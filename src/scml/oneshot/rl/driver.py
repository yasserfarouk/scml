"""
Runs a world with RL agents controlled from outside, calling their policies exactly when a deployed agent would.

`WorldDriver` steps a world normally (``world.step()``) in a worker thread. The controlled agents are
`OneShotRLAgent` instances whose model is replaced by one that hands the observation to the caller and waits
for its action. Their policies are therefore asked to act at the same moments and with the same
observations as when they are deployed in a real world or tournament (``counter_all`` and, unless skipped,
``first_proposals``), instead of once per negotiation round as `SCMLBaseWorld.step_with` does.

Example::

    driver = WorldDriver(world, agent_ids)
    request = driver.next_request()
    while request is not None:
        agent_id, observation = request
        driver.respond(agent_id, policy(observation))
        request = driver.next_request()
    driver.close()
"""

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from negmas import SAOResponse

    from scml.oneshot.agent import OneShotAgent
    from scml.oneshot.rl.agent import OneShotRLAgent
    from scml.oneshot.world import SCMLBaseWorld

__all__ = ["WorldDriver", "DriverClosed", "controlled_agent", "remove_time_limits"]

_SAO_MECHANISM = "negmas.sao.SAOMechanism"


class DriverClosed(BaseException):
    """Raised inside the world (from a controlled agent's model) to stop it when the driver is closed.

    Remarks:
        - It derives from `BaseException` so that worlds isolating agent exceptions do not swallow it.
    """


def controlled_agent(world: SCMLBaseWorld, agent_id: str) -> OneShotAgent:
    """The agent object (not its adapter) with the given id in a OneShot world."""
    agent = world.agents[agent_id]
    return getattr(agent, "_obj", agent)  # type: ignore[return-value]


def remove_time_limits(world: SCMLBaseWorld) -> None:
    """Removes the wall-clock limits of a world that has not started yet.

    Remarks:
        - A world driven from outside waits for its controller (e.g. while a learner updates its policy), so
          wall-clock limits (on the simulation, each negotiation and each negotiation step) would end
          negotiations or the simulation depending on the controller's speed.
        - Only wall-clock limits change: the number of negotiation rounds and simulation days are kept, so
          contracts, scores, observations and rewards are those of the same world run with ample time.
        - Mechanisms are created from ``world.mechanisms`` when negotiations start: call this before the
          world's first step.
    """
    inf = float("inf")
    world.time_limit = inf  # type: ignore[attr-defined]
    world.neg_time_limit = inf  # type: ignore[attr-defined]
    world.neg_step_time_limit = inf  # type: ignore[attr-defined]
    mechanisms = getattr(world, "mechanisms", None)
    if mechanisms and _SAO_MECHANISM in mechanisms:
        params = mechanisms[_SAO_MECHANISM]
        params["hidden_time_limit"] = inf


class WorldDriver:
    """
    Steps a world in a worker thread and serves the policy calls of its controlled `OneShotRLAgent` s one at a time.

    Args:
        world: A world that has not been stepped yet.
        agent_ids: The ids of the controlled agents. Each must be a `OneShotRLAgent` (or subclass) with one
                   observation encoder and one action decoder (its model is replaced by the driver).
        remove_limits: If ``True`` (default), the world's wall-clock limits are removed (see
                       `remove_time_limits`). Pass ``False`` only if the controller always answers quickly.

    Remarks:
        - Requests come one at a time, in the order the world asks the agents to act, as
          ``(agent_id, observation)``. The observation is encoded by that agent's own observation encoder.
        - `next_request` returns ``None`` only when the simulation has ended.
        - Between requests the world is paused, so the controlled agents' AWIs (scores, offers, contracts)
          can be read safely, e.g. to compute rewards.
        - An exception raised by a controlled agent (e.g. while decoding an action) is re-raised by
          `next_request` even if the world isolates agent exceptions. Exceptions of other agents follow
          the world's own rules.
        - The worker thread is a daemon and is created by `start` (called by the first `next_request`), so an
          environment holding a driver that has not started can be pickled.
        - `close` stops the world (if it is still running) and waits for the worker thread to end.
    """

    def __init__(self, world: SCMLBaseWorld, agent_ids: Iterable[str], remove_limits: bool = True):
        from scml.oneshot.rl.agent import OneShotRLAgent

        self.world = world
        self.agent_ids = tuple(agent_ids)
        if not self.agent_ids:
            raise ValueError("No controlled agents given")
        self.agents: dict[str, OneShotRLAgent] = {}
        for aid in self.agent_ids:
            agent = controlled_agent(world, aid)
            if not isinstance(agent, OneShotRLAgent):
                raise ValueError(f"Agent {aid} is a {type(agent).__name__}, not a OneShotRLAgent: it cannot be driven")
            self.agents[aid] = agent
        if remove_limits:
            remove_time_limits(world)
        self._requests: queue.Queue = queue.Queue()
        self._actions: dict[str, queue.Queue] = {aid: queue.Queue() for aid in self.agent_ids}
        self._thread: threading.Thread | None = None
        self._pending: str | None = None
        self._closed = False
        self._finished = False
        self._error: BaseException | None = None
        self.last_actions: dict[str, dict[str, SAOResponse]] = {aid: {} for aid in self.agent_ids}
        """The last decoded action of every controlled agent (responses to partners)."""
        for aid, agent in self.agents.items():
            self._attach(aid, agent)

    # ------------------------------------------------------------------ public API

    @property
    def finished(self) -> bool:
        """``True`` once the simulation has ended (or the driver was closed)."""
        return self._finished

    @property
    def pending(self) -> str | None:
        """The id of the agent whose request was returned and not answered yet, if any."""
        return self._pending

    def start(self) -> None:
        """Starts the world in the worker thread (called by the first `next_request`)."""
        if self._thread is not None:
            return
        if self._closed:
            raise RuntimeError("The driver is closed")
        self._thread = threading.Thread(target=self._run, name=f"WorldDriver-{self.world.id}", daemon=True)
        self._thread.start()

    def next_request(self) -> tuple[str, Any] | None:
        """Waits for the next policy call: ``(agent_id, observation)``, or ``None`` when the simulation has ended."""
        if self._pending is not None:
            raise RuntimeError(f"Answer the request of {self._pending} (respond) before asking for the next one")
        if self._finished:
            self._raise_error()
            return None
        self.start()
        kind, payload = self._requests.get()
        if kind == "request":
            self._raise_error()
            self._pending = payload[0]
            return payload
        self._finished = True
        self._raise_error()
        return None

    def respond(self, agent_id: str, action: Any) -> None:
        """Answers the pending request of `agent_id` with `action` (as its model would return it)."""
        if self._pending != agent_id:
            raise RuntimeError(f"No pending request of {agent_id} (pending: {self._pending})")
        self._pending = None
        self._actions[agent_id].put(("action", action))

    def run_to_end(self, policies: dict[str, Any]) -> None:
        """Runs the remaining simulation answering every request with ``policies[agent_id](observation)``."""
        request = self.next_request()
        while request is not None:
            aid, obs = request
            self.respond(aid, policies[aid](obs))
            request = self.next_request()

    def close(self) -> None:
        """Stops the world if it is running and waits for the worker thread to end (safe to call repeatedly)."""
        if self._closed:
            return
        self._closed = True
        thread = self._thread
        if thread is None or not thread.is_alive():
            self._finished = True
            return
        for q in self._actions.values():
            q.put(("close", None))
        # drain requests made while closing so that the worker never blocks
        while thread.is_alive():
            try:
                kind, payload = self._requests.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "request":
                self._actions[payload[0]].put(("close", None))
        thread.join()
        self._finished = True
        self._pending = None

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()

    def __getstate__(self):
        raise TypeError("A WorldDriver cannot be pickled; create it after the environment is copied (e.g. in reset())")

    # ------------------------------------------------------------------ internals

    def _raise_error(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            self._finished = True
            raise error

    def _attach(self, aid: str, agent: OneShotRLAgent) -> None:
        driver = self

        def model(observation: Any) -> Any:
            if driver._closed:
                raise DriverClosed()
            driver._requests.put(("request", (aid, observation)))
            kind, action = driver._actions[aid].get()
            if kind == "close":
                raise DriverClosed()
            return action

        agent._models = [model]  # type: ignore[attr-defined]
        original_decode = agent.decode_action

        def decode_action(action: Any) -> dict[str, SAOResponse]:
            decoded = original_decode(action)
            driver.last_actions[aid] = decoded
            return decoded

        agent.decode_action = decode_action  # type: ignore[method-assign]
        # a controlled agent's own errors must reach the controller even in worlds isolating agent exceptions
        for name in ("counter_all", "first_proposals", "init", "before_step", "step"):
            setattr(agent, name, self._recording(getattr(agent, name)))

    def _recording(self, method):
        driver = self

        def wrapped(*args, **kwargs):
            try:
                return method(*args, **kwargs)
            except Exception as e:
                if driver._error is None:
                    driver._error = e
                raise

        return wrapped

    def _run(self) -> None:
        try:
            while self.world.step():
                if self._error is not None:
                    break
        except DriverClosed:
            pass
        except BaseException as e:  # noqa: BLE001 (reported to the controller)
            if self._error is None:
                self._error = e
        finally:
            self._requests.put(("end", None))
