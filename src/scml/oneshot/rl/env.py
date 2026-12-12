import random
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register

from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import BaseContext, FixedPartnerNumbersOneShotContext
from scml.oneshot.rl.action import ActionManager
from scml.oneshot.rl.observation import ObservationManager
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction
from scml.oneshot.world import SCMLBaseWorld

try:
    from negmas.helpers.rand import get_seed
except ImportError:  # negmas is too old to have a global seed

    def get_seed() -> int | None:  # type: ignore[misc]
        return None


__all__ = ["OneShotEnv", "make_vector_env"]


def _disable_per_step_details(world: SCMLBaseWorld, world_params: dict[str, Any]) -> None:
    """Stops a world created without logs from saving negotiation/simulation details every step.

    Remarks:
        - negmas always assigns a log folder to a world (even with ``no_logs=True``) so, unless told
          otherwise, it rewrites its simulation, negotiation and offer tables (parquet/csv) to disk
          after *every* simulation step. In an RL environment (where the world is stepped once per
          negotiation round) this dominated the cost of ``step()``.
        - These tables are only written to disk. Nothing in the simulation reads them so contracts,
          scores, observations and rewards are not affected.
        - Nothing is changed if the world was asked to log (``no_logs=False`` with ``fast=False``) or
          if ``saved_details_level`` was given explicitly in the context's ``world_params``.
    """
    if "saved_details_level" in world_params or not getattr(world, "_no_logs", False):
        return
    if hasattr(world, "_saved_details_level"):
        world._saved_details_level = 0  # type: ignore[attr-defined]


_SAO_MECHANISM = "negmas.sao.SAOMechanism"


def _use_sync_calls(world: SCMLBaseWorld, world_params: dict[str, Any], sync_calls: bool = True) -> None:
    """Makes the negotiations of a world generated for RL training call negotiators synchronously.

    Args:
        world: The newly generated world (before its first step).
        world_params: The ``world_params`` of the context that generated the world.
        sync_calls: If ``False``, the world is left untouched.

    Remarks:
        - By default negmas runs every negotiator call through a thread pool
          (`negmas.helpers.timeout.TimeoutCaller`) to enforce per-call time limits. With ``sync_calls``
          the call is made directly in the calling thread. Responses are identical, only the per-call
          time limit is not enforced (the negotiation's own time limits still apply).
        - This is meant for training only, where the partner agents are trusted (built-in) agents.
          Tournaments and worlds running deployed RL agents keep the world's own setting.
        - Nothing is changed if ``sync_calls`` was given explicitly in the context's ``world_params``
          (either directly or in the parameters of ``negmas.sao.SAOMechanism`` under ``mechanisms``).
        - Only the world is changed. The context (and its ``world_params``) is never modified.
        - Mechanisms are created from ``world.mechanisms`` when negotiations start, so this must be
          called before the world is stepped.
    """
    if not sync_calls or "sync_calls" in world_params:
        return
    if "sync_calls" in ((world_params.get("mechanisms") or {}).get(_SAO_MECHANISM) or {}):
        return
    mechanisms = getattr(world, "mechanisms", None)
    if not mechanisms or _SAO_MECHANISM not in mechanisms:
        return
    mechanisms[_SAO_MECHANISM]["sync_calls"] = True


class OneShotEnv(gym.Env):
    def __init__(
        self,
        action_manager: ActionManager,
        observation_manager: ObservationManager,
        reward_function: RewardFunction = DefaultRewardFunction(),
        context: BaseContext = FixedPartnerNumbersOneShotContext(),
        agent_type: type[OneShotAgent] = Placeholder,
        agent_params: dict[str, Any] | None = None,
        extra_checks: bool = True,
        skip_after_negotiations: bool = True,
        render_mode=None,
        debug=False,
        sync_calls: bool = True,
    ):
        """
        An RL training environment controlling one agent of an SCML OneShot world.

        Args:
            sync_calls: If ``True`` (default), negotiators in the generated worlds are called synchronously,
                        without the thread-pool hop negmas uses to enforce per-call time limits. This is
                        faster and does not change any observation, reward or contract. Pass ``False``
                        to enforce per-call time limits (e.g. when training against untrusted or possibly
                        hanging partner agents). A ``sync_calls`` value in the context's ``world_params``
                        always takes precedence.

        Remarks:
            ``sync_calls`` affects only worlds generated by this environment. Deployed agents
            (e.g. `OneShotRLAgent`) running in normal worlds or tournaments are not affected.
        """
        # the managers must handle every world this environment can generate
        assert action_manager.context.contains_context(context, raise_on_failure=debug), (
            "Action Manager is not compatible with the given environment.\n"
            "Some worlds that can be generated by this environment are not handled"
            " correctly by this action manager"
        )

        assert observation_manager.context.contains_context(context, raise_on_failure=debug), (
            "observation Manager is not compatible with the given environment.\n"
            "Some worlds that can be generated by this environment are not handled"
            " correctly by this observation manager"
        )
        self._skip_after_negotiations = skip_after_negotiations
        self._extra_checks = extra_checks
        self._reward_function = reward_function
        self._world: SCMLBaseWorld = None  # type: ignore
        self._agent_type = agent_type
        self._agent_params = agent_params if agent_params is not None else {}
        self._agent_id: str = ""
        self._agent: OneShotAgent = None  # type: ignore
        self._obs_manager = observation_manager
        self._action_manager = action_manager
        self._context = context
        self.action_space = action_manager.make_space()
        self.observation_space = observation_manager.make_space()
        self.render_mode = render_mode
        self._negmas_seeded = False
        self._last_obs: Any = None
        self._sync_calls = sync_calls
        # self.reset()

    def _get_obs(self):
        return self._obs_manager.encode(self._agent.awi)
        # return {"agent": self._agent_location, "target": self._target_location}

    def _get_first_obs(self):
        return self._obs_manager.make_first_observation(self._agent.awi)

    def calc_info(self):
        """Calculates info to be returned from `step()`."""
        return {}

    def _render_frame(self):
        """Used for rendering. Override with your rendering code"""
        pass

    def close(self):
        pass

    def render(self):
        return self._render_frame()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        """Starts an episode in a new world generated by the context.

        Remarks:
            - A given `seed` seeds gymnasium's ``np_random``, python's `random` and numpy's global generator (world
              generation uses both), so the same seed gives the same world and observations.
            - The observation manager's history (e.g. previously received offers) is cleared by its
              ``reset()`` method, if it has one, so that nothing leaks from the previous episode.
        """
        super().reset(seed=seed, options=options)
        negmas_seed = get_seed()
        if seed is None and negmas_seed is not None:
            # NEGMAS_RAND_SEED is set. Seed everything negmas does not cover
            # once per environment and then let the seeded streams advance so
            # that later episodes still differ from the first one.
            if not self._negmas_seeded:
                self._negmas_seeded = True
                random.seed(negmas_seed)
                self.action_space.seed(negmas_seed % (2**32))
                self.observation_space.seed(negmas_seed % (2**32))
        else:
            random.seed(seed)
            if seed is not None:
                np.random.seed(seed % (2**32))
        obs_reset = getattr(self._obs_manager, "reset", None)
        if callable(obs_reset):
            obs_reset()
        self._world, agents = self._context.generate(
            types=(self._agent_type,),
            params=(self._agent_params,),
        )
        assert len(agents) == 1
        world_params = getattr(self._context, "world_params", None) or {}
        _disable_per_step_details(self._world, world_params)
        _use_sync_calls(self._world, world_params, self._sync_calls)
        self._agent = agents[0]
        if self._extra_checks:
            assert self._context.is_valid_world(self._world, agent_ids=(self._agent.id,))  # type: ignore[call-arg]
        self._agent_id = self._agent.id
        self._world.step_with({}, init=True)
        observation = self._get_first_obs()
        self._last_obs = observation
        info = self.calc_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):  # type: ignore
        """Applies the action for one negotiation round.

        Remarks:
            - The episode terminates when the world ends: the last day is negotiated and its profit is part of
              the reward (it used to terminate when the last day started).
            - When the agent has no running negotiation (e.g. at the end of the world), the last observation is
              returned again.
        """
        reward_info = self._reward_function.before_action(self._agent.awi)
        decoded_action = self._action_manager.decode(self._agent.awi, action)
        terminated = not self._world.step_with(
            {self._agent_id: decoded_action}  # type: ignore
        )
        reward = self._reward_function(self._agent.awi, decoded_action, reward_info)
        if self._skip_after_negotiations:
            while not terminated and len(self._agent.awi.current_states) < 1:
                reward_info = self._reward_function.before_action(self._agent.awi)
                terminated = not self._world.step_with(
                    {self._agent_id: {}}  # type: ignore
                )
                reward += self._reward_function(self._agent.awi, {}, reward_info)
        terminated = bool(terminated)
        if self._agent.awi.current_states:
            self._last_obs = self._get_obs()
        obs = self._last_obs
        info = self.calc_info()

        if self.render_mode == "human":
            self._render_frame()

        return obs, reward, terminated, False, info


register(
    id="scml/OneShot-v0",
    entry_point="scml.oneshot.rl.env:OneShotEnv",
    max_episode_steps=None,
)


def make_vector_env(
    make_env: Callable[[], gym.Env] | Sequence[Callable[[], gym.Env]],
    n_envs: int | None = None,
    asynchronous: bool = True,
    **kwargs,
) -> gym.vector.VectorEnv:
    """
    Creates a gymnasium vector environment running several SCML environments (in parallel if `asynchronous`).

    Args:
        make_env: A callable that creates a *new* environment every time it is called (with its own
                  observation/action managers), or a list of such callables (one per environment).
        n_envs: Number of environments. Required if `make_env` is a single callable.
        asynchronous: If `True`, use `gymnasium.vector.AsyncVectorEnv` (one process per environment),
                      otherwise use `gymnasium.vector.SyncVectorEnv` (all environments in this process).
        **kwargs: Passed to the vector environment's constructor.

    Returns:
        The vector environment. Seed all its environments with ``venv.reset(seed=seed)`` (environment
        ``i`` gets seed ``seed + i``).

    Remarks:
        - Every environment needs its own observation and action managers because
          `FlexibleObservationManager` keeps the previously received offers. Construct them
          inside `make_env` rather than sharing instances.
        - With ``asynchronous=True`` each `make_env` is pickled and sent to a new process
          (spawned on macOS/Windows) so it must be picklable: use a module-level function or a
          `functools.partial` of one, not a lambda or a local function.
        - Example::

              from functools import partial

              from scml.oneshot.context import FixedPartnerNumbersOneShotContext
              from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager, OneShotEnv
              from scml.oneshot.rl.env import make_vector_env


              def make_env(context_type=FixedPartnerNumbersOneShotContext):
                  context = context_type()
                  return OneShotEnv(
                      action_manager=FlexibleActionManager(context=context),
                      observation_manager=FlexibleObservationManager(context=context),
                      context=context,
                  )


              if __name__ == "__main__":  # needed for multiprocessing on macOS/Windows
                  venv = make_vector_env(partial(make_env), n_envs=8)
                  obs, info = venv.reset(seed=42)
                  obs, rewards, terminated, truncated, info = venv.step(venv.action_space.sample())
    """
    if callable(make_env):
        if n_envs is None:
            raise ValueError("n_envs must be given when make_env is a single callable")
        fns = [make_env] * n_envs
    else:
        fns = list(make_env)
        if n_envs is not None and n_envs != len(fns):
            raise ValueError(f"Got {len(fns)} environment makers but {n_envs=}")
    if asynchronous:
        return gym.vector.AsyncVectorEnv(fns, **kwargs)
    return gym.vector.SyncVectorEnv(fns, **kwargs)
