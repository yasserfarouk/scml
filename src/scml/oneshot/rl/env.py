import random
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import BaseContext, FixedPartnerNumbersOneShotContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.driver import WorldDriver
from scml.oneshot.rl.observation import ObservationEncoder, forward_negotiation_ends
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction
from scml.oneshot.world import SCMLBaseWorld

try:
    from negmas.helpers.rand import get_seed
except ImportError:  # negmas is too old to have a global seed

    def get_seed() -> int | None:  # type: ignore[misc]
        return None


__all__ = [
    "OneShotEnv",
    "make_vector_env",
    "make_rl_env",
    "fast_simulator_unsupported",
    "use_fast_simulator",
    "is_std_context",
    "SIMULATORS",
]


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
    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        action_decoder: ActionDecoder,
        observation_encoder: ObservationEncoder,
        reward_function: RewardFunction = DefaultRewardFunction(),
        context: BaseContext = FixedPartnerNumbersOneShotContext(),
        agent_type: type[OneShotAgent] = Placeholder,
        agent_params: dict[str, Any] | None = None,
        extra_checks: bool = True,
        skip_after_negotiations: bool = True,
        render_mode=None,
        debug=False,
        sync_calls: bool = True,
        deployment_timing: bool = True,
    ):
        """
        An RL training environment controlling one agent of an SCML OneShot world.

        Args:
            deployment_timing: If ``True`` (default), the world runs normally and the policy is asked to act exactly
                               when a deployed `OneShotRLAgent` asks its model (when the agent responds to offers and
                               makes first proposals; see `WorldDriver`): every `step()` answers one such call. The
                               observations a policy sees in training are then those it sees when deployed. If
                               ``False``, the world is advanced one negotiation round per `step()` with
                               `SCMLBaseWorld.step_with` (the previous behaviour), which asks the policy
                               about twice per round, the first time before partners' offers arrived.
            sync_calls: If ``True`` (default), negotiators in the generated worlds are called synchronously,
                        without the thread-pool hop negmas uses to enforce per-call time limits. This is
                        faster and does not change any observation, reward or contract. Pass ``False``
                        to enforce per-call time limits (e.g. when training against untrusted or possibly
                        hanging partner agents). A ``sync_calls`` value in the context's ``world_params``
                        always takes precedence.

        Remarks:
            - ``sync_calls`` affects only worlds generated by this environment. Deployed agents
              (e.g. `OneShotRLAgent`) running in normal worlds or tournaments are not affected.
            - With ``deployment_timing``, the controlled agent is a `OneShotRLAgent` (``agent_type`` must be
              `Placeholder` or a `OneShotRLAgent` subclass) using this environment's codec, and the generated
              worlds have no wall-clock limits (the world waits for the learner; see `remove_time_limits`).
        """
        if deployment_timing and not (agent_type is Placeholder or _is_rl_agent_type(agent_type)):
            raise ValueError(f"With deployment_timing, agent_type must be Placeholder or a OneShotRLAgent subclass (got {agent_type})")
        # the codec must handle every world this environment can generate
        assert action_decoder.context.contains_context(context, raise_on_failure=debug), (
            "Action decoder is not compatible with the given environment.\n"
            "Some worlds that can be generated by this environment are not handled"
            " correctly by this action decoder"
        )

        assert observation_encoder.context.contains_context(context, raise_on_failure=debug), (
            "Observation encoder is not compatible with the given environment.\n"
            "Some worlds that can be generated by this environment are not handled"
            " correctly by this observation encoder"
        )
        self._skip_after_negotiations = skip_after_negotiations
        self._extra_checks = extra_checks
        self._reward_function = reward_function
        self._world: SCMLBaseWorld = None  # type: ignore
        self._agent_type = agent_type
        self._agent_params = agent_params if agent_params is not None else {}
        self._agent_id: str = ""
        self._agent: OneShotAgent = None  # type: ignore
        self._obs_encoder = observation_encoder
        self._action_decoder = action_decoder
        self._context = context
        self.action_space = action_decoder.make_space()
        self.observation_space = observation_encoder.make_space()
        self.render_mode = render_mode
        self._negmas_seeded = False
        self._last_obs: Any = None
        self._sync_calls = sync_calls
        self._deployment_timing = deployment_timing
        self._driver: WorldDriver | None = None
        # self.reset()

    def _get_obs(self):
        return self._obs_encoder.encode(self._agent.awi)
        # return {"agent": self._agent_location, "target": self._target_location}

    def _get_first_obs(self):
        return self._obs_encoder.make_first_observation(self._agent.awi)

    def calc_info(self):
        """Calculates info to be returned from `step()`."""
        return {}

    def _render_frame(self):
        """Used for rendering. Override with your rendering code"""
        pass

    def close(self):
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get("_driver") is not None:
            raise TypeError("A OneShotEnv in the middle of an episode cannot be pickled (copy it before reset())")
        return state

    def render(self):
        return self._render_frame()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        """Starts an episode in a new world generated by the context.

        Remarks:
            - A given `seed` seeds gymnasium's ``np_random``, python's `random` and numpy's global generator (world
              generation uses both), so the same seed gives the same world and observations.
            - The observation encoder's history (e.g. previously received offers) is cleared by its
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
        obs_reset = getattr(self._obs_encoder, "reset", None)
        if callable(obs_reset):
            obs_reset()
        if self._deployment_timing:
            return self._reset_driven()
        # step_with plays one offer per mechanism step: the only path that needs half-round stepping
        self._world, agents = self._context.generate(
            types=(self._agent_type,),
            params=(self._agent_params,),
            one_offer_per_step=True,
        )
        assert len(agents) == 1
        world_params = getattr(self._context, "world_params", None) or {}
        _disable_per_step_details(self._world, world_params)
        _use_sync_calls(self._world, world_params, self._sync_calls)
        self._agent = agents[0]
        # the encoder hears of every negotiation of the agent that ends (as a deployed OneShotRLAgent's encoders do)
        forward_negotiation_ends(self._agent, lambda: [self._obs_encoder])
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

    def _generate(self) -> OneShotAgent:
        agent_type = self._agent_type
        params = dict(self._agent_params)
        if self._deployment_timing and agent_type is Placeholder:
            from scml.oneshot.rl.agent import OneShotRLAgent

            agent_type, params = OneShotRLAgent, {}
        self._world, agents = self._context.generate(types=(agent_type,), params=(params,))
        assert len(agents) == 1
        world_params = getattr(self._context, "world_params", None) or {}
        _disable_per_step_details(self._world, world_params)
        _use_sync_calls(self._world, world_params, self._sync_calls)
        agent = agents[0]
        if self._extra_checks:
            assert self._context.is_valid_world(self._world, agent_ids=(agent.id,))  # type: ignore[call-arg]
        return agent

    def _reset_driven(self) -> tuple[Any, dict[str, Any]]:
        self.close()
        for _ in range(100):
            agent = self._generate()
            # the agent acts with this environment's codec (its model is the driver)
            agent._obs_encoders = [self._obs_encoder]  # type: ignore[attr-defined]
            agent._action_decoders = [self._action_decoder]  # type: ignore[attr-defined]
            agent._default_obs_encoders = False  # type: ignore[attr-defined]
            agent._default_action_decoders = False  # type: ignore[attr-defined]
            self._agent, self._agent_id = agent, agent.id
            self._driver = WorldDriver(self._world, [agent.id])
            request = self._driver.next_request()
            if agent.has_no_valid_model():  # type: ignore[attr-defined]
                handles_prices = agent._handles_prices(self._action_decoder, self._obs_encoder)  # type: ignore[attr-defined]
                self.close()
                if not handles_prices:
                    raise ValueError(
                        "The price-free codec needs a single-price world but the context generates worlds with more than one "
                        "price per negotiation (e.g. 2024 rules or a price band): use make_observation_encoder/make_action_decoder"
                    )
                raise RuntimeError(f"The environment's codec does not accept a world its context generated ({self._world.name})")
            if request is not None:
                break
            # nothing to decide in this world (very rare): use another one
            self.close()
        else:
            raise RuntimeError("100 worlds in a row had no decision for the controlled agent")
        self._last_obs = request[1]
        info = self.calc_info()
        if self.render_mode == "human":
            self._render_frame()
        return self._last_obs, info

    def _step_driven(self, action) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        driver = self._driver
        if driver is None or driver.finished:
            raise RuntimeError("step() called before reset() or after the episode ended")
        awi = self._agent.awi
        reward_info = self._reward_function.before_action(awi)
        driver.respond(self._agent_id, action)
        request = driver.next_request()
        reward = self._reward_function(awi, driver.last_actions[self._agent_id], reward_info)
        terminated = request is None
        if request is not None:
            self._last_obs = request[1]
        else:
            self.close()
        info = self.calc_info()
        if self.render_mode == "human":
            self._render_frame()
        return self._last_obs, float(reward), terminated, False, info

    def step(self, action):  # type: ignore
        """Applies the action: answers one policy call (deployment timing) or plays one negotiation round.

        Remarks:
            - With deployment timing (default), the action answers the policy call returned by the previous
              `reset()` or `step()`, and the world runs until the next call (or its end). The reward is the reward
              function's value over that period.
            - The episode terminates when the world ends: the last day is negotiated and its profit is part of
              the reward (it used to terminate when the last day started).
            - When the agent has no running negotiation (e.g. at the end of the world), the last observation is
              returned again.
        """
        if self._deployment_timing:
            return self._step_driven(action)
        reward_info = self._reward_function.before_action(self._agent.awi)
        decoded_action = self._action_decoder.decode(self._agent.awi, action)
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


def _is_rl_agent_type(agent_type: Any) -> bool:
    from scml.oneshot.rl.agent import OneShotRLAgent

    return isinstance(agent_type, type) and issubclass(agent_type, OneShotRLAgent)


register(
    id="scml/OneShot-v0",
    entry_point="scml.oneshot.rl.env:OneShotEnv",
    max_episode_steps=None,
)


def make_vector_env(
    make_env: Callable[..., gym.Env] | Sequence[Callable[..., gym.Env]] | None = None,
    n_envs: int | None = None,
    asynchronous: bool = True,
    fast: bool | str | None = None,
    env_params: dict[str, Any] | None = None,
    **kwargs,
) -> gym.vector.VectorEnv:
    """
    Creates a gymnasium vector environment running several SCML environments (in parallel if `asynchronous`).

    Args:
        make_env: A callable that creates a *new* environment every time it is called (with its own
                  codec), or a list of such callables (one per environment).
                  `None` means `make_rl_env` (with `env_params`).
        n_envs: Number of environments. Required unless `make_env` is a list.
        asynchronous: If `True`, use `gymnasium.vector.AsyncVectorEnv` (one process per environment),
                      otherwise use `gymnasium.vector.SyncVectorEnv` (all environments in this process).
        fast: The simulator (see `make_rl_env`): ``True``/``"fast"``, ``False``/``"standard"`` or ``"auto"``.
              If given, it is passed to every `make_env` call as ``fast=...`` (so `make_env` must accept it).
              `None` (default) passes nothing (`make_rl_env` then uses the standard simulator).
        env_params: Passed to `make_rl_env` when `make_env` is `None` (e.g. ``{"context": context}``).
        **kwargs: Passed to the vector environment's constructor.

    Returns:
        The vector environment. Seed all its environments with ``venv.reset(seed=seed)`` (environment
        ``i`` gets seed ``seed + i``).

    Remarks:
        - Every environment needs its own codec because
          `FlexibleObservationEncoder` keeps the previously received offers. Construct them
          inside `make_env` rather than sharing instances.
        - With ``asynchronous=True`` each `make_env` is pickled and sent to a new process
          (spawned on macOS/Windows) so it must be picklable: use a module-level function or a
          `functools.partial` of one, not a lambda or a local function.
        - Example::

              from functools import partial

              from scml.oneshot.context import FixedPartnerNumbersOneShotContext
              from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotEnv
              from scml.oneshot.rl.env import make_vector_env


              def make_env(context_type=FixedPartnerNumbersOneShotContext):
                  context = context_type()
                  return OneShotEnv(
                      action_decoder=FlexibleActionDecoder(context=context),
                      observation_encoder=FlexibleObservationEncoder(context=context),
                      context=context,
                  )


              if __name__ == "__main__":  # needed for multiprocessing on macOS/Windows
                  venv = make_vector_env(partial(make_env), n_envs=8)
                  obs, info = venv.reset(seed=42)
                  obs, rewards, terminated, truncated, info = venv.step(venv.action_space.sample())
    """
    if make_env is None:
        make_env = partial(make_rl_env, **(env_params or {}))
    elif env_params:
        raise ValueError("env_params are only used without make_env (pass them to make_env instead)")
    if fast is not None:
        _simulator(fast)  # fail early on unknown values
        make_env = partial(make_env, fast=fast) if callable(make_env) else [partial(f, fast=fast) for f in make_env]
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


# ---------------------------------------------------------------------------------------------
# Choosing the simulator: the fast one (scml.oneshot.rl.fastsim) or the standard one (real worlds)
# ---------------------------------------------------------------------------------------------

SIMULATORS = ("auto", "fast", "standard")
"""Names of the simulator choices (`make_rl_env` and `make_marl_env` also accept ``True``/``False`` for fast/standard)."""


def _simulator(fast: bool | str) -> bool | str:
    """Normalizes a simulator choice to ``True``, ``False`` or ``"auto"``."""
    if fast is True or fast == "fast":
        return True
    if fast is False or fast is None or fast == "standard":
        return False
    if fast == "auto":
        return "auto"
    raise ValueError(f"Unknown simulator {fast!r}: use True/'fast', False/'standard' or 'auto'")


def is_std_context(context: BaseContext) -> bool:
    """Whether the context generates standard-track worlds."""
    world_type = getattr(context, "world_type", None)
    return world_type is not None and world_type.__module__.startswith("scml.std")


def fast_simulator_unsupported(context: BaseContext) -> str | None:
    """
    Why the fast simulator (`scml.oneshot.rl.fastsim`) cannot simulate the worlds of `context` (`None` if it can).

    Remarks:
        The fast simulator supports single-price, price-band (e.g. SCML 2027) or two-price (SCML 2024-2026) OneShot contexts whose non-controlled agents
        (``non_competitors``) all have a fast port (`scml.oneshot.rl.fastsim.FAST_PARTNERS`) and whose
        ``negotiation_initiator`` is ``"buyer"`` or ``"seller"`` (`scml.oneshot.rl.fastsim.SUPPORTED_INITIATORS`).
    """
    from scml.oneshot.rl.single_price import is_price_band_context, is_single_price_context, is_two_price_context

    if is_std_context(context):
        return "the fast simulator does not support standard-track (std) worlds"
    if not (is_single_price_context(context) or is_price_band_context(context) or is_two_price_context(context)):
        return "the fast simulator supports single-price, price-band or 2024-2026 (two-price) OneShot contexts only"
    from scml.oneshot.rl.fastsim.market import SUPPORTED_INITIATORS
    from scml.oneshot.rl.single_price import context_negotiation_initiator

    initiator = context_negotiation_initiator(context)
    if initiator not in SUPPORTED_INITIATORS:
        return f"the fast simulator supports negotiation_initiator {SUPPORTED_INITIATORS} only (got {initiator!r})"
    partners = getattr(context, "non_competitors", None)
    if partners:
        from negmas.helpers import get_class

        from scml.oneshot.rl.fastsim.partners import FAST_PARTNERS

        missing = [t for t in (get_class(p) if isinstance(p, str) else p for p in partners) if t not in FAST_PARTNERS]
        if missing:
            return f"the fast simulator has no port of {[t.__name__ for t in missing]} (it supports {[t.__name__ for t in FAST_PARTNERS]})"
    return None


def use_fast_simulator(context: BaseContext, fast: bool | str) -> bool:
    """
    Whether to use the fast simulator for `context`.

    Args:
        context: The context generating the training worlds.
        fast: ``True``/``"fast"``: always (raises `ValueError` if the fast simulator does not support `context`);
              ``False``/``"standard"``: never; ``"auto"``: whenever the fast simulator supports `context`.
    """
    fast = _simulator(fast)
    if not fast:
        return False
    reason = fast_simulator_unsupported(context)
    if reason is not None and fast is True:
        raise ValueError(f"Cannot use the fast simulator: {reason}. Use fast='auto' or the standard simulator (fast=False)")
    return reason is None


@_renamed_kwargs(_CODEC_KWARG_RENAMES)
def make_rl_env(
    context: BaseContext | None = None,
    fast: bool | str = False,
    observation_encoder: ObservationEncoder | Callable[[BaseContext], ObservationEncoder] | None = None,
    action_decoder: ActionDecoder | Callable[[BaseContext], ActionDecoder] | None = None,
    reward_function: RewardFunction | None = None,
    year: int = 2027,
    track: str = "oneshot",
    observation_encoder_params: dict[str, Any] | None = None,
    action_decoder_params: dict[str, Any] | None = None,
    opponents: str | None = None,
    **context_params: Any,
) -> gym.Env:
    """
    Creates a ready-to-train single-agent RL environment with the fast or the standard simulator.

    The single-agent counterpart of `scml.oneshot.rl.marl.make_marl_env` (same codec, rewards and `fast`
    switch).

    Args:
        context: The context generating the worlds, with ONE placeholder (the controlled factory). If `None`,
                 ``make_marl_context(1, year, track=track, **context_params)``: competition-like worlds.
        fast: The simulator. ``True`` (or ``"fast"``): `scml.oneshot.rl.fastsim.FastOneShotEnv` (single-price
              or price-band OneShot worlds, e.g. 2027, with built-in partners; many times faster); raises `ValueError` for other
              contexts. ``False`` (or ``"standard"``): `OneShotEnv` (`StdEnv` for std contexts), which runs
              real worlds of any year. ``"auto"``: the fast simulator whenever it supports the context.
        observation_encoder: Any observation encoder, or a callable creating one from the context. Default: that
                             of a deployed `OneShotRLAgent` (price-free in single-price worlds, price-aware with
                             ``n_prices = 2b + 1`` in price-band worlds).
        action_decoder: Any action decoder, or a callable creating one from the context. Default: as above.
        reward_function: The reward (default: the change of the agent's score).
        year: Competition year (only used if `context` is `None`; the worlds follow that year's rules).
        track: ``oneshot`` or ``std`` (only used if `context` is `None`).
        observation_encoder_params: Extra parameters of the default observation encoder.
        action_decoder_params: Extra parameters of the default action decoder.
        opponents: ``None`` (default): the other factories run the context's agents (built-in ones by default).
                   ``"self"``: single-learner self-play: every factory of worlds drawn as in the self-play evaluation
                   is controlled, one by the learner (a random one each episode) and every other by a frozen
                   snapshot of the learner's policy. Returns ``scml.oneshot.rl.selfplay.make_selfplay_single_env``
                   (refresh its snapshots with ``SelfPlayCallback`` or its ``add_snapshot`` method), to which
                   `**context_params` (e.g. ``agents_per_level=(4, 5)``, ``n_steps=20``, ``pool_size=4``,
                   ``reward="mean"``) are passed. With `context` (contextual self-play), its worlds are used
                   instead and the learner and the snapshots control its placeholders (see
                   ``scml.oneshot.rl.selfplay.make_selfplay_env``).
        **context_params: Passed to `make_marl_context` (e.g. ``n_steps=20``). Not allowed with `context`.

    Remarks:
        - Both simulators ask the policy at the same points (those at which a deployed `OneShotRLAgent` asks
          its model) with the same codec, so a policy trained with either is deployed unchanged.
        - Every call creates a new codec, so environments made by separate calls share no state (as needed
          by `make_vector_env`).
    """
    from scml.oneshot.rl.marl import _default_codec, make_marl_context

    if opponents == "self":
        from scml.oneshot.rl.selfplay import make_selfplay_single_env

        return make_selfplay_single_env(
            fast=fast,
            observation_encoder=observation_encoder,
            action_decoder=action_decoder,
            reward_function=reward_function,
            year=year,
            track=track,
            observation_encoder_params=observation_encoder_params,
            action_decoder_params=action_decoder_params,
            context=context,
            **context_params,
        )
    if opponents is not None:
        raise ValueError(f"Unknown opponents {opponents!r}: use None (the context's agents) or 'self' (frozen copies)")
    if context is None:
        context = make_marl_context(1, year, track=track, **context_params)
    elif context_params:
        raise ValueError(f"Context parameters {sorted(context_params)} cannot be used with an explicit context")
    if observation_encoder is None or action_decoder is None:
        default_obs, default_action = _default_codec(context, observation_encoder_params or {}, action_decoder_params or {})
        observation_encoder = default_obs if observation_encoder is None else observation_encoder
        action_decoder = default_action if action_decoder is None else action_decoder
    if not isinstance(observation_encoder, ObservationEncoder):
        observation_encoder = observation_encoder(context)
    if not isinstance(action_decoder, ActionDecoder):
        action_decoder = action_decoder(context)
    reward_function = reward_function if reward_function is not None else DefaultRewardFunction()
    if use_fast_simulator(context, fast):
        from scml.oneshot.rl.fastsim.env import FastOneShotEnv

        return FastOneShotEnv(
            action_decoder=action_decoder, observation_encoder=observation_encoder, reward_function=reward_function, context=context
        )
    if is_std_context(context):
        from scml.std.rl.env import StdEnv

        return StdEnv(
            action_decoder=action_decoder, observation_encoder=observation_encoder, reward_function=reward_function, context=context
        )  # type: ignore[arg-type]
    return OneShotEnv(
        action_decoder=action_decoder, observation_encoder=observation_encoder, reward_function=reward_function, context=context
    )


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
