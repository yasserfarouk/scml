"""
Simple multi-agent RL (MARL) for SCML: environments, standard trainers, deployment and evaluation.

The intended use (SCML 2027 OneShot) is *self-play training, single-factory deployment*: train one policy
that controls several factories of the same world at once (each factory has its own observation and
acts on its own negotiations, the policy weights are shared), then deploy it as an ordinary
`OneShotRLAgent` that controls ONE factory in a normal world next to built-in and other teams' agents.

Example:
    Train a shared policy with stable-baselines3 PPO and deploy it::

        from scml.oneshot.rl.marl import evaluate_single_factory, make_marl_env, rl_agent_params, train_shared_policy

        model = train_shared_policy(n_agents=4, total_timesteps=20_000, n_steps=20)  # SB3 PPO by default
        scores = evaluate_single_factory({"marl": rl_agent_params(model)}, n_worlds=4)

Remarks:
    - Everything here works without optional dependencies except the trainers: `as_pettingzoo` needs
      ``pettingzoo``, `make_sb3_vec_env` needs ``supersuit`` and ``stable-baselines3``, and
      `train_shared_policy` / `train_best_response` need ``stable-baselines3``
      (``pip install "scml[marl]"``).
    - By default worlds follow the 2027 rules (a band of prices around one price per negotiation) and the
      codec is the one `make_observation_encoder` / `make_action_decoder` choose for them (price-aware, one
      index per price of the band). This is the codec `OneShotRLAgent` uses by default in 2027 worlds, so a
      trained model is deployed by passing only the model (see `rl_agent_params`).
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import attrs
import gymnasium as gym
import numpy as np

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import ANACOneShotContext, BaseContext, world_type_matches
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.common import model_wrapper
from scml.oneshot.rl.env import is_std_context, use_fast_simulator
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.observation import ObservationEncoder
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import RewardFunction
from scml.oneshot.rl.single_price import (
    context_price_band,
    is_single_price_context,
    is_single_price_world,
    world_price_band,
    world_type_price_band,
)

try:  # PettingZoo is optional: the adapter only subclasses ParallelEnv when it is installed
    from pettingzoo import ParallelEnv as _ParallelEnvBase
except ImportError:  # pragma: no cover - exercised only without pettingzoo
    _ParallelEnvBase = object  # type: ignore[assignment,misc]

__all__ = [
    "Policy",
    "make_marl_context",
    "make_marl_env",
    "is_std_context",
    "PettingZooParallelEnv",
    "as_pettingzoo",
    "make_sb3_vec_env",
    "SingleAgentView",
    "train_shared_policy",
    "train_best_response",
    "rl_agent_params",
    "deployment_context",
    "evaluate_single_factory",
    "average_return",
    "exploitability",
]

Policy = Callable[[np.ndarray], np.ndarray]
"""A policy maps one agent's observation to its action (e.g. ``scml.oneshot.rl.model_wrapper(sb3_model)``)."""


def _missing(package: str, what: str) -> ImportError:
    return ImportError(f"{what} needs the optional package '{package}'. Install it with: pip install 'scml[marl]'")


# ---------------------------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------------------------


def make_marl_context(
    n_agents: int = 4, year: int = 2027, context_type: type[BaseContext] | None = None, track: str = "oneshot", **kwargs: Any
) -> BaseContext:
    """
    A context generating worlds with `n_agents` controlled factories (placeholders).

    Args:
        n_agents: Number of controlled factories per world.
        year: Competition year. The worlds follow the year's rules (e.g. the price band of 2027 OneShot worlds).
        context_type: The context type (default: `ANACOneShotContext`, or `ANACStdContext` for the std track,
                      i.e. competition-like worlds).
        track: ``oneshot`` or ``std``.
        **kwargs: Passed to the context (e.g. ``n_steps=20`` for shorter training episodes,
                  ``placeholder_levels=(0, 1)`` to fix the level of each controlled factory).

    Remarks:
        Controlled factories are placed like any competitor (randomly on the levels unless
        ``placeholder_levels`` is given), so they may negotiate with each other.
    """
    if n_agents < 1:
        raise ValueError(f"n_agents must be at least 1 (got {n_agents})")
    if track not in ("oneshot", "std"):
        raise ValueError(f"Unknown track {track}: use oneshot or std")
    if track == "std":
        from scml.std.agents.nothing import StdPlaceholder
        from scml.std.context import ANACStdContext

        kwargs.setdefault("placeholder_types", (StdPlaceholder,) * n_agents)
        if len(kwargs["placeholder_types"]) != n_agents:
            raise ValueError(f"Got {len(kwargs['placeholder_types'])} placeholder_types for {n_agents=}")
        return (context_type or ANACStdContext)(year=year, **kwargs)  # type: ignore[call-arg]
    context_type = context_type or ANACOneShotContext
    kwargs.setdefault("placeholder_types", (Placeholder,) * n_agents)
    if len(kwargs["placeholder_types"]) != n_agents:
        raise ValueError(f"Got {len(kwargs['placeholder_types'])} placeholder_types for {n_agents=}")
    return context_type(year=year, **kwargs)  # type: ignore[call-arg]


def _default_codec(context: BaseContext, obs_params: dict[str, Any], action_params: dict[str, Any]):
    if is_std_context(context):
        from scml.std.rl import FlexibleActionDecoder as StdActionDecoder
        from scml.std.rl import FlexibleObservationEncoder as StdObservationEncoder

        return StdObservationEncoder(context=context, **obs_params), StdActionDecoder(context=context, **action_params)
    return make_observation_encoder(context, **obs_params), make_action_decoder(context, **action_params)


@_renamed_kwargs(_CODEC_KWARG_RENAMES)
def make_marl_env(
    context: BaseContext | None = None,
    n_agents: int = 4,
    year: int = 2027,
    reward_function: RewardFunction | Sequence[RewardFunction] | None = None,
    observation_encoder: ObservationEncoder | Callable[[BaseContext], ObservationEncoder] | None = None,
    action_decoder: ActionDecoder | Callable[[BaseContext], ActionDecoder] | None = None,
    observation_encoder_params: dict[str, Any] | None = None,
    action_decoder_params: dict[str, Any] | None = None,
    check_context: bool = True,
    track: str = "oneshot",
    fast: bool | str = False,
    deployment_timing: bool = False,
    control: str = "some",
    **context_params: Any,
) -> OneShotMAEnv:
    """
    Creates a ready-to-train multi-agent OneShot environment (PettingZoo parallel API).

    Args:
        context: The context generating the worlds. Its ``placeholder_types`` define the controlled
                 factories. If `None`, ``make_marl_context(n_agents, year, **context_params)`` is used.
        n_agents: Number of controlled factories (only used if `context` is `None`).
        year: Competition year (only used if `context` is `None`; the worlds follow that year's rules).
        reward_function: One reward function for all agents or one per agent (default: score change).
        observation_encoder: Any observation encoder, or a callable creating one from the context. Default:
                             `make_observation_encoder` (price-free in single-price worlds, price-aware with one
                             index per price of the band in price-band worlds). Every agent gets
                             its own copy.
        action_decoder: Any action decoder, or a callable creating one from the context. Default: `make_action_decoder`.
        observation_encoder_params: Extra parameters of the default observation encoder.
        action_decoder_params: Extra parameters of the default action decoder.
        track: ``oneshot`` (default) or ``std`` (only used if `context` is `None`). The track of an explicit
               context is read from its world type; std worlds use `StdMAEnv` and the std flexible codec.
        fast: Use the fast simulator (`scml.oneshot.rl.fastsim.FastOneShotMAEnv`, ~25x more simulated days per
              second, and the policy is queried exactly when a deployed `OneShotRLAgent` is). It supports
              single-price and price-band (e.g. 2027) OneShot contexts with built-in partners. ``"auto"`` uses it when it
              supports the context, and `OneShotMAEnv` otherwise. ``True`` raises `ValueError` if it cannot.
              ``"fast"``/``"standard"`` are aliases of ``True``/``False``. See `scml.oneshot.rl.make_rl_env` for
              the single-agent counterpart.
        deployment_timing: Run the world normally and ask each policy to act exactly when a deployed agent is
                           asked (turn-based: one active agent per step; see `OneShotMAEnv`). Not used by the
                           fast simulator, which always has deployment timing.
        check_context: Check that the codec's context covers the environment's context. Pass `False` for
                       a codec whose context is broader than any generated context (e.g. a deployment codec).
        control: ``"some"`` (default): the policy controls `n_agents` factories, built-in agents run the others.
                 ``"all"``: the policy controls EVERY factory of worlds drawn as in the self-play evaluation (no
                 built-in agents): returns ``scml.oneshot.rl.selfplay.make_selfplay_env(track=track, year=year,
                 fast=fast, ...)``, to which `**context_params` (e.g. ``agents_per_level=(4, 5)``, ``pad=True``,
                 ``reward="mean"``, ``n_steps=20``) and the codec/reward arguments are passed. With `context`,
                 its worlds are used instead and the policy controls all its placeholders (contextual self-play;
                 `check_context` then checks the codec against sampled worlds). `n_agents` is not used.
        **context_params: Passed to `make_marl_context` (e.g. ``n_steps=20``). Not allowed with `context`.

    Returns:
        A `OneShotMAEnv` with the codec of `make_observation_encoder` / `make_action_decoder`:
        the price-free codec in single-price worlds, the price-aware flexible codec otherwise (with
        ``n_prices = 2b + 1`` in price-band worlds, e.g. 2027 OneShot worlds).
        It uses the fast settings (synchronous negotiator calls, no per-step detail logs).

    Remarks:
        - Every call creates a new codec, so environments made by separate calls share no state.
        - For a world in which ALL factories are controlled, pass a context whose generated worlds
          contain only placeholders (number of placeholders == number of factories).
    """
    if control == "all":
        from scml.oneshot.rl.selfplay import make_selfplay_env

        return make_selfplay_env(  # type: ignore[return-value]
            track=track,
            year=year,
            fast=fast,
            observation_encoder=observation_encoder,
            action_decoder=action_decoder,
            observation_encoder_params=observation_encoder_params,
            action_decoder_params=action_decoder_params,
            reward_function=reward_function,  # type: ignore[arg-type]
            deployment_timing=deployment_timing,
            context=context,
            check_context=check_context,
            **context_params,
        )
    if control != "some":
        raise ValueError(f"Unknown control {control!r}: use 'some' (n_agents factories) or 'all' (every factory)")
    if context is None:
        context = make_marl_context(n_agents, year, track=track, **context_params)
    elif context_params:
        raise ValueError(f"Context parameters {sorted(context_params)} cannot be used with an explicit context")
    default_obs, default_action = None, None
    if observation_encoder is None or action_decoder is None:
        default_obs, default_action = _default_codec(context, observation_encoder_params or {}, action_decoder_params or {})
    if observation_encoder is None:
        observation_encoder = default_obs
    elif not isinstance(observation_encoder, ObservationEncoder):
        observation_encoder = observation_encoder(context)
    if action_decoder is None:
        action_decoder = default_action
    elif not isinstance(action_decoder, ActionDecoder):
        action_decoder = action_decoder(context)
    if use_fast_simulator(context, fast):
        from scml.oneshot.rl.fastsim.multi_env import FastOneShotMAEnv

        return FastOneShotMAEnv(
            action_decoders=action_decoder, observation_encoders=observation_encoder, reward_functions=reward_function, context=context
        )
    env_type = OneShotMAEnv
    if is_std_context(context):
        from scml.std.rl.multi_env import StdMAEnv

        env_type = StdMAEnv
    return env_type(
        action_decoders=action_decoder,  # type: ignore[arg-type]
        observation_encoders=observation_encoder,  # type: ignore[arg-type]
        reward_functions=reward_function,
        context=context,
        check_context=check_context,
        deployment_timing=deployment_timing,
    )


class PettingZooParallelEnv(_ParallelEnvBase):  # type: ignore[misc,valid-type]
    """
    A `pettingzoo.ParallelEnv` wrapping a `OneShotMAEnv` (or `StdMAEnv`).

    `OneShotMAEnv` follows the PettingZoo parallel API without depending on PettingZoo. Libraries that check
    ``isinstance(env, pettingzoo.ParallelEnv)`` (SuperSuit, RLlib's ``ParallelPettingZooEnv``, TorchRL's
    ``PettingZooWrapper``) need this wrapper. Create it with `as_pettingzoo`.
    """

    def __init__(self, env: OneShotMAEnv):
        self.env = env
        self.metadata = env.metadata
        self.possible_agents = list(env.possible_agents)
        self.render_mode = None

    @property
    def agents(self) -> list[str]:  # type: ignore[override]
        return self.env.agents

    @property
    def observation_spaces(self) -> dict[str, gym.spaces.Space]:  # type: ignore[override]
        return self.env.observation_spaces

    @property
    def action_spaces(self) -> dict[str, gym.spaces.Space]:  # type: ignore[override]
        return self.env.action_spaces

    def observation_space(self, agent: str) -> gym.spaces.Space:
        return self.env.observation_space(agent)

    def action_space(self, agent: str) -> gym.spaces.Space:
        return self.env.action_space(agent)

    def reset(self, seed: int | None = None, options: dict | None = None):
        return self.env.reset(seed=seed, options=options)

    def step(self, actions):
        return self.env.step(actions)

    def state(self) -> np.ndarray:
        return self.env.state()

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


def as_pettingzoo(env: OneShotMAEnv) -> PettingZooParallelEnv:
    """Wraps a multi-agent SCML environment as a `pettingzoo.ParallelEnv` (needs ``pettingzoo``)."""
    if _ParallelEnvBase is object:
        raise _missing("pettingzoo", "as_pettingzoo")
    return PettingZooParallelEnv(env)


def make_sb3_vec_env(make_env: Callable[[], OneShotMAEnv] | None = None, n_envs: int = 1, n_cpus: int = 0, **marl_env_params: Any):
    """
    A stable-baselines3 `VecEnv` in which every controlled factory is one sub-environment (parameter sharing).

    Args:
        make_env: Creates one multi-agent environment (default: ``make_marl_env(**marl_env_params)``).
        n_envs: Number of multi-agent environments (worlds) run side by side.
        n_cpus: Processes used to run them (0: all in this process). With ``n_cpus > 0`` `make_env` must
                be picklable (a module-level function or a `functools.partial` of one).
        **marl_env_params: Passed to `make_marl_env` if `make_env` is `None`.

    Returns:
        A VecEnv with ``n_envs * n_agents`` sub-environments for any stable-baselines3 algorithm. All agents
        must have the same observation and action spaces (true for the codec of `make_marl_env`).

    Remarks:
        - Uses SuperSuit's ``pettingzoo_env_to_vec_env_v1`` and ``concat_vec_envs_v1``.
        - Agents with no running negotiation in a step (``infos[agent]["active"]`` is `False`) still appear as
          sub-environments: their actions are ignored and their observation is repeated.
    """
    try:
        import supersuit as ss
    except ImportError as e:
        raise _missing("supersuit", "make_sb3_vec_env") from e
    if make_env is None:
        env = make_marl_env(**marl_env_params)
    else:
        if marl_env_params:
            raise ValueError("Pass either make_env or parameters for make_marl_env, not both")
        env = make_env()
    spaces_ = {(repr(env.observation_space(a)), repr(env.action_space(a))) for a in env.possible_agents}
    if len(spaces_) != 1:
        raise ValueError("Parameter sharing needs the same observation and action spaces for all agents")
    venv = ss.pettingzoo_env_to_vec_env_v1(as_pettingzoo(env))
    venv = ss.concat_vec_envs_v1(venv, n_envs, num_cpus=n_cpus, base_class="gymnasium")
    return _sb3_vec_env_wrapper()(venv)


def _sb3_vec_env_wrapper() -> type:
    """SuperSuit's SB3 wrapper with the ``seed`` method stable-baselines3 (>= 2) calls (missing in SuperSuit 3.11)."""
    from supersuit.vector.sb3_vector_wrapper import SB3VecEnvWrapper

    class SeedableSB3VecEnv(SB3VecEnvWrapper):
        _next_seed: int | None = None

        def seed(self, seed: int | None = None):  # type: ignore[override]
            self._next_seed = seed
            return [None if seed is None else seed + i for i in range(self.num_envs)]

        def reset(self, seed: int | None = None, options: dict | None = None):  # type: ignore[override]
            if seed is None:
                seed, self._next_seed = self._next_seed, None
            observations, self.reset_infos = self.venv.reset(seed=seed, options=options)
            return observations

    return SeedableSB3VecEnv


class SingleAgentView(gym.Env):
    """
    A gymnasium environment controlling ONE agent of a multi-agent environment; the others follow fixed policies.

    Use it to train a best response against a frozen policy (exploitability), for independent learners
    (train each agent in turn against the others' current policies), or to run single-agent trainers on the
    same worlds as the multi-agent ones.

    Args:
        env: The multi-agent environment.
        others: The policy of every other agent: one policy for all or a mapping from agent key to policy.
                `None` means random actions.
        agent: The key of the learning agent (default: the first one).

    Remarks:
        - One `step` is one step of the multi-agent environment. Steps in which the learning agent is
          inactive (no running negotiation) are played automatically and their rewards are added to the
          next returned reward.
        - The others' policies are called only for active agents.
    """

    metadata = {"render_modes": []}

    def __init__(self, env: OneShotMAEnv, others: Policy | Mapping[str, Policy] | None = None, agent: str | None = None):
        self.env = env
        self.agent = agent if agent is not None else env.possible_agents[0]
        if self.agent not in env.possible_agents:
            raise ValueError(f"Unknown agent {self.agent}. Agents are {env.possible_agents}")
        if others is None or callable(others):
            self._others = {a: others for a in env.possible_agents if a != self.agent}
        else:
            missing = set(env.possible_agents) - {self.agent} - set(others)
            if missing:
                raise ValueError(f"No policy given for {sorted(missing)}")
            self._others = dict(others)
        self.observation_space = env.observation_space(self.agent)
        self.action_space = env.action_space(self.agent)
        self._obs: dict[str, np.ndarray] = {}
        self._infos: dict[str, dict] = {}

    def _actions(self, my_action=None) -> dict[str, Any]:
        actions = {}
        for a in self.env.agents:
            if not self._infos[a]["active"]:
                continue
            if a == self.agent:
                actions[a] = my_action
                continue
            policy = self._others[a]
            actions[a] = self.env.action_space(a).sample() if policy is None else policy(self._obs[a])
        return actions

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._obs, self._infos = self.env.reset(seed=seed, options=options)
        _, done = self._skip_inactive()  # rewards before the first decision cannot be returned by reset
        if done:  # the learning agent never negotiates in this world: try another one
            return self.reset(options=options)
        return self._obs[self.agent], self._infos[self.agent]

    def _skip_inactive(self) -> tuple[float, bool]:
        reward = 0.0
        while self.env.agents and not self._infos[self.agent]["active"]:
            self._obs, rewards, _, _, self._infos = self.env.step(self._actions())
            reward += rewards[self.agent]
        return reward, not self.env.agents

    def step(self, action):
        self._obs, rewards, _, _, self._infos = self.env.step(self._actions(action))
        reward = float(rewards[self.agent])
        extra, done = self._skip_inactive() if self.env.agents else (0.0, True)
        return self._obs[self.agent], reward + extra, bool(done), False, self._infos[self.agent]


# ---------------------------------------------------------------------------------------------
# Training with stable-baselines3
# ---------------------------------------------------------------------------------------------


def _sb3_algorithm(algorithm: str | type) -> type:
    if not isinstance(algorithm, str):
        return algorithm
    try:
        import stable_baselines3
    except ImportError as e:
        raise _missing("stable-baselines3", "Training") from e
    try:
        return getattr(stable_baselines3, algorithm.upper())
    except AttributeError as e:
        raise ValueError(f"stable-baselines3 has no algorithm {algorithm}") from e


def train_shared_policy(
    total_timesteps: int = 50_000,
    algorithm: str | type = "PPO",
    make_env: Callable[[], OneShotMAEnv] | None = None,
    n_envs: int = 1,
    n_cpus: int = 0,
    seed: int | None = 0,
    algorithm_params: dict[str, Any] | None = None,
    verbose: int = 0,
    **marl_env_params: Any,
):
    """
    Trains ONE policy controlling several factories of the same worlds (self-play with parameter sharing).

    Args:
        total_timesteps: Training budget in agent-steps (summed over all controlled factories).
        algorithm: A stable-baselines3 algorithm (class or name, e.g. ``"PPO"``, ``"A2C"``). It must support
                   ``MultiDiscrete`` actions (PPO and A2C do).
        make_env: Creates one multi-agent environment (default: ``make_marl_env(**marl_env_params)``).
        n_envs: Number of worlds simulated side by side.
        n_cpus: Processes for these worlds (0: this process).
        seed: Random seed (also seeds the worlds).
        algorithm_params: Passed to the algorithm (default for PPO: ``n_steps=256, batch_size=256``).
        verbose: Verbosity of the algorithm.
        **marl_env_params: Passed to `make_marl_env` (e.g. ``n_agents=4, n_steps=20, fast="auto"``: ``fast``
                           chooses the fast or the standard simulator).

    Returns:
        The trained stable-baselines3 model. Deploy it with ``OneShotRLAgent(**rl_agent_params(model))``.
    """
    cls = _sb3_algorithm(algorithm)
    venv = make_sb3_vec_env(make_env, n_envs=n_envs, n_cpus=n_cpus, **marl_env_params)
    params = dict(algorithm_params or {})
    if cls.__name__ == "PPO":
        params.setdefault("n_steps", 256)
        params.setdefault("batch_size", 256)
    model = cls("MlpPolicy", venv, seed=seed, verbose=verbose, **params)
    model.learn(total_timesteps=total_timesteps)
    venv.close()
    return model


def train_best_response(
    against: Policy | Mapping[str, Policy] | None,
    total_timesteps: int = 50_000,
    algorithm: str | type = "PPO",
    make_env: Callable[[], OneShotMAEnv] | None = None,
    agent: str | None = None,
    seed: int | None = 0,
    algorithm_params: dict[str, Any] | None = None,
    verbose: int = 0,
    **marl_env_params: Any,
):
    """
    Trains one agent while every other controlled factory follows `against` (e.g. a frozen trained policy).

    The gain of this best response over `against` itself (both evaluated with `SingleAgentView` or
    `evaluate_single_factory`) estimates how exploitable `against` is. With ``against=None`` the others act
    randomly. The arguments are those of `train_shared_policy` (pass ``fast=True``/``False``/``"auto"`` to choose the
    simulator, as in `make_marl_env`).
    """
    cls = _sb3_algorithm(algorithm)
    env = SingleAgentView(make_env() if make_env is not None else make_marl_env(**marl_env_params), others=against, agent=agent)
    params = dict(algorithm_params or {})
    if cls.__name__ == "PPO":
        params.setdefault("n_steps", 256)
        params.setdefault("batch_size", 64)
    model = cls("MlpPolicy", env, seed=seed, verbose=verbose, **params)
    model.learn(total_timesteps=total_timesteps)
    return model


# ---------------------------------------------------------------------------------------------
# Deployment and evaluation
# ---------------------------------------------------------------------------------------------


def _max(x: Any) -> int:
    return int(max(x)) if isinstance(x, (tuple, list)) else int(x)


def _structurally_valid(context: BaseContext, world: Any) -> tuple[bool, str]:
    """Whether the codec of `context` can encode the world: same rules (year group, track, single price or price band), a number
    of levels the context generates (its value, or any value of its range) and at most as many lines as the context
    allows. More factories per level than the context allows are accepted with a `GroupingWarning` (the codec has one
    slot per partner for the context's largest number, so partners then share slots)."""
    ok, reason = _same_rules(context, world)
    if not ok:
        return ok, reason
    n_processes = getattr(context, "n_processes", None)
    if n_processes is not None:
        low, high = (min(n_processes), max(n_processes)) if isinstance(n_processes, (tuple, list)) else (n_processes, n_processes)
        if not low <= world.n_processes <= high:
            return False, f"{world.n_processes=} but the codec handles {n_processes} levels"
    # the world's own structure: its info keeps the generator's arguments (e.g. a range of factories per level)
    profiles = [world.agent_profiles[aid] for aid in world.non_system_agent_ids]
    n_lines = getattr(context, "n_lines", None)
    world_lines = max((int(p.n_lines) for p in profiles), default=0)
    if n_lines is not None and world_lines > _max(n_lines):
        return False, f"world has {world_lines} lines but the codec handles {n_lines}"
    per_level = getattr(context, "n_agents_per_process", None)
    counts = np.bincount([int(p.level) for p in profiles]).tolist() if profiles else []
    if per_level is not None and counts and max(counts) > _max(per_level):
        _warn_grouping(max(counts), _max(per_level))
    return True, ""


def _warn_grouping(n_partners: int, n_slots: int) -> None:
    from scml.oneshot.rl.common import _WARNED, GroupingWarning

    key = (n_partners, n_slots, -1)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        f"the world has up to {n_partners} factories per level (partners per side) but the codec has {n_slots} slots "
        f"per side: partners will share slots (summed offers, randomly split quantities). Expect lower performance; "
        f"build the codec from a context covering this world.",
        GroupingWarning,
        stacklevel=3,
    )


def _position_valid(context: BaseContext, world: Any, agent_ids: Sequence[str] | None) -> tuple[bool, str]:
    """Whether the given agents are at the level a context with a fixed ``level`` (e.g. `SupplierContext`,
    `ConsumerContext`) trains for (``-1``: the last level). Contexts without one accept any position."""
    level = getattr(context, "level", None)
    if level is None or not agent_ids:
        return True, ""
    expected = world.n_processes - 1 if level < 0 else level
    for aid in agent_ids:
        if int(world.agent_profiles[aid].level) != expected:
            return False, f"{aid} is on level {world.agent_profiles[aid].level} but the codec's context trains level {expected}"
    return True, ""


def _same_rules(context: BaseContext, world: Any) -> tuple[bool, str]:
    """Whether the world follows the rules of the context's worlds (a 2024 context rejects 2027 worlds)."""
    expected = getattr(context, "world_type", None)
    if expected is not None and not world_type_matches(expected, type(world), same_year_rules=True):
        return False, f"{type(world).__name__} worlds do not follow the rules of {expected.__name__} worlds"
    if expected is not None and not is_std_context(context) and world_type_price_band(expected) is not None:
        # world types whose rules set a price band (e.g. 2027 OneShot and its rule variants): the codec handles one band
        band, world_band = context_price_band(context), world_price_band(world)
        if band != world_band:
            return False, f"the world has the price band {world_band} but the codec handles the price band {band}"
        if band == 0 and is_single_price_context(context) and not is_single_price_world(world):
            return False, "the world has more than one price per negotiation but the codec handles single-price worlds"
    return True, ""


def _is_valid_world_for_deployment(self, world, raise_on_failure=False, warn_on_failure=False, types=None, **kwargs) -> bool:
    _ = types  # any agent types
    ok, reason = _structurally_valid(self, world)
    if ok:
        ok, reason = _position_valid(self, world, kwargs.get("agent_ids"))
    if not ok and raise_on_failure:
        raise AssertionError(reason)
    if not ok and warn_on_failure:
        import warnings

        warnings.warn(reason, stacklevel=2)
    return ok


_DEPLOYMENT_TYPES: dict[type, type] = {}


def _rebuild_deployment(base: type, state: Any) -> BaseContext:
    """Unpickles a deployment context (its class is created on demand, also in other processes)."""
    obj = object.__new__(_deployment_type(base))
    obj.__setstate__(state)  # type: ignore[attr-defined]
    return obj


def _reduce_deployment(self) -> tuple:
    # the class is created at run time: pickle the context through its base class (importable everywhere)
    return _rebuild_deployment, (type(self).__bases__[0], self.__getstate__())


def _deployment_type(cls: type) -> type:
    """A subclass of a context type (same fields and slots) whose world check is only structural."""
    if cls not in _DEPLOYMENT_TYPES:
        name = f"Deployment{cls.__name__}"
        sub = type(
            name,
            (cls,),
            {
                "__slots__": (),
                "__module__": __name__,
                "__qualname__": name,
                "is_valid_world": _is_valid_world_for_deployment,
                "__reduce__": _reduce_deployment,
            },
        )
        globals()[name] = sub
        _DEPLOYMENT_TYPES[cls] = sub
    return _DEPLOYMENT_TYPES[cls]


def deployment_context(context: BaseContext) -> BaseContext:
    """
    A copy of `context` for the codec of a deployed agent: it accepts any world the codec can encode.

    This is a **deployment-only** check. It deliberately ignores the training context's ranges (number of
    days, economics, agent types), which still define the worlds used for training and the default
    codec's validity (e.g. `ANACOneShotContext` for 2027 accepts 20-200 days, as in ``anac2027_oneshot``).

    Remarks:
        A `OneShotRLAgent` uses its model only if its codec's context accepts the world, otherwise it silently
        falls back. A training context rejects worlds with agent types outside its ``non_competitors`` (other
        teams' agents, other RL agents), with a number of days outside its ``n_steps`` range, or with economic
        parameters outside its ranges (e.g. SCML 2027 tournament worlds use other profit means than
        ``ANACOneShotContext``). The returned context has the same fields (so a codec built on it has the
        same spaces) but only checks the world's structure: the number of levels, of production lines and of
        factories per level. Never use it to generate worlds.
    """
    deploy = attrs.evolve(context)
    # contexts derive world_type/world_params from the year on construction: keep the original ones
    if hasattr(context, "world_type"):
        object.__setattr__(deploy, "world_type", context.world_type)
    if hasattr(context, "world_params"):
        object.__setattr__(deploy, "world_params", dict(context.world_params))
    deploy.__class__ = _deployment_type(type(context))
    return deploy


def rl_agent_params(
    model: Any,
    context: BaseContext | None = None,
    deterministic: bool = True,
    fallback_type: type[OneShotAgent] | None = None,
    observation_encoder_params: dict[str, Any] | None = None,
    action_decoder_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Parameters of a `OneShotRLAgent` running a trained model in ONE factory of any (competition) world.

    Args:
        model: A stable-baselines3 model (anything with ``predict``) or a `Policy` callable.
        context: The training context (default: 2027 OneShot competition worlds; pass the std training context
                 for std policies and run them in a `StdRLAgent`). The codec is the default of
                 `make_marl_env` built on
                 ``deployment_context(context)`` so that the model is used in any world (any agent types and
                 number of days) instead of falling back. Pass `observation_encoders` / `action_decoders`
                 yourself to `OneShotRLAgent` if you trained with another codec.
        deterministic: Use the deterministic action of stable-baselines3 models.
        fallback_type: The agent used in worlds the codec does not support (``None``: the default of
                       `OneShotRLAgent`).
        observation_encoder_params: Parameters of the default observation encoder, as given to the training
                                    environment (e.g. ``{"continuous": True}``).
        action_decoder_params: Parameters of the default action decoder, as given to the training environment.

    Returns:
        ``dict(models=..., observation_encoders=..., action_decoders=...)`` for ``OneShotRLAgent(**params)``.
    """
    policy = model_wrapper(model, deterministic=deterministic) if hasattr(model, "predict") else model
    if context is None:
        context = ANACOneShotContext(year=2027)
    deploy = deployment_context(context)
    obs_encoder, action_decoder = _default_codec(deploy, dict(observation_encoder_params or {}), dict(action_decoder_params or {}))
    params: dict[str, Any] = {"models": [policy], "observation_encoders": [obs_encoder], "action_decoders": [action_decoder]}
    if fallback_type is not None:
        params["fallback_type"] = fallback_type
    return params


def evaluate_single_factory(
    candidates: Mapping[str, type[OneShotAgent] | dict[str, Any] | tuple[type[OneShotAgent], dict[str, Any]]],
    n_worlds: int = 4,
    context: BaseContext | None = None,
    seed: int = 0,
    n_steps: int | tuple[int, int] | None = None,
    track: str = "oneshot",
) -> dict[str, dict[str, Any]]:
    """
    Puts each candidate in ONE factory of the same normal worlds and compares their scores.

    Args:
        candidates: Maps a name to an agent type, to `OneShotRLAgent` parameters (e.g. from `rl_agent_params`)
                    or to a ``(type, params)`` tuple.
        n_worlds: Number of worlds. World ``i`` is generated with seed ``seed + i`` for every candidate, so all
                  candidates face the same initial world (same factory, partners, exogenous contracts).
        context: Generates the worlds; its placeholder is the evaluated factory. Default: 2027 competition
                 worlds (``ANACOneShotContext(year=2027)``) whose other factories run built-in
                 agents. To evaluate against other agents (e.g. past winners) pass a context with those as
                 ``non_competitors``.
        seed: Base seed.
        n_steps: Overrides the number of days of the default context.
        track: ``oneshot`` or ``std`` (default context only; RL parameters run in a `StdRLAgent` in std worlds).

    Returns:
        For each candidate: ``scores`` (one per world), ``mean``, ``std`` and ``fallbacks`` (worlds in which an
        RL agent did NOT use its model but its fallback agent; these scores are not the policy's).
    """
    if context is None:
        kw: dict[str, Any] = {} if n_steps is None else {"n_steps": n_steps}
        if track == "std":
            from scml.std.context import ANACStdContext

            context = ANACStdContext(year=2027, **kw)
        else:
            context = ANACOneShotContext(year=2027, **kw)
    rl_type = OneShotRLAgent
    if is_std_context(context):
        from scml.std.rl import StdRLAgent

        rl_type = StdRLAgent
    if len(context.placeholder_types) != 1:  # type: ignore[attr-defined]
        raise ValueError("The evaluation context must have exactly one placeholder (the evaluated factory)")
    results: dict[str, dict[str, Any]] = {}
    for name, candidate in candidates.items():
        if isinstance(candidate, dict):
            atype, params = rl_type, candidate
        elif isinstance(candidate, tuple):
            atype, params = candidate
        else:
            atype, params = candidate, {}
        if not issubclass(atype, OneShotRLAgent):
            # a built-in type may also fill other factories: a subclass marks the evaluated one
            atype = _evaluated_type(atype)
        scores, fallbacks = [], 0
        for i in range(n_worlds):
            _seed_all(seed + i)
            world, agents = context.generate(types=(atype,), params=(params,))
            world.run()
            agent = agents[0]
            if isinstance(agent, OneShotRLAgent) and agent.has_no_valid_model():
                fallbacks += 1
            scores.append(float(world.scores()[agent.id]))
        results[name] = {"scores": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores)), "fallbacks": fallbacks}
    return results


_EVAL_TYPES: dict[type, type] = {}


def _evaluated_type(atype: type) -> type:
    """A subclass of `atype` registered in this module (worlds create agents from their importable class name)."""
    if atype not in _EVAL_TYPES:
        name = f"Evaluated{atype.__name__}"
        cls = type(name, (atype,), {"__module__": __name__, "__qualname__": name})
        globals()[name] = cls
        _EVAL_TYPES[atype] = cls
    return _EVAL_TYPES[atype]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))


def average_return(
    policy: Policy | None,
    make_env: Callable[[], OneShotMAEnv],
    others: Policy | Mapping[str, Policy] | None = None,
    n_episodes: int = 4,
    seed: int = 0,
    agent: str | None = None,
) -> float:
    """
    The mean episode return of `policy` controlling `agent` while the other controlled factories follow `others`.

    Args:
        policy: The evaluated policy (`None`: random actions).
        make_env: Creates the multi-agent environment.
        others: Policies of the other controlled factories (`None`: random).
        n_episodes: Episodes; episode ``i`` uses seed ``seed + i`` so that different policies see the same worlds.
        seed: Base seed.
        agent: The evaluated agent key (default: the first).
    """
    view = SingleAgentView(make_env(), others=others, agent=agent)
    total = 0.0
    for i in range(n_episodes):
        obs, _ = view.reset(seed=seed + i)
        done = False
        while not done:
            action = view.action_space.sample() if policy is None else policy(obs)
            obs, reward, done, _, _ = view.step(action)
            total += reward
    return total / n_episodes


def exploitability(
    policy: Policy,
    make_env: Callable[[], OneShotMAEnv],
    total_timesteps: int = 50_000,
    n_episodes: int = 8,
    seed: int = 0,
    algorithm: str | type = "PPO",
    algorithm_params: dict[str, Any] | None = None,
) -> dict[str, float]:
    """
    Estimates how much a learner gains by best-responding to `policy` played by all other controlled factories.

    Trains a best response (`train_best_response`) and compares its return with the return of `policy` itself
    in the same seat and worlds.

    Returns:
        ``policy`` (return of the policy against itself), ``best_response`` (return of the trained best
        response against the policy) and ``gap`` (their difference; smaller means harder to exploit). The gap is
        a lower bound: a longer-trained best response may gain more.
    """
    br = train_best_response(
        policy, total_timesteps=total_timesteps, algorithm=algorithm, make_env=make_env, seed=seed, algorithm_params=algorithm_params
    )
    br_policy = model_wrapper(br, deterministic=True)
    own = average_return(policy, make_env, others=policy, n_episodes=n_episodes, seed=seed + 1000)
    best = average_return(br_policy, make_env, others=policy, n_episodes=n_episodes, seed=seed + 1000)
    return {"policy": own, "best_response": best, "gap": best - own}


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
