"""
Self-play RL training in which a policy controls EVERY factory of a world (OneShot and Std).

Two ways to train, both on worlds drawn by the year's tournament generator exactly as the self-play evaluation
(`scml.selfplay`) draws them:

1. **All-factory MARL** (`make_selfplay_env`, ``make_marl_env(control="all")``, `train_selfplay_policy`): one shared
   policy controls every factory; there are no built-in agents. Each factory has its own observation and acts on
   its own negotiations only. Worlds have one size per training run by default (``agents_per_level``), or several
   sizes padded to the largest one (``pad=True``).
2. **Single-learner self-play** (``make_rl_env(opponents="self")``, `train_selfplay_single`): one learning factory
   (a random seat in every episode); every other factory runs a FROZEN snapshot of the same policy, refreshed every
   few updates (`SelfPlayCallback`), optionally sampled from a pool of past snapshots (a league, `OpponentPool`).
   It is a plain `gymnasium.Env`: any single-agent trainer works.

Contextual self-play: pass ``context=`` to any of these entry points to train on the worlds of your own context
instead. The policy then controls every placeholder of the context, and any built-in agents of the context run the
other factories.

Rewards (``reward=``): ``"own"`` (default) is the change of the factory's own score; ``"mean"`` is the change of the
mean score of all factories, which is what the self-play evaluation ranks; a number ``w`` in [0, 1] mixes them
(``(1 - w) * own + w * mean``). A policy trained on the mean reward learns to cooperate with copies of itself; such
cooperation can be exploited by other agents in a normal tournament (one factory among other teams' agents).

Evaluation: `rl_competitor` turns a trained model into a competitor of `scml.selfplay.selfplay_evaluation` and
`evaluate_selfplay` runs that evaluation for several models and agent types. The normal single-factory view stays
available through `scml.oneshot.rl.marl.evaluate_single_factory` (``rl_agent_params(model)``) and
`scml.oneshot.rl.marl.exploitability`.

Example:
    Train with every factory controlled, then evaluate both ways::

        from scml.oneshot.rl.marl import evaluate_single_factory, rl_agent_params
        from scml.oneshot.rl.selfplay import evaluate_selfplay, train_selfplay_policy

        model = train_selfplay_policy(total_timesteps=20_000, n_steps=20, fast="auto")
        print(evaluate_single_factory({"selfplay-all": rl_agent_params(model)}, n_worlds=4))
        print(evaluate_selfplay({"selfplay-all": model}, n_configs=4, n_steps=20).summary())
"""

from __future__ import annotations

import copy
import itertools
import random
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import attrs
import gymnasium as gym
import numpy as np
from attr import define, field
from gymnasium import spaces

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.context import BaseContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.env import is_std_context, use_fast_simulator
from scml.oneshot.rl.marl import SingleAgentView, _default_codec, _missing, _sb3_algorithm, deployment_context, make_marl_context
from scml.oneshot.rl.multi_env import agent_key
from scml.oneshot.rl.observation import ObservationEncoder
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import RewardFunction
from scml.oneshot.world import apply_world_rules
from scml.placement import AllFactoriesContext, _default_placeholder
from scml.selfplay import preserved_random_state, selfplay_config, selfplay_world_size, selfplay_world_type

try:  # stable-baselines3 is optional: only SelfPlayCallback needs it
    from stable_baselines3.common.callbacks import BaseCallback as _CallbackBase
except ImportError:  # pragma: no cover - exercised only without stable-baselines3
    _CallbackBase = object  # type: ignore[assignment,misc]

__all__ = [
    "REWARDS",
    "selfplay_sizes",
    "sample_size",
    "reward_weight",
    "SelfPlayTrainingContext",
    "SelfPlayMAEnv",
    "context_size",
    "make_selfplay_env",
    "train_selfplay_policy",
    "FrozenPolicy",
    "OpponentPool",
    "SelfPlaySingleEnv",
    "make_selfplay_single_env",
    "SelfPlayCallback",
    "train_selfplay_single",
    "selfplay_codec",
    "rl_competitor",
    "evaluate_selfplay",
]

REWARDS = ("own", "mean")
"""Named rewards (a number in [0, 1] mixes them: ``(1 - w) * own + w * mean``)."""


def _year_size(track: str, year: int, mn: int | None = None, mx: int | None = None, n_processes: Any = None):
    return selfplay_world_size(track, year, mn, mx, n_processes)


MIN_FACTORIES_PER_LEVEL, MAX_FACTORIES_PER_LEVEL, _ = _year_size("oneshot", 2027)
"""The 2027 OneShot tournament generator's range of factories per level when this module was imported (both are
``SCML2027_ONESHOT_FACTORIES_PER_LEVEL``). The functions of this module do not use them: their ``None`` defaults
are resolved when called, from the year's world class (`scml.selfplay.selfplay_world_size`)."""


# ---------------------------------------------------------------------------------------------
# World sizes and rewards
# ---------------------------------------------------------------------------------------------


def _levels_range(track: str, n_processes: int | tuple[int, int] | None, year: int = 2027) -> tuple[int, int]:
    if n_processes is None:
        n_processes = _year_size(track, year)[2]  # as scml.selfplay (the year's runners)
    if isinstance(n_processes, (tuple, list)):
        return int(min(n_processes)), int(max(n_processes))
    return int(n_processes), int(n_processes)


def _check_track(track: str) -> str:
    track = str(track).lower()
    if track not in ("oneshot", "std"):
        raise ValueError(f"track must be 'oneshot' or 'std' (got {track!r})")
    return track


def selfplay_sizes(
    track: str = "oneshot",
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    year: int = 2027,
) -> list[tuple[int, ...]]:
    """Every world size (factories per level) in the range of the self-play evaluation's generator.

    Args:
        track: ``"oneshot"`` or ``"std"``.
        min_factories_per_level, max_factories_per_level, n_processes: The range of factories per level and the number
            of levels (an int or a range). ``None``: the year's tournament size (`scml.selfplay.selfplay_world_size`;
            for 2027 OneShot exactly ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories at both levels).
        year: Competition year (used for the ``None`` defaults).
    """
    track = _check_track(track)
    min_factories_per_level, max_factories_per_level, n_processes = _year_size(
        track, year, min_factories_per_level, max_factories_per_level, n_processes
    )
    if not 1 <= min_factories_per_level <= max_factories_per_level:
        raise ValueError(f"Invalid factories per level range [{min_factories_per_level}, {max_factories_per_level}]")
    lo, hi = _levels_range(track, n_processes, year)
    counts = range(min_factories_per_level, max_factories_per_level + 1)
    return [tuple(s) for n in range(lo, hi + 1) for s in itertools.product(counts, repeat=n)]


def sample_size(
    seed: int | None = None,
    track: str = "oneshot",
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    year: int = 2027,
) -> tuple[int, ...]:
    """One world size drawn uniformly from `selfplay_sizes` (the same seed gives the same size)."""
    sizes = selfplay_sizes(track, min_factories_per_level, max_factories_per_level, n_processes, year)
    return sizes[random.Random(seed).randrange(len(sizes))]


def reward_weight(reward: str | float) -> float:
    """The weight of the mean-score reward: ``"own"`` is 0, ``"mean"`` is 1, a number in [0, 1] is itself."""
    if isinstance(reward, str):
        if reward not in REWARDS:
            raise ValueError(f"Unknown reward {reward!r}: use {REWARDS} or a weight in [0, 1]")
        return 0.0 if reward == "own" else 1.0
    w = float(reward)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"The reward weight must be in [0, 1] (got {w})")
    return w


# ---------------------------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------------------------


@define
class SelfPlayTrainingContext(AllFactoriesContext):
    """An `AllFactoriesContext` whose worlds come from the year's tournament generator, as the self-play evaluation's.

    Every world has a placeholder in every factory and exactly ``agents_per_level`` factories per level; everything
    else (number of days unless `n_steps` is given, lines, costs, exogenous contracts, negotiation settings) is
    sampled by `scml.selfplay.selfplay_config` from a seed drawn from numpy's global generator, so seeding numpy
    (as the environments' ``reset(seed=...)`` does) makes the sequence of worlds reproducible.

    Args:
        agents_per_level: Factories per level, e.g. ``(4, 5)`` (fixes the number of levels too). ``None``: the
                          smallest world of the year's tournament size (`scml.selfplay.selfplay_world_size`), e.g.
                          ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories at both levels of 2027 OneShot worlds.
        track: ``"oneshot"`` or ``"std"``. Sets `world_type` (``SCML<year>OneShotWorld`` / ``SCML<year>StdWorld``).
        year: Competition year (its world class and tournament generator are used).
        n_steps: Days per world (int or range). ``None``: the year's tournament range (long episodes).
        tournament_kwargs: Passed to the tournament generator (as `scml.selfplay.selfplay_configs`'s extra kwargs).
        world_params: World constructor parameters that override the generated config (e.g. a price band
                      ``{"price_band": 2}`` or, for Std, ``{"horizon": 4}``), as `scml.selfplay.selfplay_world`'s.
                      A value replacing one of the world type's ``world_rules`` (e.g. the 2027 OneShot price band)
                      is used with a `scml.oneshot.world.WorldRuleOverrideWarning`; a rule variant as `world_class`
                      (see `scml.oneshot.rl.single_price.price_band_world_type`) changes it without a warning.
        world_class: A world type replacing the year's (a world type with class-level ``world_rules``): its rules apply
                     to the parameters that are not passed when worlds are built. The config still comes from the
                     year's generator, so a world type's generation rules do not apply.

    Remarks:
        - `non_competitors` is empty: there are no built-in agents (so the fast simulator accepts the context).
        - Use it to generate worlds, not to size codec: build those on the tournament
          context (`selfplay_codec`) so that the trained policy deploys in any competition world.
    """

    agents_per_level: tuple[int, ...] | None = None  # type: ignore[assignment]
    track: str = "oneshot"
    year: int = 2027
    n_steps: int | tuple[int, int] | None = None
    tournament_kwargs: dict[str, Any] = field(factory=dict)
    world_class: type | None = None

    def __attrs_post_init__(self):
        self.track = _check_track(self.track)
        if self.agents_per_level is None:
            mn, _, levels = _year_size(self.track, self.year)
            self.agents_per_level = (mn,) * _levels_range(self.track, levels, self.year)[0]
        self.world_type = self.world_class if self.world_class is not None else selfplay_world_type(self.track, self.year)
        self.non_competitors = ()
        default = _default_placeholder(self.world_type)
        if any(t is not default for t in self.placeholder_types):
            raise ValueError(f"SelfPlayTrainingContext uses {default.__name__} in every factory: do not pass other placeholder_types")
        super().__attrs_post_init__()

    def make_config(self) -> dict[str, Any]:
        """A tournament-like config with a placeholder in every factory (placeholder `i` is factory `i`)."""
        seed = int(np.random.randint(0, 2**31 - 1))
        # selfplay_config seeds the global generators (and negmas'): keep the caller's random state
        with preserved_random_state():
            config = selfplay_config(
                seed, self.track, self.year, n_steps=self.n_steps, agents_per_level=self.agents_per_level, **self.tournament_kwargs
            )
        config["info"]["placeholder_indices"] = list(range(self.n_factories))
        # explicit world parameters win over the generated ones (as in selfplay_world)
        config |= dict(self.world_params or {})
        if self.name:
            from negmas.helpers.strings import unique_name

            config["name"] = unique_name(self.name, add_time=False, rand_digits=4, sep=".")
        return config


# ---------------------------------------------------------------------------------------------
# All-factory MARL environment
# ---------------------------------------------------------------------------------------------


class SelfPlayMAEnv:
    """
    A multi-agent environment (PettingZoo parallel API) in which ONE policy controls every factory of every world.

    It wraps the multi-agent environments of one or several world sizes (`OneShotMAEnv`, `StdMAEnv` or
    `FastOneShotMAEnv`, all with every factory controlled) and adds the self-play reward and padding.
    Create it with `make_selfplay_env` (or ``make_marl_env(control="all")``).

    Args:
        make_env: Creates the inner environment of a world size (a tuple of factories per level). Every factory of
                  its worlds must be controlled, keyed ``agent_0 .. agent_{n-1}`` in level order.
        sizes: The world sizes. Without padding there must be exactly one.
        pad: If `True`, every episode draws one of `sizes` (uniformly) and the agents beyond the world's factories
             are *padding*: never active, zero observation, zero reward, ``infos[agent]["padding"]`` true; they end
             with the others (so SuperSuit/SB3 vector environments, which need a fixed set of agents, work).
        reward: ``"own"``, ``"mean"`` or a weight in [0, 1] (see `reward_weight`). The own reward of every factory
                is also given as ``infos[agent]["own_reward"]``.

    Remarks:
        - Inner environments are created lazily, one per size, and reused.
        - Attributes of the current inner environment (``world``, ``sim``, ``controlled_agents``, ...) are available
          on this environment.
    """

    metadata = {"name": "scml_selfplay_marl_v0", "render_modes": []}

    def __init__(
        self, make_env: Callable[[tuple[int, ...]], Any], sizes: Sequence[Sequence[int]], pad: bool = False, reward: str | float = "own"
    ):
        sizes = [tuple(int(_) for _ in s) for s in sizes]
        if not sizes:
            raise ValueError("No world size given")
        if not pad and len(sizes) != 1:
            raise ValueError(f"Got {len(sizes)} world sizes without padding: pass pad=True to train on several sizes")
        self.sizes = sizes
        self.pad = bool(pad)
        self.reward_weight = reward_weight(reward)
        self._make_env = make_env
        self._envs: dict[tuple[int, ...], Any] = {}
        self._inner: Any = None
        self._real: list[str] = []
        self._rng = np.random.default_rng()
        first = self._env(sizes[0])
        key = first.possible_agents[0]
        self._obs_space: spaces.Space = first.observation_space(key)
        self._action_space: spaces.Space = first.action_space(key)
        n = max(sum(s) for s in sizes) if pad else sum(sizes[0])
        self.possible_agents: list[str] = [agent_key(i) for i in range(n)]
        self.agents: list[str] = []
        self.observation_spaces = dict.fromkeys(self.possible_agents, self._obs_space)
        self.action_spaces = dict.fromkeys(self.possible_agents, self._action_space)
        self._blank = self._blank_observation()
        self._last_obs: dict[str, np.ndarray] = {}

    def _env(self, size: tuple[int, ...]):
        env = self._envs.get(size)
        if env is None:
            env = self._make_env(size)
            if len(env.possible_agents) != sum(size):
                raise RuntimeError(f"The environment of size {size} controls {len(env.possible_agents)} factories instead of {sum(size)}")
            if self._envs:
                for k in env.possible_agents:
                    if repr(env.observation_space(k)) != repr(self._obs_space) or repr(env.action_space(k)) != repr(self._action_space):
                        raise ValueError(
                            f"Agents of the size {size} environment have other spaces: the codec must not depend on the world size"
                        )
            self._envs[size] = env
        return env

    def _blank_observation(self) -> np.ndarray:
        space = self._obs_space
        sample = np.asarray(space.sample())
        blank = np.zeros_like(sample)
        if isinstance(space, spaces.Box):
            blank = np.clip(blank, space.low, space.high).astype(sample.dtype)
        return blank if space.contains(blank) else sample

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner") or next(iter(self.__dict__.get("_envs", {}).values()), None)
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    # ------------------------------------------------------------------ PettingZoo ParallelEnv API
    @property
    def num_agents(self) -> int:
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        return len(self.possible_agents)

    @property
    def unwrapped(self) -> SelfPlayMAEnv:
        return self

    @property
    def inner(self) -> Any:
        """The environment of the current episode's world size."""
        return self._inner

    @property
    def world_size(self) -> tuple[int, ...] | None:
        """Factories per level of the current episode's world."""
        return next((s for s, e in self._envs.items() if e is self._inner), None)

    @property
    def padding_agents(self) -> list[str]:
        """The agents with no factory in the current episode."""
        real = set(self._real)
        return [k for k in self.possible_agents if k not in real]

    def observation_space(self, agent: str) -> spaces.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            for i, k in enumerate(self.possible_agents):
                self.action_spaces[k].seed((seed + i) % (2**32))
        size = self.sizes[int(self._rng.integers(len(self.sizes)))] if self.pad else self.sizes[0]
        self._inner = self._env(size)
        observations, infos = self._inner.reset(seed=seed, options=options)
        self._real = list(self._inner.possible_agents)
        self.agents = list(self.possible_agents)
        self._last_obs = self._padded_obs(observations)
        return dict(self._last_obs), self._padded_infos(infos)

    def step(self, actions: dict[str, Any]):
        if not self.agents or self._inner is None:
            raise RuntimeError("step() called on a finished episode. Call reset() first")
        unknown = set(actions) - set(self.agents)
        if unknown:
            raise ValueError(f"Actions given for unknown agents {unknown}. Known agents are {self.agents}")
        inner_agents = set(self._inner.agents)
        observations, rewards, terminations, truncations, infos = self._inner.step({k: v for k, v in actions.items() if k in inner_agents})
        own = {k: float(rewards[k]) for k in self._real}
        mean = float(np.mean(list(own.values()))) if own else 0.0
        w = self.reward_weight
        mixed = {k: (1.0 - w) * r + w * mean for k, r in own.items()}
        infos = self._padded_infos(infos)
        for k in self._real:
            infos[k]["own_reward"] = own[k]
        terminated = all(bool(terminations[k]) for k in self._real)
        self._last_obs = self._padded_obs(observations)
        out_rewards = {k: mixed.get(k, 0.0) for k in self.possible_agents}
        out_terms = {k: bool(terminations[k]) if k in terminations else terminated for k in self.possible_agents}
        out_truncs = {k: bool(truncations.get(k, False)) for k in self.possible_agents}
        if terminated:
            self.agents = []
        return dict(self._last_obs), out_rewards, out_terms, out_truncs, infos

    def _padded_obs(self, observations: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: observations.get(k, self._blank) for k in self.possible_agents}

    def _padded_infos(self, infos: dict[str, dict]) -> dict[str, dict]:
        out = {}
        for k in self.possible_agents:
            if k in infos:
                out[k] = dict(infos[k]) | {"padding": False}
            else:
                out[k] = {"agent_id": None, "active": False, "padding": True}
        return out

    def render(self):
        return None

    def close(self):
        for env in self._envs.values():
            env.close()

    def state(self) -> np.ndarray:
        """A global state: the concatenation of all agents' latest observations (padding agents included)."""
        return np.concatenate([np.asarray(self._last_obs.get(k, self._blank)).flatten() for k in self.possible_agents])


@_renamed_kwargs(_CODEC_KWARG_RENAMES)
def selfplay_codec(
    track: str = "oneshot",
    year: int = 2027,
    observation_encoder_params: dict[str, Any] | None = None,
    action_decoder_params: dict[str, Any] | None = None,
    world_params: dict[str, Any] | None = None,
    world_type: type | None = None,
) -> tuple[ObservationEncoder, ActionDecoder]:
    """The default codec of self-play training and of `rl_competitor`.

    It is the codec a deployed agent uses in competition worlds (``make_marl_env``'s defaults, so
    ``rl_agent_params(model)`` deploys a self-play model unchanged), built on
    ``deployment_context(make_marl_context(1, year, track=track))`` so that it accepts every world of the
    tournament and self-play generators (for Std, 2-4 levels).

    `world_params` (e.g. ``{"price_band": 2}``) are the training worlds' extra parameters: they select the codec
    (a price-band context gets the price-aware codec with one index per price of the band). A value replacing one of
    the ``world_rules`` of `world_type` (default: the year's) is used, with a
    `scml.oneshot.world.WorldRuleOverrideWarning` (as the worlds give); a rule variant as `world_type` (e.g. from
    `scml.oneshot.rl.single_price.price_band_world_type`) changes it without a warning.
    """
    return _default_codec(
        _codec_context(track, year, world_params, world_type), observation_encoder_params or {}, action_decoder_params or {}
    )


def _codec_context(track: str, year: int, world_params: dict[str, Any] | None = None, world_type: type | None = None) -> BaseContext:
    """The context of the default codec: the tournament context, as a deployment context covering 2-4 std levels."""
    track = _check_track(track)
    kwargs: dict[str, Any] = {"world_params": dict(world_params)} if world_params else {}
    context = make_marl_context(1, year, track=track, **kwargs)
    if track == "std":
        lo, hi = _levels_range(track, None, year)
        n = getattr(context, "n_processes", None)
        if n is not None:
            nlo, nhi = (min(n), max(n)) if isinstance(n, (tuple, list)) else (n, n)
            context = attrs.evolve(context, n_processes=(min(lo, nlo), max(hi, nhi)))
    if world_type is not None:
        object.__setattr__(context, "world_type", world_type)
    # world parameters replacing a world rule: warned about as the worlds do (the codec follows the passed values)
    apply_world_rules(context.world_type, dict(world_params or {}), warn=True, stacklevel=3)
    return deployment_context(context)


def _make_encoder_or_decoder(coder: Any, context: BaseContext, kind: type) -> Any:
    if coder is None or isinstance(coder, kind):
        return coder
    return coder(context)


def _inner_env(
    size: tuple[int, ...],
    track: str,
    year: int,
    n_steps: int | tuple[int, int] | None,
    tournament_kwargs: dict[str, Any],
    fast: bool | str,
    observation_encoder: Any,
    action_decoder: Any,
    reward_function: Any,
    deployment_timing: bool,
    world_params: dict[str, Any] | None = None,
    world_type: type | None = None,
):
    context = SelfPlayTrainingContext(
        agents_per_level=size,
        track=track,
        year=year,
        n_steps=n_steps,
        tournament_kwargs=dict(tournament_kwargs),
        world_params=dict(world_params or {}),
        world_class=world_type,
    )
    return _context_env(
        size,
        context=context,
        fast=fast,
        observation_encoder=observation_encoder,
        action_decoder=action_decoder,
        reward_function=reward_function,
        deployment_timing=deployment_timing,
        check_context=False,
    )


def _context_env(
    size: tuple[int, ...],
    context: BaseContext,
    fast: bool | str,
    observation_encoder: Any,
    action_decoder: Any,
    reward_function: Any,
    deployment_timing: bool,
    check_context: bool,
):
    """The multi-agent environment controlling every placeholder of `context` (`size` is only the size key)."""
    if use_fast_simulator(context, fast):
        from scml.oneshot.rl.fastsim.multi_env import FastOneShotMAEnv

        return FastOneShotMAEnv(
            action_decoders=action_decoder, observation_encoders=observation_encoder, reward_functions=reward_function, context=context
        )
    if is_std_context(context):
        from scml.std.rl.multi_env import StdMAEnv as env_type
    else:
        from scml.oneshot.rl.multi_env import OneShotMAEnv as env_type
    return env_type(
        action_decoders=action_decoder,
        observation_encoders=observation_encoder,
        reward_functions=reward_function,
        context=context,
        check_context=check_context,
        deployment_timing=deployment_timing,
    )


def _check_codec(context: BaseContext, codec: Sequence[Any], n_tests: int = 10) -> None:
    """Raises `ValueError` unless the encoder and the decoder accept `n_tests` worlds sampled from `context`.

    Remarks:
        - Only the sampled worlds are checked (with the `is_valid_world` of each one's context), not the context
          parameters: the default codec is built on a deployment context, broader than any training context.
    """
    checked: set[int] = set()
    for coder in codec:
        mine = getattr(coder, "context", None)
        if mine is None or id(mine) in checked:
            continue
        checked.add(id(mine))
        try:
            ok = BaseContext.contains_context(mine, context, raise_on_failure=True, n_tests=n_tests)
        except (AssertionError, ValueError) as e:
            ok, reason = False, str(e)
        else:
            reason = ""
        if not ok:
            raise ValueError(
                f"{type(coder).__name__} does not accept every world of the context{': ' + reason if reason else ''}."
                " Pass a codec that does (or check_context=False)"
            )


def context_size(context: BaseContext) -> tuple[int, ...]:
    """The size key of a self-play environment over `context` (see `make_selfplay_env`).

    Its factories per level (``agents_per_level``) when every factory is a placeholder (e.g. an `AllFactoriesContext`),
    otherwise ``(number of placeholders,)``. Its sum is always the number of controlled factories.
    """
    n = len(context.placeholder_types)
    if n < 1:
        raise ValueError(f"{type(context).__name__} has no placeholder: there is nothing to control")
    counts = getattr(context, "agents_per_level", None)
    if counts is not None:
        counts = tuple(int(_) for _ in counts)
        if sum(counts) == n:
            return counts
    return (n,)


@_renamed_kwargs(_CODEC_KWARG_RENAMES)
def make_selfplay_env(
    track: str = "oneshot",
    year: int = 2027,
    fast: bool | str = False,
    agents_per_level: Sequence[int] | None = None,
    pad: bool = False,
    reward: str | float = "own",
    n_steps: int | tuple[int, int] | None = None,
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    size_seed: int | None = 0,
    observation_encoder: ObservationEncoder | Callable[[BaseContext], ObservationEncoder] | None = None,
    action_decoder: ActionDecoder | Callable[[BaseContext], ActionDecoder] | None = None,
    observation_encoder_params: dict[str, Any] | None = None,
    action_decoder_params: dict[str, Any] | None = None,
    reward_function: RewardFunction | None = None,
    deployment_timing: bool = False,
    tournament_kwargs: dict[str, Any] | None = None,
    context: BaseContext | None = None,
    check_context: bool = True,
    world_params: dict[str, Any] | None = None,
    world_type: type | None = None,
) -> SelfPlayMAEnv:
    """
    A multi-agent environment in which one policy controls EVERY factory (no built-in agents), or every placeholder
    of a given `context`.

    Args:
        track: ``"oneshot"`` or ``"std"``.
        year: Competition year (worlds and generator of that year, with that year's rules).
        fast: The simulator, as in `scml.oneshot.rl.marl.make_marl_env` (the fast one supports single-price and price-band
              OneShot worlds, e.g. 2027).
        agents_per_level: The world size, e.g. ``(4, 5)``. ``None``: one size drawn (with `size_seed`) from the
                          generator's range (`selfplay_sizes`). Ignored with `pad` (all sizes of the range are used).
        pad: Train on every size of the range, padded to the largest (see `SelfPlayMAEnv`).
        reward: ``"own"`` (default: own score change), ``"mean"`` (mean score change of all factories, what the
                self-play evaluation ranks) or a weight in [0, 1] mixing them. See the module documentation.
        n_steps: Days per world (``None``: the tournament range, i.e. long episodes; ~20 trains faster).
        min_factories_per_level, max_factories_per_level, n_processes: The range of world sizes (as
            `scml.selfplay.selfplay_configs`; default: the year's tournament size, see `scml.selfplay.selfplay_world_size`).
        size_seed: Seed used to draw the size when `agents_per_level` is ``None``.
        observation_encoder, action_decoder: The codec (or callables creating its parts from the codec's context: the
                                             tournament context as a deployment context, see `selfplay_codec`).
                                             Default: `selfplay_codec`, i.e. those of a deployed agent.
        observation_encoder_params, action_decoder_params: Extra parameters of the default codec.
        reward_function: The per-factory reward (default: score change); `reward` mixes these.
        deployment_timing: Standard simulator only: ask each factory exactly when a deployed agent would be asked
                           (turn-based; see `scml.oneshot.rl.OneShotMAEnv`).
        tournament_kwargs: Passed to the year's tournament config generator.
        context: Contextual self-play: the context generating the worlds instead of the self-play evaluation's
                 generator. The policy controls every placeholder of its worlds: with a placeholder in every factory
                 (e.g. an `scml.placement.AllFactoriesContext`) there are no built-in agents; otherwise the
                 context's built-in agents run the other factories. Its world type sets the track (`track` is
                 ignored); `year` still chooses the default codec, which must agree with it on the prices per
                 negotiation (single price, price band).
                 A context whose ``codec_from_context`` attribute is true (e.g. `scml.oneshot.context.BilateralContext`)
                 gives the default codec instead (built on ``deployment_context(context)``; `year` is then not used).
                 Cannot be combined with `agents_per_level`, `pad`, `n_steps`, `n_processes`,
                 `tournament_kwargs`, `world_params` or `world_type` (set those in the context). The world size is `context_size(context)`.
        check_context: With `context` only: check that the codec accepts worlds sampled from the context (same
                       rules, levels and lines). Worlds with more partners per side than the codec's slots are
                       accepted with a `GroupingWarning` (partners then share slots).
        world_params: World parameters overriding the generated ones (e.g. a price band ``{"price_band": 2}`` or
                      ``{"horizon": 4}`` for Std; a value replacing one of the world type's ``world_rules`` is used
                      with a `scml.oneshot.world.WorldRuleOverrideWarning`, a rule variant as `world_type` changes it
                      without one). They also select the default codec
                      (price-aware with ``n_prices = 2b + 1`` in a price-band world); deploy with
                      ``rl_competitor(model, world_params=...)`` / `rl_agent_params` on the same context.
        world_type: A world type replacing the year's in the training worlds (e.g. one with class-level ``world_rules``; see
                    `SelfPlayTrainingContext`'s ``world_class``). Also used for the default codec's context.

    Returns:
        A `SelfPlayMAEnv`. Its agents are ``agent_0 ..`` (one per factory, in level order; one per placeholder, in
        the context's order, with `context`).

    Remarks:
        - Worlds come from the generator of the self-play evaluation (`scml.selfplay.selfplay_config`), with the
          factories per level fixed to the chosen size.
        - The default codec is sized for competition worlds (the year's tournament context), so the trained model
          deploys with ``rl_agent_params(model)`` in a normal world and with `rl_competitor` in self-play worlds.
    """
    if context is not None:
        given = {"agents_per_level": agents_per_level, "pad": pad or None, "n_steps": n_steps, "n_processes": n_processes}
        given["tournament_kwargs"] = tournament_kwargs or None
        given["world_params"] = world_params or None
        given["world_type"] = world_type
        clash = sorted(k for k, v in given.items() if v is not None)
        if clash:
            raise ValueError(f"{clash} cannot be used with an explicit context: the context generates the worlds")
        track = "std" if is_std_context(context) else "oneshot"
    track = _check_track(track)
    # contexts that size their own codec (e.g. a BilateralContext) give the default codec instead of the tournament
    own_codec = context is not None and getattr(context, "codec_from_context", False)
    codec_context = deployment_context(context) if own_codec else _codec_context(track, year, world_params, world_type)
    if context is not None and not own_codec:
        from scml.oneshot.rl.single_price import context_price_band, is_single_price_context

        def _prices(c: BaseContext) -> str:
            band = context_price_band(c)
            return f"the price band {band}" if band else ("a single price" if is_single_price_context(c) else "several prices")

        if _prices(context) != _prices(codec_context) and (observation_encoder is None or action_decoder is None):
            raise ValueError(
                f"The context's worlds have {_prices(context)} per negotiation but the worlds of the default codec of"
                f" {year=} have {_prices(codec_context)}: pass the year of the context's world type (or your own codec)"
            )
    min_factories_per_level, max_factories_per_level, n_processes_range = _year_size(
        track, year, min_factories_per_level, max_factories_per_level, n_processes
    )
    if own_codec:
        default_obs, default_action = _default_codec(codec_context, observation_encoder_params or {}, action_decoder_params or {})
    else:
        default_obs, default_action = selfplay_codec(
            track, year, observation_encoder_params, action_decoder_params, world_params, world_type
        )
    obs = _make_encoder_or_decoder(observation_encoder, codec_context, ObservationEncoder) or default_obs
    act = _make_encoder_or_decoder(action_decoder, codec_context, ActionDecoder) or default_action
    if context is not None:
        if check_context:
            _check_codec(context, (obs, act))
        size = context_size(context)
        make_context_env = partial(_context_env, context=context, fast=fast, observation_encoder=obs, action_decoder=act,
                                   reward_function=reward_function, deployment_timing=deployment_timing,
                                   check_context=False)  # fmt: skip
        return SelfPlayMAEnv(make_context_env, [size], pad=False, reward=reward)
    if pad:
        sizes = selfplay_sizes(track, min_factories_per_level, max_factories_per_level, n_processes_range, year)
    elif agents_per_level is not None:
        sizes = [tuple(int(_) for _ in agents_per_level)]
    else:
        sizes = [sample_size(size_seed, track, min_factories_per_level, max_factories_per_level, n_processes_range, year)]
    make = partial(_inner_env, track=track, year=year, n_steps=n_steps, tournament_kwargs=dict(tournament_kwargs or {}), fast=fast,
                   observation_encoder=obs, action_decoder=act, reward_function=reward_function, deployment_timing=deployment_timing,
                   world_params=dict(world_params or {}), world_type=world_type)  # fmt: skip
    return SelfPlayMAEnv(make, sizes, pad=pad, reward=reward)


def train_selfplay_policy(
    total_timesteps: int = 50_000,
    algorithm: str | type = "PPO",
    n_envs: int = 1,
    n_cpus: int = 0,
    seed: int | None = 0,
    algorithm_params: dict[str, Any] | None = None,
    verbose: int = 0,
    **selfplay_env_params: Any,
):
    """
    Trains ONE shared policy controlling every factory of every world (a thin layer over `train_shared_policy`).

    Args:
        total_timesteps: Training budget in agent-steps (summed over all factories, padding agents included).
        algorithm, n_envs, n_cpus, seed, algorithm_params, verbose: As in `scml.oneshot.rl.marl.train_shared_policy`.
        **selfplay_env_params: Passed to `make_selfplay_env` (e.g. ``track="std"``, ``n_steps=20``, ``fast="auto"``,
                               ``agents_per_level=(4, 5)``, ``pad=True``, ``reward="mean"``).

    Returns:
        The trained stable-baselines3 model: deploy it with ``rl_agent_params(model)`` (one factory of a normal
        world) or evaluate it with `rl_competitor` / `evaluate_selfplay`.
    """
    from scml.oneshot.rl.marl import train_shared_policy

    return train_shared_policy(
        total_timesteps,
        algorithm=algorithm,
        make_env=partial(make_selfplay_env, **selfplay_env_params),
        n_envs=n_envs,
        n_cpus=n_cpus,
        seed=seed,
        algorithm_params=algorithm_params,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------------------------
# Single-learner self-play (frozen snapshots)
# ---------------------------------------------------------------------------------------------


def _copy_policy(policy: Any) -> Any:
    """A CPU copy of a stable-baselines3 policy with the same weights (no reference to the original)."""
    make = getattr(policy, "_get_constructor_parameters", None)
    if make is not None:
        new = type(policy)(**make())
        new.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
        return new.to("cpu")
    return copy.deepcopy(policy).to("cpu")


class FrozenPolicy:
    """
    A frozen, picklable copy of a policy: maps one observation to one action.

    Args:
        model: A stable-baselines3 algorithm or policy (its weights are COPIED, on the CPU), or any callable
               ``obs -> action`` (kept as is: freezing it is the caller's job).
        deterministic: Use the deterministic action of stable-baselines3 policies (as deployed agents do).
    """

    def __init__(self, model: Any, deterministic: bool = True):
        policy = getattr(model, "policy", model)
        self.deterministic = deterministic
        if hasattr(policy, "predict") and hasattr(policy, "state_dict"):
            policy = _copy_policy(policy)
            policy.set_training_mode(False)
            self.policy: Any = policy
            self._callable = False
        elif callable(model):
            self.policy = model
            self._callable = True
        else:
            raise ValueError(f"Cannot freeze {type(model).__name__}: pass a stable-baselines3 model/policy or a callable")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._callable:
            return self.policy(obs)
        return self.policy.predict(obs, deterministic=self.deterministic)[0]


class OpponentPool:
    """
    Snapshots of a learning policy played by the frozen factories (single-learner self-play).

    Args:
        max_size: Snapshots kept (the oldest is dropped). 1 (default): always the latest snapshot.
        latest_probability: With more snapshots: the probability that a factory plays the latest one; otherwise it
                            plays one of the older ones, uniformly (a simple league).

    Remarks:
        - An empty pool plays random actions (`sample` returns ``None``).
        - Every frozen factory draws its own snapshot at the start of every episode.
    """

    def __init__(self, max_size: int = 1, latest_probability: float = 0.5):
        if max_size < 1:
            raise ValueError(f"max_size must be at least 1 (got {max_size})")
        if not 0.0 <= latest_probability <= 1.0:
            raise ValueError(f"latest_probability must be in [0, 1] (got {latest_probability})")
        self.max_size = int(max_size)
        self.latest_probability = float(latest_probability)
        self.snapshots: list[Callable[[np.ndarray], np.ndarray]] = []
        self.n_added = 0

    def __len__(self) -> int:
        return len(self.snapshots)

    def add(self, policy: Any) -> None:
        """Adds a snapshot (a `FrozenPolicy`, a stable-baselines3 model, which is frozen, or a callable)."""
        if not isinstance(policy, FrozenPolicy) and hasattr(getattr(policy, "policy", policy), "state_dict"):
            policy = FrozenPolicy(policy)
        self.snapshots.append(policy)
        self.n_added += 1
        if len(self.snapshots) > self.max_size:
            self.snapshots.pop(0)

    def set(self, policy: Any) -> None:
        """Replaces every snapshot by `policy`."""
        self.snapshots.clear()
        self.add(policy)

    def sample(self, rng: np.random.Generator) -> Callable[[np.ndarray], np.ndarray] | None:
        if not self.snapshots:
            return None
        if len(self.snapshots) == 1 or rng.random() < self.latest_probability:
            return self.snapshots[-1]
        return self.snapshots[int(rng.integers(len(self.snapshots) - 1))]


class SelfPlaySingleEnv(SingleAgentView):
    """
    A gymnasium environment: ONE learning factory, every other factory plays a frozen snapshot of the same policy.

    Args:
        env: A multi-agent environment controlling every factory (e.g. `make_selfplay_env`, without padding).
        opponents: The snapshots (default: an `OpponentPool` keeping the latest one).
        agent: The learning factory's key. ``None`` (default): a random factory in every episode, so the policy
               learns every level (keys are in level order).

    Remarks:
        - Refresh the snapshots with `add_snapshot` (or `set_opponents`), e.g. every few updates with
          `SelfPlayCallback` for stable-baselines3, or by hand with any other trainer. Until the first snapshot the
          other factories act randomly.
        - Each other factory draws its snapshot from the pool at the start of every episode.
    """

    def __init__(self, env: Any, opponents: OpponentPool | None = None, agent: str | None = None):
        super().__init__(env, others=None, agent=agent if agent is not None else env.possible_agents[0])
        self.random_seat = agent is None
        self.opponents = opponents if opponents is not None else OpponentPool()
        self._assigned: dict[str, Any] = {}

    def add_snapshot(self, policy: Any) -> None:
        """Adds a snapshot of the learner to the pool (used from the next episode on)."""
        self.opponents.add(policy)

    def set_opponents(self, policy: Any) -> None:
        """Replaces all snapshots by `policy` (used from the next episode on)."""
        self.opponents.set(policy)

    def _actions(self, my_action=None) -> dict[str, Any]:
        actions = {}
        for a in self.env.agents:
            if not self._infos[a]["active"]:
                continue
            if a == self.agent:
                actions[a] = my_action
                continue
            policy = self._assigned.get(a)
            actions[a] = self.env.action_space(a).sample() if policy is None else policy(self._obs[a])
        return actions

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        gym.Env.reset(self, seed=seed)
        for _ in range(100):
            self._obs, self._infos = self.env.reset(seed=seed, options=options)
            seed = None
            seats = [k for k in self.env.possible_agents if not self._infos[k].get("padding", False)]
            if self.random_seat:
                self.agent = seats[int(self.np_random.integers(len(seats)))]
            self._assigned = {k: self.opponents.sample(self.np_random) for k in seats if k != self.agent}
            _, done = self._skip_inactive()
            if not done:
                return self._obs[self.agent], self._infos[self.agent]
        raise RuntimeError("The learning factory had no decision in 100 worlds in a row")


def make_selfplay_single_env(
    agent: str | None = None,
    pool_size: int = 1,
    latest_probability: float = 0.5,
    **selfplay_env_params: Any,
) -> SelfPlaySingleEnv:
    """
    A single-agent self-play environment (`SelfPlaySingleEnv`) over `make_selfplay_env` (no padding).

    Args:
        agent: The learning factory (``None``: a random one every episode).
        pool_size, latest_probability: The `OpponentPool` of snapshots.
        **selfplay_env_params: Passed to `make_selfplay_env` (``track``, ``fast``, ``agents_per_level``, ``n_steps``,
                               ``reward``, codec, ...).
    """
    if selfplay_env_params.get("pad"):
        raise ValueError("Single-learner self-play uses one world size: pad is not supported")
    env = make_selfplay_env(**selfplay_env_params)
    return SelfPlaySingleEnv(env, OpponentPool(pool_size, latest_probability), agent=agent)


class SelfPlayCallback(_CallbackBase):  # type: ignore[misc,valid-type]
    """
    A stable-baselines3 callback refreshing the frozen snapshots of single-learner self-play environments.

    Args:
        refresh_every: Add a snapshot of the learner every this many rollouts (one rollout precedes every update of
                       on-policy algorithms such as PPO/A2C; off-policy ones end a rollout every ``train_freq``).
        deterministic: Snapshots play deterministic actions (as deployed agents do).
        verbose: Verbosity.

    Remarks:
        - A first snapshot (the initial policy) is added when training starts.
        - Works with any vectorized environment (also in subprocesses): it calls ``add_snapshot`` on every
          sub-environment through ``env_method``.
    """

    def __init__(self, refresh_every: int = 1, deterministic: bool = True, verbose: int = 0):
        if _CallbackBase is object:
            raise _missing("stable-baselines3", "SelfPlayCallback")
        if refresh_every < 1:
            raise ValueError(f"refresh_every must be at least 1 (got {refresh_every})")
        super().__init__(verbose)
        self.refresh_every = int(refresh_every)
        self.deterministic = deterministic
        self.n_rollouts = 0
        self.n_refreshes = 0

    def refresh(self) -> None:
        """Adds a snapshot of the current policy to every environment's pool."""
        snapshot = FrozenPolicy(self.model, deterministic=self.deterministic)
        self.training_env.env_method("add_snapshot", snapshot)
        self.n_refreshes += 1
        if self.verbose:
            print(f"Self-play: snapshot {self.n_refreshes} after {self.n_rollouts} rollouts ({self.num_timesteps} steps)")

    def _on_training_start(self) -> None:
        self.refresh()

    def _on_rollout_end(self) -> None:
        self.n_rollouts += 1
        if self.n_rollouts % self.refresh_every == 0:
            self.refresh()

    def _on_step(self) -> bool:
        return True


def train_selfplay_single(
    total_timesteps: int = 50_000,
    algorithm: str | type = "PPO",
    refresh_every: int = 4,
    pool_size: int = 1,
    latest_probability: float = 0.5,
    n_envs: int = 1,
    seed: int | None = 0,
    algorithm_params: dict[str, Any] | None = None,
    verbose: int = 0,
    callback: Any = None,
    **selfplay_env_params: Any,
):
    """
    Trains one learner against frozen snapshots of itself in every other factory (any stable-baselines3 algorithm).

    Args:
        total_timesteps: Budget in decisions of the learning factory.
        algorithm: A stable-baselines3 algorithm (class or name) supporting the action space (``MultiDiscrete``
                   for the default codec: PPO, A2C).
        refresh_every: Rollouts between snapshots (see `SelfPlayCallback`).
        pool_size, latest_probability: The pool of past snapshots (`OpponentPool`; 1 keeps the latest only).
        n_envs: Environments simulated side by side (a ``DummyVecEnv``).
        seed: Random seed.
        algorithm_params: Passed to the algorithm (default for PPO: ``n_steps=256, batch_size=64``).
        verbose: Verbosity.
        callback: More stable-baselines3 callbacks.
        **selfplay_env_params: Passed to `make_selfplay_env` (``track``, ``fast``, ``n_steps``, ``agents_per_level``,
                               ``reward``, ...).

    Returns:
        The trained model (deploy it with ``rl_agent_params(model)`` or `rl_competitor`).
    """
    cls = _sb3_algorithm(algorithm)
    make = partial(make_selfplay_single_env, pool_size=pool_size, latest_probability=latest_probability, **selfplay_env_params)
    if n_envs > 1:
        from stable_baselines3.common.vec_env import DummyVecEnv

        env: Any = DummyVecEnv([make] * n_envs)
    else:
        env = make()
    params = dict(algorithm_params or {})
    if cls.__name__ == "PPO":
        params.setdefault("n_steps", 256)
        params.setdefault("batch_size", 64)
    model = cls("MlpPolicy", env, seed=seed, verbose=verbose, **params)
    callbacks = [SelfPlayCallback(refresh_every)] + (
        list(callback) if isinstance(callback, (list, tuple)) else [callback] if callback else []
    )
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    return model


# ---------------------------------------------------------------------------------------------
# Evaluation hooks
# ---------------------------------------------------------------------------------------------


@_renamed_kwargs(_CODEC_KWARG_RENAMES)
def rl_competitor(
    model: Any,
    track: str = "oneshot",
    year: int = 2027,
    deterministic: bool = True,
    observation_encoder: ObservationEncoder | None = None,
    action_decoder: ActionDecoder | None = None,
    fallback_type: type | None = None,
    world_params: dict[str, Any] | None = None,
    world_type: type | None = None,
) -> tuple[type, dict[str, Any]]:
    """
    A trained model as a competitor of `scml.selfplay.selfplay_evaluation`: ``(agent type, params)``.

    Args:
        model: A stable-baselines3 model or policy (frozen as a picklable `FrozenPolicy`, so the evaluation can run in
               worker processes), or a picklable callable ``obs -> action``.
        track: ``"oneshot"`` (`OneShotRLAgent`) or ``"std"`` (`StdRLAgent`).
        year: Competition year (the codec's context).
        deterministic: Deterministic actions.
        observation_encoder, action_decoder: The codec used in training if not the default (`selfplay_codec`).
        fallback_type: The agent used in worlds the codec rejects (counted as ``n_rl_fallbacks``).
        world_params, world_type: As in `make_selfplay_env` (they select the default codec).

    Example:
        ::

            agent_type, params = rl_competitor(model)
            results = selfplay_evaluation([agent_type, "GreedyOneShotAgent"], competitor_params=[params, None],
                                          competitor_names=["my-policy", None], n_configs=10)

    Remarks:
        Every factory gets its own deep copy of the parameters (policy and codec), as any competitor's.
    """
    track = _check_track(track)
    obs, act = selfplay_codec(track, year, world_params=world_params, world_type=world_type)
    obs = observation_encoder if observation_encoder is not None else obs
    act = action_decoder if action_decoder is not None else act
    policy = model if isinstance(model, FrozenPolicy) else FrozenPolicy(model, deterministic=deterministic)
    if track == "std":
        from scml.std.rl import StdRLAgent as agent_type
    else:
        from scml.oneshot.rl.agent import OneShotRLAgent as agent_type
    params: dict[str, Any] = {"models": [policy], "observation_encoders": [obs], "action_decoders": [act]}
    if fallback_type is not None:
        params["fallback_type"] = fallback_type
    return agent_type, params


def evaluate_selfplay(
    candidates: Mapping[str, Any],
    track: str = "oneshot",
    year: int = 2027,
    **selfplay_evaluation_params: Any,
):
    """
    Self-play evaluation (`scml.selfplay.selfplay_evaluation`) of trained models and agent types, by name.

    Args:
        candidates: Maps a name to a trained model (see `rl_competitor`), an agent type (or full class name) or a
                    ``(type, params)`` tuple.
        track, year: As in `selfplay_evaluation`.
        **selfplay_evaluation_params: Passed to `selfplay_evaluation` (``n_configs``, ``n_steps``, ``seed``,
                                      ``parallelism``, ``path``, ...).

    Returns:
        `scml.selfplay.SelfPlayResults` with one competitor per name. Check its ``n_rl_fallbacks`` column.
    """
    from scml.selfplay import selfplay_evaluation

    types, params, names = [], [], []
    for name, c in candidates.items():
        if isinstance(c, tuple):
            t, p = c
        elif isinstance(c, (type, str)):
            t, p = c, None
        else:
            t, p = rl_competitor(c, track=track, year=year, world_params=selfplay_evaluation_params.get("world_params"))
        types.append(t)
        params.append(p)
        names.append(name)
    return selfplay_evaluation(
        types, competitor_params=params, competitor_names=names, track=track, year=year, **selfplay_evaluation_params
    )


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
