"""
`FastOneShotMAEnv`: a PettingZoo-parallel-style environment controlling several agents of a single-price or price-band
(e.g. SCML 2027) OneShot world, backed by `FastSim`.

It mirrors `OneShotMAEnv` (agent keys ``agent_0, agent_1, ...`` in the order of the context's placeholders, dicts of
observations, rewards, terminations, truncations and infos, inactive agents) with the fast simulator's schedule: one
environment step is one half-round of negotiation (all buyers move, then all sellers; the reverse when the sellers
initiate negotiations), and the agents acting in it
are those that a deployed `OneShotRLAgent` would be called for at that point of a competition world.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from gymnasium import spaces

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.common import renamed_method as _renamed_method
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.multi_env import agent_key
from scml.oneshot.rl.observation import ObservationEncoder, notify_negotiation_end
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction
from scml.oneshot.rl.single_price import is_price_band_context, is_single_price_context, is_two_price_context

from .engine import FastSim
from .market import FastMarket

__all__ = ["FastOneShotMAEnv"]


def _per_agent(x: Any, n: int, name: str) -> list:
    if isinstance(x, (list, tuple)):
        if len(x) != n:
            raise ValueError(f"{name} has {len(x)} values but the context controls {n} agents")
        return list(x)
    return [x] * n


class FastOneShotMAEnv:
    """
    A fast multi-agent environment for single-price or price-band OneShot worlds (see the module docstring).

    Args:
        action_decoders: One action decoder for all agents or one per agent (default: `make_action_decoder(context)`).
        observation_encoders: One observation encoder for all agents or one per agent (default:
                              `make_observation_encoder(context)`). Every agent gets its own copy, renewed at `reset`.
        reward_functions: One reward function for all agents or one per agent (default: the score change).
        context: A single-price or price-band context with one placeholder per controlled agent (default:
                 ``ANACOneShotContext(year=2027, placeholder_types=(Placeholder,) * n_agents)``).
        n_agents: Number of controlled agents. Only used if `context` is `None`.
        max_regenerations: How many worlds to generate at `reset` to find one in which an agent has to act.
        render_mode: Not used.

    Remarks:
        - Agents are keyed ``agent_0``, ``agent_1``, ... in the order of the context's placeholders (honouring its
          `placeholder_levels`), as in `OneShotMAEnv`. ``infos[agent]["agent_id"]`` is the agent's id in the episode.
        - An agent that does not act in a step is *inactive*: its action (if given) is ignored, it receives its last
          observation again and ``infos[agent]["active"]`` is `False`. Actions must be given for all active agents.
        - Differences from `OneShotMAEnv` (to match deployed agents): buyers and sellers act in alternate steps
          (the side responding sees the offers the initiating side made in the same round), offers are already visible when partners move
          first, the last day is played and the offer histories start empty.
        - All agents terminate together at the end of the simulation; `truncations` are always `False`.
    """

    metadata = {"name": "scml_oneshot_fast_marl_v0", "render_modes": []}

    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        action_decoders: ActionDecoder | Sequence[ActionDecoder] | None = None,
        observation_encoders: ObservationEncoder | Sequence[ObservationEncoder] | None = None,
        reward_functions: RewardFunction | Sequence[RewardFunction] | None = None,
        context: BaseContext | None = None,
        n_agents: int = 2,
        max_regenerations: int = 100,
        render_mode=None,
    ):
        if context is None:
            context = ANACOneShotContext(year=2027, placeholder_types=(Placeholder,) * n_agents)
        if not (is_single_price_context(context) or is_price_band_context(context) or is_two_price_context(context)):
            raise ValueError(
                "FastOneShotMAEnv simulates single-price or price-band worlds only: use make_single_price_context() or"
                " make_price_band_context()"
            )
        n = len(context.placeholder_types)
        if n < 1:
            raise ValueError("The context has no placeholder types: nothing to control")
        self._context = context
        if action_decoders is None:
            action_decoders = make_action_decoder(context)
        if observation_encoders is None:
            observation_encoders = make_observation_encoder(context)
        if reward_functions is None:
            reward_functions = DefaultRewardFunction()
        # private copies so that no state is shared with the caller or between agents; an encoder and its decoder are
        # copied together, so whatever they share (e.g. the one-sided codec's memory) stays shared
        self._codec_templates = [
            self._fresh_codec(o, a)
            for o, a in zip(
                _per_agent(observation_encoders, n, "observation_encoders"), _per_agent(action_decoders, n, "action_decoders"), strict=True
            )
        ]
        self._action_decoders: list[ActionDecoder] = [a for _, a in self._codec_templates]
        self._obs_templates: list[ObservationEncoder] = [o for o, _ in self._codec_templates]
        self._obs_encoders: list[ObservationEncoder] = list(self._obs_templates)
        self._new_codecs()
        self._reward_functions: list[RewardFunction] = _per_agent(reward_functions, n, "reward_functions")
        self._max_regenerations = max_regenerations
        self.render_mode = render_mode
        self.possible_agents: list[str] = [agent_key(i) for i in range(n)]
        self.agents: list[str] = []
        self.action_spaces: dict[str, spaces.Space] = {
            k: m.make_space() for k, m in zip(self.possible_agents, self._action_decoders, strict=True)
        }
        self.observation_spaces: dict[str, spaces.Space] = {
            k: m.make_space() for k, m in zip(self.possible_agents, self._obs_encoders, strict=True)
        }
        self._sim: FastSim | None = None
        self._index: dict[str, int] = {}
        self._last_obs: dict[str, np.ndarray] = {}

    @staticmethod
    def _fresh(encoder: ObservationEncoder) -> ObservationEncoder:
        return copy.deepcopy(encoder, memo={id(encoder.context): encoder.context})

    @staticmethod
    def _fresh_codec(encoder: ObservationEncoder, decoder: ActionDecoder) -> tuple[ObservationEncoder, ActionDecoder]:
        """Copies of an encoder and its decoder (sharing their contexts) that keep whatever they share with each other."""
        memo = {id(encoder.context): encoder.context, id(decoder.context): decoder.context}
        return copy.deepcopy((encoder, decoder), memo)

    def _new_codecs(self) -> None:
        """Fresh encoders and decoders (copies of the templates) for a new episode."""
        pairs = [self._fresh_codec(o, a) for o, a in self._codec_templates]
        self._obs_encoders = [o for o, _ in pairs]
        self._action_decoders = [a for _, a in pairs]

    # ------------------------------------------------------------------ PettingZoo ParallelEnv API
    @property
    def num_agents(self) -> int:
        return len(self.agents)

    @property
    def max_num_agents(self) -> int:
        return len(self.possible_agents)

    def observation_space(self, agent: str) -> spaces.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self.action_spaces[agent]

    @property
    def unwrapped(self) -> FastOneShotMAEnv:
        return self

    @property
    def sim(self) -> FastSim | None:
        """The simulation of the current episode."""
        return self._sim

    @property
    def controlled_agents(self) -> dict[str, int]:
        """Maps each agent key to the index (in `sim.market`) of the agent it controls in the current episode."""
        return dict(self._index)

    @property
    def active_agents(self) -> list[str]:
        """The agents that must act in the next step."""
        if self._sim is None:
            return []
        pending = self._sim.pending
        return [k for k in self.possible_agents if self._index[k] in pending]

    def observation_encoder(self, agent: str) -> ObservationEncoder:
        return self._obs_encoders[self.possible_agents.index(agent)]

    def action_decoder(self, agent: str) -> ActionDecoder:
        return self._action_decoders[self.possible_agents.index(agent)]

    observation_manager = _renamed_method("observation_manager", "observation_encoder")
    action_manager = _renamed_method("action_manager", "action_decoder")

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        _ = options
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            for i, k in enumerate(self.possible_agents):
                self.action_spaces[k].seed((seed + i) % (2**32))
                self.observation_spaces[k].seed((seed + i) % (2**32))
        n = len(self.possible_agents)
        for _ in range(self._max_regenerations):
            market = FastMarket.from_context(self._context)
            if len(market.rl_indices) != n:
                raise RuntimeError(f"The context generated {len(market.rl_indices)} controlled agents instead of {n}")
            sim = FastSim(market)
            # fresh encoders before the simulation starts: they hear of their agents' negotiations that end from then on
            self._index = dict(zip(self.possible_agents, market.rl_indices, strict=True))
            self._new_codecs()
            encoder_of = {idx: self._obs_encoders[i] for i, idx in enumerate(market.rl_indices)}
            sim.end_listener = lambda idx, partner, agreement, sim=sim, encoder_of=encoder_of: notify_negotiation_end(
                encoder_of[idx], sim.awis[idx], partner, agreement
            )
            sim.reset()
            if sim.needs_action:
                break
        else:
            raise RuntimeError(f"No generated world needed an action in {self._max_regenerations} tries")
        self._sim = sim
        self.agents = list(self.possible_agents)
        observations = {}
        for i, k in enumerate(self.possible_agents):
            awi = sim.awis[self._index[k]]
            if self._index[k] in sim.pending:
                observations[k] = self._obs_encoders[i].make_first_observation(awi)  # type: ignore[arg-type]
            else:
                # informative only: encoded by a throw-away copy so that the agent's history starts at its first decision
                observations[k] = self._fresh(self._obs_encoders[i]).make_first_observation(awi)  # type: ignore[arg-type]
        self._last_obs = dict(observations)
        return observations, self._infos()

    def step(self, actions: dict[str, Any]):
        sim = self._sim
        if sim is None or not self.agents:
            raise RuntimeError("step() called on a finished episode. Call reset() first")
        unknown = set(actions) - set(self.agents)
        if unknown:
            raise ValueError(f"Actions given for unknown agents {unknown}. Known agents are {self.agents}")
        active = self.active_agents
        missing = [k for k in active if k not in actions]
        if missing:
            raise ValueError(f"No action given for active agents {missing}")
        before = {k: self._reward_functions[i].before_action(sim.awis[self._index[k]]) for i, k in enumerate(self.possible_agents)}  # type: ignore[arg-type]
        decoded: dict[str, dict] = {}
        for k in active:
            i = self.possible_agents.index(k)
            decoded[k] = self._action_decoders[i].decode(sim.awis[self._index[k]], np.asarray(actions[k]))  # type: ignore[arg-type]
        sim.act_all({self._index[k]: responses for k, responses in decoded.items()})
        rewards = {
            k: float(self._reward_functions[i](sim.awis[self._index[k]], decoded.get(k, {}), before[k]))  # type: ignore[arg-type]
            for i, k in enumerate(self.possible_agents)
        }
        terminated = sim.done
        if not terminated:
            pending = sim.pending
            for i, k in enumerate(self.possible_agents):
                if self._index[k] in pending:
                    self._last_obs[k] = self._obs_encoders[i].encode(sim.awis[self._index[k]])  # type: ignore[arg-type]
        observations = dict(self._last_obs)
        infos = self._infos()
        terminations = dict.fromkeys(self.possible_agents, terminated)
        truncations = dict.fromkeys(self.possible_agents, False)
        if terminated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        self._sim = None

    def state(self) -> np.ndarray:
        """A global state: the concatenation of all agents' latest observations."""
        return np.concatenate([np.asarray(self._last_obs[k]).flatten() for k in self.possible_agents])

    def _infos(self) -> dict[str, dict]:
        sim = self._sim
        assert sim is not None
        pending = sim.pending
        return {
            k: {
                "agent_id": sim.market.agent_ids[i],
                "level": int(sim.market.levels[i]),
                "step": sim.day,
                "round": sim.round,
                "active": i in pending,
                "score": sim.score(i),
            }
            for k, i in self._index.items()
        }


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
