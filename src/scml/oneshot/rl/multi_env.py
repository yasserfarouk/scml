"""
A multi-agent (MARL) environment in which several agents of the same SCML world are controlled at once.

The environment follows the PettingZoo ``ParallelEnv`` interface (dict in, dict out) without
depending on PettingZoo. If PettingZoo is installed you can test it with
``pettingzoo.test.parallel_api_test`` or wrap it with any PettingZoo/SuperSuit utility.

Example:
    Train or run two agents that are controlled together in the same world::

        from scml.oneshot.agents import Placeholder
        from scml.oneshot.context import ANACOneShotContext
        from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotMAEnv

        # one placeholder per controlled agent
        context = ANACOneShotContext(placeholder_types=(Placeholder, Placeholder))
        env = OneShotMAEnv(
            action_decoders=FlexibleActionDecoder(context),
            observation_encoders=FlexibleObservationEncoder(context),
            context=context,
        )
        observations, infos = env.reset(seed=42)
        while env.agents:
            actions = {a: env.action_space(a).sample() for a in env.agents}
            observations, rewards, terminations, truncations, infos = env.step(actions)
"""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces
from negmas.sao.common import SAOResponse

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.common import renamed_method as _renamed_method
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import BaseContext, FixedPartnerNumbersOneShotContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.env import _disable_per_step_details, _use_sync_calls
from scml.oneshot.rl.observation import ObservationEncoder, forward_negotiation_ends
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction

if TYPE_CHECKING:
    from scml.oneshot.agent import OneShotAgent
    from scml.oneshot.world import SCMLBaseWorld

__all__ = ["OneShotMAEnv", "agent_key"]


def agent_key(i: int) -> str:
    """The key used by `OneShotMAEnv` for the `i`-th controlled agent (``agent_0``, ``agent_1``, ...)."""
    return f"agent_{i}"


def _per_agent(x: Any, n: int, name: str) -> list:
    """Expands a single value to `n` values or checks that a sequence has `n` values."""
    if isinstance(x, (list, tuple)):
        if len(x) != n:
            raise ValueError(f"{name} has {len(x)} values but the context controls {n} agents")
        return list(x)
    return [x] * n


class OneShotMAEnv:
    """
    A PettingZoo-style parallel environment controlling several agents of one SCML world.

    Each of the context's placeholder agents becomes one learning agent. All agents act
    simultaneously: every call to `step` receives one action per agent, advances all
    negotiations in the world by one negotiation step and returns per-agent observations,
    rewards, terminations, truncations and infos (all dicts keyed by agent).

    Args:
        action_decoders: One action decoder for all agents or one per agent.
        observation_encoders: One observation encoder for all agents or one per agent.
                              They are copied: every agent gets its own copy, renewed on every `reset`,
                              because observation encoders may keep history (e.g. past offers).
        reward_functions: One reward function for all agents or one per agent.
        context: The context used to generate worlds. It must have one entry in `placeholder_types`
                 for each controlled agent (e.g. ``ANACOneShotContext(placeholder_types=(Placeholder,) * 3)``).
                 If `None`, a `FixedPartnerNumbersOneShotContext` with `n_agents` placeholders is used.
        n_agents: Number of controlled agents. Only used if `context` is `None`.
        agent_types: The types to put in place of the placeholders (default: the context's placeholder types).
        agent_params: The parameters of these agent types.
        extra_checks: If `True`, check that every generated world is valid for the context.
        skip_after_negotiations: If `True`, simulation steps in which no controlled agent is negotiating
                                 are run without returning to the caller (rewards are accumulated).
        check_context: If `True`, check that the codec's contexts cover the environment's context.
        render_mode: Not used. Kept for API compatibility.
        sync_calls: If `True` (default), negotiators in the generated worlds are called synchronously, without
                    the thread-pool hop negmas uses to enforce per-call time limits. This is faster and changes
                    no observation, reward or contract. Pass `False` to enforce per-call time limits. A
                    ``sync_calls`` value in the context's ``world_params`` always takes precedence.
        deployment_timing: If `True`, the world runs normally (`scml.oneshot.rl.driver.WorldDriver`) and each policy
                           is asked to act exactly when a deployed `OneShotRLAgent` asks its model, with the same
                           observations. Requests come one at a time, so every `step` answers ONE agent: the only
                           agent with ``infos[agent]["active"]`` true (actions of the others are ignored); all agents
                           receive their rewards for the step. Placeholders are replaced by `OneShotRLAgent`
                           (`StdRLAgent` in `StdMAEnv`). Needs the world driver. Default `False`: one negotiation
                           round per step for all agents at once (see the remarks).

    Remarks:
        - Agents are keyed ``agent_0``, ``agent_1``, ... in the order of the context's placeholders.
          These keys are stable across episodes; the world ID of each agent (which changes with every
          episode) is available as ``infos[agent]["agent_id"]``.
        - An agent with no running negotiation while others still negotiate is *inactive*: its action
          is ignored, it receives its last observation again and ``infos[agent]["active"]`` is `False`.
        - All agents terminate together at the end of the simulation. `truncations` are always `False`.
          After termination `agents` is empty (PettingZoo convention).
        - Actions of agents negotiating with each other are delivered to both sides of the negotiation.
        - Several RL-controlled agents can later be deployed in normal worlds with
          `OneShotRLAgent` (see its documentation).
    """

    metadata = {"name": "scml_oneshot_marl_v0", "render_modes": []}

    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        action_decoders: ActionDecoder | Sequence[ActionDecoder],
        observation_encoders: ObservationEncoder | Sequence[ObservationEncoder],
        reward_functions: RewardFunction | Sequence[RewardFunction] | None = None,
        context: BaseContext | None = None,
        n_agents: int = 2,
        agent_types: Sequence[type[OneShotAgent]] | None = None,
        agent_params: Sequence[dict[str, Any] | None] | None = None,
        extra_checks: bool = False,
        skip_after_negotiations: bool = True,
        check_context: bool = True,
        render_mode=None,
        sync_calls: bool = True,
        deployment_timing: bool = False,
    ):
        if context is None:
            context = self._default_context(n_agents)
        n = len(context.placeholder_types)
        if n < 1:
            raise ValueError("The context has no placeholder types: nothing to control")
        if agent_types is None:
            agent_types = context.placeholder_types
        agent_types = tuple(agent_types)
        if len(agent_types) != n:
            raise ValueError(f"Got {len(agent_types)} agent types but the context has {n} placeholder types ({context.placeholder_types})")
        if agent_params is None:
            agent_params = tuple({} for _ in agent_types)
        agent_params = tuple(p if p is not None else {} for p in agent_params)
        if len(agent_params) != n:
            raise ValueError(f"Got {len(agent_params)} agent params but the context has {n} placeholder types")
        if deployment_timing:
            self._driver_module()  # fails early with a clear message if the driver is not available
            rl_type = self._rl_agent_type()
            agent_types = tuple(t if issubclass(t, rl_type) else rl_type for t in agent_types)
            agent_params = tuple(p if issubclass(t, rl_type) else {} for t, p in zip(agent_types, agent_params, strict=True))
        self._deployment_timing = deployment_timing
        self._driver: Any = None
        self._pending: str | None = None
        self._ambiguous = self._same_type_differs(context.placeholder_types, agent_types, agent_params)
        if reward_functions is None:
            reward_functions = DefaultRewardFunction()
        self._context = context
        self._agent_types = agent_types
        self._agent_params = agent_params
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
        if check_context:
            checked: set[int] = set()
            for m in self._action_decoders + self._obs_templates:
                if id(m.context) in checked:
                    continue
                checked.add(id(m.context))
                if not context.contains_context(m.context):
                    raise ValueError(
                        f"{type(m).__name__} is not compatible with the given context: some worlds"
                        " that can be generated by this environment are not handled by it"
                    )
        self._extra_checks = extra_checks
        self._skip_after_negotiations = skip_after_negotiations
        self._sync_calls = sync_calls
        self.render_mode = render_mode
        self.possible_agents: list[str] = [agent_key(i) for i in range(n)]
        self.agents: list[str] = []
        self.action_spaces: dict[str, spaces.Space] = {
            k: m.make_space() for k, m in zip(self.possible_agents, self._action_decoders, strict=True)
        }
        self.observation_spaces: dict[str, spaces.Space] = {
            k: m.make_space() for k, m in zip(self.possible_agents, self._obs_encoders, strict=True)
        }
        self._world: SCMLBaseWorld = None  # type: ignore
        self._agents: dict[str, OneShotAgent] = {}
        self._last_obs: dict[str, np.ndarray] = {}

    @staticmethod
    def _default_context(n_agents: int) -> BaseContext:
        return FixedPartnerNumbersOneShotContext(placeholder_types=(Placeholder,) * n_agents)  # type: ignore[call-arg]

    @staticmethod
    def _rl_agent_type() -> type:
        """The agent type controlled through the world driver (deployment timing)."""
        from scml.oneshot.rl.agent import OneShotRLAgent

        return OneShotRLAgent

    @staticmethod
    def _driver_module():
        try:
            from scml.oneshot.rl import driver
        except ImportError as e:
            raise ImportError("deployment_timing needs scml.oneshot.rl.driver (WorldDriver), not available in this scml version") from e
        return driver

    @staticmethod
    def _same_type_differs(placeholders: Sequence[type], agent_types: Sequence[type], agent_params: Sequence[dict[str, Any]]) -> bool:
        """Whether placeholders of the same type are replaced by different agent types or parameters.

        Remarks:
            `SCMLBaseWorld.replace_agents` gives each placeholder its own type and parameters. Which
            factory gets which entry is exact when the context records ``placeholder_indices`` (e.g.
            `scml.placement.AllFactoriesContext`); otherwise the j-th factory (in world order) running a
            placeholder type gets the j-th entry of that type, and the environment cannot tell which key
            controls which factory. `reset` raises in that case.
        """
        seen: dict[type, tuple[type, dict[str, Any]]] = {}
        for placeholder, t, p in zip(placeholders, agent_types, agent_params, strict=True):
            if placeholder not in seen:
                seen[placeholder] = (t, p)
            elif seen[placeholder][0] is not t or seen[placeholder][1] != p:
                return True
        return False

    def _recorded_agents(self, agents: Sequence[OneShotAgent]) -> list[OneShotAgent] | None:
        """The controlled agents in placeholder order from the world's recorded ``placeholder_indices`` (if any)."""
        indices = (getattr(self._world, "info", None) or {}).get("placeholder_indices", None)
        if indices is None or len(indices) != len(self._agent_types):
            return None
        factories = list(self._world.agent_profiles.keys())  # factories in config order
        generated = {a.id: a for a in agents}
        ordered = [generated.get(factories[i]) for i in indices]
        if any(a is None or type(a) is not t for a, t in zip(ordered, self._agent_types, strict=True)):
            return None
        return ordered  # type: ignore[return-value]

    def _match_agents(self, agents: Sequence[OneShotAgent]) -> list[OneShotAgent]:
        """Orders the generated agents so that the i-th one replaced the i-th placeholder.

        Remarks:
            `BaseContext.generate` returns the agents in world order. Agent ``i`` must have type ``agent_types[i]``
            and, if the context has `placeholder_levels`, be on level ``placeholder_levels[i]``.
        """
        levels = getattr(self._context, "placeholder_levels", None)
        if levels is not None and len(levels) != len(self._agent_types):
            levels = None
        profiles = self._world.agent_profiles
        remaining = list(agents)
        ordered = []
        for i, t in enumerate(self._agent_types):
            for a in remaining:
                if type(a) is not t:
                    continue
                if levels is not None and levels[i] >= 0 and profiles[a.id].input_product != levels[i]:
                    continue
                break
            else:
                raise RuntimeError(f"Cannot find a generated agent of type {t.__name__} for {agent_key(i)} in {[_.id for _ in agents]}")
            remaining.remove(a)
            ordered.append(a)
        return ordered

    @staticmethod
    def _fresh(encoder: ObservationEncoder) -> ObservationEncoder:
        """A copy of the encoder (sharing its context) with its own internal state."""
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

    # ---------------------------------------------------------------------------------
    # PettingZoo ParallelEnv API
    # ---------------------------------------------------------------------------------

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
    def unwrapped(self) -> OneShotMAEnv:
        return self

    @property
    def world(self) -> SCMLBaseWorld:
        """The world of the current episode."""
        return self._world

    @property
    def controlled_agents(self) -> dict[str, OneShotAgent]:
        """Maps each agent key (``agent_0``, ...) to the world agent it controls in the current episode."""
        return self._agents

    def observation_encoder(self, agent: str) -> ObservationEncoder:
        """The observation encoder used for the given agent in the current episode."""
        return self._obs_encoders[self.possible_agents.index(agent)]

    def action_decoder(self, agent: str) -> ActionDecoder:
        """The action decoder used for the given agent."""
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
        if self._deployment_timing:
            return self._reset_driven()
        self._generate(one_offer_per_step=True)  # step_with plays one offer per mechanism step
        # each encoder hears of every negotiation of its agent that ends (as a deployed OneShotRLAgent's encoders do)
        for i, k in enumerate(self.possible_agents):
            forward_negotiation_ends(self._agents[k], lambda i=i: [self._obs_encoders[i]])
        self._world.step_with({}, init=True)
        observations = {}
        for k, m in zip(self.possible_agents, self._obs_encoders, strict=True):
            observations[k] = m.make_first_observation(self._agents[k].awi)
        self._last_obs = dict(observations)
        return observations, self._infos()

    def _generate(self, one_offer_per_step: bool | None = None) -> None:
        """Generates the episode's world, matches its controlled agents to keys and renews the observation encoders
        (tournament schedule unless `one_offer_per_step`, which `SCMLBaseWorld.step_with` needs)."""
        self._world, agents = self._context.generate(
            types=self._agent_types, params=self._agent_params, one_offer_per_step=one_offer_per_step
        )
        if len(agents) != len(self.possible_agents):
            raise RuntimeError(f"The context generated {len(agents)} controlled agents instead of {len(self.possible_agents)}")
        world_params = getattr(self._context, "world_params", None) or {}
        _disable_per_step_details(self._world, world_params)
        _use_sync_calls(self._world, world_params, self._sync_calls)
        if self._extra_checks:
            assert self._context.is_valid_world(self._world, types=self._agent_types)  # type: ignore[call-arg]
        ordered = self._recorded_agents(agents)
        if ordered is None:
            if self._ambiguous:
                raise ValueError(
                    "Placeholders of the same type are replaced by different agent types or parameters, but the context does"
                    " not record which factory each placeholder is (placeholder_indices), so agent keys cannot be matched"
                    " to factories. Use a context that records them (e.g. scml.placement.AllFactoriesContext) or a"
                    " distinct placeholder type (e.g. a subclass of Placeholder) for each different agent type/parameters"
                )
            ordered = self._match_agents(agents)
        self._agents = dict(zip(self.possible_agents, ordered, strict=True))
        self._new_codecs()
        for m in self._obs_encoders:  # encoders with a reset() (e.g. clearing offer history) start the episode clean
            reset_encoder = getattr(m, "reset", None)
            if callable(reset_encoder):
                reset_encoder()
        self.agents = list(self.possible_agents)

    def _blank_observation(self, agent: str) -> np.ndarray:
        """An observation for an agent that was not asked to act yet in the episode (zeros, inside its space)."""
        space = self.observation_spaces[agent]
        sample = np.asarray(space.sample())
        blank = np.zeros_like(sample)
        if isinstance(space, spaces.Box):
            blank = np.clip(blank, space.low, space.high).astype(sample.dtype)
        return blank if space.contains(blank) else sample

    def _reset_driven(self) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        """Starts an episode in which the world runs normally and the policies are asked to act when deployed agents are."""
        driver_module = self._driver_module()
        self.close()
        for _ in range(100):
            self._generate()
            for i, k in enumerate(self.possible_agents):
                agent = self._agents[k]
                agent._obs_encoders = [self._obs_encoders[i]]  # type: ignore[attr-defined]
                agent._action_decoders = [self._action_decoders[i]]  # type: ignore[attr-defined]
                agent._default_obs_encoders = False  # type: ignore[attr-defined]
                agent._default_action_decoders = False  # type: ignore[attr-defined]
            self._driver = driver_module.WorldDriver(self._world, [a.id for a in self._agents.values()])
            request = self._driver.next_request()
            fallen = [k for k, a in self._agents.items() if a.has_no_valid_model()]  # type: ignore[attr-defined]
            if fallen:
                self.close()
                raise RuntimeError(f"The codec of {fallen} does not accept a world the context generated ({self._world.name})")
            if request is not None:
                break
            self.close()  # nothing to decide in this world: use another one
        else:
            raise RuntimeError("100 worlds in a row had no decision for the controlled agents")
        self._last_obs = {k: self._blank_observation(k) for k in self.possible_agents}
        self._accept_request(request)
        return dict(self._last_obs), self._infos()

    def _accept_request(self, request: tuple[str, Any] | None) -> None:
        self._pending = None
        if request is None:
            return
        agent_id, obs = request
        key = next(k for k, a in self._agents.items() if a.id == agent_id)
        self._pending = key
        self._last_obs[key] = obs

    def _step_driven(self, actions: dict[str, Any]):
        key = self._pending
        if key is None or self._driver is None:
            raise RuntimeError("step() called on a finished episode. Call reset() first")
        if key not in actions:
            raise ValueError(f"No action given for {key} which is asked to act")
        before = {k: self._reward_functions[i].before_action(self._agents[k].awi) for i, k in enumerate(self.possible_agents)}
        agent_id = self._agents[key].id
        self._driver.respond(agent_id, np.asarray(actions[key]))
        request = self._driver.next_request()
        decoded = self._driver.last_actions.get(agent_id, {})
        rewards = {
            k: float(self._reward_functions[i](self._agents[k].awi, decoded if k == key else {}, before[k]))
            for i, k in enumerate(self.possible_agents)
        }
        self._accept_request(request)
        terminated = request is None
        infos = self._infos()
        if terminated:
            self.close()
            self.agents = []
        observations = dict(self._last_obs)
        return observations, rewards, dict.fromkeys(self.possible_agents, terminated), dict.fromkeys(self.possible_agents, False), infos

    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict],
    ]:
        if not self.agents:
            raise RuntimeError("step() called on a finished episode. Call reset() first")
        unknown = set(actions.keys()) - set(self.agents)
        if unknown:
            raise ValueError(f"Actions given for unknown agents {unknown}. Known agents are {self.agents}")
        if self._deployment_timing:
            return self._step_driven(actions)
        decoded: dict[str, dict[str, SAOResponse]] = {}
        for i, k in enumerate(self.possible_agents):
            awi = self._agents[k].awi
            if not awi.current_states:
                continue
            if k not in actions:
                raise ValueError(f"No action given for {k} which is negotiating")
            decoded[k] = self._action_decoders[i].decode(awi, np.asarray(actions[k]))
        rewards = dict.fromkeys(self.possible_agents, 0.0)
        terminated = self._step_world(decoded, rewards)
        while self._skip_after_negotiations and not terminated and not any(a.awi.current_states for a in self._agents.values()):
            terminated = self._step_world({}, rewards)
        observations = {}
        for i, k in enumerate(self.possible_agents):
            awi = self._agents[k].awi
            if awi.current_states:
                self._last_obs[k] = self._obs_encoders[i].encode(awi)
            observations[k] = self._last_obs[k]
        infos = self._infos()
        terminations = dict.fromkeys(self.possible_agents, terminated)
        truncations = dict.fromkeys(self.possible_agents, False)
        if terminated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def render(self):
        return None

    def close(self):
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def state(self) -> np.ndarray:
        """A global state: the concatenation of all agents' latest observations."""
        return np.concatenate([np.asarray(self._last_obs[k]).flatten() for k in self.possible_agents])

    # ---------------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------------

    def _infos(self) -> dict[str, dict]:
        if self._deployment_timing:
            return {
                k: {"agent_id": a.id, "level": a.awi.level, "step": self._world.current_step, "active": k == self._pending}
                for k, a in self._agents.items()
            }
        return {
            k: {"agent_id": a.id, "level": a.awi.level, "step": self._world.current_step, "active": bool(a.awi.current_states)}
            for k, a in self._agents.items()
        }

    def _neg_actions(self, decoded: dict[str, dict[str, SAOResponse]]) -> dict[str, dict[str, SAOResponse]]:
        """Maps mechanism IDs to the responses of all controlled negotiators in it.

        Remarks:
            Unlike `SCMLBaseWorld.step_with`, actions of two controlled agents negotiating with each
            other are both kept (they share the mechanism ID).
        """
        neg_actions: dict[str, dict[str, SAOResponse]] = {}
        for k, responses in decoded.items():
            agent = self._agents[k]
            details = agent.awi.current_negotiation_details
            for partner, neg in (details["buy"] | details["sell"]).items():
                response = responses.get(partner, None)
                if response is None:
                    continue
                mine = [_ for _ in neg.nmi._mechanism.negotiators if _.owner and _.owner.id == agent.id]
                assert len(mine) == 1, f"{agent.id} has {len(mine)} negotiators with {partner}"
                neg_actions.setdefault(neg.nmi.mechanism_id, {})[mine[0].id] = response
        return neg_actions

    def _step_world(self, decoded: dict[str, dict[str, SAOResponse]], rewards: dict[str, float]) -> bool:
        """Runs one negotiation step, adds rewards to `rewards` and returns whether the episode terminated."""
        world = self._world
        before = {k: self._reward_functions[i].before_action(self._agents[k].awi) for i, k in enumerate(self.possible_agents)}
        terminated = not world.step(n_neg_steps=1, neg_actions=self._neg_actions(decoded))
        for i, k in enumerate(self.possible_agents):
            rewards[k] += float(self._reward_functions[i](self._agents[k].awi, decoded.get(k, {}), before[k]))
        return bool(terminated)


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
