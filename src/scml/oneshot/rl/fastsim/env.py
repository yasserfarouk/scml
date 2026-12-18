"""
`FastOneShotEnv`: a gymnasium environment for single-price or price-band (e.g. SCML 2027) OneShot worlds backed by `FastSim`.

One environment step is one decision of the RL agent, made at the same points a deployed `OneShotRLAgent` makes
it in a competition world (one per negotiation round while it has running negotiations), with the same
codec. A policy trained here is deployed unchanged with `OneShotRLAgent` and the same
codec (``make_observation_encoder(context)`` / ``make_action_decoder(context)`` when none are given: those of
`default_price_band_codec` in price-band worlds and of `default_single_price_codec` in single-price worlds).
"""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.observation import ObservationEncoder, notify_negotiation_end
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction
from scml.oneshot.rl.single_price import is_price_band_context, is_single_price_context, is_two_price_context

from .engine import FastSim
from .market import FastMarket

__all__ = ["FastOneShotEnv"]


class FastOneShotEnv(gym.Env):
    """
    A fast gymnasium environment for single-price or price-band OneShot worlds (see the module docstring).

    Args:
        action_decoder: Decodes actions (default: `make_action_decoder(context)`: price-free in single-price worlds,
                        price-aware in price-band worlds).
        observation_encoder: Encodes observations (default: `make_observation_encoder(context)`).
        reward_function: The reward (default: the change of the agent's score, as `OneShotEnv`).
        context: A single-price or price-band context generating the worlds (default: ``ANACOneShotContext(year=2027)``).
                 With a price-band context the default codec is price-aware (``n_prices = 2b + 1``).
        max_regenerations: How many worlds to generate at `reset` to find one in which the RL agent has to
                           decide at least once.
        render_mode: Unused (for gymnasium compatibility).

    Remarks:
        - Differences from `OneShotEnv` (both by design, to match a deployed agent): the observation of a day
          already includes the partners' offers when the partners move first, the last day is played, and the
          offer history is empty at the start of an episode.
        - The partners are fast ports of the context's partner agents (see `scml.oneshot.rl.fastsim.partners`);
          a context with other partner types raises `ValueError` at `reset`.
        - There is no negmas world, so `OneShotEnv`'s ``sync_calls`` and per-step logging options do not apply.
        - `reset(seed=...)` seeds python's and numpy's global generators, which world generation and the
          partner agents use (as in real worlds).
    """

    metadata = {"render_modes": []}

    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        action_decoder: ActionDecoder | None = None,
        observation_encoder: ObservationEncoder | None = None,
        reward_function: RewardFunction | None = None,
        context=None,
        max_regenerations: int = 100,
        render_mode=None,
    ):
        if context is None:
            context = ANACOneShotContext(year=2027)
        if not (is_single_price_context(context) or is_price_band_context(context) or is_two_price_context(context)):
            raise ValueError(
                "FastOneShotEnv simulates single-price or price-band worlds only: use make_single_price_context() or make_price_band_context()"
            )
        self._context = context
        self._action_decoder = action_decoder if action_decoder is not None else make_action_decoder(context)
        self._obs_encoder = observation_encoder if observation_encoder is not None else make_observation_encoder(context)
        self._reward_function = reward_function if reward_function is not None else DefaultRewardFunction()
        self._max_regenerations = max_regenerations
        self.render_mode = render_mode
        self.action_space = self._action_decoder.make_space()
        self.observation_space = self._obs_encoder.make_space()
        self._sim: FastSim | None = None
        self._obs: np.ndarray | None = None

    @property
    def sim(self) -> FastSim | None:
        """The current simulation (None before the first reset)."""
        return self._sim

    @property
    def context(self):
        return self._context

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed, options=options)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        for _ in range(self._max_regenerations):
            market = FastMarket.from_context(self._context)
            if len(market.rl_indices) != 1:
                raise ValueError(
                    f"FastOneShotEnv controls one agent but the context has {len(market.rl_indices)} placeholder agents"
                    " (use FastOneShotMAEnv for several)"
                )
            sim = FastSim(market)
            # clears the encoder's history (a deployed agent starts each world without one): price-free encoders do it
            # in make_first_observation, price-aware ones (price-band worlds) in reset. Before the simulation starts,
            # as the encoder hears of the negotiations that end from then on.
            reset = getattr(self._obs_encoder, "reset", None)
            if callable(reset):
                reset()
            sim.end_listener = lambda i, partner, agreement, sim=sim: notify_negotiation_end(
                self._obs_encoder, sim.awis[i], partner, agreement
            )
            sim.reset()
            if sim.needs_action:
                break
        else:
            raise RuntimeError(f"No generated world needed a decision of the RL agent in {self._max_regenerations} tries")
        self._sim = sim
        awi = sim.rl_awi
        obs = self._obs_encoder.make_first_observation(awi)  # type: ignore[arg-type]
        self._obs = obs
        return obs, self._info()

    def step(self, action):
        sim = self._sim
        if sim is None or sim.done:
            raise RuntimeError("Call reset() first")
        awi = sim.rl_awi
        before = self._reward_function.before_action(awi)  # type: ignore[arg-type]
        responses = self._action_decoder.decode(awi, action)  # type: ignore[arg-type]
        sim.act(responses)
        reward = self._reward_function(awi, responses, before)  # type: ignore[arg-type]
        terminated = sim.done
        if not terminated:
            self._obs = self._obs_encoder.encode(awi)  # type: ignore[arg-type]
        return self._obs, reward, terminated, False, self._info()

    def _info(self) -> dict[str, Any]:
        sim = self._sim
        if sim is None:
            return {}
        return {"day": sim.day, "round": sim.round, "score": sim.score(sim.rl_index) if sim.rl_index is not None else None}

    def render(self):
        return None

    def close(self):
        self._sim = None


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
