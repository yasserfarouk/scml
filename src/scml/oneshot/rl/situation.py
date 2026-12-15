"""
Situation-aware observations: one policy for every market situation, without contexts.

The best strategy in SCML depends on the market and on where the agent sits in it. Contexts handle this by
training one model per context and picking, at deployment, the model whose context accepts the world. This
module gives the policy the information instead, so that ONE model adapts to its situation:

- `SituationFeatures` builds a fixed-size vector in ``[0, 1]`` describing the agent's factory and market:

  - *static* features (fixed for the episode): position in the chain, number of suppliers, consumers and
    competitors, production capacity and cost, penalties (relative to prices), single price or not,
    exogenous regime, number of days and of negotiation rounds;
  - *dynamic* features (change during the episode): time, today's exogenous quantities and prices, needs,
    trading prices, balance, current offers and running summaries of partners' behaviour;
  - *per-slot* features for the partner slots of the action decoder (variable numbers of partners are
    mapped onto a fixed number of slots, as the action decoders do), with a mask of the real partners;
  - optionally a coarse *context id* (one-hot position x market power) computed from the world itself.

  Quantities are relative to the number of production lines and counts to fixed maxima, so the same policy
  runs in worlds of different sizes. The vector size depends only on the constructor arguments, never on
  the world or the agent's level (needed for parameter sharing in MARL).

- `SituationObservationEncoder` (price-aware worlds, e.g. SCML 2024 or the price band of SCML 2027) and
  `PriceFreeSituationObservationEncoder` (single-price worlds) append these features to the observation of `FlexibleObservationEncoder`
  and `PriceFreeObservationEncoder` (normalized to ``[0, 1]``) and return a `gymnasium.spaces.Box`.
  `SituationWrapper` does the same for any other observation encoder.

- `make_situation_codec` returns matching codec whose context accepts every
  world of the year with agents of any type: a `OneShotRLAgent` given them runs its single model in any
  normal world (it never falls back because of an unknown context).

- `MixtureEnv` samples one of several environments at every reset: contexts then shape the *training*
  distribution only, while deployment still uses one situation-aware policy.

Example:
    Train on a broad distribution of 2027 worlds with the fast simulator, then deploy the one model in a normal
    world (here a random "model"; use ``scml.oneshot.rl.common.model_wrapper(ppo_model)`` for a trained one):

    >>> from scml.oneshot.rl.agent import OneShotRLAgent
    >>> from scml.oneshot.rl.fastsim import FastOneShotEnv
    >>> from scml.oneshot.rl.situation import make_situation_codec, situation_training_context
    >>> obs_encoder, action_decoder = make_situation_codec(year=2027, deployment=False)
    >>> env = FastOneShotEnv(
    ...     action_decoder=action_decoder,
    ...     observation_encoder=obs_encoder,
    ...     context=situation_training_context(year=2027, n_steps=10),
    ... )
    >>> obs, _ = env.reset(seed=0)
    >>> env.observation_space.contains(obs)
    True
    >>> obs_encoder, action_decoder = make_situation_codec(year=2027)  # deployment: accepts any world
    >>> model = lambda obs: action_decoder.make_space().sample()
    >>> context = situation_training_context(year=2027, n_steps=5)
    >>> world, (agent,) = context.generate(
    ...     types=(OneShotRLAgent,),
    ...     params=(dict(models=[model], observation_encoders=[obs_encoder], action_decoders=[action_decoder], fallback_type=None),),
    ... )
    >>> world.run()
    >>> agent.has_no_valid_model()  # it ran its model (fallback_type=None would have raised otherwise)
    False
"""

from __future__ import annotations

import random
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import attrs
import gymnasium as gym
import numpy as np
from attr import define, field
from gymnasium import spaces
from negmas.outcomes import Outcome

from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.awi import OneShotAWI
from scml.oneshot.common import QUANTITY, UNIT_PRICE, is_system_agent
from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.common import group_partners
from scml.oneshot.rl.observation import FlexibleObservationEncoder, ObservationEncoder, notify_negotiation_end
from scml.oneshot.rl.price_free import PriceFreeActionDecoder, PriceFreeObservationEncoder
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.single_price import (
    context_price_band,
    is_single_price_context,
    make_price_band_context,
    make_single_price_context,
    price_band_n_prices,
)

__all__ = [
    "SituationFeatures",
    "SituationObservationEncoder",
    "PriceFreeSituationObservationEncoder",
    "SituationWrapper",
    "make_situation_codec",
    "situation_training_context",
    "accept_any_agent_type",
    "AnyOneShotWorldContext",
    "coarse_context_id",
    "N_CONTEXT_IDS",
    "MixtureEnv",
]

N_POSITIONS = 3
N_POWERS = 3
N_CONTEXT_IDS = N_POSITIONS * N_POWERS
"""Number of coarse context ids returned by `coarse_context_id` (position x market power)."""


def _clip01(x: float) -> float:
    if x != x:  # nan
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def _real(partners: Sequence[str]) -> list[str]:
    return [p for p in partners if not is_system_agent(p)]


def coarse_context_id(awi: OneShotAWI) -> int:
    """
    A coarse context id computed from the world (no training context needed): position x market power.

    Returns:
        ``position * 3 + power`` where position is 0 (first level), 1 (middle) or 2 (last level) and power is
        0 (weak), 1 (balanced) or 2 (strong): the ratio of the agent's negotiation partners to its
        same-level competitors (both sides pooled) is below 0.8, between 0.8 and 1.25, or above 1.25.
    """
    position = 0 if awi.is_first_level else (2 if awi.is_last_level else 1)
    n_partners = len(_real(awi.my_suppliers)) + len(_real(awi.my_consumers))
    n_sides = int(not awi.is_first_level) + int(not awi.is_last_level)
    r = _ratio(n_partners / max(1, n_sides), awi.n_competitors + 1)
    power = 0 if r < 0.8 else (2 if r > 1.25 else 1)
    return position * N_POWERS + power


@define
class SituationFeatures:
    """
    Builds the situation vector (all values in ``[0, 1]``) of one agent. Keep one instance per agent.

    Args:
        n_suppliers: Number of supplier slots. Must equal the codec's (the encoders of this module pass theirs).
        n_consumers: Number of consumer slots (as in the action decoder).
        max_group_size: Maximum number of partners sharing a slot (as in the action decoder).
        include_prices: Include the price range of today's negotiations (drop it in single-price worlds).
        include_context_id: Append the one-hot `coarse_context_id`.
        include_slots: Include the per-slot features.
        ema: Weight of the newest day in the running summaries of partners' behaviour.
        max_lines: Production capacity mapped to 1.
        max_partners: Number of partners (or competitors) mapped to 1.
        max_steps: Number of simulated days mapped to 1.
        max_rounds: Number of negotiation rounds mapped to 1.

    Remarks:
        - Fill rates (per side) are the secured quantity over the secured plus the still needed quantity at the
          agent's last decision of each day; per-slot summaries are the quantity agreed with, and the mean
          quantity offered by, the partners of the slot (relative to the production capacity).
        - The state (running summaries, the episode's first balance) lives in the instance and is cleared by
          `reset`. A new episode is also detected when the day goes back, so a deployed agent that never calls
          `reset` gets the same features as in training. Instances are deep-copy safe.
        - Only AWI attributes available both in real worlds and in the fast simulator's `FastAWI` are read.
        - `names` gives the name of every feature (same order as the vector).
    """

    n_suppliers: int = 4
    n_consumers: int = 4
    max_group_size: int = 1
    include_prices: bool = True
    include_context_id: bool = False
    include_slots: bool = True
    ema: float = 0.3
    max_lines: int = 20
    max_partners: int = 16
    max_steps: int = 200
    max_rounds: int = 40
    _day: int = field(init=False, default=-1)
    _first_balance: float | None = field(init=False, default=None)
    _fill: list[float] = field(init=False, factory=lambda: [0.0, 0.0])
    _slot_agreed: list[float] = field(init=False, factory=list)
    _slot_offered: list[float] = field(init=False, factory=list)
    _day_offered: list[float] = field(init=False, factory=list)
    _day_rounds: int = field(init=False, default=0)
    _last: dict[str, Any] = field(init=False, factory=dict)

    def __attrs_post_init__(self):
        self.reset()

    @property
    def n_slots(self) -> int:
        return self.n_suppliers + self.n_consumers

    def reset(self) -> None:
        """Clears the state (call at the start of every episode)."""
        self._day = -1
        self._first_balance = None
        self._fill = [0.0, 0.0]
        self._slot_agreed = [0.0] * self.n_slots
        self._slot_offered = [0.0] * self.n_slots
        self._day_offered = [0.0] * self.n_slots
        self._day_rounds = 0
        self._last = {}

    # ------------------------------------------------------------------ names
    def static_names(self) -> list[str]:
        return [
            "is_first_level",
            "is_last_level",
            "is_middle_level",
            "relative_level",
            "n_suppliers",
            "n_consumers",
            "n_competitors",
            "market_power",
            "n_lines",
            "production_cost",
            "shortfall_penalty_mean",
            "disposal_cost_mean",
            "storage_cost_mean",
            "single_price",
            "n_steps",
            "n_rounds",
            "exogenous_forced",
            "perishable",
            "catalog_margin",
        ]

    def dynamic_names(self) -> list[str]:
        names = [
            "relative_time",
            "negotiation_time",
            "exogenous_input_quantity",
            "exogenous_output_quantity",
            "exogenous_input_price",
            "exogenous_output_price",
            "needed_supplies",
            "needed_sales",
            "secured_supplies",
            "secured_sales",
            "trading_margin",
            "trading_input_price",
            "trading_output_price",
            "market_exogenous_supply",
            "market_exogenous_demand",
            "shortfall_penalty",
            "disposal_cost",
            "storage_cost",
            "balance",
            "suppliers_offering",
            "consumers_offering",
            "offered_supplies",
            "offered_sales",
            "supply_fill_rate",
            "sales_fill_rate",
        ]
        if self.include_prices:
            names += ["input_price_min", "input_price_max", "output_price_min", "output_price_max"]
        return names

    def slot_names(self) -> list[str]:
        if not self.include_slots:
            return []
        return [f"slot{i}_{k}" for i in range(self.n_slots) for k in ("mask", "group_size", "agreed", "offered")]

    def context_names(self) -> list[str]:
        return [f"context_{i}" for i in range(N_CONTEXT_IDS)] if self.include_context_id else []

    def names(self) -> list[str]:
        """Names of all features in the order of the vector."""
        return self.static_names() + self.dynamic_names() + self.slot_names() + self.context_names()

    @property
    def size(self) -> int:
        return len(self.names())

    # ------------------------------------------------------------------ features
    def static(self, awi: OneShotAWI) -> list[float]:
        """Features fixed for the episode."""
        suppliers, consumers = _real(awi.my_suppliers), _real(awi.my_consumers)
        n_sides = int(not awi.is_first_level) + int(not awi.is_last_level)
        p = awi.profile
        cin, cout = awi.catalog_prices[awi.my_input_product], awi.catalog_prices[awi.my_output_product]
        n_rounds = 0
        for nmi in awi.current_nmis.values():
            n_rounds = max(n_rounds, int(getattr(nmi, "n_steps", 0) or 0))
        issues = awi.current_output_issues or awi.current_input_issues
        single = bool(issues) and issues[UNIT_PRICE].min_value == issues[UNIT_PRICE].max_value
        return [
            float(awi.is_first_level),
            float(awi.is_last_level),
            float(awi.is_middle_level),
            _ratio(awi.level, awi.n_processes - 1),
            len(suppliers) / self.max_partners,
            len(consumers) / self.max_partners,
            awi.n_competitors / self.max_partners,
            _ratio(
                (len(suppliers) + len(consumers)) / max(1, n_sides),
                (len(suppliers) + len(consumers)) / max(1, n_sides) + awi.n_competitors + 1,
            ),
            awi.n_lines / self.max_lines,
            _ratio(p.cost, cout),
            p.shortfall_penalty_mean / 2,
            p.disposal_cost_mean,
            p.storage_cost_mean,
            float(single),
            awi.n_steps / self.max_steps,
            n_rounds / self.max_rounds,
            float(awi.is_exogenous_forced),
            float(awi.is_perishable),
            (_ratio(cout - cin - p.cost, cout) + 1) / 2,
        ]

    def _slots(self, awi: OneShotAWI) -> list[list[str]]:
        return group_partners(awi.my_suppliers, self.n_suppliers, self.max_group_size) + group_partners(
            awi.my_consumers, self.n_consumers, self.max_group_size
        )

    def _end_day(self) -> None:
        """Folds the last observation of the finished day into the running summaries."""
        last = self._last
        if not last:
            return
        a = self.ema
        for side, (secured, remaining) in enumerate(((last["bought"], last["need_in"]), (last["sold"], last["need_out"]))):
            needed = secured + max(0, remaining)
            if needed > 0:
                self._fill[side] = (1 - a) * self._fill[side] + a * min(1.0, secured / needed)
        nl = max(1, last["n_lines"])
        for i, slot in enumerate(last["slots"]):
            agreed = sum(last["agreements"].get(p, 0) for p in slot)
            self._slot_agreed[i] = (1 - a) * self._slot_agreed[i] + a * min(1.0, agreed / nl)
            if self._day_rounds:
                self._slot_offered[i] = (1 - a) * self._slot_offered[i] + a * min(1.0, self._day_offered[i] / self._day_rounds / nl)
        self._day_offered = [0.0] * self.n_slots
        self._day_rounds = 0

    def _update(self, awi: OneShotAWI) -> None:
        day = awi.current_step
        if day < self._day:  # a new episode (a deployed agent never calls reset)
            self.reset()
        if day != self._day:
            self._end_day()
            self._day = day
        if self._first_balance is None:
            self._first_balance = float(awi.current_balance)
        slots = self._slots(awi)
        offers = awi.current_offers
        for i, slot in enumerate(slots):
            self._day_offered[i] += sum(offers[p][QUANTITY] for p in slot if offers.get(p) is not None)
        self._day_rounds += 1
        self._last = {
            "slots": slots,
            "agreements": dict(awi.supplies) | dict(awi.sales),
            "bought": awi.total_supplies,
            "sold": awi.total_sales,
            "need_in": awi.needed_supplies,
            "need_out": awi.needed_sales,
            "n_lines": awi.n_lines,
        }

    def dynamic(self, awi: OneShotAWI) -> list[float]:
        """Features that change during the episode (call `_update` first)."""
        nl = max(1, awi.n_lines)
        tp = awi.trading_prices
        pin, pout = tp[awi.my_input_product], tp[awi.my_output_product]
        cin, cout = awi.catalog_prices[awi.my_input_product], awi.catalog_prices[awi.my_output_product]
        states = awi.current_states
        neg_time = min((s.relative_time for s in states.values()), default=1.0)
        exo = awi.exogenous_contract_summary
        caps = awi.production_capacities
        offers = awi.current_offers
        suppliers, consumers = _real(awi.my_suppliers), _real(awi.my_consumers)

        def side(partners: list[str]) -> tuple[float, float]:
            if not partners:
                return 0.0, 0.0
            o = [offers.get(p) for p in partners]
            return sum(x is not None for x in o) / len(partners), sum(x[QUANTITY] for x in o if x is not None) / nl

        s_offering, s_q = side(suppliers)
        c_offering, c_q = side(consumers)
        values = [
            awi.relative_time,
            neg_time,
            awi.current_exogenous_input_quantity / nl,
            awi.current_exogenous_output_quantity / nl,
            _ratio(awi.current_exogenous_input_price, pin * max(1, awi.current_exogenous_input_quantity)) / 2,
            _ratio(awi.current_exogenous_output_price, pout * max(1, awi.current_exogenous_output_quantity)) / 2,
            (awi.needed_supplies / nl + 1) / 2,
            (awi.needed_sales / nl + 1) / 2,
            awi.total_supplies / nl,
            awi.total_sales / nl,
            (_ratio(pout - pin - awi.profile.cost, pout) + 1) / 2,
            _ratio(pin, cin) / 2,
            _ratio(pout, cout) / 2,
            _ratio(exo[0][0], caps[0]) if exo else 0.0,
            _ratio(exo[-1][0], caps[-1]) if exo else 0.0,
            awi.current_shortfall_penalty / 2,
            awi.current_disposal_cost,
            awi.current_storage_cost,
            _ratio(awi.current_balance, self._first_balance or 0.0) / 2,
            s_offering,
            c_offering,
            s_q,
            c_q,
            self._fill[0],
            self._fill[1],
        ]
        if self.include_prices:
            for issues, p in ((awi.current_input_issues, pin), (awi.current_output_issues, pout)):
                if issues:
                    values += [_ratio(issues[UNIT_PRICE].min_value, p) / 2, _ratio(issues[UNIT_PRICE].max_value, p) / 2]
                else:
                    values += [0.0, 0.0]
        return values

    def slots(self, awi: OneShotAWI) -> list[float]:
        """Per-slot features: mask (slot holds a partner not in an earlier slot), group size, agreed and offered summaries."""
        if not self.include_slots:
            return []
        values, seen = [], set()
        for i, slot in enumerate(self._last.get("slots") or self._slots(awi)):
            new = [p for p in slot if p not in seen]
            seen.update(slot)
            values += [float(bool(new)), len(new) / self.max_group_size, self._slot_agreed[i], self._slot_offered[i]]
        return values

    def context_id(self, awi: OneShotAWI) -> list[float]:
        if not self.include_context_id:
            return []
        v = [0.0] * N_CONTEXT_IDS
        v[coarse_context_id(awi)] = 1.0
        return v

    def __call__(self, awi: OneShotAWI) -> np.ndarray:
        """Updates the running summaries with the current state and returns the feature vector."""
        self._update(awi)
        v = self.static(awi) + self.dynamic(awi) + self.slots(awi) + self.context_id(awi)
        return np.asarray([_clip01(x) for x in v], dtype=np.float32)


def _normalized(v: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    return np.asarray(v, dtype=np.float32) / np.maximum(np.asarray(dims, dtype=np.float32) - 1, 1)


def _denormalized(v: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    return np.rint(np.asarray(v, dtype=np.float32) * np.maximum(np.asarray(dims, dtype=np.float32) - 1, 1)).astype(np.int32)


class _SituationMixin:
    """Appends `SituationFeatures` to the (normalized) observation of a Flexible/PriceFree observation encoder."""

    situation: SituationFeatures
    include_context_id: bool
    include_slots: bool

    def _make_situation(self, include_prices: bool) -> None:
        self.situation = SituationFeatures(
            n_suppliers=self.n_suppliers,  # type: ignore[attr-defined]
            n_consumers=self.n_consumers,  # type: ignore[attr-defined]
            max_group_size=self.max_group_size,  # type: ignore[attr-defined]
            include_prices=include_prices,
            include_context_id=self.include_context_id,
            include_slots=self.include_slots,
        )

    @property
    def n_base(self) -> int:
        """Number of entries coming from the base observation encoder."""
        return len(self.get_dims())  # type: ignore[attr-defined]

    def feature_names(self) -> list[str]:
        """Names of all entries of the observation (base entries are named ``base<i>``)."""
        return [f"base{i}" for i in range(self.n_base)] + self.situation.names()

    def make_space(self) -> spaces.Box:
        return spaces.Box(0.0, 1.0, shape=(self.n_base + self.situation.size,), dtype=np.float32)

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        self.situation.reset()
        return super().make_first_observation(awi)  # type: ignore[misc]

    def reset(self) -> None:
        """Forgets everything from earlier episodes (the situation summaries and the offer history)."""
        parent = getattr(super(), "reset", None)
        if callable(parent):
            parent()
        elif self._previous_offers:  # type: ignore[attr-defined]
            n = len(self._previous_offers)  # type: ignore[attr-defined]
            self._previous_offers = deque([0] * n, maxlen=n)  # type: ignore[attr-defined]
        self.situation.reset()

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        base = super().encode(awi)  # type: ignore[misc]
        if not self.continuous:  # type: ignore[attr-defined]
            base = _normalized(base, self.get_dims())  # type: ignore[attr-defined]
        v = np.concatenate([np.clip(np.asarray(base, dtype=np.float32), 0.0, 1.0), self.situation(awi)])
        return v

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        base = np.asarray(encoded)[: self.n_base]
        if not self.continuous:  # type: ignore[attr-defined]
            base = _denormalized(base, self.get_dims())  # type: ignore[attr-defined]
        return super().get_offers(awi, base)  # type: ignore[misc]


@define
class SituationObservationEncoder(_SituationMixin, FlexibleObservationEncoder):
    """
    `FlexibleObservationEncoder` (offers with prices) plus `SituationFeatures`, as a ``Box`` in ``[0, 1]``.

    Args:
        include_context_id: Append the one-hot `coarse_context_id`.
        include_slots: Include per-partner-slot features.
        All other arguments as `FlexibleObservationEncoder`.

    Remarks:
        Use `make_situation_codec` to get it with an action decoder and a context accepting any world.
    """

    include_context_id: bool = False
    include_slots: bool = True
    situation: SituationFeatures = field(init=False, default=None)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self._make_situation(include_prices=True)


@define
class PriceFreeSituationObservationEncoder(_SituationMixin, PriceFreeObservationEncoder):
    """
    `PriceFreeObservationEncoder` (offered quantities only, single-price worlds) plus `SituationFeatures`.

    Args:
        include_context_id: Append the one-hot `coarse_context_id`.
        include_slots: Include per-partner-slot features.
        All other arguments as `PriceFreeObservationEncoder`.

    Remarks:
        - The price range is not part of the features (it has one value).
        - As a `PriceFreeObservationEncoder`, a deployed `OneShotRLAgent` calls the model once per negotiation
          round, as `scml.oneshot.rl.fastsim.FastOneShotEnv` does in training.
    """

    include_context_id: bool = False
    include_slots: bool = True
    situation: SituationFeatures = field(init=False, default=None)

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        self._make_situation(include_prices=False)


class SituationWrapper:
    """
    Appends `SituationFeatures` to the observation of ANY observation encoder.

    Args:
        base: The wrapped observation encoder. A ``MultiDiscrete`` observation is normalized to ``[0, 1]``;
              a ``Box`` observation is rescaled from its bounds to ``[0, 1]``.
        features: The feature builder (default: the base encoder's slots, prices included). Its slots must match
                  the base encoder's (`ValueError` otherwise).
        context: The context reported to environments and agents (default: the base encoder's).

    Remarks:
        - Prefer `SituationObservationEncoder` / `PriceFreeSituationObservationEncoder` for the codec of this
          package: deployed agents treat the latter as price-free (see `OneShotRLAgent`).
    """

    def __init__(self, base: ObservationEncoder, features: SituationFeatures | None = None, context: BaseContext | None = None):
        self.base = base
        slots = {k: getattr(base, k) for k in ("n_suppliers", "n_consumers", "max_group_size") if hasattr(base, k)}
        if features is None:
            features = SituationFeatures(**slots)
        mismatch = {k: (getattr(features, k), v) for k, v in slots.items() if getattr(features, k) != v}
        if mismatch:
            raise ValueError(f"The situation features' slots differ from the wrapped encoder's ((features, encoder): {mismatch})")
        self.situation = features
        self._context = context if context is not None else base.context
        self._base_space = base.make_space()

    @property
    def context(self) -> BaseContext:
        return self._context

    def _scale(self) -> tuple[np.ndarray, np.ndarray]:
        s = self._base_space
        if isinstance(s, spaces.MultiDiscrete):
            return np.zeros(s.shape, dtype=np.float32), np.maximum(s.nvec.astype(np.float32) - 1, 1)
        assert isinstance(s, spaces.Box), f"Cannot wrap observation space {s}"
        low, high = s.low.astype(np.float32), s.high.astype(np.float32)
        return low, np.maximum(high - low, 1e-9)

    def make_space(self) -> spaces.Box:
        n = int(np.prod(self._base_space.shape))  # type: ignore[arg-type]
        return spaces.Box(0.0, 1.0, shape=(n + self.situation.size,), dtype=np.float32)

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        self.situation.reset()
        return self._combine(self.base.make_first_observation(awi), awi)

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        return self._combine(self.base.encode(awi), awi)

    def on_negotiation_end(self, awi: OneShotAWI, partner: str, agreement: Any) -> None:
        notify_negotiation_end(self.base, awi, partner, agreement)

    def _combine(self, base: np.ndarray, awi: OneShotAWI) -> np.ndarray:
        low, scale = self._scale()
        b = np.clip((np.asarray(base, dtype=np.float32).reshape(-1) - low.reshape(-1)) / scale.reshape(-1), 0.0, 1.0)
        return np.concatenate([b, self.situation(awi)])

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        low, scale = self._scale()
        n = low.size
        base = np.asarray(encoded)[:n] * scale.reshape(-1) + low.reshape(-1)
        if isinstance(self._base_space, spaces.MultiDiscrete):
            base = np.rint(base).astype(np.int32)
        return self.base.get_offers(awi, base)


@define
class AnyOneShotWorldContext(ANACOneShotContext):
    """
    Generates ANAC OneShot worlds (as `ANACOneShotContext`) but accepts ANY OneShot world it can be deployed in.

    Args:
        max_agents_per_level: If given, worlds where an agent has more partners on a side than this are rejected (the
                              agent falls back). Default (`None`): any number is accepted; a codec built on this
                              context have `partner_limit()` slots per side and group partners beyond that with a
                              `GroupingWarning`.
        All other arguments as `ANACOneShotContext`.

    Remarks:
        - `is_valid_world` only checks that the world is a perishable (OneShot) world (and, if given, the
          ``max_agents_per_level`` limit): number of days, lines, costs, penalties, partners and agent types are free. Use it as the context of the codec of a deployed situation-aware agent so that it runs
          its single model everywhere instead of falling back.
        - The spaces of a codec built on it are those of `ANACOneShotContext`.
    """

    max_agents_per_level: int | None = None

    def partner_limit(self) -> int:
        """The number of partner slots per side of its codec (the largest number of factories per level of its
        ranges), or `max_agents_per_level` if given."""
        if self.max_agents_per_level is not None:
            return self.max_agents_per_level
        p = self.extract_context_params(False)
        return max(p.nsuppliers, p.nconsumers)

    def is_valid_world(  # type: ignore[override]
        self,
        world,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        **kwargs: Any,
    ) -> bool:
        _ = types, kwargs  # e.g. agent_ids: any agent of an accepted world is accepted
        reason = ""
        if not getattr(world, "perishable", False):
            reason = "not a OneShot (perishable) world"
        else:
            n = max((len(_real(c)) for c in list(world.consumers) + list(world.suppliers)), default=0)
            limit = self.max_agents_per_level
            if limit is not None and n > limit:
                reason = f"{n} partners on a side > {limit} (the largest number of factories per level of the context)"
        if reason:
            if raise_on_failure:
                raise ValueError(reason)
            if warn_on_failure:
                warnings.warn(reason, stacklevel=2)
            return False
        return True


def accept_any_agent_type(context: BaseContext) -> BaseContext:
    """
    A copy of `context` that accepts worlds with agents of any type (for the codec of a deployed agent).

    Remarks:
        A training context rejects worlds containing agent types outside its ``non_competitors`` (other
        teams' agents, other RL agents), and a `OneShotRLAgent` then falls back. The spaces do not change.
    """
    result = attrs.evolve(context, non_competitors=tuple(context.non_competitors) + (OneShotAgent,))  # type: ignore[misc]
    # evolve re-runs __attrs_post_init__, which may reset the world type (e.g. the single-price world of
    # make_single_price_context): keep the original world type and parameters
    object.__setattr__(result, "world_type", context.world_type)
    object.__setattr__(result, "world_params", dict(context.world_params))
    return result


def _price_choice(single_price: bool | None, price_band: int | None) -> tuple[bool | None, int | None]:
    if price_band is not None and price_band < 0:
        raise ValueError(f"price_band must be a non-negative integer (got {price_band})")
    if price_band and single_price is False:
        raise ValueError("A price band is a band around the single price: do not pass single_price=False with it")
    return single_price, price_band


def _year_price_context(
    context_type: type[BaseContext], year: int, single_price: bool | None, price_band: int | None, **kwargs: Any
) -> BaseContext:
    """A context of `context_type` for `year`: the year's own rules unless `single_price` / `price_band` are given."""
    if price_band:
        return make_price_band_context(context_type, price_band=price_band, year=year, **kwargs)
    if price_band == 0 or single_price:
        return make_single_price_context(context_type, year=year, **kwargs)
    return context_type(year=year, **kwargs)  # type: ignore[call-arg]


def situation_training_context(
    year: int = 2027, single_price: bool | None = None, price_band: int | None = None, **kwargs: Any
) -> BaseContext:
    """
    The broad context (every ANAC world of the year) used to train one situation-aware policy.

    Args:
        year: The competition year.
        single_price: Single price per negotiation (``None``: as the year's worlds; ``True``: the single-price
                      variant of the year's worlds if they use a price band, see `make_single_price_context`).
        price_band: The price band ``b`` (prices ``max(1, v - b) .. v + b`` around the single price; ``0``: single
                    price). ``None``: as the year's worlds (e.g. the band of 2027 OneShot worlds).
        **kwargs: Passed to `ANACOneShotContext`.
    """
    single_price, price_band = _price_choice(single_price, price_band)
    return _year_price_context(ANACOneShotContext, year, single_price, price_band, **kwargs)


def make_situation_codec(
    year: int = 2027,
    single_price: bool | None = None,
    include_context_id: bool = False,
    include_slots: bool = True,
    deployment: bool = True,
    context: BaseContext | None = None,
    price_band: int | None = None,
    **kwargs: Any,
) -> tuple[FlexibleObservationEncoder, FlexibleActionDecoder]:
    """
    A situation-aware observation encoder and its action decoder for every OneShot world of a year.

    Args:
        year: The competition year (the codec follows the price rules of its worlds).
        single_price: Use the price-free codec (``None``: if the worlds of the codec's context are single-price).
        include_context_id: Append the one-hot `coarse_context_id` to the observation.
        include_slots: Include per-partner-slot features.
        deployment: Give the codec an `AnyOneShotWorldContext`, which accepts every OneShot world (any number
                    of factories per level, agents of any type), so that a `OneShotRLAgent` never falls back.
                    Otherwise their context is `situation_training_context`. The spaces are the same either way.
        context: The codec's context (default: see `deployment`). Its price rules choose the codec unless
                 `single_price` / `price_band` are given.
        price_band: The price band ``b``: price-aware codec with ``n_prices = 2b + 1`` (unless ``n_prices`` is in
                    `kwargs`) for ``b > 0``. ``None``: the band of the codec's context (e.g. that of 2027 OneShot
                    worlds).
        **kwargs: Passed to the observation encoder.

    Returns:
        ``(observation_encoder, action_decoder)``. Their spaces depend only on the arguments (one slot per
        partner for the largest number of partners per side of the context's ranges), never on the world or the agent's level,
        so the same pair works for every agent, in training and deployment, and for parameter sharing in MARL.
    """
    single_price, price_band = _price_choice(single_price, price_band)
    if context is None and deployment:
        context = _year_price_context(AnyOneShotWorldContext, year, single_price, price_band)
    elif context is None:
        context = situation_training_context(year, single_price, price_band)
    if price_band is None:
        price_band = context_price_band(context)
    if single_price is None:
        single_price = price_band == 0 and is_single_price_context(context)
    if price_band:
        n_prices = kwargs.pop("n_prices", price_band_n_prices(price_band))
        return (
            SituationObservationEncoder(
                context=context, include_context_id=include_context_id, include_slots=include_slots, n_prices=n_prices, **kwargs
            ),
            FlexibleActionDecoder(context=context, n_prices=n_prices),
        )
    if single_price:
        return (
            PriceFreeSituationObservationEncoder(
                context=context, include_context_id=include_context_id, include_slots=include_slots, **kwargs
            ),
            PriceFreeActionDecoder(context=context),
        )
    return (
        SituationObservationEncoder(context=context, include_context_id=include_context_id, include_slots=include_slots, **kwargs),
        FlexibleActionDecoder(context=context),
    )


class MixtureEnv(gym.Env):
    """
    Samples one of several environments at every `reset` (e.g. one per context) with the given weights.

    Args:
        envs: The environments, or callables creating them. All must have the same observation and action spaces
              (use the codec of `make_situation_codec` for all of them).
        weights: Sampling weights (default: uniform).

    Remarks:
        This lets contexts shape the *training* distribution while one policy is trained and deployed.
        ``info["mixture_index"]`` says which environment produced the episode.
    """

    metadata = {"render_modes": []}

    def __init__(self, envs: Sequence[gym.Env | Callable[[], gym.Env]], weights: Sequence[float] | None = None):
        self.envs = [e if isinstance(e, gym.Env) else e() for e in envs]
        if not self.envs:
            raise ValueError("MixtureEnv needs at least one environment")
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        for e in self.envs[1:]:
            if e.observation_space != self.observation_space or e.action_space != self.action_space:
                raise ValueError(f"All environments must have the same spaces: {e.observation_space} != {self.observation_space}")
        self.weights = list(weights) if weights is not None else [1.0] * len(self.envs)
        self._rng = random.Random()
        self._current = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng.seed(seed)
        self._current = self._rng.choices(range(len(self.envs)), weights=self.weights)[0]
        obs, info = self.envs[self._current].reset(seed=seed, options=options)
        return obs, dict(info) | {"mixture_index": self._current}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.envs[self._current].step(action)
        return obs, reward, terminated, truncated, dict(info) | {"mixture_index": self._current}

    def close(self):
        for e in self.envs:
            e.close()


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
