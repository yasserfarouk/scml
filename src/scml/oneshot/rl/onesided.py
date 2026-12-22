"""
A codec for agents that negotiate on ONE side: first-level sellers and last-level buyers (OneShot).

A OneShot factory at the first level only sells and one at the last level only buys, so the codec has slots only for
the partners of the agent's active side. The observation has two blocks:

- a general block: the agent's needs, the negotiation and simulation time, its costs and penalties, its market share and
  a few summaries of its past negotiations with all partners;
- a per-partner block (one per slot): the negotiation's state, the partner's current and previous offers today, the
  agent's own last offer, and running averages over all past days with that partner (agreement rate, agreed quantity
  and price, the partner's first offers, the time of agreement, how often it accepted the agent's offers).

Every value is in ``[0, 1]`` (a ``Box`` observation, no bins) and is normalized with information the agent has: its
AWI, the negotiations' outcome spaces and states, and the ranges of the codec's context.

The action has three values per partner slot: the response (end, accept the partner's offer, or counter-offer), the
quantity and the price of the counter-offer.

Use `make_onesided_codec` to get an encoder and a decoder that share a `NegotiationMemory` (the encoder observes the
agent's own last offers through it). Train a seller on `SupplierContext` and a buyer on `ConsumerContext` worlds and
deploy both in one `OneShotRLAgent`: each model is used where its context accepts the agent's position.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np
from attrs import define, field
from gymnasium import spaces
from negmas import ResponseType, SAOResponse
from negmas.helpers import distribute_integer_randomly

from scml.oneshot.common import QUANTITY, UNIT_PRICE
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.common import group_partners
from scml.oneshot.rl.observation import BaseObservationEncoder, earliest_negotiation_time, negotiation_rounds

if TYPE_CHECKING:
    from negmas import Outcome

    from scml.oneshot.awi import OneShotAWI
    from scml.oneshot.context import BaseContext

__all__ = [
    "NegotiationMemory",
    "OneSidedObservationEncoder",
    "OneSidedActionDecoder",
    "make_onesided_codec",
    "GENERAL_FEATURES",
    "PARTNER_FEATURES",
    "MARKET_FEATURES",
    "OTHERS_FEATURES",
    "FINANCIAL_FEATURES",
]

END, ACCEPT, COUNTER = 0, 1, 2
_HOLD_END, _HOLD_ACCEPT, _HOLD_PRICE = 0.2, 0.4, 0.6  # thresholds of OneSidedActionDecoder.hold_prior

GENERAL_FEATURES = (
    "need",
    "excess",
    "exogenous",
    "secured",
    "negotiation_time",
    "simulation_time",
    "production_cost",
    "disposal_cost",
    "shortfall_penalty",
    "break_even_price",
    "market_share",
    "active_partners",
    "running_negotiations",
    "past_agreement_rate",
    "past_secured_vs_exogenous",
    "past_agreement_time",
)
"""Names of the general features (in order) without optional blocks."""

MARKET_FEATURES = ("market_balance", "price_trend")
"""General features added with ``market=True`` (in order)."""

OTHERS_FEATURES = (
    "others_running",
    "others_agreed_quantity",
    "others_offer_quantity",
    "others_offer_price",
    "others_best_offer",
    "others_my_offer_quantity",
)
"""Per-partner features added with ``others=True``: what happens today in the agent's negotiations with its OTHER partners."""

FINANCIAL_FEATURES = ("balance_trend", "breach_rate", "bankrupt")
"""Per-partner features added with ``financial=True``: the partner's latest published financial report."""

_STATS = (
    "history_weight",
    "agreement_rate",
    "agreed_quantity",
    "agreed_price",
    "first_offer_quantity",
    "first_offer_price",
    "agreement_time",
    "accepted_my_offer",
)


def _partner_feature_names(n_history: int, others: bool = False, financial: bool = False) -> tuple[str, ...]:
    current = ("present", "running", "agreed_today", "agreed_quantity_today", "has_offer", "offer_quantity", "offer_price")
    history = tuple(f"previous_offer_{i}_{x}" for i in range(1, n_history + 1) for x in ("quantity", "price"))
    mine = ("has_my_offer", "my_offer_quantity", "my_offer_price")
    optional = (OTHERS_FEATURES if others else ()) + (FINANCIAL_FEATURES if financial else ())
    return current + history + mine + tuple(f"past_{s}" for s in _STATS) + optional


PARTNER_FEATURES = _partner_feature_names(3)
"""Names of the features of one partner slot (in order) with the default history length (3)."""


class NegotiationMemory:
    """
    What the codec of ONE agent remembers between calls: offers within today's negotiations and running averages
    over past days, per partner.

    Remarks:
        - A new world (another AWI) or a day going back clears it, so a deployed agent needs no explicit reset.
        - The decoder records the agent's own offers here and the encoder reads them.
        - How each negotiation ended comes from the agent's callbacks (`on_negotiation_end` of the encoder, called by
          `OneShotRLAgent` and the training environments), so agreements reached after the agent's last call of a day
          are counted. The time of such an agreement is the last negotiation time the agent saw that day.
    """

    def __init__(self, n_history: int = 3, decay: float = 0.8):
        self.n_history = n_history
        self.decay = decay
        self.clear()

    def clear(self) -> None:
        self._awi_id: int | None = None
        self.day = -1
        self.offers: dict[str, deque] = {}  # partner -> its previous offers today, (quantity, price position)
        self.current: dict[str, tuple[float, float] | None] = {}  # partner -> its current offer (as last seen)
        self.mine: dict[str, tuple[int, float]] = {}  # partner -> my last offer today, (quantity, price position)
        self.today: dict[str, dict[str, Any]] = {}  # partner -> today's record
        self.stats: dict[str, np.ndarray] = {}  # partner -> running sums over past days (_STATS), discounted
        self.weights: dict[str, np.ndarray] = {}  # partner -> the discounted number of days of each sum
        self.common = np.zeros(3, dtype=np.float64)  # agreement rate, tanh(secured / exogenous), agreement time
        self.common_weight = 0.0
        self.day_exogenous = 0.0
        self.partners: list[str] = []
        self.selling = True
        self.n_lines = 1

    def sync(self, awi: OneShotAWI) -> None:
        """Starts a new world or a new day when needed (call before reading)."""
        day = int(awi.current_step)
        if self._awi_id != id(awi) or day < self.day:
            self.clear()
            self._awi_id = id(awi)
            self.day = day
            return
        if day > self.day:
            self._close_day()
            self.day = day

    def observe_end(self, partner: str, agreement: Any) -> None:
        """Records how today's negotiation with `partner` ended (the agreement ``(quantity, time, unit_price)`` or None)."""
        rec = self.today.setdefault(partner, {})
        if agreement is not None:
            rec["agreement"] = (int(agreement[QUANTITY]), float(agreement[UNIT_PRICE]))
            rec.setdefault("agreed_t", rec.get("last_t", 1.0))

    def _close_day(self) -> None:
        d = self.decay
        rates, times, secured = [], [], 0
        for partner in dict.fromkeys([*self.partners, *self.today]):
            rec = self.today.setdefault(partner, {})
            q, unit = rec.get("agreement", (0, 0.0))
            agreed = q > 0
            secured += q
            if agreed:
                lo, hi = rec.get("price_range", (0.0, 0.0))
                mine = self.mine.get(partner)
                rec["agreed_q"] = q / max(1, self.n_lines)
                rec["agreed_p"] = (unit - lo) / (hi - lo) if hi > lo else 0.5
                rec["agreed_t"] = rec.get("agreed_t", rec.get("last_t", 1.0))
                rec["mine_accepted"] = float(mine is not None and mine[0] == q)
            s = self.stats.setdefault(partner, np.zeros(len(_STATS), dtype=np.float64))
            w = self.weights.setdefault(partner, np.zeros(len(_STATS), dtype=np.float64))
            # (index in _STATS, value): each statistic averages the days it was observed on
            values = [(0, 1.0), (1, float(agreed))]
            if "first_q" in rec:
                values += [(4, rec["first_q"]), (5, rec["first_p"])]
            if agreed:
                values += [
                    (2, rec["agreed_q"]),
                    (3, rec.get("agreed_p", 0.5)),
                    (6, rec.get("agreed_t", 1.0)),
                    (7, rec.get("mine_accepted", 0.0)),
                ]
                times.append(rec.get("agreed_t", 1.0))
            for i, v in values:
                s[i] = d * s[i] + (1 - d) * v
                w[i] = d * w[i] + (1 - d)
            rates.append(float(agreed))
        if rates:
            ratio = float(np.tanh(secured / self.day_exogenous)) if self.day_exogenous > 0 else 0.5
            today = np.asarray([np.mean(rates), ratio, np.mean(times) if times else 1.0], dtype=np.float64)
            self.common = d * self.common + (1 - d) * today
            self.common_weight = d * self.common_weight + (1 - d)
        self.offers, self.current, self.mine, self.today = {}, {}, {}, {}
        self.day_exogenous = 0.0

    def record_mine(self, partner: str, quantity: int, price_position: float) -> None:
        self.mine[partner] = (int(quantity), float(price_position))

    def observe_offer(self, partner: str, offer: tuple[float, float] | None) -> None:
        """Records the partner's current offer (quantity scaled to [0, 1], price position) if it is new."""
        if offer is None:
            return
        rec = self.today.setdefault(partner, {})
        if "first_q" not in rec:
            rec["first_q"], rec["first_p"] = offer
        if self.current.get(partner) != offer:
            if self.current.get(partner) is not None:
                self.offers.setdefault(partner, deque(maxlen=self.n_history)).appendleft(self.current[partner])
            self.current[partner] = offer

    def observe_negotiation(self, partner: str, time: float, price_range: tuple[float, float], agreed: bool) -> None:
        """Records the negotiation time seen with the partner (and when an agreement was first seen) and its price range."""
        rec = self.today.setdefault(partner, {})
        rec["price_range"] = price_range
        if agreed:
            rec.setdefault("agreed_t", float(time))
        else:
            rec["last_t"] = float(time)


def _price_position(price: float, issues: Any) -> float:
    lo, hi = float(issues[UNIT_PRICE].min_value), float(issues[UNIT_PRICE].max_value)
    return (float(price) - lo) / (hi - lo) if hi > lo else 0.5


def _active_partners(awi: OneShotAWI) -> tuple[bool, list[str]]:
    """(is the agent a seller, its partners on its active side). Raises `ValueError` for agents with two sides."""
    if awi.is_first_level and not awi.is_last_level:
        return True, list(awi.my_consumers)
    if awi.is_last_level and not awi.is_first_level:
        return False, list(awi.my_suppliers)
    raise ValueError(f"The one-sided codec needs a first-level seller or a last-level buyer: {awi.agent.id} is on level {awi.level}")


class _Row:
    """The values of one observation in order. Those squashed by ``tanh`` are computed together when the row is complete."""

    __slots__ = ("values", "at", "args", "half")

    def __init__(self):
        self.values: list[float] = []
        self.at: list[int] = []
        self.args: list[float] = []
        self.half: list[bool] = []

    def tanh(self, x: float) -> None:
        """Adds ``tanh(x)``."""
        self.at.append(len(self.values))
        self.args.append(x)
        self.half.append(False)
        self.values.append(0.0)

    def half_tanh(self, x: float) -> None:
        """Adds ``0.5 + 0.5 tanh(x)``."""
        self.at.append(len(self.values))
        self.args.append(x)
        self.half.append(True)
        self.values.append(0.0)

    def array(self) -> np.ndarray:
        values = self.values
        if self.args:
            for i, half, t in zip(self.at, self.half, np.tanh(np.asarray(self.args, dtype=np.float64)).tolist(), strict=True):
                values[i] = 0.5 + 0.5 * t if half else t
        return np.asarray(values, dtype=np.float32)


def _range(x: Any) -> tuple[float, float]:
    if isinstance(x, tuple | list):
        return float(min(x)), float(max(x))
    return float(x), float(x)


def _time_scale(t: float, rounds: int) -> float:
    """Relative negotiation time spread over the early rounds (where most agreements happen): ``log(1 + t n) / log(1 + n)``
    for a negotiation of ``n`` rounds (the square root when ``n`` is unknown)."""
    t = min(1.0, max(0.0, float(t)))
    return float(np.log1p(t * rounds) / np.log1p(rounds)) if rounds > 0 else float(np.sqrt(t))


def _noisy_range(context: Any, name: str, default: tuple[float, float]) -> tuple[float, float]:
    """The context's range of a cost widened by twice its per-agent deviation (``<name>_dev``) on each side."""
    lo, hi = _range(getattr(context, name, default))
    dev = 2 * max(_range(getattr(context, f"{name}_dev", 0.0)))
    return max(0.0, lo - dev), hi + dev


def _scaled(x: float, rng: tuple[float, float]) -> float:
    lo, hi = rng
    return (x - lo) / (hi - lo) if hi > lo else 0.5


def _slots_of(context: BaseContext) -> int:
    p = context.extract_context_params(False)
    return int(max(p.nsuppliers, p.nconsumers))


def _max_quantity(context: BaseContext) -> int:
    from scml.oneshot.rl.single_price import context_quantity_multiplier, max_issue_quantity

    return int(max_issue_quantity(context.extract_context_params(False).nlines, context_quantity_multiplier(context)))


def _n_prices(context: BaseContext) -> int:
    from scml.oneshot.rl.single_price import context_price_band, is_single_price_context, price_band_n_prices

    band = context_price_band(context)
    if band:
        return price_band_n_prices(band)
    return 1 if is_single_price_context(context) else 3


class _Others:
    """`OTHERS_FEATURES`: today's negotiations with the agent's partners outside a slot."""

    def __init__(self, partners: list[str], states, agreements, offers: dict[str, tuple[int, float]], mine, selling: bool, n_lines: int):
        self.index = {p: i for i, p in enumerate(partners)}
        self.selling, self.n_lines = selling, n_lines
        self.running = [p in states for p in partners]
        self.agreed = [agreements.get(p, 0) for p in partners]
        quantities = [offers.get(p, (0, 0.0)) for p in partners]
        self.offered = [q for q, _ in quantities]
        self.value = [float(q) * x for q, x in quantities]  # quantity x price position
        none = float("-inf") if selling else float("inf")
        self.position = [offers[p][1] if p in offers else none for p in partners]
        self.mine = [mine[p][0] if p in states and p in mine else 0 for p in partners]
        self.totals = [sum(x) for x in (self.running, self.agreed, self.offered, self.mine)]  # integers: exact

    def add(self, row: _Row, group: list[str]) -> None:
        """Adds the features of the slot holding the partners `group`."""
        n_rest = len(self.index) - len(group)
        if not group or n_rest <= 0:
            row.values += [0.0] * len(OTHERS_FEATURES)
            return
        running, agreed, offered, mine = self.totals
        inside = [self.index[p] for p in group]
        for i in inside:
            running -= self.running[i]
            agreed -= self.agreed[i]
            offered -= self.offered[i]
            mine -= self.mine[i]
        if len(inside) == 1:
            i = inside[0]
            value, position = self.value[:i] + self.value[i + 1 :], self.position[:i] + self.position[i + 1 :]
        else:
            rest = [i for i in range(len(self.index)) if i not in inside]
            value, position = [self.value[i] for i in rest], [self.position[i] for i in rest]
        best = max(position) if self.selling else min(position)
        n_lines = self.n_lines
        row.values.append(running / n_rest)
        row.tanh(1.5 * agreed / n_lines)
        row.tanh(1.5 * offered / n_lines)
        row.values.append(sum(value) / offered if offered > 0 else 0.0)
        row.values.append(0.0 if best in (float("inf"), float("-inf")) else best if self.selling else 1.0 - best)
        row.tanh(1.5 * mine / n_lines)


@define
class OneSidedObservationEncoder(BaseObservationEncoder):
    """
    Observations of a first-level seller or a last-level buyer: a general block and one block per partner slot.

    Args:
        context: The context of the worlds (sets the number of partner slots, the largest quantity and the ranges
                 of costs and penalties used to scale them).
        n_history: The number of the partner's previous offers in today's negotiation kept per partner.
        decay: The weight of the past in the running averages over days (``0.8``: about the last five days).
        memory: Shared with the action decoder (see `make_onesided_codec`).
        market: Add `MARKET_FEATURES` to the general block: the balance of today's exogenous supply and demand of the
                whole market and the trend of the trading price of the agent's product.
        others: Add `OTHERS_FEATURES` to every partner slot: today's negotiations with the agent's other partners
                (those not in the slot), so each slot sees the alternatives to its partner.
        financial: Add `FINANCIAL_FEATURES` to every partner slot: the partner's latest published financial report.
        extra_checks: Check every observation against the space.

    Remarks:
        - The observation is a ``Box`` in ``[0, 1]``: `GENERAL_FEATURES` then, per slot, ``partner_features``.
        - Slots follow the order of the agent's partners. A world with more partners than slots groups them with a
          `scml.oneshot.rl.common.GroupingWarning` (offers summed, statistics of the group's first partner).
        - General features (quantities are divided by the number of production lines ``L``):

          - ``need``, ``excess``: the remaining need (sales or supplies) and the over-secured quantity, over ``L``;
          - ``exogenous``: today's exogenous quantity over ``L``; ``secured``: ``tanh(1.5 secured / L)``;
          - ``negotiation_time``: ``log(1 + t n) / log(1 + n)`` for relative time ``t`` of negotiations of ``n``
            rounds (spreads the early rounds, where most agreements happen); ``simulation_time``: the relative day;
          - ``production_cost`` (without its growth with the level), ``disposal_cost``, ``shortfall_penalty``: scaled
            over the context's ranges (widened by twice their per-agent deviation);
          - ``break_even_price``: ``0.5 + 0.5 tanh(2 (b - m) / m)`` for the break-even unit price ``b`` and the middle
            ``m`` of the negotiated price range;
          - ``market_share``: the agent and its competitors over them and the partners; ``active_partners``: partners
            over slots; ``running_negotiations``: the share of partners still negotiating;
          - ``past_*``: running averages over past days of the agreement rate, ``tanh(secured / exogenous)`` and the
            agreement time.

        - Per-partner features: whether the slot has a partner, is negotiating, agreed today (and the quantity over
          ``L``); the partner's current and ``n_history`` previous offers today (quantity over the largest quantity,
          price position in the price range); the agent's own last offer; running averages over past days
          (``past_history_weight`` is the weight of the days seen so far).
        - Optional general features (``market``): ``market_balance`` is ``0.5 + 0.5 tanh(2 (S - D) / (S + D))`` for
          today's exogenous supply ``S`` (raw material) and demand ``D`` (final product) of the market (``0.5`` when not
          published; above ``0.5`` sellers compete for buyers); ``price_trend`` is ``0.5 + 0.5 tanh(4 (t - c) / c)`` for
          the trading price ``t`` and the catalog price ``c`` of the product the agent negotiates.
        - Optional per-partner features (``others``), over the agent's partners outside the slot: the share still
          negotiating; ``tanh(1.5 q / L)`` of the quantity they agreed today, they offer now and the agent offers them;
          the quantity-weighted mean price position of their offers and the best of them for the agent (the highest
          price position when selling, one minus the lowest when buying; ``0`` without offers).
        - Optional per-partner features (``financial``), from the partner's latest financial report (published every
          few days; neutral values ``0.5, 0, 0`` before the first): ``0.5 + 0.5 tanh(5 (cash / first_cash - 1))``, its
          breach rate and whether it is bankrupt.
        - Nothing is clipped in practice: values that can exceed their range are squashed smoothly.
        - With every option off (the default) the observation is the original one (policies trained on it keep
          working).
    """

    n_history: int = 3
    decay: float = 0.8
    memory: NegotiationMemory | None = None
    market: bool = False
    others: bool = False
    financial: bool = False
    extra_checks: bool = False
    max_quantity: int = field(init=False, default=10)
    partner_features: tuple[str, ...] = field(init=False, default=PARTNER_FEATURES)

    def __attrs_post_init__(self):
        object.__setattr__(self, "n_partners", _slots_of(self.context))
        object.__setattr__(self, "max_quantity", _max_quantity(self.context))
        object.__setattr__(self, "partner_features", _partner_feature_names(self.n_history, self.others, self.financial))
        if self.memory is None:
            object.__setattr__(self, "memory", NegotiationMemory(self.n_history, self.decay))
        object.__setattr__(self, "continuous", True)

    @property
    def general_features(self) -> tuple[str, ...]:
        """Names of the general features (in order)."""
        return GENERAL_FEATURES + (MARKET_FEATURES if self.market else ())

    @property
    def n_general(self) -> int:
        return len(self.general_features)

    @property
    def n_features(self) -> int:
        return self.n_general + self.n_partners * len(self.partner_features)

    def make_space(self) -> spaces.Box:
        return spaces.Box(0.0, 1.0, shape=(self.n_features,), dtype=np.float32)

    def reset(self) -> None:
        assert self.memory is not None
        self.memory.clear()

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        self.reset()
        return self.encode(awi)

    def groups(self, awi: OneShotAWI) -> list[list[str]]:
        """The partners of every slot."""
        return group_partners(_active_partners(awi)[1], self.n_partners, 1)

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        v = np.minimum(np.maximum(self.encode_raw(awi), 0.0), 1.0)
        if self.extra_checks:
            assert self.make_space().contains(v), v
        return v

    def encode_raw(self, awi: OneShotAWI) -> np.ndarray:
        """The observation before it is clipped to ``[0, 1]`` (to measure clipping; updates the memory as `encode`)."""
        memory = self.memory
        assert memory is not None
        memory.sync(awi)
        selling, partners = _active_partners(awi)
        n_lines = max(1, int(awi.n_lines))
        states, nmis = awi.current_states, awi.current_nmis
        agreements = awi.sales if selling else awi.supplies
        # counted in rounds: the same with one offer per mechanism step (half rounds) as in tournament worlds
        rounds = max((negotiation_rounds(n) for n in nmis.values()), default=0)
        neg_time = _time_scale(earliest_negotiation_time(awi, default=1.0, states=states, nmis=nmis), rounds)
        # update today's memory
        memory.partners, memory.selling, memory.n_lines = partners, selling, n_lines
        issues, prange, qmax = None, (0.0, 0.0), 1
        offers: dict[str, tuple[int, float]] = {}  # partner -> its current offer (quantity, price position)
        for partner in partners:
            nmi = nmis.get(partner)
            if nmi is not None:
                if nmi.outcome_space.issues is not issues:  # the negotiations of a day usually share their issues
                    issues = nmi.outcome_space.issues
                    prange = (float(issues[UNIT_PRICE].min_value), float(issues[UNIT_PRICE].max_value))
                    qmax = max(1, issues[QUANTITY].max_value)
                memory.observe_negotiation(partner, neg_time, prange, agreements.get(partner, 0) > 0)
                state = states.get(partner)
                if state is not None and state.current_offer is not None:
                    o = state.current_offer
                    lo, hi = prange
                    position = (float(o[UNIT_PRICE]) - lo) / (hi - lo) if hi > lo else 0.5
                    offers[partner] = (o[QUANTITY], position)
                    memory.observe_offer(partner, (o[QUANTITY] / qmax, position))
            elif agreements.get(partner, 0) > 0:
                memory.observe_negotiation(partner, neg_time, memory.today.get(partner, {}).get("price_range", (0.0, 0.0)), True)
        secured = awi.total_sales if selling else awi.total_supplies
        exogenous = awi.current_exogenous_input_quantity if selling else awi.current_exogenous_output_quantity
        memory.day_exogenous = float(exogenous)
        need = awi.needed_sales if selling else awi.needed_supplies
        row = _Row()
        self._general(row, awi, selling, partners, need, exogenous, secured, neg_time, n_lines, states)
        if self.market:
            self._market(row, awi, selling)
        others = _Others(partners, states, agreements, offers, memory.mine, selling, n_lines) if self.others else None
        for group in self.groups(awi):
            self._partner(row, group, states, agreements, n_lines)
            if others is not None:
                others.add(row, group)
            if self.financial:
                self._financial(row, awi, group)
        return row.array()

    def _market(self, row: _Row, awi: OneShotAWI, selling: bool) -> None:
        summary = awi.exogenous_contract_summary
        supply, demand = (float(summary[0][0]), float(summary[-1][0])) if summary else (0.0, 0.0)
        if supply + demand > 0:
            row.half_tanh(2 * (supply - demand) / (supply + demand))
        else:
            row.values.append(0.5)
        product = awi.my_output_product if selling else awi.my_input_product
        t, c = float(awi.trading_prices[product]), float(awi.catalog_prices[product])
        if c > 0:
            row.half_tanh(4 * (t - c) / c)
        else:
            row.values.append(0.5)

    def _financial(self, row: _Row, awi: OneShotAWI, group: list[str]) -> None:
        if not group:
            row.values += [0.0] * len(FINANCIAL_FEATURES)
            return
        reports = awi.reports_of_agent(group[0])
        if not reports:
            row.values += [0.5, 0.0, 0.0]
            return
        first, last = reports[min(reports)], reports[max(reports)]
        if first.cash > 0:
            row.half_tanh(5 * (last.cash / first.cash - 1))
        else:
            row.values.append(0.0 if last.cash <= 0 else 0.5)
        row.values += [float(last.breach_prob), float(last.is_bankrupt)]

    def _general(self, row: _Row, awi, selling, partners, need, exogenous, secured, neg_time, n_lines, states) -> None:
        c = self.context
        memory = self.memory
        assert memory is not None
        w = memory.common_weight
        n_competitors = int(awi.n_competitors)
        row.values += [max(0.0, need) / n_lines, max(0.0, -need) / n_lines, exogenous / n_lines]
        row.tanh(1.5 * secured / n_lines)  # over-securing happens: squashed, not clipped
        row.values += [
            neg_time,
            awi.relative_time,
            _scaled(self._base_cost(awi), _range(getattr(c, "production_costs", (1.0, 10.0)))),
            _scaled(awi.current_disposal_cost, _noisy_range(c, "disposal_cost", (0.0, 1.0))),
            _scaled(awi.current_shortfall_penalty, _noisy_range(c, "shortfall_penalty", (0.0, 2.0))),
        ]
        self._break_even(row, awi, selling)
        row.values += [
            (n_competitors + 1) / (n_competitors + 1 + len(partners)) if partners else 1.0,
            len(partners) / self.n_partners,
            len(states) / len(partners) if partners else 0.0,
        ]
        row.values += [x / w for x in memory.common.tolist()] if w > 0 else [0.5, 0.5, 1.0]

    def _base_cost(self, awi: OneShotAWI) -> float:
        """The production cost without its growth with the level (``cost_increases_with_level``), as the context gives it."""
        cost = float(awi.profile.cost)
        if getattr(self.context, "cost_increases_with_level", True):
            cost /= awi.level + 1
        return cost

    def _break_even(self, row: _Row, awi: OneShotAWI, selling: bool) -> None:
        """The break-even unit price relative to the middle of the negotiated price range: input price plus cost when
        selling, output price minus cost when buying (today's exogenous unit price when there is one, else the trading
        price). ``0.5`` is break-even at the middle price; the relative gap is squashed smoothly (never clipped)."""
        cost = float(awi.profile.cost)
        if selling:
            q, total = awi.current_exogenous_input_quantity, awi.current_exogenous_input_price
            price = (total / q if q > 0 else float(awi.trading_prices[awi.my_input_product])) + cost
            issues = awi.current_output_issues
        else:
            q, total = awi.current_exogenous_output_quantity, awi.current_exogenous_output_price
            price = (total / q if q > 0 else float(awi.trading_prices[awi.my_output_product])) - cost
            issues = awi.current_input_issues
        mid = (float(issues[UNIT_PRICE].min_value) + float(issues[UNIT_PRICE].max_value)) / 2
        if mid > 0:
            row.half_tanh(2 * (price - mid) / mid)
        else:
            row.values.append(0.5)

    def _partner(self, row: _Row, group: list[str], states, agreements, n_lines) -> None:
        memory = self.memory
        assert memory is not None
        n_history = self.n_history
        if not group:  # the optional features (`others`, `financial`) are separate blocks
            row.values += [0.0] * (10 + 2 * n_history + len(_STATS))
            return
        first = group[0]
        agreed_q = sum(agreements.get(p, 0) for p in group) if len(group) > 1 else agreements.get(first, 0)
        offers = [o for p in group if p in states and (o := memory.current.get(p)) is not None]
        values = row.values
        values += [1.0, float(any(p in states for p in group)), float(agreed_q > 0), agreed_q / n_lines]
        if len(offers) == 1:
            values += [1.0, *offers[0]]
        elif offers:
            values += [1.0, sum(o[0] for o in offers), float(np.mean([o[1] for o in offers]))]
        else:
            values += [0.0, 0.0, 0.0]
        history = memory.offers.get(first, ())
        n = 0
        for offer in history:
            if n == n_history:
                break
            values += offer
            n += 1
        values += [0.0] * (2 * (n_history - n))
        mine = memory.mine.get(first)
        values += [1.0, mine[0] / self.max_quantity, mine[1]] if mine is not None else [0.0, 0.0, 0.0]
        sums, weights = memory.stats.get(first), memory.weights.get(first)
        if sums is None or weights is None:
            values += [0.0] * len(_STATS)
        else:  # averages over the days each statistic was observed on; the first entry is the weight of past days
            w = weights.tolist()
            stats = [x / y if y > 0 else 0.0 for x, y in zip(sums.tolist(), w, strict=True)]
            stats[0] = w[0]
            values += stats

    def on_negotiation_end(self, awi: OneShotAWI, partner: str, agreement: Outcome | None) -> None:
        """Records how a negotiation ended (called from the agent's callbacks; see `NegotiationMemory`)."""
        memory = self.memory
        assert memory is not None
        memory.sync(awi)
        selling, _ = _active_partners(awi)
        issues = awi.current_output_issues if selling else awi.current_input_issues
        rec = memory.today.setdefault(partner, {})
        rec.setdefault("price_range", (float(issues[UNIT_PRICE].min_value), float(issues[UNIT_PRICE].max_value)))
        memory.observe_end(partner, agreement)

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        """The partners' current offers (keyed by partner, partners of a slot joined with '+')."""
        offers = awi.current_offers
        return {"+".join(g): (offers.get(g[0]) if len(g) == 1 else None) for g in self.groups(awi) if g}


@define(frozen=True)
class OneSidedActionDecoder(ActionDecoder):
    """
    Responses of a first-level seller or a last-level buyer: per partner slot, a response, a quantity and a price.

    Args:
        context: The context of the worlds (sets the number of slots, quantities and prices).
        continuous: A ``Box`` action (three values in ``[0, 1]`` per slot) instead of a ``MultiDiscrete`` one.
        memory: Shared with the observation encoder (see `make_onesided_codec`): the decoder records the offers sent.
        hold_prior: (``Box`` actions only) Maps the action so that its middle (``0.5``, where a new SAC or PPO policy
                    starts) counters at the agent's best price: the response is end below ``0.2``, accept below ``0.4``
                    and counter above; the price is the agent's best (highest when selling, lowest when buying) up to
                    ``0.6`` and concedes one price per equal interval of ``[0.6, 1]`` above it. Giving way (accepting
                    or a worse price) then needs a deliberate action.

    Remarks:
        - Per slot: the response (``0`` end, ``1`` accept the partner's current offer, ``2`` counter-offer; accepting
          without an offer counters), the quantity of the counter-offer and its price index (``0`` the lowest price of
          the negotiation's range, ``n_prices - 1`` the highest).
        - Quantity index ``i`` is quantity ``i + 1`` (every quantity of the issue, so any agent's offer is reproduced
          exactly). With ``relative_quantities`` quantity index ``i`` of ``K`` offers ``(i + 1) / K`` of twice the
          agent's fair share of its remaining need (the need divided by the partners still negotiating; at most the
          largest quantity of the negotiations, so no index is clipped), at least 1: the middle is the fair share.
        - With a ``Box`` action each value is split into equal intervals.
        - Empty slots are ignored. A counter-offer for a slot holding several partners is split randomly over them.
    """

    memory: NegotiationMemory | None = None
    relative_quantities: bool = False
    hold_prior: bool = False
    n_partners: int = field(init=False, default=8)
    max_quantity: int = field(init=False, default=10)
    n_prices: int = field(init=False, default=1)

    def __attrs_post_init__(self):
        object.__setattr__(self, "n_partners", _slots_of(self.context))
        object.__setattr__(self, "max_quantity", _max_quantity(self.context))
        object.__setattr__(self, "n_prices", _n_prices(self.context))
        if self.hold_prior and not self.continuous:
            raise ValueError("hold_prior needs continuous (Box) actions")

    def make_space(self) -> spaces.MultiDiscrete | spaces.Box:
        if self.continuous:
            return spaces.Box(0.0, 1.0, shape=(3 * self.n_partners,), dtype=np.float32)
        return spaces.MultiDiscrete(np.asarray([3, self.max_quantity, self.n_prices] * self.n_partners))

    def _indices(self, action: np.ndarray, selling: bool = True) -> np.ndarray:
        a = np.asarray(action, dtype=np.float64).reshape(self.n_partners, 3)
        if not self.continuous:
            return a.astype(np.int64)
        a = np.clip(a, 0.0, 1.0)
        sizes = np.asarray([3, self.max_quantity, self.n_prices])
        result = np.minimum((a * sizes).astype(np.int64), sizes - 1)
        if self.hold_prior:
            result[:, 0] = np.where(a[:, 0] < _HOLD_END, END, np.where(a[:, 0] < _HOLD_ACCEPT, ACCEPT, COUNTER))
            conceded = np.minimum(
                (np.maximum(0.0, a[:, 2] - _HOLD_PRICE) / (1 - _HOLD_PRICE) * self.n_prices).astype(np.int64), self.n_prices - 1
            )
            result[:, 2] = self.n_prices - 1 - conceded if selling else conceded
        return result

    def decode(self, awi: OneShotAWI, action: np.ndarray) -> dict[str, SAOResponse]:
        selling, partners = _active_partners(awi)
        groups = group_partners(partners, self.n_partners, 1)
        nmis = awi.current_nmis
        responses: dict[str, SAOResponse] = {}
        top = self._top(awi, nmis) if self.relative_quantities else 0.0  # the same for every slot
        for group, (r, qi, pi) in zip(groups, self._indices(action, selling).tolist(), strict=True):
            live = [p for p in group if p in nmis]
            if not live:
                continue
            if r == END:
                responses |= {p: SAOResponse(ResponseType.END_NEGOTIATION, None) for p in live}
                continue
            q = self._quantity(qi, top) * (len(live) if self.relative_quantities else 1)
            split = [q] if len(live) == 1 else distribute_integer_randomly(q, len(live))
            for p, qp in zip(live, split, strict=True):
                nmi = nmis[p]
                offer = nmi.state.current_offer  # type: ignore[attr-defined]
                if r == ACCEPT and offer is not None:
                    responses[p] = SAOResponse(ResponseType.ACCEPT_OFFER, offer)
                    continue
                if qp <= 0:
                    responses[p] = SAOResponse(ResponseType.END_NEGOTIATION, None)
                    continue
                issues = nmi.outcome_space.issues  # type: ignore[attr-defined]
                lo, hi = int(issues[QUANTITY].min_value), int(issues[QUANTITY].max_value)
                qp = max(lo, min(hi, qp))
                plo, phi = int(issues[UNIT_PRICE].min_value), int(issues[UNIT_PRICE].max_value)
                price = plo if self.n_prices <= 1 or phi <= plo else plo + round(pi * (phi - plo) / (self.n_prices - 1))
                responses[p] = SAOResponse(ResponseType.REJECT_OFFER, (qp, awi.current_step, price))
                if self.memory is not None:
                    self.memory.record_mine(p, qp, _price_position(price, issues))
        return responses

    def _share(self, awi: OneShotAWI, nmis: dict) -> float:
        selling, _ = _active_partners(awi)
        need = awi.needed_sales if selling else awi.needed_supplies
        return max(0.0, float(need)) / max(1, len(nmis))

    def _top(self, awi: OneShotAWI, nmis: dict) -> float:
        """The quantity of the largest index: twice the fair share, at most the largest quantity of the negotiations."""
        qmax = max((int(n.outcome_space.issues[QUANTITY].max_value) for n in nmis.values()), default=self.max_quantity)
        return min(2 * self._share(awi, nmis), float(qmax))

    def _quantity(self, index: int, top: float) -> int:
        if not self.relative_quantities:
            return index + 1
        return max(1, int(round((index + 1) / self.max_quantity * top)))

    def _index(self, awi: OneShotAWI, quantity: int, nmis: dict) -> int:
        if not self.relative_quantities:
            return min(self.max_quantity, max(1, int(quantity))) - 1
        top = self._top(awi, nmis)
        i = round(quantity * self.max_quantity / top) - 1 if top > 0 else 0
        return int(min(self.max_quantity - 1, max(0, i)))

    def encode(self, awi: OneShotAWI, responses: dict[str, SAOResponse]) -> np.ndarray:
        """The action giving `responses` (for slots of one partner; used to replay other agents' moves)."""
        _, partners = _active_partners(awi)
        nmis = awi.current_nmis
        rows = []
        for group in group_partners(partners, self.n_partners, 1):
            resp = responses.get(group[0]) if group else None
            if resp is None or resp.response == ResponseType.END_NEGOTIATION:
                rows.append((END, 0, 0))
                continue
            if resp.response == ResponseType.ACCEPT_OFFER:
                rows.append((ACCEPT, 0, 0))
                continue
            issues = nmis[group[0]].outcome_space.issues  # type: ignore[attr-defined]
            q, price = resp.outcome[QUANTITY], resp.outcome[UNIT_PRICE]  # type: ignore[index]
            pi = round(_price_position(price, issues) * (self.n_prices - 1)) if self.n_prices > 1 else 0
            rows.append((COUNTER, self._index(awi, int(q), nmis), pi))
        a = np.asarray(rows, dtype=np.int64)
        if self.continuous and self.hold_prior:
            selling, _ = _active_partners(awi)
            conceded = (self.n_prices - 1 - a[:, 2]) if selling else a[:, 2]
            out = np.empty(a.shape, dtype=np.float64)
            out[:, 0] = np.choose(a[:, 0], [_HOLD_END / 2, (_HOLD_END + _HOLD_ACCEPT) / 2, (_HOLD_ACCEPT + 1) / 2])
            out[:, 1] = (a[:, 1] + 0.5) / self.max_quantity
            out[:, 2] = np.where(conceded == 0, _HOLD_PRICE / 2, _HOLD_PRICE + (1 - _HOLD_PRICE) * (conceded + 0.5) / self.n_prices)
            return out.astype(np.float32).reshape(-1)
        if self.continuous:
            sizes = np.asarray([3, self.max_quantity, self.n_prices])
            return ((a + 0.5) / sizes).astype(np.float32).reshape(-1)
        return a.reshape(-1)


def make_onesided_codec(
    context: BaseContext, continuous_actions: bool = False, hold_prior: bool = False, **kwargs: Any
) -> tuple[OneSidedObservationEncoder, OneSidedActionDecoder]:
    """
    An observation encoder and an action decoder for first-level sellers or last-level buyers, sharing their memory.

    Args:
        context: The worlds' context, e.g. ``SupplierContext(year=2027)`` for sellers and ``ConsumerContext(year=2027)``
                 for buyers (with `scml.oneshot.rl.single_price.make_price_band_context` or
                 `make_single_price_context` for 2027 rules).
        continuous_actions: A ``Box`` action (e.g. for SAC).
        hold_prior: See `OneSidedActionDecoder` (``Box`` actions only).
        **kwargs: Passed to `OneSidedObservationEncoder` (``n_history``, ``decay``).
    """
    memory = NegotiationMemory(kwargs.get("n_history", 3), kwargs.get("decay", 0.8))
    return (
        OneSidedObservationEncoder(context=context, memory=memory, **kwargs),
        OneSidedActionDecoder(context=context, continuous=continuous_actions, memory=memory, hold_prior=hold_prior),
    )
