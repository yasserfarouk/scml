"""
Defines ways to encode and decode observations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from attr import define, field
from gymnasium import spaces
from negmas.helpers.strings import itertools
from negmas.outcomes import Outcome

from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.awi import OneShotAWI
from scml.oneshot.common import UNIT_PRICE
from scml.oneshot.context import BaseContext
from scml.oneshot.rl.helpers import (
    clip,
    discretize_and_clip,
    price_to_index,
    read_offers,
    recover_offers,
)
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES

__all__ = [
    "agreement_outcome",
    "negotiation_rounds",
    "negotiation_time",
    "earliest_negotiation_time",
    "notify_negotiation_end",
    "forward_negotiation_ends",
    "ObservationEncoder",
    "FlexibleObservationEncoder",
    "DefaultObservationEncoder",
]


def astuple(x: Iterable | int | float | str) -> tuple:
    if not isinstance(x, Iterable):
        return (x, x)
    return tuple(x)


@runtime_checkable
class ObservationEncoder(Protocol):
    """Manages the observations of an agent in an RL environment"""

    @property
    def context(self) -> BaseContext: ...

    def make_space(self) -> spaces.Space:
        """Creates the observation space"""
        ...

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        """Encodes an observation from the agent's awi"""
        ...

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        """Creates the initial observation (returned from gym's reset())"""
        ...

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        """Gets the offers from an encoded awi"""
        ...


@define
class BaseObservationEncoder(ABC):
    """Base class for all observation encoders that use a context"""

    context: BaseContext
    continuous: bool = False
    n_partners: int = field(init=False, default=16)
    n_suppliers: int = field(init=False, default=8)
    n_consumers: int = field(init=False, default=8)

    @abstractmethod
    def make_space(self) -> spaces.Space:
        """Creates the observation space"""
        ...

    @abstractmethod
    def encode(self, awi: OneShotAWI) -> np.ndarray:
        """Encodes an observation from the agent's awi"""
        ...

    @abstractmethod
    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        """Gets the offers from an encoded awi"""
        ...

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        """Creates the initial observation (returned from gym's reset())"""
        return self.encode(awi)

    def reset(self) -> None:
        """Clears any history kept between observations. Called at the start of every episode/world."""
        return None

    def on_negotiation_end(self, awi: OneShotAWI, partner: str, agreement: Outcome | None) -> None:
        """
        Called when one of the agent's negotiations ends, before the next observation is encoded.

        Args:
            awi: The agent's AWI.
            partner: The partner of the negotiation.
            agreement: The agreed outcome ``(quantity, time, unit_price)`` or ``None`` when it ended without one.

        Remarks:
            - Deployed agents (`OneShotRLAgent`) call it from their ``on_negotiation_success`` /
              ``on_negotiation_failure`` callbacks and the training environments (real and fast) the same way, so an
              encoder can keep whatever history it needs. The default ignores it.
        """
        return None


@define
class FlexibleObservationEncoder(BaseObservationEncoder):
    """
    An observation encoder that can be used with any SCML world.

    Args:
        capacity_multiplier: A factor to multiply by the number of lines to give the maximum quantity allowed in offers
        exogenous_multiplier: A factor to multiply maximum production capacity with when encoding exogenous quantities
        continuous: If given the observation space will be a Box otherwise it will be a MultiDiscrete
        n_prices: The number of prices to use for encoding the unit price (if not `continuous`)
        max_production_cost: The limit for production cost. Anything above that will be mapped to this max
        max_group_size: Maximum number of partners sharing one slot. The default (1) gives one partner per slot
                        and raises `ValueError` in a world with more partners on a side than slots. Larger
                        values group partners (their offers are summed, quantities split randomly: lossy).
        n_past_received_offers: Number of past received offers to add to the observation.
        reduce_space_size: If `False` (default) the space has one slot per partner for the LARGEST number of
                           suppliers/consumers the context allows (spare slots stay empty), so partners are
                           never grouped in the context's worlds. If `True` it uses the smallest number, which
                           groups partners (up to `max_group_size` per slot) in larger worlds.
        n_bins: N. bins to use for discretization (if not `continuous`)
        n_sigmas: The number of sigmas used for limiting the range of randomly distributed variables
        extra_checks: If given, extra checks are applied to make sure encoding and decoding make sense
        zero_needs_and_time: If `True`, a discrete observation has 0 for the needed sales, the needed supplies and the
                             relative negotiation time, as in all versions before 0.10.0. Use it to run discrete models
                             that were trained with those versions. No effect if `continuous`.
    Remarks:
        - An encoder pickled by a version before 0.10.0 keeps that version's observations.
    """

    capacity_multiplier: int = 1
    n_prices: int = 2
    max_group_size: int = 1
    reduce_space_size: bool = False
    n_past_received_offers: int = 1
    extra_checks: bool = False
    n_bins: int = 40
    n_sigmas: int = 2
    max_production_cost: int = 10
    exogenous_multiplier: int = 1
    zero_needs_and_time: bool = field(default=False, kw_only=True)
    max_quantity: int = field(init=False, default=10)
    _chosen_partner_indices: list[int] | None = field(init=False, default=None)
    _previous_offers: deque = field(init=False)
    _dims: list[int] | None = field(init=False, default=None)

    def __attrs_post_init__(self):
        p = self.context.extract_context_params(self.reduce_space_size)
        if p.nlines:
            object.__setattr__(self, "n_suppliers", p.nsuppliers)
            object.__setattr__(self, "n_consumers", p.nconsumers)
            from scml.oneshot.rl.single_price import context_quantity_multiplier, max_issue_quantity

            qmax = max_issue_quantity(p.nlines, context_quantity_multiplier(self.context))
            object.__setattr__(self, "max_quantity", qmax * self.capacity_multiplier)
            if not self.exogenous_multiplier:
                object.__setattr__(self, "exogenous_multiplier", p.nlines)
            object.__setattr__(self, "n_partners", p.nsuppliers + p.nconsumers)
        n = (2 * self.n_partners) * self.n_past_received_offers
        self._previous_offers = deque([0] * n, maxlen=n) if n else deque()

    def reset(self) -> None:
        """Clears the previously received offers (called by `OneShotEnv.reset` and when a `OneShotRLAgent` starts)."""
        n = len(self._previous_offers)
        self._previous_offers = deque([0] * n, maxlen=n) if n else deque()

    def get_dims(self) -> list[int]:
        """Get the sizes of all dimensions in the observation space. Used if not continuous."""
        return (
            list(itertools.chain([self.max_group_size * self.max_quantity + 1, self.n_prices] * self.n_partners))
            + list(
                itertools.chain(
                    [self.max_group_size * self.max_quantity + 1, self.n_prices] * self.n_partners * self.n_past_received_offers
                )
            )
            + [self.max_quantity + 1] * 2  # needed sales and supplies
            + [self.n_bins] * 2  # level, relative_simulation
            + [self.n_bins * 2]  # neg_relative
            + [self.n_bins] * 3  # production cost, penalties and other costs
            + [self.n_bins] * 2  # exogenous_contract quantity summary
        )

    def make_space(self) -> spaces.MultiDiscrete | spaces.Box:
        """Creates the action space"""
        dims = self.get_dims()
        if self._dims is None:
            self._dims = dims
        elif self.extra_checks:
            assert all(a == b for a, b in zip(dims, self._dims, strict=True)), f"Surprising dims while making space\n{self._dims=}\n{dims=}"
        if self.continuous:
            return spaces.Box(0.0, 1.0, shape=(len(dims),))
        return spaces.MultiDiscrete(np.asarray(dims))

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        """Creates the initial observation (returned from gym's reset())"""
        return self.encode(awi)

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        """Encodes the awi as an array"""

        offers = read_offers(
            awi,
            self.n_suppliers,
            self.n_consumers,
            self.max_group_size,
            self.continuous,
        )

        if not self.continuous:
            offers = self._price_indices(awi, offers)  # type: ignore[arg-type]
        current_offers = np.asarray(offers).flatten().tolist()

        if self.extra_checks:
            assert len(current_offers) == self.n_partners * 2, f"{len(current_offers)=} but {self.n_partners=}"
            assert len(self._previous_offers) == self.n_past_received_offers * self.n_partners * 2, (
                f"{self._previous_offers=} but {self.n_partners=}"
            )

        extra = self.extra_obs(awi)
        v = np.asarray(
            current_offers + list(self._previous_offers) + self._encode_extra(extra),
            dtype=np.float32 if self.continuous else np.int32,
        )
        if self.continuous:
            v = np.minimum(np.maximum(v, 0.0), 1.0)
        else:
            # saturate values the space cannot represent (e.g. std worlds with more prices or larger quantities)
            if self._dims is None:
                self._dims = self.get_dims()
            v = np.minimum(np.maximum(v, 0), np.asarray(self._dims, dtype=v.dtype) - 1)

        if self._previous_offers:
            for _ in current_offers:
                self._previous_offers.append(_)
        if self.extra_checks:
            space = self.make_space()
            assert self.continuous or isinstance(space, spaces.MultiDiscrete)
            assert not self.continuous or isinstance(space, spaces.Box)
            assert space is not None and space.shape is not None
            exp = space.shape[0]
            assert len(v) == exp, (
                f"{len(v)=}, {len(extra)=}, {len(offers)=}, {exp=}, {self.n_partners=}\n{awi.current_negotiation_details=}"
            )
            if self._dims is None:
                self._dims = self.get_dims()
            assert self.continuous or all(a <= b for a, b in zip(v, self._dims, strict=True)), f"Surprising dims\n{v=}\n{self._dims=}"
            assert not self.continuous or all(0 <= x <= 1 for x in v), f"Surprising dims (continuous)\n{v=}"
            if isinstance(space, spaces.MultiDiscrete):
                if not all(0 <= a < b for a, b in zip(v, space.nvec, strict=False)):
                    print(
                        f"{v=}\n{space.nvec=}\n{space.nvec - v =}\n{(awi.current_exogenous_input_quantity, awi.total_supplies, awi.total_sales, awi.current_exogenous_output_quantity)}"
                    )
                assert all(0 <= a < b for a, b in zip(v, space.nvec, strict=False)), (
                    f"{offers=}\n{extra=}\n{v=}\n{space.nvec=}\n{space.nvec - v =}\n{(awi.current_exogenous_input_quantity, awi.total_supplies, awi.total_sales, awi.current_exogenous_output_quantity)}"
                )  # type: ignore

        return v

    def _encode_extra(self, extra: list[tuple[float, int] | float]) -> list[float] | list[int]:
        """Converts the values of `extra_obs` to entries of the observation (bins if not `continuous`)."""
        if self.continuous:
            return [min(1, max(0, v[0] if isinstance(v, Iterable) else v)) for v in extra]
        # encoders pickled before the option existed do not have it: they keep the zeros their models were trained with
        zero = getattr(self, "zero_needs_and_time", True)
        return [
            (0 if zero else discretize_and_clip(clip(v[0]), v[1])) if isinstance(v, Iterable) else discretize_and_clip(clip(v), self.n_bins)
            for v in extra
        ]

    def _price_indices(self, awi: OneShotAWI, offers: list[tuple[int, int]]) -> list[tuple[float, float]]:
        """
        Maps the price offsets of the encoded offers to price indices in ``[0, n_prices - 1]``.

        Remarks:
            - The inverse of the action decoders' decoding (`index_to_price`): with as many indices as prices the
              offsets are unchanged; otherwise they are spread linearly over the indices instead of saturating at
              ``n_prices - 1`` (e.g. the std track's wide ranges, or a price band clipped at 1).
        """
        ranges = []
        for os_ in (awi.current_input_outcome_space, awi.current_output_outcome_space):
            issue = os_.issues[UNIT_PRICE] if os_ is not None else None
            ranges.append((int(issue.min_value), int(issue.max_value)) if issue is not None else (0, 0))
        result = []
        for i, (q, offset) in enumerate(offers):
            lo, hi = ranges[0] if i < self.n_suppliers else ranges[1]
            result.append((q, price_to_index(offset, self.n_prices, lo, hi)))
        return result

    def extra_obs(self, awi: OneShotAWI) -> list[tuple[float, int] | float]:
        """
        The observation values other than offers and previous offers.

        Returns:
            A list of tuples. Each is some observation variable as a
            real number between zero and one and a number of bins to
            use for discrediting this variable. If a single value, the
            number of bins will be self.n_bin

        """
        # adding extra components to the observation
        neg_relative_time = earliest_negotiation_time(awi)
        exogenous = awi.exogenous_contract_summary
        incost = awi.current_disposal_cost if awi.is_perishable else awi.current_storage_cost

        return [
            (awi.needed_sales / self.max_quantity, self.max_quantity + 1),
            (awi.needed_supplies / self.max_quantity, self.max_quantity + 1),
            awi.level / (awi.n_processes - 1),
            awi.relative_time,
            (neg_relative_time, 2 * self.n_bins),
            awi.profile.cost / self.max_production_cost,
            incost / (incost + awi.current_shortfall_penalty),
            (awi.trading_prices[awi.my_output_product] - awi.trading_prices[awi.my_input_product])
            / awi.trading_prices[awi.my_output_product],
            exogenous[0][0] / (self.exogenous_multiplier * awi.production_capacities[0]),
            exogenous[-1][0] / (self.exogenous_multiplier * awi.production_capacities[-1]),
        ]

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        """
        Gets offers from an encoded awi.
        """
        return recover_offers(
            encoded,
            awi,
            self.n_suppliers,
            self.n_consumers,
            self.max_group_size,
            self.continuous,
            n_prices=self.n_prices,
        )


DefaultObservationEncoder = FlexibleObservationEncoder
"""The default observation encoder"""


def negotiation_rounds(nmi: Any) -> int:
    """The number of rounds of a negotiation (0 if unknown), whether its mechanism takes one offer per step or not.

    Remarks:
        - Worlds created with ``one_offer_per_step=True`` double each negotiation's ``n_steps``: a step is half a round.
    """
    n = int(getattr(nmi, "n_steps", 0) or 0)
    return n // 2 if getattr(nmi, "one_offer_per_step", False) else n


def negotiation_time(state: Any, nmi: Any) -> float:
    """
    The relative time of a negotiation counted in rounds: the same value whether its mechanism takes one offer per step
    (``one_offer_per_step=True``, half rounds) or a full round per step (tournament worlds and the fast simulator).

    Remarks:
        - Equals ``state.relative_time`` (``(step + 1) / (n_steps + 1)``) unless the mechanism takes one offer per
          step, where it is ``(round + 1) / (rounds + 1)`` with ``round = step // 2`` (a negotiation that has not
          started, e.g. when its initiator is asked for its first offer, keeps its time of 0 in both).
    """
    if nmi is None or not getattr(nmi, "one_offer_per_step", False) or not getattr(state, "started", True):
        return float(state.relative_time)
    rounds = negotiation_rounds(nmi)
    if rounds <= 0:
        return float(state.relative_time)
    return min(1.0, (int(state.step) // 2 + 1) / (rounds + 1))


def earliest_negotiation_time(awi: Any, default: float | None = None, states: Any = None, nmis: Any = None) -> float:
    """The smallest `negotiation_time` of the agent's running negotiations (`default` if there is none; with `default`
    None, there must be one). `states` and `nmis` are the AWI's ``current_states`` and ``current_nmis`` if already read."""
    nmis = awi.current_nmis if nmis is None else nmis
    states = awi.current_states if states is None else states
    times = [negotiation_time(s, nmis.get(p)) for p, s in states.items()]
    if not times and default is not None:
        return float(default)
    return min(times)


def agreement_outcome(agreement: Any) -> Outcome | None:
    """An agreement as an outcome ``(quantity, time, unit_price)`` (contracts give it as a dict)."""
    if agreement is None:
        return None
    if isinstance(agreement, dict):
        return (int(agreement["quantity"]), int(agreement["time"]), agreement["unit_price"])
    return tuple(agreement)


def notify_negotiation_end(encoder: Any, awi: OneShotAWI, partner: str, agreement: Any) -> None:
    """Tells `encoder` that a negotiation with `partner` ended (encoders without ``on_negotiation_end`` ignore it)."""
    hook = getattr(encoder, "on_negotiation_end", None)
    if callable(hook):
        hook(awi, partner, agreement_outcome(agreement))


def forward_negotiation_ends(agent: Any, encoders: Callable[[], Sequence[Any]]) -> None:
    """Makes `agent` (any OneShot agent, e.g. a placeholder controlled by an environment) tell the encoders returned by
    `encoders` about every negotiation of it that ends (see `BaseObservationEncoder.on_negotiation_end`)."""
    success, failure = agent.on_negotiation_success, agent.on_negotiation_failure

    def on_negotiation_success(contract, mechanism, *args, **kwargs):
        partner = next((p for p in contract.partners if p != agent.id), None)
        for e in encoders():
            notify_negotiation_end(e, agent.awi, partner, contract.agreement)
        return success(contract, mechanism, *args, **kwargs)

    def on_negotiation_failure(partners, annotation, mechanism, state, *args, **kwargs):
        partner = next((p for p in partners if p != agent.id), None)
        for e in encoders():
            notify_negotiation_end(e, agent.awi, partner, None)
        return failure(partners, annotation, mechanism, state, *args, **kwargs)

    agent.on_negotiation_success = on_negotiation_success
    agent.on_negotiation_failure = on_negotiation_failure


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
