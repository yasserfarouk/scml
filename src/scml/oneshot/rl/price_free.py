"""
codec that ignore the unit price (for single-price worlds).

In a single-price world (see `scml.oneshot.rl.single_price`) every offer on a product has the
same unit price, so the price carries no information and needs no decision. This codec
encode offers and actions as quantities only:

- Observation: the quantity offered by every partner (group) now and in the last
  ``n_past_received_offers`` rounds, followed by the same extra features as
  `FlexibleObservationEncoder` (needs, level, times, costs, trading-price margin, exogenous summary).
- Action: one quantity per partner (group). Zero ends the negotiation, any other value is an
  offer of that quantity at the single price (accepting the partner's offer if it is the same).

Use `make_observation_encoder` / `make_action_decoder` to get this codec for single-price
contexts and the original price-aware codec for every other context (earlier years). For a price-band
context (``price_band = b > 0`` in the world type's ``world_rules``, e.g. SCML 2027, or in ``world_params``) they are the price-aware codec with
one price index per price of the band (``n_prices = 2b + 1``) unless ``n_prices`` is given.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from attr import define
from gymnasium import spaces
from negmas.gb.common import ResponseType
from negmas.helpers import distribute_integer_randomly
from negmas.outcomes import Outcome
from negmas.sao.common import SAOResponse

from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.awi import OneShotAWI
from scml.oneshot.common import QUANTITY, UNIT_PRICE
from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.common import group_partners
from scml.oneshot.rl.helpers import clip, discretize_and_clip
from scml.oneshot.rl.observation import FlexibleObservationEncoder
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.single_price import (
    QUANTITY_MULTIPLIER_PARAM,
    context_price_band,
    is_price_band_context,
    is_single_price_context,
    make_price_band_context,
    make_single_price_context,
    price_band_n_prices,
)

__all__ = [
    "PriceFreeObservationEncoder",
    "PriceFreeActionDecoder",
    "make_observation_encoder",
    "make_action_decoder",
    "single_prices",
    "default_single_price_codec",
    "default_price_band_codec",
]


def single_prices(awi: OneShotAWI) -> tuple[int, int]:
    """
    The single unit prices for buying (input product) and selling (output product).

    Raises:
        ValueError: If the current negotiations allow more than one price (not a single-price world).
    """
    result = []
    for issues in (awi.current_input_issues, awi.current_output_issues):
        if not issues:
            result.append(0)
            continue
        price = issues[UNIT_PRICE]
        if price.min_value != price.max_value:
            raise ValueError(
                f"The price-free codec needs a single-price world but the price issue is {price} "
                "(use FlexibleObservationEncoder/FlexibleActionDecoder for multi-price worlds)"
            )
        result.append(int(price.min_value))
    return result[0], result[1]


def _partner_groups(awi: OneShotAWI, n_suppliers: int, n_consumers: int, max_group_size: int) -> list[list[str]]:
    return group_partners(awi.my_suppliers, n_suppliers, max_group_size) + group_partners(awi.my_consumers, n_consumers, max_group_size)


def _max_issue_quantities(awi: OneShotAWI) -> tuple[int, int]:
    q = []
    for issues in (awi.current_input_issues, awi.current_output_issues):
        q.append(int(issues[QUANTITY].max_value) if issues else 0)
    return q[0], q[1]


@define
class PriceFreeObservationEncoder(FlexibleObservationEncoder):
    """
    An observation encoder for single-price worlds: offers are encoded as quantities only.

    Args:
        Same as `FlexibleObservationEncoder` (``n_prices`` is ignored).

    Remarks:
        - The offer history (``n_past_received_offers``) is cleared by `make_first_observation`
          so that every episode starts without history, as a deployed agent does.
        - Encoding raises `ValueError` in a world with more than one price per negotiation.
    """

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        n = self.n_partners * self.n_past_received_offers
        self._previous_offers = deque([0] * n, maxlen=n) if n else deque()

    def get_dims(self) -> list[int]:
        """Get the sizes of all dimensions in the observation space. Used if not continuous."""
        nq = self.max_group_size * self.max_quantity + 1
        return (
            [nq] * self.n_partners
            + [nq] * (self.n_partners * self.n_past_received_offers)
            + [self.max_quantity + 1] * 2  # needed sales and supplies
            + [self.n_bins] * 2  # level, relative_simulation
            + [self.n_bins * 2]  # neg_relative
            + [self.n_bins] * 3  # production cost, penalties and other costs
            + [self.n_bins] * 2  # exogenous_contract quantity summary
        )

    def make_first_observation(self, awi: OneShotAWI) -> np.ndarray:
        """Creates the initial observation (returned from gym's reset()), clearing the offer history."""
        if self._previous_offers:
            n = len(self._previous_offers)
            self._previous_offers = deque([0] * n, maxlen=n)
        return self.encode(awi)

    def offered_quantities(self, awi: OneShotAWI) -> list[float]:
        """Total quantity currently offered by each partner group (normalized to [0, 1] if continuous)."""
        single_prices(awi)
        offers = awi.current_offers
        groups = _partner_groups(awi, self.n_suppliers, self.n_consumers, self.max_group_size)
        maxq = _max_issue_quantities(awi)
        result: list[float] = []
        for i, group in enumerate(groups):
            q = 0
            for partner in group:
                outcome = offers.get(partner, None)
                if outcome is not None:
                    q += outcome[QUANTITY]
            if self.continuous:
                d = maxq[0] if i < self.n_suppliers else maxq[1]
                result.append(q / (d if d else 1))
            else:
                result.append(q)
        return result

    def encode(self, awi: OneShotAWI) -> np.ndarray:
        """Encodes the awi as an array"""
        current = self.offered_quantities(awi)
        extra = self.extra_obs(awi)
        v = np.asarray(
            current
            + list(self._previous_offers)
            + (
                [min(1, max(0, e[0] if isinstance(e, Iterable) else e)) for e in extra]
                if self.continuous
                else [
                    discretize_and_clip(
                        clip(e[0]) if isinstance(e, Iterable) else clip(e),
                        clip(e[1]) if isinstance(e, Iterable) else self.n_bins,
                    )
                    for e in extra
                ]
            ),
            dtype=np.float32 if self.continuous else np.int32,
        )
        if self.continuous:
            v = np.minimum(np.maximum(v, 0.0), 1.0)
        else:
            v = np.minimum(v, np.asarray(self.get_dims(), dtype=np.int32) - 1)
        if self._previous_offers:
            self._previous_offers.extend(v[: self.n_partners].tolist())
        if self.extra_checks:
            space = self.make_space()
            assert space.shape is not None and len(v) == space.shape[0], f"{len(v)=}, {space.shape=}"
            assert space.contains(v), f"{v=} not in {space}"
        return v

    def get_offers(self, awi: OneShotAWI, encoded: np.ndarray) -> dict[str, Outcome | None]:
        """Gets the offers (keyed by partner group, partners joined with '+') from an encoded observation."""
        pin, pout = single_prices(awi)
        maxq = _max_issue_quantities(awi)
        groups = _partner_groups(awi, self.n_suppliers, self.n_consumers, self.max_group_size)
        result: dict[str, Outcome | None] = {}
        for i, group in enumerate(groups):
            q = float(encoded[i])
            is_supplier = i < self.n_suppliers
            if self.continuous:
                q *= maxq[0] if is_supplier else maxq[1]
            q = int(q + 0.5)
            result["+".join(group)] = (q, awi.current_step, pin if is_supplier else pout) if q > 0 else None
        return result


@define(frozen=True)
class PriceFreeActionDecoder(FlexibleActionDecoder):
    """
    An action decoder for single-price worlds: the action is one quantity per partner (group).

    Args:
        Same as `FlexibleActionDecoder` (``n_prices`` is ignored).

    Remarks:
        - Zero ends the negotiation with the partner (group). A positive quantity is offered at the
          single price; if it equals the partner's current offer, the offer is accepted.
        - When a quantity is given to a group of partners (``max_group_size`` > 1) it is distributed
          randomly over them as in `FlexibleActionDecoder`. Partners that get zero end the negotiation.
        - Quantities are clipped to the negotiation's quantity range.
        - Decoding raises `ValueError` in a world with more than one price per negotiation.
    """

    def make_space(self) -> spaces.MultiDiscrete | spaces.Box:
        """Creates the action space"""
        if self.continuous:
            return spaces.Box(0.0, 1.0, shape=(self.n_partners,))
        return spaces.MultiDiscrete(np.asarray([self.max_quantity + 1] * self.n_partners))

    def decode(self, awi: OneShotAWI, action: np.ndarray) -> dict[str, SAOResponse]:
        """Generates responses to all partners from an encoded action."""
        action = np.asarray(action).reshape(-1)
        if len(action) != self.n_partners:
            raise AssertionError(f"{len(action)=}, {self.n_partners=} ({self.n_suppliers=}, {self.n_consumers=})")
        pin, pout = single_prices(awi)
        maxq = _max_issue_quantities(awi)
        groups = _partner_groups(awi, self.n_suppliers, self.n_consumers, self.max_group_size)
        step = awi.current_step
        quantities: dict[str, tuple[int, int]] = {}  # partner -> (quantity, price)
        for i, (group, a) in enumerate(zip(groups, action, strict=True)):
            is_supplier = i < self.n_suppliers
            mx = maxq[0] if is_supplier else maxq[1]
            q = int(float(a) * mx + 0.5) if self.continuous else int(a)
            price = pin if is_supplier else pout
            if not group:
                continue
            if len(group) == 1:
                quantities[group[0]] = (q, price)
                continue
            dist = distribute_integer_randomly(q, len(group)) if q > 0 else [0] * len(group)
            quantities |= {p: (d, price) for p, d in zip(group, dist, strict=True)}

        responses: dict[str, SAOResponse] = {}
        nmis = awi.current_nmis
        for partner, (q, price) in quantities.items():
            nmi = nmis.get(partner, None)
            if nmi is None:
                continue
            if q <= 0:
                responses[partner] = SAOResponse(ResponseType.END_NEGOTIATION, None)
                continue
            qissue = nmi.outcome_space.issues[QUANTITY]  # type: ignore
            q = max(int(qissue.min_value), min(int(qissue.max_value), q))
            offer = (q, step, price)
            partner_offer = nmi.state.current_offer  # type: ignore
            if partner_offer is not None and tuple(partner_offer) == offer:
                responses[partner] = SAOResponse(ResponseType.ACCEPT_OFFER, partner_offer)
            else:
                responses[partner] = SAOResponse(ResponseType.REJECT_OFFER, offer)
        return responses

    def encode(self, awi: OneShotAWI, responses: dict[str, SAOResponse]) -> np.ndarray:
        """Encodes responses as an action (used for testing)."""
        maxq = _max_issue_quantities(awi)
        groups = _partner_groups(awi, self.n_suppliers, self.n_consumers, self.max_group_size)
        encoded = []
        for i, group in enumerate(groups):
            q = 0
            for partner in group:
                r = responses.get(partner)
                if r is None or r.response == ResponseType.END_NEGOTIATION or r.outcome is None:
                    continue
                q += r.outcome[QUANTITY]
            if self.continuous:
                d = maxq[0] if i < self.n_suppliers else maxq[1]
                encoded.append(q / (d if d else 1))
            else:
                encoded.append(min(q, self.max_quantity))
        return np.asarray(encoded, dtype=np.float32 if self.continuous else np.int64)


def _price_aware_kwargs(context: BaseContext, kwargs: dict[str, Any]) -> dict[str, Any]:
    """`kwargs` with ``n_prices`` set to one index per price of the band in a price-band context (if not given)."""
    if is_price_band_context(context) and "n_prices" not in kwargs:
        return kwargs | {"n_prices": price_band_n_prices(context_price_band(context))}
    return kwargs


def make_observation_encoder(context: BaseContext, **kwargs: Any) -> FlexibleObservationEncoder:
    """
    The observation encoder for the context: price-free in single-price worlds, `FlexibleObservationEncoder` otherwise.

    Remarks:
        - In a price-band context, ``n_prices`` defaults to ``2b + 1`` (every price of the band is observable).
    """
    if is_single_price_context(context):
        return PriceFreeObservationEncoder(context=context, **kwargs)
    return FlexibleObservationEncoder(context=context, **_price_aware_kwargs(context, kwargs))


def make_action_decoder(context: BaseContext, **kwargs: Any) -> FlexibleActionDecoder:
    """
    The action decoder for the context: price-free in single-price worlds, `FlexibleActionDecoder` otherwise.

    Remarks:
        - In a price-band context, ``n_prices`` defaults to ``2b + 1`` (every price of the band can be offered).
    """
    if is_single_price_context(context):
        return PriceFreeActionDecoder(context=context, **kwargs)
    return FlexibleActionDecoder(context=context, **_price_aware_kwargs(context, kwargs))


def default_single_price_codec(
    quantity_multiplier: float = 1.0,
) -> tuple[Callable[[], PriceFreeObservationEncoder], Callable[[], PriceFreeActionDecoder]]:
    """
    Factories for the default codec of single-price worlds.

    Args:
        quantity_multiplier: The world's ``quantity_multiplier`` (the maximum quantity is scaled by it).

    Remarks:
        - This is the codec a deployed `OneShotRLAgent` uses when it is not given any (in a
          single-price world). Train with the same codec (``make_observation_encoder(ctx)`` and
          ``make_action_decoder(ctx)`` for ``ctx = make_single_price_context(ANACOneShotContext)``)
          to deploy without passing a codec.
        - Their context accepts worlds with agents of any `OneShotAgent` type (competitors) and of any length,
          so that a deployed agent runs its model in single-price 2027 worlds (the rule variant of
          `make_single_price_context`) of any length and agent types instead of falling back. Its world profile
          ranges are those of the 2027 competition (``SCML2027_ONESHOT_GENERATE_RULES``). In 2027 OneShot worlds
          themselves (price band) the default is `default_price_band_codec`.
    """
    base = ANACOneShotContext()
    # Accept worlds containing any OneShotAgent type (as in a tournament). With the context's default
    # non_competitors, an agent of any other type makes the world invalid and the RL agent falls back.
    # Only the validity check changes: the spaces are those of make_single_price_context(ANACOneShotContext).
    # Any simulation length is accepted too: the codec's spaces do not depend on n_steps (worlds made with
    # SCML2027OneShotWorld.generate(n_steps=10), for example, are otherwise rejected).
    context = make_single_price_context(
        ANACOneShotContext,
        non_competitors=tuple(base.non_competitors) + (OneShotAgent,),
        n_steps=(1, 100_000),
        **_quantity_world_params(quantity_multiplier),
    )
    return (
        lambda: PriceFreeObservationEncoder(context=context),
        lambda: PriceFreeActionDecoder(context=context),
    )


def _quantity_world_params(quantity_multiplier: float) -> dict[str, Any]:
    """Context arguments carrying a non-default ``quantity_multiplier`` (none for 1.0, as before it existed)."""
    return {"world_params": {QUANTITY_MULTIPLIER_PARAM: float(quantity_multiplier)}} if quantity_multiplier != 1.0 else {}


def default_price_band_codec(
    price_band: int = 1,
    quantity_multiplier: float = 1.0,
) -> tuple[Callable[[], FlexibleObservationEncoder], Callable[[], FlexibleActionDecoder]]:
    """
    Factories for the default observation encoder and action decoder of price-band worlds.

    Args:
        price_band: The band ``b`` (prices ``max(1, v - b) .. v + b``).
        quantity_multiplier: The world's ``quantity_multiplier`` (the maximum quantity is scaled by it).

    Remarks:
        - This is the codec a deployed `OneShotRLAgent` uses when it is not given any, in a world with
          ``price_band = b``: ``make_observation_encoder(ctx)`` / ``make_action_decoder(ctx)`` for
          ``ctx = make_price_band_context(ANACOneShotContext, price_band=b)`` (price-aware, ``n_prices = 2b + 1``).
          Train with those to deploy without passing a codec.
        - As for `default_single_price_codec`, their context accepts worlds with agents of any `OneShotAgent`
          type and of any length.
    """
    base = ANACOneShotContext()
    context = make_price_band_context(
        ANACOneShotContext,
        price_band=price_band,
        non_competitors=tuple(base.non_competitors) + (OneShotAgent,),
        n_steps=(1, 100_000),
        **_quantity_world_params(quantity_multiplier),
    )
    return (
        lambda: make_observation_encoder(context),  # type: ignore[return-value]
        lambda: make_action_decoder(context),  # type: ignore[return-value]
    )


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
