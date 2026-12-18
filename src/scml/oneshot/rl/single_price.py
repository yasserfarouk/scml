"""
Single-price and price-band OneShot worlds for RL training.

The RL layer's helpers for rule set ``oneshot-2027 v0.4`` (see `RULESET`), which `SCML2027OneShotWorld`
implements natively (``single_price``, ``price_band``, ``private_scoring_ufun``, ``isolate_agent_exceptions``):

- Single price: the unit-price issue of every negotiation has one value ``(v, v)`` with
  ``v = max(1, int(round(p)))`` where ``p`` is the trading price of the product when the
  day's negotiations are created (the catalog price if trading prices are not published).
  Any world type accepting ``single_price=True`` in its ``world_params`` is single-price too.
- Price band: with the world parameter ``price_band = b > 0`` (`PRICE_BAND_PARAM`) the
  unit-price issue becomes ``(max(1, v - b), v + b)`` around the same ``v`` (``b = 0`` is the single price). Such
  worlds and contexts are NOT single-price: `is_price_band_context` / `is_price_band_world` detect them and
  `price_band_n_prices` gives the number of price indices the price-aware codec uses for them.

What a context uses is read from its ``world_params`` and its world type's ``world_rules`` (used for the parameters
that ``world_params`` do not set, as in the world: `scml.oneshot.world.apply_world_rules`), never assumed from the
year: `SCML2027OneShotWorld` worlds use the band of ``SCML2027_ONESHOT_WORLD_RULES`` unless ``world_params`` set
another one (the world then warns). A rule variant of the world type (`price_band_world_type`) gives another band
(including the single price, ``b = 0``) without a warning; `make_single_price_context` and `make_price_band_context`
use it when needed.
"""

from __future__ import annotations

import math
from typing import Any

from scml.oneshot.common import UNIT_PRICE
from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.world import SCMLBaseWorld, apply_world_rules, make_candidate_world

__all__ = [
    "RULESET",
    "PRICE_BAND_PARAM",
    "single_price_value",
    "band_price_range",
    "price_band_n_prices",
    "context_price_band",
    "context_world_params",
    "context_negotiation_initiator",
    "world_price_band",
    "is_price_band_context",
    "is_price_band_world",
    "make_single_price_context",
    "make_price_band_context",
    "is_single_price_context",
    "is_two_price_context",
    "is_two_price_world",
    "two_price_range",
    "is_single_price_world",
    "price_band_world_type",
    "world_type_price_band",
]

RULESET = "oneshot-2027 v0.4"
"""The version of the 2027 OneShot rule set implemented by the RL layer (owner: eval-oneshot-rules)."""


QUANTITY_MULTIPLIER_PARAM = "quantity_multiplier"
"""The world parameter scaling the maximum quantity of the quantity issue (default 1.0)."""

PRICE_BAND_PARAM = "price_band"
"""The world parameter of the price band (an int ``b``; 0 or missing: single price)."""


def single_price_value(p: float) -> int:
    """The single unit price used for a product whose trading (or catalog) price is `p` (as `SCMLBaseWorld._make_issues`)."""
    return max(1, int(round(p)))


def band_price_range(p: float, price_band: int = 0) -> tuple[int, int]:
    """The unit-price range ``(max(1, v - b), v + b)`` with ``v = single_price_value(p)`` (``(v, v)`` for ``b = 0``)."""
    v = single_price_value(p)
    b = max(0, int(price_band))
    return max(1, v - b), v + b


def two_price_range(p: float) -> tuple[int, int]:
    """The unit-price range of the 2024-2026 OneShot rules for a product whose trading (or catalog) price is `p`:
    ``(max(1, ceil(p) - 1), max(1, ceil(p)))`` (as `SCMLBaseWorld._make_issues` without a band, a single price, a price
    multiplier or a price-range fraction)."""
    c = int(math.ceil(p))
    return max(1, c - 1), max(1, c)


def is_two_price_context(context: BaseContext) -> bool:
    """
    Whether the worlds of `context` follow the 2024-2026 OneShot price rule (`two_price_range`): their world type is
    `SCML2024OneShotWorld` or a subclass (e.g. the 2025 and 2026 worlds) and they use neither a price band nor a single
    price.

    Remarks:
        - Decided from `context_world_params` and the world type only, as `is_single_price_context`.
        - The 2021-2023 worlds set wider price ranges in their constructors and are not two-price.
    """
    from scml.oneshot.world import SCML2024OneShotWorld

    world_type = getattr(context, "world_type", None)
    if world_type is None or not issubclass(world_type, SCML2024OneShotWorld):
        return False
    if is_price_band_context(context) or is_single_price_context(context):
        return False
    params = context_world_params(context)
    return not (params.get("price_multiplier") or params.get("price_range_fraction") or params.get("wide_price_range"))


def is_two_price_world(world: SCMLBaseWorld) -> bool:
    """Whether `world` follows the 2024-2026 OneShot price rule (see `is_two_price_context`)."""
    return (
        world_price_band(world) <= 0
        and not getattr(world, "single_price", False)
        and not getattr(world, "price_multiplier", 0)
        and not getattr(world, "price_range_fraction", 0)
        and not getattr(world, "wide_price_range", False)
    )


def price_band_n_prices(price_band: int) -> int:
    """The number of price indices of the price-aware codec in a band world: one per price of the band (``2b + 1``)."""
    return 2 * max(0, int(price_band)) + 1


def context_world_params(context: BaseContext) -> dict[str, Any]:
    """
    The rule and extra parameters of the worlds of `context`: its world type's ``world_rules`` for the parameters that
    its ``world_params`` do not set, and its ``world_params`` (as the world: `scml.oneshot.world.apply_world_rules`).
    """
    params = dict(getattr(context, "world_params", None) or {})
    world_type = getattr(context, "world_type", None)
    return apply_world_rules(world_type, params) if world_type is not None else params


def context_price_band(context: BaseContext) -> int:
    """
    The price band ``b`` of the worlds of `context` (0 if not given).

    Remarks:
        - Read from `context_world_params`: the context's ``world_params``, else its world type's ``world_rules``.
    """
    return int(context_world_params(context).get(PRICE_BAND_PARAM, 0) or 0)


def context_negotiation_initiator(context: BaseContext) -> str:
    """
    The ``negotiation_initiator`` of the worlds of `context` (``"buyer"`` if not given).

    Remarks:
        - Read from `context_world_params`: the context's ``world_params``, else its world type's ``world_rules``.
    """
    return str(context_world_params(context).get("negotiation_initiator", "buyer"))


def context_quantity_multiplier(context: BaseContext) -> float:
    """
    The ``quantity_multiplier`` of the worlds of `context` (1.0 if not given): the quantity issue of every negotiation
    is ``(1, max(1, int(max_n_lines * quantity_multiplier + 0.5)))`` (see `max_issue_quantity`).

    Remarks:
        - Read from `context_world_params`: the context's ``world_params``, else its world type's ``world_rules``.
    """
    return float(context_world_params(context).get(QUANTITY_MULTIPLIER_PARAM, 1.0))


def world_quantity_multiplier(world: SCMLBaseWorld) -> float:
    """The ``quantity_multiplier`` of `world` (1.0 if it has none)."""
    return float(getattr(world, QUANTITY_MULTIPLIER_PARAM, 1.0))


def max_issue_quantity(n_lines: int, quantity_multiplier: float = 1.0) -> int:
    """The largest quantity of a negotiation's issue in a world whose largest factory has `n_lines` lines (as the world)."""
    return max(1, int(n_lines * quantity_multiplier + 0.5))


def world_price_band(world: SCMLBaseWorld) -> int:
    """The price band ``b`` of `world` (its ``price_band`` attribute; 0 if it has none)."""
    return int(getattr(world, PRICE_BAND_PARAM, 0) or 0)


def _uses_single_price_rule(context: BaseContext) -> bool:
    if getattr(context, "world_type", None) is None:
        return False
    return bool(context_world_params(context).get("single_price", False))


def world_type_price_band(world_type: type) -> int | None:
    """The price band of the ``world_rules`` of `world_type` (``None`` if they do not set one)."""
    rules = getattr(world_type, "world_rules", None) or {}
    if PRICE_BAND_PARAM not in rules:
        return None
    return int(rules[PRICE_BAND_PARAM] or 0)


_VARIANT_SUFFIX = "PriceBand"


def price_band_world_type(base: type[SCMLBaseWorld], price_band: int) -> type[SCMLBaseWorld]:
    """
    A world type with the rules of `base` but the price band ``b = price_band`` (``0``: single price).

    Remarks:
        - `base` itself if its ``world_rules`` do not set a band (``price_band`` is then a plain world parameter) or set
          this one.
        - Otherwise a rule variant (`scml.oneshot.world.make_candidate_world`) of `base` whose ``world_rules`` set
          ``price_band = b``. It is created once per ``(base, b)`` and is importable from this module (so worlds and
          contexts using it can be pickled).
    """
    b = int(price_band)
    if b < 0:
        raise ValueError(f"price_band must be a non-negative integer (got {price_band})")
    forced = world_type_price_band(base)
    if forced is None or forced == b:
        return base
    variant = _VARIANTS.get((base, b))
    if variant is not None:
        return variant
    name = f"{base.__name__}{_VARIANT_SUFFIX}{b}"
    variant = make_candidate_world(
        base,  # type: ignore[arg-type]
        name,
        world_rules={PRICE_BAND_PARAM: b},
        doc=f"{base.__name__} with the price band {b} (see `scml.oneshot.rl.single_price.price_band_world_type`)",
    )
    _VARIANTS[(base, b)] = variant
    if base.__module__ in _YEAR_MODULES:
        # importable by name from this module (see `__getattr__`), so it pickles
        variant.__module__ = __name__
        variant.__qualname__ = name
    return variant


_YEAR_MODULES = ("scml.oneshot.world", "scml.std.world")
_VARIANTS: dict[tuple[type, int], type[SCMLBaseWorld]] = {}


def __getattr__(name: str) -> Any:
    # rule variants of the year world types are created on first use (e.g. when unpickled in another process)
    head, sep, tail = name.rpartition(_VARIANT_SUFFIX)
    if sep and tail.isdigit():
        import importlib

        bases = (getattr(importlib.import_module(m), head, None) for m in _YEAR_MODULES)
        base = next((b for b in bases if isinstance(b, type)), None)
        if base is not None and world_type_price_band(base) is not None:
            return price_band_world_type(base, int(tail))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_price_band_context(context: BaseContext) -> bool:
    """
    Whether the worlds of `context` use a price band (``price_band > 0``).

    Remarks:
        - Decided from `context_world_params` only, as `is_single_price_context`.
        - As in the world, a positive band applies whatever the other price parameters are (it replaces them).
    """
    return getattr(context, "world_type", None) is not None and context_price_band(context) > 0


def is_price_band_world(world: SCMLBaseWorld) -> bool:
    """
    Whether `world` uses a price band (a ``price_band > 0`` attribute).

    Remarks:
        - A band world is not single-price: its ``single_price`` attribute is False (the band replaces it).
    """
    return world_price_band(world) > 0


def _year_world_type(context_type: type[BaseContext], kwargs: dict[str, Any]) -> type | None:
    """The world type the context `context_type(**kwargs)` would use (without creating it)."""
    if "world_type" in kwargs:
        return kwargs["world_type"]
    years = getattr(context_type, "_year_worlds", None)
    if years is None and "year" in {f.name for f in getattr(context_type, "__attrs_attrs__", ())}:
        from scml.oneshot.context import ONESHOT_YEAR_WORLDS

        years = ONESHOT_YEAR_WORLDS
    if years is not None:
        return years.get(kwargs.get("year", 2024))
    return None


def make_price_band_context(context_type: type[BaseContext] = ANACOneShotContext, price_band: int = 1, **kwargs: Any) -> BaseContext:
    """
    Creates a context generating OneShot worlds (by default of 2027) with the price band ``b = price_band``.

    Args:
        context_type: Any OneShot context type (default `ANACOneShotContext`).
        price_band: The band ``b`` (``0``: single price).
        **kwargs: Passed to the context constructor (``year`` defaults to 2027).

    Remarks:
        - ``world_params["price_band"] = b`` is added. If the ``world_rules`` of the context's world type set another
          band, the context uses the rule variant of `price_band_world_type` (so its worlds do not warn).
    """
    kwargs.setdefault("year", 2027)
    world_params = dict(kwargs.pop("world_params", None) or {})
    world_params[PRICE_BAND_PARAM] = int(price_band)
    world_type = _year_world_type(context_type, kwargs)
    if world_type is not None:
        variant = price_band_world_type(world_type, int(price_band))
        if variant is not world_type or "world_type" in kwargs:
            kwargs["world_type"] = variant
    return context_type(world_params=world_params, **kwargs)


def make_single_price_context(context_type: type[BaseContext] = ANACOneShotContext, **kwargs: Any) -> BaseContext:
    """
    Creates a context generating single-price OneShot worlds (by default of 2027).

    Args:
        context_type: Any OneShot context type accepting a ``year`` parameter (default `ANACOneShotContext`).
        **kwargs: Passed to the context constructor (``year`` defaults to 2027).

    Remarks:
        - This is ``context_type(year=2027, **kwargs)`` when the ``world_rules`` of the year's world type set no price
          band.
          Otherwise (e.g. `SCML2027OneShotWorld`) the context uses its rule variant with ``price_band = 0``
          (`price_band_world_type`): the same worlds with a single price per negotiation.
        - For years whose worlds have several prices per negotiation (before 2027), the context is the year's own
          (not single-price; see `is_single_price_context`).
    """
    kwargs.setdefault("year", 2027)
    world_type = _year_world_type(context_type, kwargs)
    if world_type is not None:
        variant = price_band_world_type(world_type, 0)
        if variant is not world_type:
            kwargs["world_type"] = variant
    return context_type(**kwargs)


def is_single_price_world(world: SCMLBaseWorld) -> bool:
    """
    Whether the world uses a single unit price per negotiation.

    Remarks:
        - A price-band world (`is_price_band_world`) is not single-price, nor is any world whose current
          negotiations allow more than one price (whatever its attributes say).
    """
    if world_price_band(world) > 0:
        return False
    issues = [_ for _ in world._current_issues[1:] if _]
    if issues and any(i[UNIT_PRICE].min_value != i[UNIT_PRICE].max_value for i in issues):
        return False
    if getattr(world, "single_price", False):
        return True
    return bool(issues)


def is_single_price_context(context: BaseContext) -> bool:
    """
    Whether the worlds generated by the context use a single unit price per negotiation.

    Remarks:
        - Decided from `context_world_params` only (no world is generated): the context's ``world_params``, else the
          ``world_rules`` of its world type (e.g. those of `SCML2027OneShotWorld`).
        - A context with ``world_params["price_band"] > 0`` (a price band) is not single-price
          (see `is_price_band_context`).
    """
    return _uses_single_price_rule(context) and context_price_band(context) <= 0
