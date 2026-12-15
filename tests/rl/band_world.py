"""
A test-only stand-in for a OneShot price band.

`SCML2027OneShotWorld` sets its own band through ``world_rules`` (see `SCML2027_ONESHOT_WORLD_RULES`), so
`band_context` gives that world for the year's band and a rule variant
(`scml.oneshot.rl.single_price.price_band_world_type`) for any other band. The band (``price_band = b``: unit-price
issue ``(max(1, v - b), v + b)`` around the single price ``v = max(1, round(trading price))``) is a base-world
parameter. When the installed base world does not accept it,
these tests use `BandOneShotWorld`, a subclass of `SCML2027OneShotWorld` accepting the same ``price_band`` world
parameter, so the RL layer (which only reads ``world_params["price_band"]`` / ``world.price_band``) is tested
against the interface it will meet. Once the base world accepts ``price_band`` (`NATIVE_PRICE_BAND`), the
stand-in only forwards it and `band_context` uses the real year world.
"""

from __future__ import annotations

import inspect
from typing import Any, ClassVar

from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl.single_price import band_price_range, make_price_band_context
from scml.oneshot.world import SCML2027OneShotWorld, SCMLBaseWorld

__all__ = ["NATIVE_PRICE_BAND", "BandOneShotWorld", "BandForcedWorld", "band_context"]

NATIVE_PRICE_BAND = "price_band" in inspect.signature(SCMLBaseWorld.__init__).parameters
"""Whether the base world implements the price band itself (then the stand-in only forwards it)."""


class BandOneShotWorld(SCML2027OneShotWorld):
    """
    `SCML2027OneShotWorld` with the ``price_band`` parameter (see the module docstring).

    Remarks:
        - As the base-world parameter: a positive band replaces the single price,
          so ``single_price`` is False in a band world and every issue is ``(max(1, v - b), v + b)``.
    """

    def __init__(self, *args, price_band: int | None = None, **kwargs):
        if NATIVE_PRICE_BAND:
            # passed only if given, so the world rules of the type apply otherwise
            super().__init__(*args, **kwargs, **({} if price_band is None else {"price_band": price_band}))
            return
        price_band = int(price_band or 0)
        # _make_issues may run during construction
        self.price_band = int(price_band)
        super().__init__(*args, **kwargs)
        self.price_band = int(price_band)
        if self.price_band > 0:
            self.single_price = False

    def _make_issues(self, product):
        unit_price, time, quantity = super()._make_issues(product)
        b = getattr(self, "price_band", 0)
        if b > 0 and not NATIVE_PRICE_BAND:
            price = self.trading_prices[product] if self.publish_trading_prices else self.catalog_prices[product]
            unit_price = band_price_range(price, b)
        return unit_price, time, quantity


class BandForcedWorld(BandOneShotWorld):
    """A world type whose class-level ``world_rules`` set the band."""

    world_rules: ClassVar[dict[str, Any]] = {"price_band": 1}


def band_context(context_type: type[BaseContext] = ANACOneShotContext, price_band: int = 1, **kwargs: Any) -> BaseContext:
    """
    `make_price_band_context` (the year's world with ``world_params["price_band"]``).

    Remarks:
        - Until the base world implements the band (`NATIVE_PRICE_BAND`), its worlds are `BandOneShotWorld`.
    """
    context = make_price_band_context(context_type, price_band=price_band, **kwargs)
    if not NATIVE_PRICE_BAND:
        object.__setattr__(context, "world_type", BandOneShotWorld)
    return context
