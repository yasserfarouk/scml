from typing import Any

from scml.oneshot.world import PLACEHOLDER_AGENT_PREFIX, SCMLBaseWorld

__all__ = [
    "StdWorld",
    "SCML2024StdWorld",
    "SCML2025StdWorld",
    "SCML2026StdWorld",
    "SCML2027StdWorld",
    "STD_DEFAULT_PARAMS",
    "STD_DEFAULT_PARAMS2024",
    "STD_DEFAULT_PARAMS2025",
    "STD_DEFAULT_PARAMS2026",
    "STD_DEFAULT_PARAMS2027",
    "SCML2027_STD_WORLD_RULES",
    "SCML2027_STD_GENERATE_RULES",
    "PLACEHOLDER_AGENT_PREFIX",
]

STD_DEFAULT_PARAMS = {
    "perishable": False,
    "n_processes": (2, 3),
    "horizon": 10,
    "disposal_cost": 0,
    "disposal_cost_dev": 0,
    "storage_cost": (0.01, 0.05),
    "storage_cost_dev": 0,
    "price_range_fraction": 0.1,
    "price_multiplier": 0.0,
    "wide_price_range": False,
    "one_time_per_negotiation": False,
    "quantity_multiplier": 3,
    "max_productivity": (0.8, 1.0),
    "max_supply": (0.2, 1.0),
    "exogenous_supply_predictability": (0.0, 0.7),
    "exogenous_sales_predictability": (0.0, 0.7),
    "cap_exogenous_quantities": False,
}
STD_DEFAULT_PARAMS2024 = STD_DEFAULT_PARAMS
STD_DEFAULT_PARAMS2025 = STD_DEFAULT_PARAMS
STD_DEFAULT_PARAMS2026 = STD_DEFAULT_PARAMS
STD_DEFAULT_PARAMS2027 = STD_DEFAULT_PARAMS


class StdWorld(SCMLBaseWorld):
    """The world representing the base standard simulation (starting SCML 2024)"""

    def __init__(
        self,
        *args,
        horizon=STD_DEFAULT_PARAMS["horizon"],
        price_range_fraction=STD_DEFAULT_PARAMS["price_range_fraction"],
        price_multiplier=STD_DEFAULT_PARAMS["price_multiplier"],
        wide_price_range=STD_DEFAULT_PARAMS["wide_price_range"],
        one_time_per_negotiation=STD_DEFAULT_PARAMS["one_time_per_negotiation"],
        perishable=STD_DEFAULT_PARAMS["perishable"],
        quantity_multiplier=STD_DEFAULT_PARAMS["quantity_multiplier"],
        conserve_inventory: bool = False,
        price_range_anchor: str = "trading",
        idle_line_cost: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            conserve_inventory: If `True`, input units taken from storage for production are removed from
                                the inventory (stock is conserved). The default (`False`) keeps the SCML 2024
                                behaviour in which the input inventory only grows: units produced from stock
                                are never removed from it.
            price_range_anchor: The price around which the negotiated unit-price range
                                (+-`price_range_fraction`) is built. "trading" (default, SCML 2024 behaviour)
                                uses the current trading price, so the range drifts with past agreements;
                                "catalog" keeps it fixed around the catalog price (rounded, not truncated).
            idle_line_cost: Daily cost of every production line left idle, as a fraction of the catalog price of
                            the factory's output product. The default (0) keeps the SCML 2024 behaviour in which
                            a factory that never trades keeps its balance unchanged. Only middle-level factories
                            (neither first nor last process) are charged: first- and last-level factories have
                            exogenous contracts and cannot run more lines than those allow. Bankrupt factories are
                            not charged.
        """
        if idle_line_cost < 0:
            raise ValueError(f"idle_line_cost must be non-negative (got {idle_line_cost})")
        if price_range_anchor not in ("trading", "catalog"):
            raise ValueError(f"price_range_anchor must be 'trading' or 'catalog' (got {price_range_anchor})")
        self.conserve_inventory = conserve_inventory
        self.price_range_anchor = price_range_anchor
        self.idle_line_cost = idle_line_cost
        super().__init__(
            *args,
            price_range_fraction=price_range_fraction,  # type: ignore
            horizon=horizon,  # type: ignore
            one_time_per_negotiation=one_time_per_negotiation,  # type: ignore
            perishable=perishable,  # type: ignore
            quantity_multiplier=quantity_multiplier,  # type: ignore
            price_multiplier=price_multiplier,  # type: ignore
            wide_price_range=wide_price_range,  # type: ignore
            **kwargs,
        )
        self.bulletin_board.record("settings", self.conserve_inventory, "conserve_inventory")
        self.bulletin_board.record("settings", self.price_range_anchor, "price_range_anchor")
        self.bulletin_board.record("settings", self.idle_line_cost, "idle_line_cost")
        if self.info is not None:
            self.info["idle_line_cost"] = self.idle_line_cost
            self.info["conserve_inventory"] = self.conserve_inventory
            self.info["price_range_anchor"] = self.price_range_anchor

    def _make_issues(self, product):
        unit_price, time, quantity = super()._make_issues(product)
        if getattr(self, "price_range_anchor", "trading") == "catalog" and self.price_range_fraction > 1e-6:
            p = float(self.catalog_prices[product])
            unit_price = (
                max(1, int(round(p * (1.0 - self.price_range_fraction)))),
                max(1, int(round(p * (1.0 + self.price_range_fraction)))),
            )
        return unit_price, time, quantity

    def simulation_step(self, stage=0):
        if stage == 0:
            return super().simulation_step(stage)
        conserve = self.conserve_inventory and not self.perishable
        if conserve:
            before = {aid: self._inventory_input[aid] for aid in self.agent_profiles}
            bought = {aid: self._input_quantity[aid] for aid in self.agent_profiles}
        result = super().simulation_step(stage)
        if not conserve and self.idle_line_cost <= 0:
            return result
        for aid, profile in self.agent_profiles.items():
            if not self.penalize_bankrupt_for_future_contracts and self.is_bankrupt[aid]:
                continue
            producible = int(round(self._productivity[aid] * profile.n_lines))
            if conserve:
                # stock at the end of the day = stock at its start + what was received - what was used in production
                self._inventory_input[aid] = max(0, before[aid] + bought[aid] - producible)
            middle = profile.input_product > 0 and profile.output_product < self.n_products - 1
            if self.idle_line_cost > 0 and middle and not self.is_bankrupt[aid] and self._profits[aid]:
                idle = max(0, profile.n_lines - producible)
                self._profits[aid][-1] -= self.idle_line_cost * idle * float(self.catalog_prices[profile.output_product])
        return result

    @classmethod
    def generate(
        cls,
        *args,
        n_processes=STD_DEFAULT_PARAMS["n_processes"],
        disposal_cost=STD_DEFAULT_PARAMS["disposal_cost"],
        disposal_cost_dev=STD_DEFAULT_PARAMS["disposal_cost_dev"],
        storage_cost=STD_DEFAULT_PARAMS["storage_cost"],
        storage_cost_dev=STD_DEFAULT_PARAMS["storage_cost_dev"],
        perishable=STD_DEFAULT_PARAMS["perishable"],
        max_productivity=STD_DEFAULT_PARAMS["max_productivity"],
        max_supply=STD_DEFAULT_PARAMS["max_supply"],
        exogenous_supply_predictability=STD_DEFAULT_PARAMS["exogenous_supply_predictability"],
        exogenous_sales_predictability=STD_DEFAULT_PARAMS["exogenous_sales_predictability"],
        cap_exogenous_quantities=STD_DEFAULT_PARAMS["cap_exogenous_quantities"],
        **kwargs,
    ) -> dict[str, Any]:
        """
        Generates the configuration for a world

        Remarks:
            - This method just sets the defaults differently to create a std instead of a oneshot world.

        """
        return super().generate(
            *args,
            n_processes=n_processes,  # type: ignore
            disposal_cost=disposal_cost,
            disposal_cost_dev=disposal_cost_dev,
            storage_cost=storage_cost,
            storage_cost_dev=storage_cost_dev,
            perishable=perishable,  # type: ignore
            max_productivity=max_productivity,
            max_supply=max_supply,
            exogenous_supply_predictability=exogenous_supply_predictability,
            exogenous_sales_predictability=exogenous_sales_predictability,
            cap_exogenous_quantities=cap_exogenous_quantities,  # type: ignore
            **kwargs,
        )


class SCML2024StdWorld(StdWorld):
    """The SCML-standard simulation as used in [SCML 2024](https://scml.cs.brown.edu)"""

    pass


class SCML2025StdWorld(SCML2024StdWorld):
    """The SCML-standard simulation as used in SCML 2025 (same rules as SCML 2024)"""

    pass


class SCML2026StdWorld(SCML2025StdWorld):
    """The SCML-standard simulation as used in SCML 2026 (same rules as SCML 2025)"""

    pass


SCML2027_STD_WORLD_RULES: dict[str, Any] = {
    # input units used in production leave the stock (2024: the stock only grew, so one purchase fed production forever)
    "conserve_inventory": True,
    # the unit-price range is fixed around the catalog price (2024: around the trading price, which ratcheted down)
    "price_range_anchor": "catalog",
    # +-25% around the catalog price: about 12 negotiable prices instead of about 5
    "price_range_fraction": 0.25,
    # a middle-level factory pays 0.2 x its output's catalog price per idle line per day (never trading must not pay)
    "idle_line_cost": 0.2,
    # scores use the world's private copy of each agent's utility function
    "private_scoring_ufun": True,
    # an exception in one agent does not abort the world (see SCMLBaseWorld)
    "isolate_agent_exceptions": True,
}
"""World parameters that `SCML2027StdWorld` always uses (they override anything passed)."""

SCML2027_STD_GENERATE_RULES: dict[str, Any] = {
    # no factory gets more exogenous supply or demand in a day than it has production lines
    "cap_exogenous_quantities": True,
}
"""Defaults that `SCML2027StdWorld.generate` uses unless the caller passes the parameter."""


class SCML2027StdWorld(SCML2026StdWorld):
    """The SCML-standard simulation as used in SCML 2027.

    Remarks:
        - World rules (always applied): `SCML2027_STD_WORLD_RULES`.
        - Generated-world defaults (overridable by passing the parameter to `generate`): `SCML2027_STD_GENERATE_RULES`.
        - Everything else is as in SCML 2026 (= 2024).
    """

    def __init__(self, *args, **kwargs):
        kwargs |= SCML2027_STD_WORLD_RULES
        super().__init__(*args, **kwargs)

    @classmethod
    def generate(cls, *args, **kwargs) -> dict[str, Any]:
        for k, v in SCML2027_STD_GENERATE_RULES.items():
            kwargs.setdefault(k, v)
        return super().generate(*args, **kwargs)
