from typing import Any, ClassVar

from scml.oneshot.world import PLACEHOLDER_AGENT_PREFIX, SCMLBaseWorld, apply_world_rules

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
    "SCML2027_STD_TOURNAMENT_SIZE",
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
        conserve_inventory: bool = True,
        price_range_anchor: str = "trading",
        idle_line_cost_fraction: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            conserve_inventory: If `True` (default), input units taken from storage for production are removed
                                from the inventory, as the rules always required. `False` only reproduces results
                                of the old, buggy simulator, in which the input inventory never went down: units
                                produced from stock were never removed from it.
            price_range_anchor: The price around which the negotiated unit-price range
                                (+-`price_range_fraction`) is built. "trading" (default, SCML 2024 behaviour)
                                uses the current trading price, so the range drifts with past agreements;
                                "catalog" keeps it fixed around the catalog price (rounded, not truncated).
            idle_line_cost_fraction: Daily cost of every production line left idle, as a fraction of the catalog
                            price of the factory's output product. The default (0) keeps the SCML 2024 behaviour in
                            which a factory that never trades keeps its balance unchanged. Only middle-level
                            factories (neither first nor last process) are charged: first- and last-level factories
                            have exogenous contracts and cannot run more lines than those allow. Bankrupt factories
                            are not charged. Each factory's resulting cost per idle line per day, in money, is in its
                            profile (`awi.profile.idle_line_cost`).
        """
        if idle_line_cost_fraction < 0:
            raise ValueError(f"idle_line_cost_fraction must be non-negative (got {idle_line_cost_fraction})")
        if price_range_anchor not in ("trading", "catalog"):
            raise ValueError(f"price_range_anchor must be 'trading' or 'catalog' (got {price_range_anchor})")
        self.conserve_inventory = conserve_inventory
        self.price_range_anchor = price_range_anchor
        self.idle_line_cost_fraction = idle_line_cost_fraction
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
        self.bulletin_board.record("settings", self.idle_line_cost_fraction, "idle_line_cost_fraction")
        if self.info is not None:
            self.info["idle_line_cost_fraction"] = self.idle_line_cost_fraction
            self.info["conserve_inventory"] = self.conserve_inventory
            self.info["price_range_anchor"] = self.price_range_anchor

    def _idle_line_cost(self, profile):
        """Only middle-level factories pay for idle lines: the fraction times the output's catalog price."""
        middle = profile.input_product > 0 and profile.output_product < self.n_products - 1
        if not middle:
            return 0.0
        return self.idle_line_cost_fraction * float(self.catalog_prices[profile.output_product])

    def _make_issues(self, product):
        unit_price, time, quantity = super()._make_issues(product)
        if (
            getattr(self, "price_range_anchor", "trading") == "catalog"
            and self.price_range_fraction > 1e-6
            and getattr(self, "price_band", 0) <= 0
        ):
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
        if not conserve and self.idle_line_cost_fraction <= 0:
            return result
        for aid, profile in self.agent_profiles.items():
            if not self.penalize_bankrupt_for_future_contracts and self.is_bankrupt[aid]:
                continue
            producible = int(round(self._productivity[aid] * profile.n_lines))
            if conserve:
                # stock at the end of the day = stock at its start + what was received - what was used in production
                self._inventory_input[aid] = max(0, before[aid] + bought[aid] - producible)
            if profile.idle_line_cost > 0 and not self.is_bankrupt[aid] and self._profits[aid]:
                self._profits[aid][-1] -= profile.idle_line_cost * max(0, profile.n_lines - producible)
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
    # the unit-price range is fixed around the catalog price (2024: around the trading price, which ratcheted down)
    "price_range_anchor": "catalog",
    # unit prices within +-15% of the catalog price
    "price_range_fraction": 0.15,
    # a middle-level factory pays 0.2 x its output's catalog price per idle line per day (never trading must not pay)
    "idle_line_cost_fraction": 0.2,
    # scores use the world's private copy of each agent's utility function
    "private_scoring_ufun": True,
    # an exception in one agent does not abort the world (see SCMLBaseWorld)
    "isolate_agent_exceptions": True,
}
"""World parameters of `SCML2027StdWorld` (a parameter passed with another value replaces the rule's, with a
`WorldRuleOverrideWarning`; see `scml.oneshot.world.apply_world_rules`)."""

SCML2027_STD_TOURNAMENT_SIZE: dict[str, Any] = {
    "n_processes": (2, 4),
    "n_agents_per_process": (3, 5),
}
"""Ranges (inclusive) of the number of levels and of factories per level of SCML 2027 Std tournament worlds: the
defaults of `SCML2027StdWorld.generate` (through `SCML2027_STD_GENERATE_RULES`) and used by `scml.utils.anac2027_std`,
the year-2027 Std contexts and Std self-play (see `scml.oneshot.context.year_world_size`)."""

SCML2027_STD_GENERATE_RULES: dict[str, Any] = {
    # the tournament world size: SCML2027_STD_TOURNAMENT_SIZE levels and factories per level
    **SCML2027_STD_TOURNAMENT_SIZE,
    # no factory gets more exogenous supply or demand in a day than it has production lines
    "cap_exogenous_quantities": True,
    # production cost per factory drawn from this range (scaled by the level as in 2024; 2024: (1, 4))
    "production_costs": (2, 3),
    # mean markup per level drawn from this range (2024: (0.1, 0.2))
    "profit_means": (0.45, 0.55),
    # std. dev. 0.02 of the markup at every level (a range: `make_array` truncates a scalar to an int, so the 2024
    # default 0.05 gives 0)
    "profit_stddevs": (0.02, 0.02),
}
"""Defaults that `SCML2027StdWorld.generate` uses unless the caller passes the parameter.

A tuple (a, b) is a range drawn per factory (``production_costs``) or per level (``profit_means``,
``profit_stddevs``)."""


class SCML2027StdWorld(SCML2026StdWorld):
    """The SCML-standard simulation as used in SCML 2027.

    Remarks:
        - World rules: `SCML2027_STD_WORLD_RULES` (a parameter passed to the world or to `generate` with another value
          replaces the rule's, with a `WorldRuleOverrideWarning`).
        - Generated-world defaults (overridable by passing the parameter to `generate`): `SCML2027_STD_GENERATE_RULES`.
        - Everything else is as in SCML 2026 (= 2024).
    """

    world_rules: ClassVar[dict[str, Any]] = SCML2027_STD_WORLD_RULES
    """World parameters used unless passed (see `scml.oneshot.world.apply_world_rules`). Rule variants replace it in a
    subclass."""
    generate_rules: ClassVar[dict[str, Any]] = SCML2027_STD_GENERATE_RULES
    """Defaults of `generate` (overridable by passing the parameter). Rule variants replace it in a subclass."""
    tournament_size: ClassVar[dict[str, Any]] = SCML2027_STD_TOURNAMENT_SIZE
    """Levels and factories per level of the year's tournament worlds (see `scml.oneshot.context.year_world_size`)."""

    def __init__(self, *args, **kwargs):
        kwargs = apply_world_rules(type(self), kwargs, warn=True, stacklevel=2)
        super().__init__(*args, **kwargs)

    @classmethod
    def generate(cls, *args, **kwargs) -> dict[str, Any]:
        for k, v in cls.generate_rules.items():
            kwargs.setdefault(k, v)
        return super().generate(*args, **kwargs)
