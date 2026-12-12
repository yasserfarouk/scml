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
        **kwargs,
    ):
        """
        Args:
            conserve_inventory: If `True`, input units taken from storage for production are removed from
                                the inventory (stock is conserved). The default (`False`) keeps the SCML 2024
                                behaviour in which the input inventory only grows: units produced from stock
                                are never removed from it.
        """
        self.conserve_inventory = conserve_inventory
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
        if self.info is not None:
            self.info["conserve_inventory"] = self.conserve_inventory

    def simulation_step(self, stage=0):
        if stage == 0 or self.perishable or not self.conserve_inventory:
            return super().simulation_step(stage)
        before = {aid: self._inventory_input[aid] for aid in self.agent_profiles}
        bought = {aid: self._input_quantity[aid] for aid in self.agent_profiles}
        result = super().simulation_step(stage)
        for aid, profile in self.agent_profiles.items():
            if not self.penalize_bankrupt_for_future_contracts and self.is_bankrupt[aid]:
                continue
            producible = int(round(self._productivity[aid] * profile.n_lines))
            # stock at the end of the day = stock at its start + what was received - what was used in production
            self._inventory_input[aid] = max(0, before[aid] + bought[aid] - producible)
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


class SCML2027StdWorld(SCML2026StdWorld):
    """The SCML-standard simulation as used in SCML 2027 (same rules as SCML 2026)"""

    pass
