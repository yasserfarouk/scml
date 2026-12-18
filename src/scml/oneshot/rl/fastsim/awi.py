"""
`FastAWI`: the part of `OneShotAWI` that observation encoders, action decoders, reward functions and the
fast partner agents read, served from a `FastSim`'s state.

Only reading is supported. The members mirror `OneShotAWI`'s semantics for perishable, same-day, two-level
worlds; the replay parity tests compare the encoded observations with those of real worlds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from negmas import make_os

from scml.oneshot.common import SYSTEM_BUYER_ID, SYSTEM_SELLER_ID, OneShotProfile

if TYPE_CHECKING:
    from .engine import FastSim

__all__ = ["FastAWI", "FastState", "FastNMI"]


class FastState:
    """The subset of `SAOState` read by the codec (one negotiation, as seen at the time of a call)."""

    __slots__ = ("step", "relative_time", "current_offer", "started", "running", "ended", "agreement")

    def __init__(self, step: int, relative_time: float, current_offer, started: bool, running: bool, agreement=None):
        self.step = step
        self.relative_time = relative_time
        self.current_offer = current_offer
        self.started = started
        self.running = running
        self.ended = not running
        self.agreement = agreement


class FastNMI:
    """The subset of `SAONMI` read by the codec."""

    __slots__ = ("outcome_space", "state", "annotation", "n_steps")

    def __init__(self, outcome_space, state: FastState, annotation: dict[str, Any], n_steps: int):
        self.outcome_space = outcome_space
        self.state = state
        self.annotation = annotation
        self.n_steps = n_steps

    @property
    def issues(self):
        return self.outcome_space.issues


class _AgentProxy:
    __slots__ = ("id", "name")

    def __init__(self, aid: str):
        self.id = self.name = aid


class FastAWI:
    """
    A read-only `OneShotAWI` look-alike for agent `index` of a `FastSim`.

    Remarks:
        - `current_offers`, `current_states` and `current_nmis` include the running negotiations only (as the
          real AWI, whose negotiation details drop ended negotiations), with the states as they are at the
          time of the agent's call.
    """

    def __init__(self, sim: FastSim, index: int):
        self._sim = sim
        self._i = index
        m = sim.market
        self._id = m.agent_ids[index]
        self.agent = _AgentProxy(self._id)
        self._level = int(m.levels[index])
        # as the real AWI: the system agents are the partners of the first and last levels
        self._suppliers = [m.agent_ids[j] for j in m.suppliers_of(index)] if self._level > 0 else [SYSTEM_SELLER_ID]
        self._consumers = [m.agent_ids[j] for j in m.consumers_of(index)] if self._level < m.n_products - 2 else [SYSTEM_BUYER_ID]
        self._profile: OneShotProfile = m.profiles[index]
        self._capacities = [int(m.n_lines[m.levels == lv].sum()) for lv in range(m.n_products - 1)]
        self._n_competitors = int((m.levels == self._level).sum()) - 1

    # ------------------------------------------------------------------ static information
    @property
    def n_products(self) -> int:
        return self._sim.market.n_products

    @property
    def n_processes(self) -> int:
        return self._sim.market.n_products - 1

    @property
    def n_steps(self) -> int:
        return self._sim.market.n_steps

    @property
    def level(self) -> int:
        return self._level

    @property
    def my_input_product(self) -> int:
        return self._level

    @property
    def my_output_product(self) -> int:
        return self._level + 1

    @property
    def is_first_level(self) -> bool:
        return self._level == 0

    @property
    def is_last_level(self) -> bool:
        return self._level == self.n_processes - 1

    @property
    def is_middle_level(self) -> bool:
        return not (self.is_first_level or self.is_last_level)

    @property
    def is_perishable(self) -> bool:
        return True

    @property
    def is_exogenous_forced(self) -> bool:
        return True

    @property
    def allow_zero_quantity(self) -> bool:
        return self._sim.market.allow_zero_quantity

    @property
    def penalties_scale(self) -> str:
        return self._sim.market.penalties_scale

    @property
    def profile(self) -> OneShotProfile:
        return self._profile

    @property
    def n_lines(self) -> int:
        return int(self._profile.n_lines)

    @property
    def production_capacities(self) -> list[int]:
        return self._capacities

    @property
    def my_suppliers(self) -> list[str]:
        return self._suppliers

    @property
    def my_consumers(self) -> list[str]:
        return self._consumers

    @property
    def my_partners(self) -> list[str]:
        return self._suppliers + self._consumers

    @property
    def n_competitors(self) -> int:
        return self._n_competitors

    @property
    def catalog_prices(self) -> np.ndarray:
        return self._sim.market.catalog_prices

    # ------------------------------------------------------------------ time
    @property
    def current_step(self) -> int:
        return self._sim.day

    @property
    def relative_time(self) -> float:
        return self._sim.day / self._sim.market.n_steps

    # ------------------------------------------------------------------ market information
    @property
    def trading_prices(self) -> np.ndarray:
        sim = self._sim
        return sim.trading_prices if sim.market.publish_trading_prices else sim.market.catalog_prices

    @property
    def exogenous_contract_summary(self) -> list[tuple[int, int]]:
        return self._sim.exogenous_summary

    # ------------------------------------------------------------------ other agents' information
    def reports_of_agent(self, aid: str) -> dict[int, Any] | None:
        """The financial reports of agent `aid` published so far (step -> `FinancialReport`), None if there is none."""
        sim = self._sim
        try:
            i = sim.market.agent_ids.index(aid)
        except ValueError:
            return None
        return dict(sim.reports[i]) or None

    @property
    def current_exogenous_input_quantity(self) -> int:
        return int(self._sim.market.ex_qin[self._i, self._sim.day])

    @property
    def current_exogenous_input_price(self) -> int:
        return int(self._sim.market.ex_pin[self._i, self._sim.day])

    @property
    def current_exogenous_output_quantity(self) -> int:
        return int(self._sim.market.ex_qout[self._i, self._sim.day])

    @property
    def current_exogenous_output_price(self) -> int:
        return int(self._sim.market.ex_pout[self._i, self._sim.day])

    @property
    def current_disposal_cost(self) -> float:
        return float(self._sim.market.disposal_costs[self._i, self._sim.day])

    @property
    def current_storage_cost(self) -> float:
        return float(self._sim.market.storage_costs[self._i, self._sim.day])

    @property
    def current_shortfall_penalty(self) -> float:
        return float(self._sim.market.shortfall_penalties[self._i, self._sim.day])

    @property
    def current_inventory_input(self) -> int:
        return 0

    @property
    def current_inventory_output(self) -> int:
        return 0

    @property
    def current_balance(self) -> float:
        return float(self._sim.balances[self._i])

    @property
    def current_score(self) -> float:
        return float(self._sim.balances[self._i] / self._sim.market.initial_balances[self._i])

    # ------------------------------------------------------------------ today's negotiations
    @property
    def current_input_issues(self):
        return self._sim.issues[self._level]

    @property
    def current_output_issues(self):
        return self._sim.issues[self._level + 1]

    @property
    def current_input_outcome_space(self):
        """The outcome space of today's negotiations to buy (as `OneShotAWI`; used by the price-aware codec)."""
        return make_os(self.current_input_issues)

    @property
    def current_output_outcome_space(self):
        """The outcome space of today's negotiations to sell (as `OneShotAWI`; used by the price-aware codec)."""
        return make_os(self.current_output_issues)

    @property
    def current_offers(self) -> dict[str, Any]:
        return self._sim.offers_for(self._i)

    @property
    def current_states(self) -> dict[str, FastState]:
        return self._sim.states_for(self._i)

    @property
    def running_states(self) -> dict[str, FastState]:
        return self._sim.states_for(self._i)

    @property
    def current_nmis(self) -> dict[str, FastNMI]:
        return self._sim.nmis_for(self._i)

    @property
    def sales(self) -> dict[str, int]:
        return self._sim.secured(self._i, selling=True)

    @property
    def supplies(self) -> dict[str, int]:
        return self._sim.secured(self._i, selling=False)

    @property
    def total_sales(self) -> int:
        return int(self._sim.sold[self._i])

    @property
    def total_supplies(self) -> int:
        return int(self._sim.bought[self._i])

    @property
    def needed_sales(self) -> int:
        if self.is_last_level:
            return 0
        x = self.current_exogenous_input_quantity + self.total_supplies - self.total_sales - self.current_exogenous_output_quantity
        return min(self.n_lines, x)

    @property
    def needed_supplies(self) -> int:
        if self.is_first_level:
            return 0
        x = self.current_exogenous_output_quantity + self.total_sales - self.total_supplies - self.current_exogenous_input_quantity
        return min(self.n_lines, x)

    @property
    def invalid_offers(self) -> list[tuple[int, str, int, str, Any]]:
        """This agent's offers discarded as invalid: (day, negotiation id, round, partner id, offer), as `OneShotAWI`."""
        return list(self._sim.invalid_offers[self._i])

    @property
    def price_range(self) -> int:
        """The maximum number of unit prices in any negotiation agenda (1: single-price worlds, ``2b + 1`` with a price
        band ``b``, 2 with the 2024-2026 rule), as `OneShotAWI.price_range`."""
        m = self._sim.market
        return 2 if m.price_rule == "two" else 2 * int(m.price_band) + 1

    def penalty_multiplier(self, is_input: bool, unit_price: float | None) -> float:
        scale = self.penalties_scale
        if scale.startswith("n"):
            return 1
        product = self.my_input_product if is_input else self.my_output_product
        if scale.startswith("t"):
            return self.trading_prices[product]
        if scale.startswith("c"):
            return self.catalog_prices[product]
        if unit_price is None:
            raise ValueError("Must pass unit price to the penalty multiplier if the scale does not start with n, t or c")
        return unit_price
