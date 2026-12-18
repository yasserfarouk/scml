"""
The static data of one fast-simulator episode, and the rules applied at the end of each day.

`FastMarket` holds what a real world fixes when it is constructed (profiles, exogenous contracts, per-day
penalties, initial balances, catalog prices) and the parameters of the rules the fast simulator applies.
It can be built from a real world (`FastMarket.from_world`, used by the parity tests) or from the config a
context generates (`FastMarket.from_context`, used for training). The parameters are always read from the
world type's defaults, the context's ``world_params`` and the generated config; none is hard-coded here.

The end-of-day rules (`day_utility`, `update_trading_prices`) mirror `OneShotUFun.from_offers` and
`SCML2024OneShotWorld.simulation_step`.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from attrs import define, field

from scml.oneshot.common import is_system_agent
from scml.oneshot.rl.single_price import PRICE_BAND_PARAM, RULESET, band_price_range, single_price_value, two_price_range

PRICE_RULES = ("single", "band", "two")
"""How a day's unit-price issue is set: one price, a band around it (2027), or the 2024-2026 rule (`two_price_range`)."""

if TYPE_CHECKING:
    from scml.oneshot.context import BaseContext
    from scml.oneshot.world import SCML2024OneShotWorld

__all__ = ["FastMarket", "day_utility", "world_parameters", "SUPPORTED_INITIATORS"]

NEGOTIATION_INITIATOR_PARAM = "negotiation_initiator"
SUPPORTED_INITIATORS = ("buyer", "seller")
"""Values of the world parameter ``negotiation_initiator`` that the fast simulator supports."""


def world_parameters(world_type: type, *dicts: dict[str, Any]) -> dict[str, Any]:
    """The constructor parameters of `world_type`: its defaults (over the MRO) updated by `dicts` in order."""
    params: dict[str, Any] = {}
    for cls in reversed(world_type.__mro__):
        init = cls.__dict__.get("__init__", None)
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            continue
        for name, p in sig.parameters.items():
            if p.default is not inspect.Parameter.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                params[name] = p.default
    for d in dicts:
        params.update(d)
    return params


def day_utility(
    inputs: Sequence[tuple[int, float]],
    outputs: Sequence[tuple[int, float]],
    ex_qin: int,
    ex_pin: float,
    ex_qout: int,
    ex_pout: float,
    production_cost: float,
    disposal_cost: float,
    shortfall_penalty: float,
    storage_cost: float,
    input_penalty_scale: float | None,
    output_penalty_scale: float | None,
    storage_penalty_scale: float | None,
    n_lines: int,
    current_balance: float,
) -> tuple[float, int, int, int]:
    """
    The utility of one day for one agent, exactly as `OneShotUFun.from_offers` computes it (perishable worlds).

    Args:
        inputs: (quantity, unit price) of each negotiated supply contract executed today.
        outputs: (quantity, unit price) of each negotiated sale contract executed today.
        ex_qin, ex_pin, ex_qout, ex_pout: today's exogenous input/output quantity and total price.
        production_cost, disposal_cost, shortfall_penalty, storage_cost: today's costs of the agent.
        input_penalty_scale, output_penalty_scale, storage_penalty_scale: penalty multipliers (None: unit prices).
        n_lines: production capacity.
        current_balance: the agent's balance before this day's profit.

    Returns:
        (utility, producible, total input quantity, total output quantity)
    """
    offers: list[tuple[int, float, bool]] = [(q, p, False) for q, p in inputs] + [(q, p, True) for q, p in outputs]
    offers.append((ex_qin, ex_pin / ex_qin if ex_qin else 0, False))
    offers.append((ex_qout, ex_pout / ex_qout if ex_qout else 0, True))
    # inputs from cheapest, outputs from most expensive (python's sort is stable, as in from_offers)
    # Tied contracts keep the order given: agreement order here, signing order in the world. When the balance
    # cannot pay for every input (going_bankrupt below), that order can change the result, so near bankruptcy
    # an agent's utility may differ from the world's.
    offers.sort(key=lambda x: -x[1] if x[2] else x[1])
    qin = qout = 0
    pin = pout = 0.0
    qin_bar, going_bankrupt = 0, current_balance < 0
    pout_bar = 0.0
    output_offers: list[tuple[int, float]] = []
    for q, p, is_output in offers:
        if is_output:
            output_offers.append((q, p))
            continue
        topay = p * q
        if not going_bankrupt and (pin + topay + q * production_cost > current_balance):
            unit_total_cost = p + production_cost
            can_buy = int((current_balance - pin) // unit_total_cost)
            qin_bar = qin + can_buy
            going_bankrupt = True
        pin += topay
        qin += q
    if not going_bankrupt:
        qin_bar = qin
    producible = min(qin_bar, n_lines)
    done_selling = False
    for q, p in output_offers:
        if not done_selling:
            if qout + q >= producible:
                can_sell = producible - qout
                done_selling = True
            else:
                can_sell = q
            pout_bar += can_sell * p
        pout += p * q
        qout += q
    producible = min(producible, qout)
    producible = min(qin, n_lines, producible)
    output_penalty = output_penalty_scale if output_penalty_scale is not None else (pout / qout if qout else 0)
    shortfall = max(0, qout - producible)
    output_penalty *= shortfall_penalty * shortfall
    disposal = input_penalty_scale if input_penalty_scale is not None else (pin / qin if qin else 0)
    disposal *= disposal_cost * max(0, qin - producible)
    storage = storage_penalty_scale if storage_penalty_scale is not None else (pin / qin if qin else 0)
    storage *= storage_cost * max(0, qin - producible)
    # OneShotUFun.from_aggregates
    u = pout_bar - pin - production_cost * producible - disposal - output_penalty - storage
    return u, producible, qin, qout


@define
class FastMarket:
    """
    The static data of one episode and the rule parameters (see the module docstring).

    Remarks:
        - Agents are indexed in the world's order; level-0 agents sell the intermediate product to level-1 agents.
        - `rl_indices` are the indices of the agents controlled by RL policies (empty for a market of partners
          only), in the order of the context's placeholders; `rl_index` is the first one (None if there is none).
        - `price_band` is the price band ``b`` (world parameter ``price_band``): the price issue of a
          day is ``(max(1, v - b), v + b)`` around the single price ``v`` (`price_ranges`).
        - `price_rule` (`PRICE_RULES`): ``"band"`` with a positive band, ``"single"`` for one price per day, ``"two"``
          for the 2024-2026 rule (``(max(1, ceil(p) - 1), max(1, ceil(p)))`` of the trading price ``p``).
        - `negotiation_initiator` is the side that moves first in every negotiation (world parameter
          ``negotiation_initiator``): ``"buyer"`` or ``"seller"`` (``"random"`` is not supported).
    """

    ruleset: str
    agent_ids: list[str]
    controller_types: list[type | None]
    controller_params: list[dict[str, Any]]
    profiles: list[Any]
    levels: np.ndarray
    n_lines: np.ndarray
    costs: np.ndarray
    initial_balances: np.ndarray
    disposal_costs: np.ndarray
    storage_costs: np.ndarray
    shortfall_penalties: np.ndarray
    ex_qin: np.ndarray
    ex_pin: np.ndarray
    ex_qout: np.ndarray
    ex_pout: np.ndarray
    exogenous_summary: np.ndarray
    catalog_prices: np.ndarray
    n_steps: int
    neg_n_steps: int
    quantity_range: tuple[int, int]
    trading_price_discount: float
    catalog_quantities: np.ndarray
    penalties_scale: str
    bankruptcy_limit: float
    penalize_bankrupt_for_future_contracts: bool
    publish_trading_prices: bool
    publish_exogenous_summary: bool
    allow_zero_quantity: bool
    rl_indices: tuple[int, ...] = ()
    params: dict[str, Any] = field(factory=dict)
    price_band: int = 0
    price_rule: str = "single"
    negotiation_initiator: str = "buyer"
    financial_report_period: int = 5

    @property
    def rl_index(self) -> int | None:
        """The first controlled agent (None if there is none)."""
        return self.rl_indices[0] if self.rl_indices else None

    @property
    def n_agents(self) -> int:
        return len(self.agent_ids)

    @property
    def n_products(self) -> int:
        return len(self.catalog_prices)

    def suppliers_of(self, i: int) -> list[int]:
        """Agents selling to agent `i` (world order)."""
        return [j for j in range(self.n_agents) if self.levels[j] == self.levels[i] - 1]

    def consumers_of(self, i: int) -> list[int]:
        """Agents buying from agent `i` (world order)."""
        return [j for j in range(self.n_agents) if self.levels[j] == self.levels[i] + 1]

    def single_prices(self, trading_prices: np.ndarray) -> np.ndarray:
        """The single price of each product for a day starting with these trading prices."""
        source = trading_prices if self.publish_trading_prices else self.catalog_prices
        return np.asarray([single_price_value(p) for p in source], dtype=int)

    def price_ranges(self, trading_prices: np.ndarray) -> np.ndarray:
        """The (min, max) unit price of each product for a day starting with these trading prices (shape: products x 2)."""
        source = trading_prices if self.publish_trading_prices else self.catalog_prices
        if self.price_rule == "two":
            return np.asarray([two_price_range(p) for p in source], dtype=int).reshape(-1, 2)
        return np.asarray([band_price_range(p, self.price_band) for p in source], dtype=int).reshape(-1, 2)

    # ------------------------------------------------------------------ construction

    @classmethod
    def _check_initiator(cls, params: dict[str, Any]) -> None:
        initiator = params.get(NEGOTIATION_INITIATOR_PARAM, "buyer")
        if initiator not in SUPPORTED_INITIATORS:
            raise ValueError(
                f"The fast simulator supports negotiation_initiator {SUPPORTED_INITIATORS} only (got {initiator!r}): use the standard simulator"
            )

    @classmethod
    def _check(cls, params: dict[str, Any]) -> None:
        if not params.get("perishable", True):
            raise ValueError("The fast simulator supports perishable (OneShot) worlds only")
        if params.get("horizon", 0) or not params.get("one_time_per_negotiation", True):
            raise ValueError("The fast simulator supports same-day negotiations only (horizon == 0)")
        if params.get("price_multiplier", 0) or params.get("price_range_fraction", 0):
            # the price issue is replaced by a single price (or the band around it) anyway; nothing to check
            pass
        cls._check_initiator(params)
        if int(params.get(PRICE_BAND_PARAM, 0) or 0) < 0:
            raise ValueError(f"The price band must not be negative (got {params.get(PRICE_BAND_PARAM)})")

    @classmethod
    def from_context(
        cls,
        context: BaseContext,
        rl_index: int | None = None,
        rng: np.random.Generator | None = None,
        placeholder_type: type | None = None,
        rl_indices: tuple[int, ...] | None = None,
    ) -> FastMarket:
        """
        Generates a market from ``context.make_config()`` (same distribution of worlds as the context).

        Args:
            context: A single-price or price-band context (see `make_single_price_context` / `make_price_band_context`).
            rl_index: A single agent the RL policy controls (shortcut for ``rl_indices=(rl_index,)``).
            rng: Random generator for the per-day penalty noise (the world uses numpy's global generator). If not given
                 and the context has a ``construction_seed`` (e.g. a `BilateralContext` with ``repeat_world``), the
                 noise is drawn from that seed.
            placeholder_type: If given, the context's placeholder agents become agents of this type and
                              there is no RL agent (unless `rl_index`/`rl_indices` are given).
            rl_indices: The agents (world order indices) controlled by RL policies. If None (and no
                        `rl_index`), every placeholder agent of the context, in the order of
                        ``context.placeholder_types`` honouring ``context.placeholder_levels`` (as `OneShotMAEnv`
                        maps ``agent_0``, ``agent_1``, ...).
        """
        if rl_index is not None:
            if rl_indices is not None:
                raise ValueError("Pass rl_index or rl_indices, not both")
            rl_indices = (rl_index,)
        config = context.make_config()
        # the world type's rules (`world_rules`) apply to the parameters that are not passed, as in the world
        rules = getattr(context.world_type, "world_rules", None) or {}
        params = world_parameters(context.world_type, dict(rules), getattr(context, "world_params", {}) or {}, config)
        cls._check(params)
        from scml.oneshot.rl.single_price import is_price_band_context, is_single_price_context, is_two_price_context

        if is_two_price_context(context):
            params["__price_rule"] = "two"
        elif not (is_single_price_context(context) or is_price_band_context(context)):
            raise ValueError("The fast simulator supports single-price, price-band and 2024-2026 (two-price) OneShot worlds only")
        profiles = list(config["profiles"])
        len(profiles)
        n_steps = int(params["n_steps"])
        types: list[type | None] = []
        cparams: list[dict[str, Any]] = []
        placeholders = tuple(getattr(context, "placeholder_types", ()) or ())
        for t, p in zip(config["agent_types"], config["agent_params"], strict=True):
            p = dict(p or {})
            ctype = p.pop("controller_type", t)
            # an adapter's parameters: the controller's own ones are under "controller_params"
            p = dict(p.get("controller_params") or {}) if "controller_params" in p or ctype is not t else p
            if placeholders and issubclass(ctype, placeholders) and placeholder_type is not None:
                ctype = placeholder_type
            types.append(ctype)
            cparams.append(p)
        if rl_indices is None:
            rl_indices = () if placeholder_type is not None else _placeholder_order(context, types, profiles)
        rl_indices = tuple(int(i) for i in rl_indices)
        for i in rl_indices:
            types[i] = None
        ids = [f"{i:02}{_abbreviation(t)}@{profiles[i].level}" for i, t in enumerate(types)]
        exogenous = config.get("exogenous_contracts", ())
        seed = getattr(context, "construction_seed", None)
        if seed is None or rng is not None:
            return cls._make(ids, types, cparams, profiles, params, exogenous, n_steps, rl_indices, rng)
        # contexts repeating one world create every world from the same random state (as its worlds)
        from scml.oneshot.context import seed_construction
        from scml.selfplay import preserved_random_state

        with preserved_random_state():
            seed_construction(seed)
            return cls._make(ids, types, cparams, profiles, params, exogenous, n_steps, rl_indices, rng)

    @classmethod
    def from_world(cls, world: SCML2024OneShotWorld, rl_id: str | None = None, rl_ids: tuple[str, ...] | None = None) -> FastMarket:
        """Copies the static data of a real world (before it runs) and its parameters.

        Args:
            world: The world.
            rl_id: The agent controlled by an RL policy (shortcut for ``rl_ids=(rl_id,)``).
            rl_ids: The agents controlled by RL policies (in this order).
        """
        if rl_id is not None:
            if rl_ids is not None:
                raise ValueError("Pass rl_id or rl_ids, not both")
            rl_ids = (rl_id,)
        rl_ids = tuple(rl_ids or ())
        agent_ids = [aid for aid in world.agents if not is_system_agent(aid)]
        n_steps = world.n_steps
        profiles = [world.agent_profiles[aid] for aid in agent_ids]
        params = dict(world.info)
        for k in (
            "trading_price_discount",
            "catalog_quantities",
            "penalties_scale",
            "penalize_bankrupt_for_future_contracts",
            "publish_trading_prices",
            "publish_exogenous_summary",
            "allow_zero_quantity",
            "quantity_multiplier",
        ):
            params[k] = getattr(world, k)
        params["neg_n_steps"] = world.neg_n_steps
        params["financial_report_period"] = world.financial_reports_period
        params["bankruptcy_limit_abs"] = world.bankruptcy_limit
        params["initial_balance"] = [world.initial_balances[aid] for aid in agent_ids]
        params["catalog_prices"] = np.asarray(world.catalog_prices)
        params[PRICE_BAND_PARAM] = int(getattr(world, PRICE_BAND_PARAM, 0) or 0)
        params[NEGOTIATION_INITIATOR_PARAM] = getattr(world, NEGOTIATION_INITIATOR_PARAM, "buyer")
        cls._check_initiator(params)
        from scml.oneshot.rl.single_price import is_two_price_world

        if params[PRICE_BAND_PARAM] <= 0 and not getattr(world, "single_price", False):
            if not is_two_price_world(world):
                raise ValueError("The fast simulator supports single-price, price-band and 2024-2026 (two-price) OneShot worlds only")
            params["__price_rule"] = "two"
        types = [type(world.agents[aid]._obj) if aid not in rl_ids else None for aid in agent_ids]  # type: ignore[attr-defined]
        rl_indices = tuple(agent_ids.index(a) for a in rl_ids)
        index = {aid: i for i, aid in enumerate(agent_ids)}
        market = cls._make(agent_ids, types, [{} for _ in agent_ids], profiles, params, (), n_steps, rl_indices, None)
        # exact per-day penalties and exogenous contracts of this world
        for aid, i in index.items():
            market.disposal_costs[i] = world.agent_disposal_cost[aid]
            market.storage_costs[i] = world.agent_storage_cost[aid]
            market.shortfall_penalties[i] = world.agent_shortfall_penalty[aid]
        for s, contracts in world.exogenous_contracts.items():
            if s >= n_steps:
                continue
            for c in contracts:
                q, p, product = c.agreement["quantity"], c.agreement["unit_price"], c.annotation["product"]
                seller, buyer = c.annotation["seller"], c.annotation["buyer"]
                if buyer in index:
                    market.ex_qin[index[buyer], s] += q
                    market.ex_pin[index[buyer], s] += q * p
                if seller in index:
                    market.ex_qout[index[seller], s] += q
                    market.ex_pout[index[seller], s] += q * p
                market.exogenous_summary[s, product, 0] += q
                market.exogenous_summary[s, product, 1] += q * p
        return market

    @classmethod
    def _make(
        cls,
        ids: list[str],
        types: list[type | None],
        cparams: list[dict[str, Any]],
        profiles: list[Any],
        params: dict[str, Any],
        exogenous: Any,
        n_steps: int,
        rl_indices: tuple[int, ...],
        rng: np.random.Generator | None,
    ) -> FastMarket:
        n = len(profiles)
        levels = np.asarray([p.level for p in profiles], dtype=int)
        if levels.max() > 1:
            raise ValueError("The fast simulator supports two-level (single process pair) worlds only")
        n_lines = np.asarray([p.n_lines for p in profiles], dtype=int)
        catalog = np.asarray(params["catalog_prices"], dtype=float)
        n_products = len(catalog)
        initial = np.asarray(_as_array(params.get("initial_balance", 1000), n), dtype=int)
        if "bankruptcy_limit_abs" in params:
            limit = params["bankruptcy_limit_abs"]
        else:
            b = params.get("bankruptcy_limit", 0.0)
            limit = -b if isinstance(b, int) else -int(0.5 + b * initial.mean())
        normal = rng.standard_normal if rng is not None else np.random.randn

        def noisy(mean: float, dev: float) -> np.ndarray:
            return np.abs(normal(n_steps) * dev + mean)

        disposal = np.zeros((n, n_steps))
        storage = np.zeros((n, n_steps))
        shortfall = np.zeros((n, n_steps))
        for i, p in enumerate(profiles):  # same order of draws as the world
            disposal[i] = noisy(p.disposal_cost_mean, p.disposal_cost_dev)
            storage[i] = noisy(p.storage_cost_mean, p.storage_cost_dev)
            shortfall[i] = noisy(p.shortfall_penalty_mean, p.shortfall_penalty_dev)
        ex = {k: np.zeros((n, n_steps), dtype=np.int64) for k in ("qin", "pin", "qout", "pout")}
        summary = np.zeros((n_steps, n_products, 2))
        for c in exogenous:
            if c.time >= n_steps:
                continue
            q, p = int(c.quantity), int(c.unit_price)
            if c.buyer >= 0:
                ex["qin"][c.buyer, c.time] += q
                ex["pin"][c.buyer, c.time] += q * p
            if c.seller >= 0:
                ex["qout"][c.seller, c.time] += q
                ex["pout"][c.seller, c.time] += q * p
            summary[c.time, c.product, 0] += q
            summary[c.time, c.product, 1] += q * p
        max_n_lines = int(n_lines.max())
        allow_zero = bool(params.get("allow_zero_quantity", False))
        qrange = (int(not allow_zero), max(1, int(max_n_lines * params.get("quantity_multiplier", 1.0) + 0.5)))
        return cls(
            ruleset=RULESET,
            agent_ids=list(ids),
            controller_types=list(types),
            controller_params=list(cparams),
            profiles=list(profiles),
            levels=levels,
            n_lines=n_lines,
            costs=np.asarray([p.cost for p in profiles], dtype=float),
            initial_balances=initial,
            disposal_costs=disposal,
            storage_costs=storage,
            shortfall_penalties=shortfall,
            ex_qin=ex["qin"],
            ex_pin=ex["pin"],
            ex_qout=ex["qout"],
            ex_pout=ex["pout"],
            exogenous_summary=summary,
            catalog_prices=catalog,
            n_steps=n_steps,
            neg_n_steps=int(params.get("neg_n_steps", 20)),
            quantity_range=qrange,
            trading_price_discount=float(params.get("trading_price_discount", 0.9)),
            catalog_quantities=np.asarray(_as_array(params.get("catalog_quantities", 50), n_products), dtype=float),
            penalties_scale=str(params.get("penalties_scale", "trading")),
            bankruptcy_limit=limit,
            penalize_bankrupt_for_future_contracts=bool(params.get("penalize_bankrupt_for_future_contracts", True)),
            publish_trading_prices=bool(params.get("publish_trading_prices", True)),
            publish_exogenous_summary=bool(params.get("publish_exogenous_summary", True)),
            allow_zero_quantity=allow_zero,
            rl_indices=tuple(rl_indices),
            params=params,
            price_band=int(params.get(PRICE_BAND_PARAM, 0) or 0),
            price_rule="band" if int(params.get(PRICE_BAND_PARAM, 0) or 0) > 0 else params.get("__price_rule", "single"),
            negotiation_initiator=str(params.get(NEGOTIATION_INITIATOR_PARAM, "buyer")),
            financial_report_period=_report_period(params.get("financial_report_period", 5), n_steps),
        )

    def penalty_scales(self, i: int, trading_prices: np.ndarray) -> tuple[float | None, float | None]:
        """(input, output) penalty multipliers of agent `i` (as `OneShotAWI.penalty_multiplier`)."""
        scale = self.penalties_scale
        inp, out = int(self.levels[i]), int(self.levels[i]) + 1
        if scale.startswith("n"):
            return 1.0, 1.0
        if scale.startswith("t"):
            tp = trading_prices if self.publish_trading_prices else self.catalog_prices
            return float(tp[inp]), float(tp[out])
        if scale.startswith("c"):
            return float(self.catalog_prices[inp]), float(self.catalog_prices[out])
        return None, None


def _placeholder_order(context: Any, types: list[type | None], profiles: list[Any]) -> tuple[int, ...]:
    """The agents that replace the context's placeholders, in placeholder order (as `OneShotMAEnv._match_agents`)."""
    placeholders = tuple(getattr(context, "placeholder_types", ()) or ())
    levels = getattr(context, "placeholder_levels", None)
    if levels is not None and len(levels) != len(placeholders):
        levels = None
    remaining = [i for i, t in enumerate(types) if t is not None and placeholders and issubclass(t, placeholders)]
    order: list[int] = []
    for k, t in enumerate(placeholders):
        for i in remaining:
            if types[i] is not t:
                continue
            if levels is not None and levels[k] >= 0 and profiles[i].level != levels[k]:
                continue
            break
        else:
            continue
        remaining.remove(i)
        order.append(i)
    return tuple(order)


def _as_array(x: Any, n: int) -> np.ndarray:
    if isinstance(x, (int, float, np.integer, np.floating)):
        return np.full(n, x)
    return np.asarray(x)


def _abbreviation(t: type | None) -> str:
    if t is None:
        return "RL"
    s2 = t.__name__.replace("Agent", "").replace("OneShot", "")
    s = "".join(c for c in s2 if c.isupper())[:3]
    return s if len(s) >= 2 else s2[:2]


def _report_period(period: float, n_steps: int) -> int:
    """The days between financial reports, as the world computes it (a value below 1 is a fraction of the days)."""
    return max(1, int(period) if period >= 1 else int(0.5 + period * n_steps))
