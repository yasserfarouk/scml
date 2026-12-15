"""Helpers for placement experiments and for worlds fully populated by a single strategy.

This module works for OneShot and Std worlds (any subclass of `SCMLBaseWorld`, including
the year classes such as `SCML2024OneShotWorld`, `SCML2027OneShotWorld`, `SCML2024StdWorld`
and `SCML2027StdWorld`). The same functions are also available as class methods of the
world classes (`World.single_strategy_config`, `World.single_strategy`, `World.centralized`,
`World.replace_agents_at`).

Placement inspection:
    - `agent_levels`: the level of every factory in a config or world.
    - `agent_indices_at_level`: the factory indices at one level.
    - `placement`: (type name, level) for every factory.

Single strategy worlds (one strategy controls *every* factory, no built-in fillers):
    - Per-factory copies (self-play): `single_strategy_config`, `single_strategy_world`.
    - Centralized (one controller decides for all factories): `centralized_config`,
      `centralized_world` with a `scml.oneshot.centralized.CentralizedController`.
    - `AllFactoriesContext`: a context whose worlds have a placeholder in every factory
      (useful for RL/MARL environments that control all factories).
    - `all_factories_metrics`: welfare, profit, contracts, shortfall/disposal/storage totals.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from attr import define, field
from negmas.helpers import get_class, get_full_type_name, instantiate
from negmas.helpers.strings import unique_name

from scml.oneshot.centralized import CentralizedController, CentralizedProxy
from scml.oneshot.common import is_system_agent
from scml.oneshot.context import BaseContext, ContextParams
from scml.oneshot.world import SCMLBaseWorld

if TYPE_CHECKING:
    from scml.oneshot.agent import OneShotAgent

__all__ = [
    "agent_levels",
    "agent_indices_at_level",
    "placement",
    "single_strategy_config",
    "single_strategy_world",
    "centralized_config",
    "centralized_world",
    "all_factories_metrics",
    "AllFactoriesContext",
]

_FORBIDDEN_SINGLE = ("agent_types", "random_agent_types")


def agent_levels(config_or_world: dict[str, Any] | SCMLBaseWorld) -> list[int]:
    """The production level of every factory (non-system agent), in config/world order."""
    if isinstance(config_or_world, dict):
        return [int(p.level) for p in config_or_world["profiles"]]
    world = config_or_world
    return [int(world.agent_profiles[aid].level) for aid in world.non_system_agent_ids]


def agent_indices_at_level(config_or_world: dict[str, Any] | SCMLBaseWorld, level: int) -> list[int]:
    """Indices (in config order, which is also the world's agent order) of the factories at `level`."""
    return [i for i, lvl in enumerate(agent_levels(config_or_world)) if lvl == level]


def placement(config_or_world: dict[str, Any] | SCMLBaseWorld) -> list[tuple[str, int]]:
    """The full type name of the strategy and the level of every factory, in config/world order."""
    levels = agent_levels(config_or_world)
    if isinstance(config_or_world, dict):
        types = [get_full_type_name(get_class(p["controller_type"])) for p in config_or_world["agent_params"]]
    else:
        world = config_or_world
        types = [get_full_type_name(type(world.agents[aid]._obj)) for aid in world.non_system_agent_ids]  # type: ignore
    return list(zip(types, levels, strict=True))


def single_strategy_config(
    world_type: type[SCMLBaseWorld],
    agent_type: type[OneShotAgent] | str,
    params: dict[str, Any] | None = None,
    **generate_kwargs,
) -> dict[str, Any]:
    """A world configuration in which every factory runs its own instance of `agent_type`.

    Args:
        world_type: The world class (e.g. `SCML2024OneShotWorld`, `SCML2027StdWorld`).
        agent_type: The strategy (agent class or full class name) to run in every factory.
        params: Constructor parameters of `agent_type` (each factory gets its own copy).
        **generate_kwargs: Passed to `world_type.generate` (e.g. `n_steps`, `n_processes`,
                           `n_agents_per_process`, `agent_processes`).

    Returns:
        A config to pass to `world_type(**config)`. `config["info"]["single_strategy"]` holds the
        strategy's type name.

    Raises:
        ValueError: if `agent_types` or `random_agent_types` is passed, or if the resulting config does
                    not have `agent_type` in every factory.
    """
    bad = [k for k in _FORBIDDEN_SINGLE if k in generate_kwargs]
    if bad:
        raise ValueError(f"Cannot pass {bad} to a single strategy world: the strategy is `agent_type`")
    agent_params = {"controller_params": dict(params)} if params else {}
    config = world_type.generate(agent_type, agent_params=agent_params, **generate_kwargs)
    name = get_full_type_name(get_class(agent_type))
    found = {get_full_type_name(get_class(p["controller_type"])) for p in config["agent_params"]}
    if found != {name}:
        raise ValueError(f"Expected every factory to run {name} but found {found}")
    config["info"]["single_strategy"] = name
    return config


def _check_single(world: SCMLBaseWorld, agent_type: type) -> None:
    others = [aid for aid in world.non_system_agent_ids if type(world.agents[aid]._obj) is not agent_type]  # type: ignore
    if others:
        raise ValueError(f"Factories {others} do not run {agent_type.__name__}")


def single_strategy_world(
    world_type: type[SCMLBaseWorld],
    agent_type: type[OneShotAgent] | str,
    params: dict[str, Any] | None = None,
    world_params: dict[str, Any] | None = None,
    **generate_kwargs,
) -> SCMLBaseWorld:
    """A world in which every factory runs its own instance of `agent_type` (self-play).

    Args:
        world_type: The world class.
        agent_type: The strategy for every factory.
        params: Constructor parameters of `agent_type` (each factory gets its own copy).
        world_params: Extra parameters passed to the world constructor only (e.g. `sync_calls`,
                      `one_offer_per_step`, `name`).
        **generate_kwargs: Passed to `world_type.generate`.
    """
    config = single_strategy_config(world_type, agent_type, params, **generate_kwargs)
    world = world_type(**(config | (world_params or {})))
    _check_single(world, get_class(agent_type))
    return world


def centralized_config(
    world_type: type[SCMLBaseWorld],
    proxy_type: type[CentralizedProxy] | str = CentralizedProxy,
    **generate_kwargs,
) -> dict[str, Any]:
    """A world configuration with a `CentralizedProxy` in every factory (see `centralized_world`)."""
    proxy = get_class(proxy_type)
    if not issubclass(proxy, CentralizedProxy):
        raise ValueError(f"{proxy} is not a CentralizedProxy")
    config = single_strategy_config(world_type, proxy, **generate_kwargs)
    config["info"]["centralized"] = True
    return config


def centralized_world(
    world_type: type[SCMLBaseWorld],
    controller: CentralizedController | type[CentralizedController] | str,
    controller_params: dict[str, Any] | None = None,
    proxy_type: type[CentralizedProxy] | str = CentralizedProxy,
    world_params: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    **generate_kwargs,
) -> SCMLBaseWorld:
    """A world in which ONE controller decides for every factory.

    Args:
        world_type: The world class.
        controller: A `CentralizedController` instance, or its class (or class name) to instantiate with
                    `controller_params`. The controller is available as `world.controller` afterwards.
        controller_params: Constructor parameters when `controller` is a class.
        proxy_type: The proxy agent placed in every factory.
        world_params: Extra parameters passed to the world constructor only.
        config: A config from `centralized_config` to use instead of generating one.
        **generate_kwargs: Passed to `world_type.generate` (ignored when `config` is given).
    """
    if not isinstance(controller, CentralizedController):
        controller = instantiate(controller, **(controller_params or {}))
    elif controller_params:
        raise ValueError("controller_params can only be used when controller is a class")
    if config is None:
        config = centralized_config(world_type, proxy_type, **generate_kwargs)
    world = world_type(**(config | (world_params or {})))
    controller.attach(world, require_all=True)  # type: ignore
    world.controller = controller  # type: ignore
    return world


def _sum_stat(world: SCMLBaseWorld, prefix: str, ids: list[str]) -> float:
    return float(sum(sum(world.stats.get(f"{prefix}_{aid}", [])) for aid in ids))


def all_factories_metrics(world: SCMLBaseWorld) -> dict[str, Any]:
    """Market-level metrics for a world in which one strategy controls every factory.

    All money values are in the world's money units (not normalized by initial balances).

    Returns:
        A dict with:

        - `n_factories`, `n_steps`, `n_bankrupt`.
        - `total_profit`: sum over factories of (final balance - initial balance). This is the market welfare.
        - `mean_profit`, `min_profit`, `max_profit`: per factory statistics of the same.
        - `total_score`, `mean_score`: sum/mean of the world's (normalized) scores (what `world.welfare()` sums).
        - `relative_welfare`: `total_profit` divided by the generator's expected welfare (if known).
        - `n_negotiated_contracts`, `negotiated_quantity`, `negotiated_value`: signed contracts between factories.
        - `n_exogenous_contracts`, `exogenous_quantity`: contracts with the exogenous market.
        - `agreement_fraction`: fraction of negotiations that ended with a signed contract.
        - `shortfall_quantity`, `shortfall_penalty`, `disposal_cost`, `storage_cost`: totals over factories and days.
        - `inventory_penalized`: total quantity left unused (penalized) at the end of days.
    """
    ids = [aid for aid in world.non_system_agent_ids if not is_system_agent(aid)]
    profits = [float(world.current_balance(aid) - world.initial_balances[aid]) for aid in ids]  # type: ignore
    scores = world.scores()
    negotiated = world.negotiated_contract_records
    exogenous = world.exogenous_contract_records
    expected = world.info.get("expected_welfare", None) if world.info else None
    total_profit = float(sum(profits))
    return {
        "n_factories": len(ids),
        "n_steps": world.n_steps,
        "n_bankrupt": int(sum(bool(world.is_bankrupt.get(aid, False)) for aid in ids)),
        "total_profit": total_profit,
        "mean_profit": float(np.mean(profits)) if profits else 0.0,
        "min_profit": float(min(profits)) if profits else 0.0,
        "max_profit": float(max(profits)) if profits else 0.0,
        "total_score": float(sum(scores[aid] for aid in ids)),
        "mean_score": float(np.mean([scores[aid] for aid in ids])) if ids else 0.0,
        "relative_welfare": (total_profit / expected) if expected else None,
        "n_negotiated_contracts": len(negotiated),
        "negotiated_quantity": int(sum(c["quantity"] for c in negotiated)),
        "negotiated_value": float(sum(c["quantity"] * c["unit_price"] for c in negotiated)),
        "n_exogenous_contracts": len(exogenous),
        "exogenous_quantity": int(sum(c["quantity"] for c in exogenous)),
        "agreement_fraction": float(world.agreement_fraction),
        "shortfall_quantity": _sum_stat(world, "shortfall_quantity", ids),
        "shortfall_penalty": _sum_stat(world, "shortfall_penalty", ids),
        "disposal_cost": _sum_stat(world, "disposal_cost", ids),
        "storage_cost": _sum_stat(world, "storage_cost", ids),
        "inventory_penalized": _sum_stat(world, "inventory_penalized", ids),
    }


def _default_placeholder(world_type: type[SCMLBaseWorld]) -> type:
    from scml.std.world import StdWorld

    if issubclass(world_type, StdWorld):
        from scml.std.agents import StdPlaceholder

        return StdPlaceholder
    from scml.oneshot.agents import Placeholder

    return Placeholder


@define
class AllFactoriesContext(BaseContext):
    """A context whose worlds have a placeholder agent in EVERY factory (no built-in agents).

    Use it when one strategy, a team of strategies, or a MARL policy must control all factories.

    Args:
        agents_per_level: The number of factories at every level, e.g. `(2, 3)` is a two-level chain with two
                          factories at level 0 and three at level 1. The world size is fixed.
        world_type: The world class (OneShot or Std, any year).
        generate_kwargs: Passed to `world_type.generate` (e.g. `n_steps`, `n_lines`).
        placeholder_types: Either one type (repeated for every factory) or one per factory, in factory
                           (level-sorted) order. Defaults to `Placeholder`/`StdPlaceholder`.
        placeholder_params: Optional parameters, one dict per placeholder.

    Remarks:
        - Placeholder `i` is factory `i` in level order: `placeholder_levels[i]` is its level and
          `config["info"]["placeholder_indices"] == list(range(n_factories))`.
        - `generate(types, params)` returns the world and the agents in the same order as `types`.
    """

    agents_per_level: tuple[int, ...] = (2, 2)
    generate_kwargs: dict[str, Any] = field(factory=dict)
    placeholder_types: tuple[type[OneShotAgent], ...] = ()  # type: ignore

    def __attrs_post_init__(self):
        if not isinstance(self.agents_per_level, Iterable) or len(tuple(self.agents_per_level)) < 2:
            raise ValueError(f"agents_per_level must list the number of factories of at least two levels: {self.agents_per_level}")
        counts = tuple(int(_) for _ in self.agents_per_level)
        if any(_ < 1 for _ in counts):
            raise ValueError(f"Every level needs at least one factory: {counts}")
        self.agents_per_level = counts
        n = sum(counts)
        types = tuple(self.placeholder_types) if self.placeholder_types else (_default_placeholder(self.world_type),)
        if len(types) == 1:
            types = types * n
        if len(types) != n:
            raise ValueError(f"Got {len(types)} placeholder types for {n} factories")
        self.placeholder_types = types  # type: ignore
        levels = tuple(lvl for lvl, k in enumerate(counts) for _ in range(k))
        if self.placeholder_levels is not None and tuple(self.placeholder_levels) != levels:
            raise ValueError(f"placeholder_levels must be {levels} (factories in level order)")
        self.placeholder_levels = levels
        if self.placeholder_params is not None and len(self.placeholder_params) != n:
            raise ValueError(f"Got {len(self.placeholder_params)} placeholder params for {n} factories")
        bad = [k for k in ("agent_types", "agent_params", "agent_processes", "random_agent_types") if k in self.generate_kwargs]
        if bad:
            raise ValueError(f"Cannot pass {bad} in generate_kwargs: placement is defined by agents_per_level")

    @property
    def n_factories(self) -> int:
        return sum(self.agents_per_level)

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        """Basic parameters of the generated worlds (used by RL codec to size their spaces).

        Args:
            min_values: Return the minimum (`True`) or maximum (`False`) values when they vary between worlds.
            level: If given, the numbers of suppliers/consumers of a factory at this level (-1 is the last level).
        """
        from scml.std.world import StdWorld

        perishable = self.generate_kwargs.get("perishable", None)
        if perishable is None:
            perishable = not issubclass(self.world_type, StdWorld)
        n_lines = self.generate_kwargs.get("n_lines", 10)
        if isinstance(n_lines, Iterable):
            n_lines = min(n_lines) if min_values else max(n_lines)
        counts = self.agents_per_level
        n = len(counts)
        if level is None:
            suppliers, consumers = counts[:-1], counts[1:]
            pick = min if min_values else max
            nsuppliers, nconsumers = pick(suppliers), pick(consumers)
        else:
            level = level % n
            nsuppliers = counts[level - 1] if level > 0 else 0
            nconsumers = counts[level + 1] if level < n - 1 else 0
        return ContextParams(bool(perishable), int(n_lines), int(nsuppliers), int(nconsumers))

    def make_config(self) -> dict[str, Any]:
        """A config with placeholder `i` in factory `i` (level order)."""
        params = [{"controller_params": dict(p)} if p else {} for p in (self.placeholder_params or [{}] * self.n_factories)]
        config = self.world_type.generate(
            list(self.placeholder_types),
            agent_params=params,
            agent_processes=list(self.placeholder_levels),  # type: ignore
            **self.generate_kwargs,
        )
        config["info"]["placeholder_indices"] = list(range(self.n_factories))
        if self.name:
            config["name"] = unique_name(self.name, add_time=False, rand_digits=4, sep=".")
        return config

    def generate(  # type: ignore
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> tuple[SCMLBaseWorld, tuple[OneShotAgent, ...]]:
        """Generates a world with `types[i]` (and `params[i]`) in factory `i` and returns it with those agents in order
        (``one_offer_per_step``: see `ANACOneShotContext.make_world`; tournament schedule by default)."""
        if types is None:
            types = self.placeholder_types
            params = self.placeholder_params
        if isinstance(types, (type, str)):
            types = (types,) * self.n_factories  # type: ignore
        types = tuple(types)
        if len(types) != self.n_factories:
            raise ValueError(f"Got {len(types)} types for {self.n_factories} factories")
        world = self.make_world(types, params, name=name or self.name, one_offer_per_step=one_offer_per_step)
        ids = world.non_system_agent_ids
        agents = tuple(world.agents[aid]._obj for aid in ids)  # type: ignore
        return world, agents  # type: ignore

    def is_valid_world(  # type: ignore
        self,
        world: SCMLBaseWorld,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """A world is valid if it has `agents_per_level` factories per level and every factory runs one of `types`.

        Remarks:
            - `agent_ids` (see `BaseContext.is_valid_world`) is accepted for compatibility: every factory is checked.
        """
        _ = warn_on_failure, agent_ids
        if types is None:
            types = self.placeholder_types
        classes = tuple({get_class(_) for _ in types})
        levels = agent_levels(world)
        counts = tuple(int(c) for c in np.bincount(levels)) if levels else ()
        ok = counts == tuple(self.agents_per_level) and all(
            isinstance(world.agents[aid]._obj, classes)
            for aid in world.non_system_agent_ids  # type: ignore
        )
        if not ok and raise_on_failure:
            raise ValueError(f"World does not match {self}: levels {counts}")
        return ok
