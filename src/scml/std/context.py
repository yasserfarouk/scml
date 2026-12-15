from typing import Any, ClassVar

import attr
import numpy as np
from attr import define, field

from scml.oneshot.agent import OneShotAgent
from scml.oneshot.context import (
    N_CONSUMERS,
    N_SUPPLIERS,
    BaseContext,
    BilateralContext,
    ConsumerContext,
    FixedPartnerNumbersContext,
    GeneralContext,
    LimitedPartnerNumbersOneShotContext,
    RepeatingContext,
    Strength,
    SupplierContext,
    _apply_year_generate_defaults,
    _same_value,
)
from scml.oneshot.world import (
    SCMLBaseWorld,
)
from scml.std.agents.greedy import GreedyStdAgent
from scml.std.agents.rand import RandomStdAgent, SyncRandomStdAgent
from scml.std.world import (
    STD_DEFAULT_PARAMS,
    SCML2024StdWorld,
    SCML2025StdWorld,
    SCML2026StdWorld,
    SCML2027StdWorld,
)

__all__ = [
    "DefaultAgentsStd2027",
    "BilateralStdContext",
    "BaseStdContext",
    "GeneralStdContext",
    "FixedPartnerNumbersStdContext",
    "LimitedPartnerNumbersStdContext",
    "ANACStdContext",
    "SupplierStdContext",
    "StrongSupplierStdContext",
    "BalancedSupplierStdContext",
    "WeakSupplierStdContext",
    "MiddleManStdContext",
    "StrongMiddleManStdContext",
    "BalancedMiddleManStdContext",
    "WeakMiddleManStdContext",
    "ConsumerStdContext",
    "StrongConsumerStdContext",
    "BalancedConsumerStdContext",
    "WeakConsumerStdContext",
    "StdContext",
    "RepeatingStdContext",
]


STD_YEAR_WORLDS: dict[int, type[SCMLBaseWorld]] = {
    2027: SCML2027StdWorld,
    2026: SCML2026StdWorld,
    2025: SCML2025StdWorld,
    2024: SCML2024StdWorld,
}
"""The std world type of every ANAC year (the std track started in 2024)."""

STD_CONTEXT_DEFAULTS: dict[str, Any] = {
    k: STD_DEFAULT_PARAMS[k]
    for k in (
        "perishable",
        "disposal_cost",
        "disposal_cost_dev",
        "storage_cost",
        "storage_cost_dev",
        "price_multiplier",
        "max_productivity",
        "exogenous_supply_predictability",
        "exogenous_sales_predictability",
        "cap_exogenous_quantities",
    )
}
"""Std world defaults of the context fields that the OneShot contexts also have (with OneShot defaults)."""

WARN_ON_FAILURE = True
RAISE_ON_FAILURE = False

DefaultAgentsStd = (
    GreedyStdAgent,
    RandomStdAgent,
    SyncRandomStdAgent,
)

# SCML 2027 std: only the greedy agent as background (the random agents went bankrupt, dragged prices down and
# delivered goods they never produced). Year-2027 std contexts use it instead of `DefaultAgentsStd`.
DefaultAgentsStd2027 = (GreedyStdAgent,)


@define
class BaseStdContext(BaseContext):
    """A context that generates std worlds with agents of a given `types` with predetermined structure and settings"""

    world_type: type[SCMLBaseWorld] = SCML2024StdWorld
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsStd


@define
class GeneralStdContext(GeneralContext):
    """A context that generates std worlds with agents of a given `types` with predetermined structure and settings"""

    world_type: type[SCMLBaseWorld] = SCML2024StdWorld
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsStd
    perishable: bool = False
    horizon: int = STD_DEFAULT_PARAMS["horizon"]  # type: ignore
    n_processes: tuple[int, int] | int = STD_DEFAULT_PARAMS["n_processes"]  # type: ignore
    disposal_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost"]
    disposal_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost_dev"]
    storage_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost"]
    storage_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost_dev"]
    price_range_fraction: float | tuple[float, float] = STD_DEFAULT_PARAMS["price_range_fraction"]
    price_multiplier: np.ndarray | tuple[float, float] | float = STD_DEFAULT_PARAMS["price_multiplier"]
    wide_price_range: bool = STD_DEFAULT_PARAMS["wide_price_range"]  # type: ignore
    one_time_per_negotiation: bool = STD_DEFAULT_PARAMS["one_time_per_negotiation"]  # type: ignore
    quantity_multiplier: int = STD_DEFAULT_PARAMS["quantity_multiplier"]  # type: ignore
    max_productivity: tuple[float, float] | float = STD_DEFAULT_PARAMS[  # type: ignore
        "max_productivity"
    ]
    max_supply: tuple[float, float] | float = STD_DEFAULT_PARAMS["max_supply"]
    exogenous_supply_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_supply_predictability"]
    exogenous_sales_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_sales_predictability"]
    cap_exogenous_quantities: bool = STD_DEFAULT_PARAMS["cap_exogenous_quantities"]  # type: ignore

    _WORLD_FIELDS: ClassVar[tuple[str, ...]] = ("horizon", "price_range_fraction", "wide_price_range", "one_time_per_negotiation")
    """Fields that are world constructor parameters which the world type's ``generate`` does not put in the config."""

    def make_config(self) -> dict[str, Any]:
        """
        Generates a config for a world.

        Remarks:
            - The world fields of the context (`horizon`, `price_range_fraction`, `wide_price_range`,
              `one_time_per_negotiation`) are passed to the world (they were ignored before: the world
              always used its default values). A value in ``world_params`` wins over the field.
            - A field left at its default is not passed if the world type's ``world_rules`` set it (e.g.
              `SCML2027StdWorld`'s price range): the rule applies. Another value replaces the rule's (the world warns).
        """
        config = super().make_config()
        world_params = self.world_params or {}
        rules = getattr(self.world_type, "world_rules", None) or {}
        fields = attr.fields_dict(type(self))
        for name in self._WORLD_FIELDS:
            if name in world_params or name in config:
                continue
            value = getattr(self, name)
            if name in rules and name in fields and _same_value(value, fields[name].default):
                continue
            if name == "price_range_fraction" and isinstance(value, (tuple, list)):
                value = float(np.random.uniform(*value))
            config[name] = value
        return config


@define
class FixedPartnerNumbersStdContext(FixedPartnerNumbersContext):
    """Generates a std world fixing the agent level, production capacity
    and the number of suppliers, consumers, and same-level competitors."""

    world_type: type[SCMLBaseWorld] = SCML2024StdWorld
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsStd
    perishable: bool = False
    disposal_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost"]
    disposal_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost_dev"]
    storage_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost"]
    storage_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost_dev"]
    price_multiplier: np.ndarray | tuple[float, float] | float = STD_DEFAULT_PARAMS["price_multiplier"]
    max_productivity: tuple[float, float] | float = STD_DEFAULT_PARAMS["max_productivity"]  # type: ignore
    exogenous_supply_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_supply_predictability"]
    exogenous_sales_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_sales_predictability"]
    cap_exogenous_quantities: bool = STD_DEFAULT_PARAMS["cap_exogenous_quantities"]  # type: ignore


@define
class LimitedPartnerNumbersStdContext(LimitedPartnerNumbersOneShotContext):
    """Generates a std world limiting the range of the agent level, production capacity
    and the number of suppliers, consumers, and optionally same-level competitors."""

    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = STD_YEAR_WORLDS
    world_type: type[SCMLBaseWorld] = SCML2024StdWorld
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsStd
    perishable: bool = False
    disposal_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost"]
    disposal_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["disposal_cost_dev"]
    storage_cost: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost"]
    storage_cost_dev: tuple[float, float] | float = STD_DEFAULT_PARAMS["storage_cost_dev"]
    price_multiplier: np.ndarray | tuple[float, float] | float = STD_DEFAULT_PARAMS["price_multiplier"]
    max_productivity: tuple[float, float] | float = STD_DEFAULT_PARAMS["max_productivity"]  # type: ignore
    exogenous_supply_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_supply_predictability"]
    exogenous_sales_predictability: tuple[float, float] | float = STD_DEFAULT_PARAMS["exogenous_sales_predictability"]
    cap_exogenous_quantities: bool = STD_DEFAULT_PARAMS["cap_exogenous_quantities"]  # type: ignore


@define
class ANACStdContext(GeneralStdContext):
    """Generates a std world with no constraints except compatibility with a specific ANAC competition year."""

    year: int = 2024

    def __attrs_post_init__(self):
        object.__setattr__(self, "world_type", STD_YEAR_WORLDS[self.year])
        _apply_year_generate_defaults(self)


@define
class MiddleManStdContext(LimitedPartnerNumbersStdContext):
    """An agent in the middle level of a three-level std world (it has both suppliers and consumers)"""

    def __init__(self, *args, **kwargs):
        n_agents_per_process = (
            min(N_SUPPLIERS[0], N_CONSUMERS[0]),  # type: ignore
            max(N_SUPPLIERS[1], N_CONSUMERS[1]),  # type: ignore
        )
        kwargs |= {
            "n_suppliers": N_SUPPLIERS,
            "n_consumers": N_CONSUMERS,
            "n_competitors": (n_agents_per_process[0] - 1, n_agents_per_process[1] - 1),
            "n_agents_per_process": n_agents_per_process,
            "n_processes": 3,
            "level": 1,  # the middle level
        }
        super().__init__(*args, **kwargs)


@define
class StrongMiddleManStdContext(MiddleManStdContext):
    """A supplier with almost many consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Strong}
        super().__init__(*args, **kwargs)


@define
class BalancedMiddleManStdContext(MiddleManStdContext):
    """A supplier with almost same number of consumers as competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Balanced}
        super().__init__(*args, **kwargs)


@define
class WeakMiddleManStdContext(MiddleManStdContext):
    """A supplier with few consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Weak}
        super().__init__(*args, **kwargs)


@define
class SupplierStdContext(SupplierContext):
    """A std world context in which the agent is on the first level (it has no suppliers)"""

    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = STD_YEAR_WORLDS

    def __init__(self, *args, **kwargs):
        # an explicit __init__: an attrs-generated one would skip SupplierContext.__init__ (level, partner numbers)
        for k, v in STD_CONTEXT_DEFAULTS.items():
            kwargs.setdefault(k, v)
        kwargs.setdefault("non_competitors", DefaultAgentsStd)
        super().__init__(*args, **kwargs)


@define
class StrongSupplierStdContext(SupplierStdContext):
    """A supplier with almost many consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Strong}
        super().__init__(*args, **kwargs)


@define
class BalancedSupplierStdContext(SupplierStdContext):
    """A supplier with almost same number of consumers as competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Balanced}
        super().__init__(*args, **kwargs)


@define
class WeakSupplierStdContext(SupplierStdContext):
    """A supplier with few consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Weak}
        super().__init__(*args, **kwargs)


@define
class ConsumerStdContext(ConsumerContext):
    """A std world context in which the agent is on the last level (it has no consumers)"""

    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = STD_YEAR_WORLDS

    def __init__(self, *args, **kwargs):
        # an explicit __init__: an attrs-generated one would skip ConsumerContext.__init__ (level, partner numbers)
        for k, v in STD_CONTEXT_DEFAULTS.items():
            kwargs.setdefault(k, v)
        kwargs.setdefault("non_competitors", DefaultAgentsStd)
        super().__init__(*args, **kwargs)


@define
class StrongConsumerStdContext(ConsumerStdContext):
    """A consumer with almost many suppliers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Strong}
        super().__init__(*args, **kwargs)


@define
class BalancedConsumerStdContext(ConsumerStdContext):
    """A consumer with almost same number of suppliers as competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Balanced}
        super().__init__(*args, **kwargs)


@define
class WeakConsumerStdContext(ConsumerStdContext):
    """A consumer with few suppliers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Weak}
        super().__init__(*args, **kwargs)


@define
class StdContext(GeneralStdContext):
    """A basic context fixing stationary world config parameters"""


@define
class RepeatingStdContext(RepeatingContext):
    """Encapsulates one or more configs and switches between them when asked to generate or make something."""

    world_type: type[SCMLBaseWorld] = SCML2024StdWorld
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsStd
    configs: tuple[dict[str, Any], ...] = field(factory=lambda: (GeneralStdContext().make_config(),))


@define
class BilateralStdContext(BilateralContext):
    """
    Generates std worlds with exactly two factories: one supplier (level 0) and one consumer (level 1).

    The std counterpart of `scml.oneshot.context.BilateralContext` (same arguments): the worlds follow the rules of the
    std world type of `year` and the partners are drawn from the year's std background agents by default.
    """

    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = STD_YEAR_WORLDS
    _oneshot: ClassVar[bool] = False
