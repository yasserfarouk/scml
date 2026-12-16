import contextvars
import copy
import random
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Any, ClassVar

import attr
import numpy as np
from attr import define, field
from negmas.helpers.strings import unique_name

from scml.common import intin, isin, isinclass, isinfloat, isinobject, make_array
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import Placeholder
from scml.oneshot.agents.greedy import GreedyOneShotAgent
from scml.oneshot.agents.rand import (
    EqualDistOneShotAgent,
    NiceAgent,
    RandDistOneShotAgent,
)
from scml.oneshot.awi import OneShotAWI
from scml.oneshot.common import is_system_agent
from scml.oneshot.world import (
    SCML2027_ONESHOT_GENERATE_RULES,
    SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS,
    SCML2021OneShotWorld,
    SCML2022OneShotWorld,
    SCML2023OneShotWorld,
    SCML2024OneShotWorld,
    SCML2025OneShotWorld,
    SCML2026OneShotWorld,
    SCML2027OneShotWorld,
    SCMLBaseWorld,
    get_n_agents_per_process,
    get_n_lines,
)

__all__ = [
    "Context",
    "GeneralContext",
    "ANACContext",
    "LimitedPartnerNumbersContext",
    "FixedPartnerNumbersContext",
    "ANACOneShotContext",
    "LimitedPartnerNumbersOneShotContext",
    "FixedPartnerNumbersOneShotContext",
    "SupplierContext",
    "ConsumerContext",
    "StrongSupplierContext",
    "StrongConsumerContext",
    "WeakSupplierContext",
    "WeakConsumerContext",
    "BalancedSupplierContext",
    "BalancedConsumerContext",
    "RepeatingContext",
    "ContextParams",
    "MonopolicContext",
    "SingleAgentPerLevelSupplierContext",
    "EutopiaContext",
    "EutopiaConsumerContext",
    "EutopiaSupplierContext",
    "BilateralContext",
    "BILATERAL_SIDES",
]


DefaultAgentsOneShot = (
    GreedyOneShotAgent,
    RandDistOneShotAgent,
    EqualDistOneShotAgent,
)


@define
class ContextParams:
    """Basic Parameters you can assume about a context. Returned by `extract_context_params`"""

    perishable: bool
    nlines: int
    nsuppliers: int
    nconsumers: int


class Strength(Enum):
    Weak = -1
    Balanced = 0
    Strong = 1


def strength_possible(c: int | tuple[int, int], n: int | tuple[int, int], s: Strength | None) -> bool:
    """Whether some number of competitors in `c` and of partners in `n` satisfies the strength `s` (see
    `sample_with_strength`)."""
    if s is None:
        return True
    mnc, mxc = c if isinstance(c, Iterable) else (c, c)
    mnn, mxn = n if isinstance(n, Iterable) else (n, n)
    if s == Strength.Strong:
        return mxn >= mnc + 1
    if s == Strength.Weak:
        return mnn <= mxc - 1
    return mnc - 1 <= mxn and mnn <= mxc + 1


def sample_with_strength(c: int | tuple[int, int], n: int | tuple[int, int], s: Strength | None):
    """Sample (n_competitors, n_partners) satisfying the strength constraint.

    For buying_strength (n = n_suppliers):
        - Strong: n_suppliers >= n_competitors + 1  (many suppliers)
        - Weak: n_suppliers <= n_competitors - 1  (few suppliers)
        - Balanced: n_competitors - 1 <= n_suppliers <= n_competitors + 1

    For selling_strength (n = n_consumers):
        - Strong: n_consumers >= n_competitors + 1  (many consumers)
        - Weak: n_consumers <= n_competitors - 1  (few consumers)
        - Balanced: n_competitors - 1 <= n_consumers <= n_competitors + 1
    """
    if s is None:
        c = intin(c)
        n = intin(n)
        return c, n
    mnc, mxc = c if isinstance(c, Iterable) else (c, c)
    mnn, mxn = n if isinstance(n, Iterable) else (n, n)
    if s == Strength.Balanced:
        # Condition: n_competitors - 1 <= n <= n_competitors + 1
        # Pick c such that we can satisfy [c-1, c+1] intersected with [mnn, mxn]
        # Need c - 1 <= mxn and c + 1 >= mnn, i.e., c <= mxn + 1 and c >= mnn - 1
        min_c = max(mnc, mnn - 1)
        max_c = min(mxc, mxn + 1)
        if min_c > max_c:
            c = mnc
            mn, mx = mnn, mxn
        else:
            c = intin((min_c, max_c))
            mn = max(mnn, c - 1)
            mx = min(mxn, c + 1)
    elif s == Strength.Strong:
        # Condition: n >= c + 1 (many partners)
        # Need c + 1 <= mxn, i.e., c <= mxn - 1
        max_c = min(mxc, mxn - 1)
        if mnc > max_c:
            # Impossible to satisfy, use minimum competitors and maximum partners
            c = mnc
            mn, mx = mxn, mxn
        else:
            c = intin((mnc, max_c))
            mn = c + 1
            mx = mxn
    else:  # Weak
        # Condition: n <= c - 1 (few partners)
        # Need c - 1 >= mnn, i.e., c >= mnn + 1
        min_c = max(mnc, mnn + 1)
        if min_c > mxc:
            # Impossible to satisfy, use maximum competitors and minimum partners
            c = mxc
            mn, mx = mnn, mnn
        else:
            c = intin((min_c, mxc))
            mn = mnn
            mx = c - 1
    return c, intin((mn, mx))


def safemax(x: Iterable | int):
    if isinstance(x, Iterable):
        return max(x)
    return x


def safemin(x: Iterable | int):
    if isinstance(x, Iterable):
        return min(x)
    return x


ONESHOT_YEAR_WORLDS: dict[int, type[SCMLBaseWorld]] = {
    2027: SCML2027OneShotWorld,
    2026: SCML2026OneShotWorld,
    2025: SCML2025OneShotWorld,
    2024: SCML2024OneShotWorld,
    2023: SCML2023OneShotWorld,
    2022: SCML2022OneShotWorld,
    2021: SCML2021OneShotWorld,
    2020: SCMLBaseWorld,
}
"""The OneShot world type of every ANAC year (used by year-specific contexts)."""


def _rule_groups() -> list[tuple[type[SCMLBaseWorld], ...]]:
    from scml.std.world import SCML2024StdWorld, SCML2025StdWorld, SCML2026StdWorld, SCML2027StdWorld

    return [
        (SCML2021OneShotWorld, SCML2022OneShotWorld),
        (SCML2023OneShotWorld,),
        (SCML2024OneShotWorld, SCML2025OneShotWorld, SCML2026OneShotWorld),
        (SCML2027OneShotWorld,),
        (SCML2024StdWorld, SCML2025StdWorld, SCML2026StdWorld),
        (SCML2027StdWorld,),
    ]


def rule_group(world_type: type[SCMLBaseWorld]) -> tuple[type[SCMLBaseWorld], ...] | None:
    """
    The ANAC year world classes that have the same rules as `world_type`.

    Remarks:
        - The year of `world_type` is that of the closest ANAC year class among its bases (so a subclass of
          `SCML2027OneShotWorld` is a 2027 world even though `SCML2027OneShotWorld` derives from the 2026 world).
        - Same-rule years: OneShot 2021-2022, 2023, 2024-2026 and 2027; std 2024-2026 and 2027.
        - ``None`` if `world_type` has no ANAC year class among its bases.
    """
    groups = _rule_groups()
    year_classes = {cls: g for g in groups for cls in g}
    for cls in world_type.__mro__:
        if cls in year_classes:
            return year_classes[cls]
    return None


def world_type_matches(expected: type[SCMLBaseWorld], world_type: type[SCMLBaseWorld], same_year_rules: bool) -> bool:
    """
    Checks that worlds of `world_type` are acceptable for a context generating `expected` worlds.

    Args:
        expected: The context's world type.
        world_type: The world type to check.
        same_year_rules: If ``True`` (contexts made for an ANAC year), `world_type` must have the rules of the
                         year of `expected` (see `rule_group`), e.g. a 2024 context rejects 2027 worlds although
                         `SCML2027OneShotWorld` derives from the 2024 world. Otherwise any subclass of `expected` is
                         acceptable.
    """
    if not same_year_rules:
        return issubclass(world_type, expected)
    group = rule_group(expected)
    if group is None:
        return issubclass(world_type, expected)
    return rule_group(world_type) == group


def year_generate_defaults(world_type: type[SCMLBaseWorld], n_processes: Any = 2) -> dict[str, Any]:
    """
    The world-generation parameters that differ from the 2024 defaults for worlds of `world_type`.

    Remarks:
        - For SCML 2027 OneShot worlds these are `SCML2027_ONESHOT_GENERATE_RULES` and, for two-level
          worlds, the per-level `SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS` (what ``SCML2027OneShotWorld.generate``
          uses by default, i.e. the competition's worlds).
        - For SCML 2027 std worlds these are `SCML2027_STD_GENERATE_RULES`.
        - For world types made by `make_candidate_world` these are their `generate_rules`.
        - Empty for other world types.
    """
    # checked by name first: importing scml.std here while scml.oneshot is being imported would be circular
    if any(cls.__name__ == "SCML2027StdWorld" for cls in world_type.__mro__):
        from scml.std.world import SCML2027_STD_GENERATE_RULES, SCML2027StdWorld

        if issubclass(world_type, SCML2027StdWorld):
            return dict(getattr(world_type, "generate_rules", SCML2027_STD_GENERATE_RULES))
    if not issubclass(world_type, SCML2027OneShotWorld):
        return {}
    defaults: dict[str, Any] = dict(getattr(world_type, "generate_rules", SCML2027_ONESHOT_GENERATE_RULES))
    if n_processes == 2 or (isinstance(n_processes, tuple) and tuple(n_processes) == (2, 2)):
        defaults.setdefault("profit_means", list(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS))
    return defaults


_SIZE_FIELDS = ("n_processes", "n_agents_per_process")


def _as_range(x: Any) -> tuple[int, int]:
    if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
        values = [int(_) for _ in x]
        return min(values), max(values)
    return int(x), int(x)


def year_world_size(world_type: type[SCMLBaseWorld]) -> dict[str, tuple[int, int]] | None:
    """
    The ranges (inclusive) of the number of levels and of factories per level of the tournament worlds of the year of
    `world_type`.

    Returns:
        ``{"n_processes": (min, max), "n_agents_per_process": (min, max)}`` or ``None`` if the world type does not
        define them (years before 2027).

    Remarks:
        - Read from the class attributes ``tournament_size`` and ``generate_rules`` of `world_type` (an entry of
          ``generate_rules`` wins), e.g. ``SCML2027_ONESHOT_GENERATE_RULES["n_agents_per_process"]`` for 2027 OneShot
          worlds (``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` at every level) and `SCML2027_STD_TOURNAMENT_SIZE` for 2027
          Std worlds.
        - The year's runner (``scml.utils.anac<year>_<track>``), its contexts (``ANACOneShotContext(year=...)``,
          ``ANACStdContext(year=...)`` and the other year-based contexts) and self-play use these ranges.
    """
    size = dict(getattr(world_type, "tournament_size", None) or {})
    rules = getattr(world_type, "generate_rules", None) or {}
    for k in _SIZE_FIELDS:
        if k in rules:
            size[k] = rules[k]
    if "n_agents_per_process" not in size:
        return None
    size.setdefault("n_processes", 2)
    return {k: _as_range(size[k]) for k in _SIZE_FIELDS}


def _same_value(a: Any, b: Any) -> bool:
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
        return bool(a == b)
    except Exception:
        return False


def _apply_year_non_competitors(context: "BaseContext") -> None:
    """Gives year-2027 std contexts the 2027 background agents (`DefaultAgentsStd2027`) instead of the 2024 ones.

    Remarks:
        - Only a context whose `non_competitors` are the 2024 std defaults (`DefaultAgentsStd`, what it gets when
          none are given) is changed; an explicit other list is kept.
    """
    # checked by name first: importing scml.std here while scml.oneshot is being imported would be circular
    if not any(cls.__name__ == "SCML2027StdWorld" for cls in context.world_type.__mro__):
        return
    from scml.std.context import DefaultAgentsStd, DefaultAgentsStd2027
    from scml.std.world import SCML2027StdWorld

    if not issubclass(context.world_type, SCML2027StdWorld) or not hasattr(context, "non_competitors"):
        return
    if _same_value(tuple(context.non_competitors), tuple(DefaultAgentsStd)):
        object.__setattr__(context, "non_competitors", tuple(DefaultAgentsStd2027))


def _year_world_type(context: "BaseContext", year_type: type[SCMLBaseWorld]) -> type[SCMLBaseWorld]:
    """The world type of a year context: `year_type`, or a rule variant of it passed explicitly as ``world_type``.

    A passed world type is kept if it is a subclass of `year_type` with the same year rules (`rule_group`), e.g. a
    type made by `scml.oneshot.world.make_candidate_world` from the year's world type. ``attrs.evolve`` passes every
    field, so copies keep it too."""
    passed = context.world_type
    if (
        "world_type" in _explicit_fields(context)
        and isinstance(passed, type)
        and passed is not year_type
        and issubclass(passed, year_type)
        and rule_group(passed) == rule_group(year_type)
    ):
        return passed
    return year_type


def _apply_year_generate_defaults(context: "BaseContext") -> None:
    """Replaces the fields a year-specific context left at their (2024) defaults by the year's generation rules.

    Remarks:
        - Fields passed explicitly to the constructor are kept (also when equal to the field's default), and so are
          all fields of a copy made with ``attrs.evolve`` (which passes every field).
        - With this, a year-2027 context generates the same worlds as ``SCML2027OneShotWorld.generate``
          (the competition's worlds) and accepts them.
    """
    _apply_year_non_competitors(context)
    defaults = year_generate_defaults(context.world_type, getattr(context, "n_processes", 2))
    size = year_world_size(context.world_type)
    if size is not None:
        # the year's tournament world size (`year_world_size`)
        defaults = {k: v for k, v in defaults.items() if k not in _SIZE_FIELDS} | {k: _size_value(k, v) for k, v in size.items()}
    if not defaults:
        return
    fields = attr.fields_dict(type(context))
    explicit = _explicit_fields(context)
    for name, value in defaults.items():
        f = fields.get(name)
        if f is None or name in explicit:
            continue
        default = f.default.factory() if isinstance(f.default, attr.Factory) else f.default  # type: ignore[union-attr]
        if _same_value(getattr(context, name), default):
            object.__setattr__(context, name, value)
    if size is not None:
        per_level = size["n_agents_per_process"]
        if "n_agents_per_process" in explicit:
            given = getattr(context, "n_agents_per_process", None)
            if isinstance(given, Iterable) and not isinstance(given, str):
                given = [int(_) for _ in given]
                per_level = (min(given), max(given))
            elif given is not None:
                per_level = (int(given), int(given))
        _fit_partner_ranges(context, per_level, explicit)


def _size_value(name: str, x: tuple[int, int]) -> Any:
    """A size range as context fields store it: an int for a fixed number of levels, a (min, max) tuple otherwise."""
    if name == "n_processes" and x[0] == x[1]:
        return x[0]
    return x


def _fit_partner_ranges(context: "BaseContext", per_level: tuple[int, int], explicit: frozenset[str] = frozenset()) -> None:
    """Replaces the partner-number ranges a context left at the 2024 defaults (`N_SUPPLIERS`, `N_CONSUMERS` and the
    matching competitor ranges) by the ranges that the year's factories per level allow."""
    lo, hi = per_level
    for name, legacy, value in (
        ("n_suppliers", N_SUPPLIERS, (lo, hi)),
        ("n_consumers", N_CONSUMERS, (lo, hi)),
        ("n_competitors", (N_CONSUMERS[0] - 1, N_CONSUMERS[1] - 1), (lo - 1, hi - 1)),
        ("n_competitors", (N_SUPPLIERS[0] - 1, N_SUPPLIERS[1] - 1), (lo - 1, hi - 1)),
    ):
        if name in explicit:
            continue
        current = getattr(context, name, None)
        if isinstance(current, Iterable) and _same_value(tuple(current), legacy):
            object.__setattr__(context, name, value)


_EXPLICIT_FIELDS: contextvars.ContextVar[tuple[int, dict[str, Any]] | None] = contextvars.ContextVar("_EXPLICIT_FIELDS", default=None)
"""``(id of the context being created, the fields its caller passed and their values)``, set by `Context.__new__` and
read by `_apply_year_generate_defaults` while that context initializes."""


def _explicit_fields(context: "Context") -> frozenset[str]:
    """The fields the caller passed when creating `context` and that still have the passed value.

    A field that a subclass ``__init__`` replaced by its own fixed value does not count. Empty if unknown (e.g. for an
    unpickled context)."""
    entry = _EXPLICIT_FIELDS.get()
    if entry is None or entry[0] != id(context):
        return frozenset()
    return frozenset(name for name, value in entry[1].items() if _same_value(getattr(context, name, None), value))


class Context(ABC):
    """A context used for generating worlds satisfying predefined conditions and testing for them"""

    def __new__(cls, *args, **kwargs):
        # Record what the caller passed (before any subclass __init__ adds its own fixed values), so that year
        # contexts keep explicit fields (see `_apply_year_generate_defaults`). `attrs.evolve` passes every field.
        obj = super().__new__(cls)
        names = [a.name for a in attr.fields(cls) if a.init] if attr.has(cls) else []
        _EXPLICIT_FIELDS.set((id(obj), dict(zip(names, args, strict=False)) | dict(kwargs)))
        return obj

    def __call__(self, *args, **kwargs):
        return self.generate(*args, **kwargs)

    @abstractmethod
    def generate(
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> tuple[SCMLBaseWorld, tuple[OneShotAgent]]:
        """
        Generates a world with one or more agents to be controlled externally and returns both

        Args:
            agent_types: The types of a list of agents to be guaranteed to exist in the world
            agent_params: The parameters to pass to the constructors of these agents. None means no parameters for any agents
            name: The name of the worlds to generate. Uses a random name if not given
            one_offer_per_step: Whether each negotiation step is a single offer (half a round), as
                                `SCMLBaseWorld.step_with` needs. ``None`` (default): the world type's default, the
                                schedule of tournament worlds (a full round per step).

        Returns:
            The constructed world and a tuple of the agents created corresponding (in order) to the given agent types/params
        """
        ...

    @abstractmethod
    def is_valid_world(
        self,
        world: SCMLBaseWorld,
    ) -> bool:
        """Checks that the given world could have been generated from this context"""
        ...

    @abstractmethod
    def is_valid_awi(self, awi: OneShotAWI) -> bool:
        """Checks that the given AWI is connected to a world that could have been generated from this context"""
        ...

    @abstractmethod
    def contains_context(self, context: "Context") -> bool:
        """Checks that the any world generated from the given `context` could have been generated from this context"""
        ...

    def __contains__(self, other: "SCMLBaseWorld | OneShotAWI | Context") -> bool:
        if isinstance(other, Context):
            return self.contains_context(other)
        if isinstance(other, OneShotAWI):
            return self.is_valid_awi(other)
        return self.is_valid_world(other)


N_SUPPLIERS = (4, 8)
"""Numbers of suppliers supported"""
N_CONSUMERS = (4, 8)
"""Numbers of consumers supported"""
NTESTS = 20
DEFAULT_PLACEHOLDER_AGENT_TYPES = (Placeholder,)

WARN_ON_FAILURE = True
RAISE_ON_FAILURE = False


def _is(
    condition: bool,
    raise_on_failure=RAISE_ON_FAILURE,
    warn_on_failure=WARN_ON_FAILURE,
    message: str = "",
) -> bool:
    if not condition:
        return False
    if raise_on_failure:
        raise AssertionError(message)
    if warn_on_failure:
        warnings.warn(message, stacklevel=2)
    return True


def _not(
    condition: bool,
    raise_on_failure=RAISE_ON_FAILURE,
    warn_on_failure=WARN_ON_FAILURE,
    message: str = "",
) -> bool:
    if condition:
        return False
    if raise_on_failure:
        raise AssertionError(message)
    if warn_on_failure:
        warnings.warn(message, stacklevel=2)
    return True


def _safeget(d: dict[str, dict[str, Any]], x: str, y: str):
    return d.get(x, {}).get(y, None)


def _world_matches_config(
    world: SCMLBaseWorld,
    config: dict[str, Any],
    expected_types: Iterable[type[OneShotAgent] | str] | None,
    expected_world_type: type[SCMLBaseWorld] | None = None,
    raise_on_failure: bool = False,
    warn_on_failure: bool = False,
):
    if _is(
        world.perishable != _safeget(config, "info", "perishable"),
        raise_on_failure,
        warn_on_failure,
        f'{world.perishable=} != f{_safeget(config, "info", "perishable")=}',
    ):
        return False
    if _not(
        isin(world.n_steps, _safeget(config, "info", "n_steps")),
        raise_on_failure,
        warn_on_failure,
        f'not isin({world.n_steps=}, {_safeget(config, "info", "n_steps")=})',
    ):
        return False
    if _not(
        isin(world.n_processes, _safeget(config, "info", "n_processes")),
        raise_on_failure,
        warn_on_failure,
        "not isin(world.n_processes, self.n_processes)",
    ):
        return False
    if _not(
        isin(world.info["n_lines"], _safeget(config, "info", "n_lines")),
        raise_on_failure,
        warn_on_failure,
        'not isin(world.info["n_lines"], _safeget(config,"info","n_lines"))',
    ):
        return False
    if _not(
        all(isin(_, _safeget(config, "info", "n_agents_per_process")) for _ in world.info["n_agents_per_process"]),
        raise_on_failure,
        warn_on_failure,
        "not all( isin(_, self.n_agents_per_process) for _ in world.info['n_agents_per_process'])",
    ):
        return False
    if _not(
        isin(
            world.info["process_inputs_generator"],
            _safeget(config, "info", "process_inputs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(world.info['process_inputs_generator'], self.process_inputs)",
    ):
        return False
    if _not(
        isin(
            world.info["process_outputs_generator"],
            _safeget(config, "info", "process_outputs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(world.info['process_outputs_generator'], self.process_outputs)",
    ):
        return False
    if _not(
        isin(
            world.info["production_costs"],
            _safeget(config, "info", "production_costs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(world.info['production_costs'], self.production_costs)",
    ):
        return False
    if _not(
        isinfloat(world.info["profit_means"], _safeget(config, "info", "profit_means")),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['profit_means'], self.profit_means)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["profit_stddevs"],
            _safeget(config, "info", "profit_stddevs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['profit_stddevs'], self.profit_stddevs)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["max_productivity"],
            _safeget(config, "info", "max_productivity"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['max_productivity'], self.max_productivity)",
    ):
        return False
    if _is(
        _safeget(config, "info", "initial_balance") is not None
        and not isin(
            world.info["initial_balance"],
            _safeget(config, "info", "initial_balance"),
        ),
        raise_on_failure,
        warn_on_failure,
        "self.initial_balance is not None and not isin(world.info['initial_balance'], self.initial_balance)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["exogenous_supply_predictability"],
            _safeget(config, "info", "exogenous_supply_predictability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( world.info['exogenous_supply_predictability'], self.exogenous_supply_predictability,)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["exogenous_sales_predictability"],
            _safeget(config, "info", "exogenous_sales_predictability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( world.info['exogenous_sales_predictability'], self.exogenous_sales_predictability,)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["exogenous_control"],
            _safeget(config, "info", "exogenous_control"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['exogenous_control'], self.exogenous_control)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["cash_availability"],
            _safeget(config, "info", "cash_availability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['cash_availability'], self.cash_availability)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["shortfall_penalty"],
            _safeget(config, "info", "shortfall_penalty"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['shortfall_penalty'], self.shortfall_penalty)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["shortfall_penalty_dev"],
            _safeget(config, "info", "shortfall_penalty_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( world.info['shortfall_penalty_dev'], self.shortfall_penalty_dev)",
    ):
        return False
    if _not(
        isinfloat(world.info["disposal_cost"], _safeget(config, "info", "disposal_cost")),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['disposal_cost'], self.disposal_cost)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["disposal_cost_dev"],
            _safeget(config, "info", "disposal_cost_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['disposal_cost_dev'], self.disposal_cost_dev)",
    ):
        return False
    if _not(
        isinfloat(world.info["storage_cost"], _safeget(config, "info", "storage_cost")),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['storage_cost'], self.storage_cost)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["storage_cost_dev"],
            _safeget(config, "info", "storage_cost_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['storage_cost_dev'], self.storage_cost_dev)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["exogenous_price_dev"],
            _safeget(config, "info", "exogenous_price_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['exogenous_price_dev'], self.exogenous_price_dev)",
    ):
        return False
    if _not(
        isinfloat(
            world.info["price_multiplier"],
            _safeget(config, "info", "price_multiplier"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(world.info['price_multiplier'], self.price_multiplier)",
    ):
        return False
    if _is(
        world.info["cost_increases_with_level"] != _safeget(config, "info", "cost_increases_with_level"),
        raise_on_failure,
        warn_on_failure,
        "world.info['cost_increases_with_level'] != self.cost_increases_with_level",
    ):
        return False
    if _is(
        world.info["equal_exogenous_supply"] != _safeget(config, "info", "equal_exogenous_supply"),
        raise_on_failure,
        warn_on_failure,
        "world.info['equal_exogenous_supply'] != self.equal_exogenous_supply",
    ):
        return False
    if _is(
        world.info["equal_exogenous_sales"] != _safeget(config, "info", "equal_exogenous_sales"),
        raise_on_failure,
        warn_on_failure,
        "world.info['equal_exogenous_sales'] != self.equal_exogenous_sales",
    ):
        return False
    if _is(
        world.info["cap_exogenous_quantities"] != _safeget(config, "info", "cap_exogenous_quantities"),
        raise_on_failure,
        warn_on_failure,
        "world.info['cap_exogenous_quantities'] != self.cap_exogenous_quantities",
    ):
        return False
    if _is(
        world.info["force_signing"] != _safeget(config, "info", "force_signing"),
        raise_on_failure,
        warn_on_failure,
        "world.info['force_signing'] != self.force_signing",
    ):
        return False
    if _is(
        world.info["random_agent_types"] != _safeget(config, "info", "random_agent_types"),
        raise_on_failure,
        warn_on_failure,
        "world.info['random_agent_types'] != self.random_agent_types",
    ):
        return False
    if _is(
        world.info["penalties_scale"] != _safeget(config, "info", "penalties_scale"),
        raise_on_failure,
        warn_on_failure,
        "world.info['penalties_scale'] != self.penalties_scale",
    ):
        return False
    if _is(
        world.info["exogenous_generation_method"] != _safeget(config, "info", "exogenous_generation_method"),
        raise_on_failure,
        warn_on_failure,
        "world.info['exogenous_generation_method'] != self.method",
    ):
        return False
    if expected_world_type and _not(
        isinstance(world, expected_world_type),
        raise_on_failure,
        warn_on_failure,
        "not isinstance(world, self.world_type)",
    ):
        return False

    if expected_types:
        world_agent_types = [
            type(_._obj)  # type: ignore
            for aid, _ in world.agents.items()
            if not is_system_agent(aid)
        ]
        if _not(
            isinclass(world_agent_types, list(expected_types)),
            raise_on_failure,
            warn_on_failure,
            f"not isinclass({world_agent_types=}, {list(expected_types)=})",
        ):
            return False
    return True


def _config_matches_base(
    config: dict[str, Any],
    base: dict[str, Any],
    raise_on_failure: bool,
    warn_on_failure: bool,
):
    if _is(
        _safeget(config, "info", "perishable") != _safeget(base, "info", "perishable"),
        raise_on_failure,
        warn_on_failure,
        f'{_safeget(config, "info", "perishable")=} != {_safeget(base, "info", "perishable")=}',
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "n_steps"),
            _safeget(base, "info", "n_steps"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(config.n_steps, self.n_steps)",
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "n_processes"),
            _safeget(base, "info", "n_processes"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(config.n_processes, self.n_processes)",
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "n_lines"),
            _safeget(base, "info", "n_lines"),
        ),
        raise_on_failure,
        warn_on_failure,
        'not isin(_safeget(config,"info", dict())["n_lines"], config.get("info","n_lines"))',
    ):
        return False
    if _not(
        all(isin(_, _safeget(base, "info", "n_agents_per_process")) for _ in _safeget(config, "info", "n_agents_per_process")),
        raise_on_failure,
        warn_on_failure,
        f"not all( isin(_, self.n_agents_per_process) for _ in config.get('info', dict())['n_agents_per_process'])\n"
        f'{_safeget(base, "info", "n_agents_per_process")=}\n {_safeget(config, "info", "n_agents_per_process")=}',
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "process_inputs_generator"),
            _safeget(base, "info", "process_inputs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(config.get('info', dict())['process_inputs_generator'], self.process_inputs)",
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "process_outputs_generator"),
            _safeget(base, "info", "process_outputs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(config.get('info', dict())['process_outputs_generator'], self.process_outputs)",
    ):
        return False
    if _not(
        isin(
            _safeget(config, "info", "production_costs"),
            _safeget(base, "info", "production_costs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isin(config.get('info', dict())['production_costs'], self.production_costs)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "profit_means"),
            _safeget(base, "info", "profit_means"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['profit_means'], self.profit_means)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "profit_stddevs"),
            _safeget(base, "info", "profit_stddevs"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['profit_stddevs'], self.profit_stddevs)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "max_productivity"),
            _safeget(base, "info", "max_productivity"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['max_productivity'], self.max_productivity)",
    ):
        return False
    if _is(
        _safeget(base, "info", "initial_balance") is None
        and not isin(
            _safeget(config, "info", "initial_balance"),
            _safeget(base, "info", "initial_balance"),
        ),
        raise_on_failure,
        warn_on_failure,
        "self.initial_balance is not None and not isin(config.get('info', dict())['initial_balance'], self.initial_balance)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "exogenous_supply_predictability"),
            _safeget(base, "info", "exogenous_supply_predictability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( config.get('info', dict())['exogenous_supply_predictability'], self.exogenous_supply_predictability,)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "exogenous_sales_predictability"),
            _safeget(base, "info", "exogenous_sales_predictability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( config.get('info', dict())['exogenous_sales_predictability'], self.exogenous_sales_predictability,)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "exogenous_control"),
            _safeget(base, "info", "exogenous_control"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['exogenous_control'], self.exogenous_control)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "cash_availability"),
            _safeget(base, "info", "cash_availability"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['cash_availability'], self.cash_availability)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "shortfall_penalty"),
            _safeget(base, "info", "shortfall_penalty"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['shortfall_penalty'], self.shortfall_penalty)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "shortfall_penalty_dev"),
            _safeget(base, "info", "shortfall_penalty_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat( config.get('info', dict())['shortfall_penalty_dev'], self.shortfall_penalty_dev)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "disposal_cost"),
            _safeget(base, "info", "disposal_cost"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['disposal_cost'], self.disposal_cost)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "disposal_cost_dev"),
            _safeget(base, "info", "disposal_cost_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['disposal_cost_dev'], self.disposal_cost_dev)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "storage_cost"),
            _safeget(base, "info", "storage_cost"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['storage_cost'], self.storage_cost)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "storage_cost_dev"),
            _safeget(base, "info", "storage_cost_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['storage_cost_dev'], self.storage_cost_dev)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "exogenous_price_dev"),
            _safeget(base, "info", "exogenous_price_dev"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['exogenous_price_dev'], self.exogenous_price_dev)",
    ):
        return False
    if _not(
        isinfloat(
            _safeget(config, "info", "price_multiplier"),
            _safeget(base, "info", "price_multiplier"),
        ),
        raise_on_failure,
        warn_on_failure,
        "not isinfloat(config.get('info', dict())['price_multiplier'], self.price_multiplier)",
    ):
        return False
    if _is(
        _safeget(config, "info", "cost_increases_with_level") != _safeget(base, "info", "cost_increases_with_level"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['cost_increases_with_level'] != self.cost_increases_with_level",
    ):
        return False
    if _is(
        _safeget(config, "info", "equal_exogenous_supply") != _safeget(base, "info", "equal_exogenous_supply"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['equal_exogenous_supply'] != self.equal_exogenous_supply",
    ):
        return False
    if _is(
        _safeget(config, "info", "equal_exogenous_sales") != _safeget(base, "info", "equal_exogenous_sales"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['equal_exogenous_sales'] != self.equal_exogenous_sales",
    ):
        return False
    if _is(
        _safeget(config, "info", "cap_exogenous_quantities") != _safeget(base, "info", "cap_exogenous_quantities"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['cap_exogenous_quantities'] != self.cap_exogenous_quantities",
    ):
        return False
    if _is(
        _safeget(config, "info", "force_signing") != _safeget(base, "info", "force_signing"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['force_signing'] != self.force_signing",
    ):
        return False
    if _is(
        _safeget(config, "info", "random_agent_types") != _safeget(base, "info", "random_agent_types"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['random_agent_types'] != self.random_agent_types",
    ):
        return False
    if _is(
        _safeget(config, "info", "penalties_scale") != _safeget(base, "info", "penalties_scale"),
        raise_on_failure,
        warn_on_failure,
        "config.get('info', dict())['penalties_scale'] != self.penalties_scale",
    ):
        return False
    return not _is(
        _safeget(config, "info", "exogenous_generation_method") != _safeget(base, "info", "exogenous_generation_method"),
        raise_on_failure,
        warn_on_failure,
        f' {_safeget(config, "info", "exogenous_generation_method")=} != {_safeget(base, "info", "exogenous_generation_method")=}, ',
    )


@define
class BaseContext(Context, ABC):
    """A context that generates oneshot worlds with agents of a given `types` with predetermined structure and settings"""

    name: str | None = None
    world_type: type[SCMLBaseWorld] = SCML2024OneShotWorld
    world_params: dict[str, Any] = field(factory=dict)
    non_competitors: tuple[str | type[OneShotAgent], ...] = DefaultAgentsOneShot
    placeholder_types: tuple[type[OneShotAgent], ...] = DEFAULT_PLACEHOLDER_AGENT_TYPES
    placeholder_params: tuple[dict, ...] | None = None
    placeholder_levels: tuple[int, ...] | None = None

    @abstractmethod
    def make_config(self) -> dict[str, Any]:
        """Generates a config for a world"""

    @abstractmethod
    def is_valid_world(  # type: ignore
        self,
        world: SCMLBaseWorld,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """
        Checks that the given world could have been generated from this context.

        Args:
            world: The world to check.
            raise_on_failure: Raise an `AssertionError` describing the first failed condition.
            warn_on_failure: Warn describing the first failed condition.
            types: Types of the agents controlled from outside (e.g. the RL agents). If given, every other
                   (non-system) agent must be of one of the context's `non_competitors` types (or of `types`).
                   If not given, the types of other agents are not checked.
            agent_ids: The IDs of the agents whose position in the world (level, partners, ...) is checked.
                       If not given, contexts constraining that position check every agent of one of the
                       given `types` (or of the context's `placeholder_types` if `types` is not given).
        """

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        _ = min_values, level
        raise NotImplementedError(f"{self.__class__.__name__} did not implement `extrtact_context_params`")

    def make(
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> SCMLBaseWorld:
        """Generates the oneshot world and assigns an agent of type `agent_type` to it (see `make_world` for
        `one_offer_per_step`)"""
        if types is None:
            types = self.placeholder_types
            params = self.placeholder_params
        return self.make_world(types, params, name=name, one_offer_per_step=one_offer_per_step)

    def make_world(
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        config: dict[str, Any] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> SCMLBaseWorld:
        """
        Generates a world

        Args:
            one_offer_per_step: Whether each negotiation step is a single offer (half a round), as
                                `SCMLBaseWorld.step_with` needs. ``None`` (default): the world type's default, the
                                schedule of tournament worlds (a full round per step).
        """
        if types is None:
            types = self.placeholder_types
            params = self.placeholder_params
        test_world = config is not None
        if config is None:
            config = self.make_config()
        config = self.world_type.replace_agents(config, self.placeholder_types, types, params)
        if name is None:
            name = unique_name(self.name, sep=".")
        if name is not None:
            config["name"] = name

        kwargs = self.world_params | config
        if one_offer_per_step is not None:
            kwargs["one_offer_per_step"] = one_offer_per_step
        world = self.world_type(**kwargs)
        if test_world:
            assert self.is_valid_world(world, types=types)
        return world

    def generate(  # type: ignore
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> tuple[SCMLBaseWorld, tuple[OneShotAgent, ...]]:
        """Generates the world and assigns an agent to it (``one_offer_per_step``: see `make_world`; tournament
        schedule by default)"""
        if not name:
            name = self.name
        if types is None:
            types = self.placeholder_types
            params = self.placeholder_params
        if isinstance(types, type):
            types = (types,)  # type: ignore
        if isinstance(params, dict):
            params = (params,)
        types = tuple(types) if types else ()
        if len(types) != len(self.placeholder_types):
            raise ValueError(
                f"{self.__class__.__name__} has {len(self.placeholder_types)} placeholder(s) ({self.placeholder_types}) but "
                f"{len(types)} type(s) were given ({types}). Pass `placeholder_types` with one entry per agent to generate."
            )
        if params is not None and len(params) != len(types):
            raise ValueError(f"Got {len(types)} types but {len(params)} params")
        world = self.make(types, params, name, one_offer_per_step=one_offer_per_step)
        if not types:
            return world, ()  # type: ignore
        indices = (getattr(world, "info", None) or {}).get("placeholder_indices", None)
        if indices is not None and len(indices) == len(types):
            # the i-th returned agent is the one created for the i-th type (not the world order)
            agent_ids = [aid for aid in world.agents if not is_system_agent(aid)]
            ids = [agent_ids[i] for i in indices]
        else:
            ids = [id for id, a in world.agents.items() if isinobject(a._obj, types)]  # type: ignore
        if len(ids) != len(types):
            raise ValueError(f"Expected {len(types)} agents of types {types} in the generated world but found {ids}")
        agents = tuple(world.agents[id]._obj for id in ids)  # type: ignore
        return world, agents  # type: ignore

    def is_valid_awi(
        self,
        awi: OneShotAWI,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
    ) -> bool:  # type: ignore
        """
        Checks that the world of the given AWI could have been generated from this context *for the agent owning it*.

        Args:
            awi: The AWI of the agent. Only this agent's position (level, partners, ...) is checked so other
                 agents of the same type elsewhere in the world do not matter.
            raise_on_failure: Raise an `AssertionError` describing the first failed condition.
            warn_on_failure: Warn describing the first failed condition.
            types: If given, every other (non-system) agent must be of one of the context's `non_competitors`
                   types or of `types`. Leave it as `None` at deployment where other competitors' agents can be
                   of any type.
        """
        return self.is_valid_world(
            awi._world,  # type: ignore[attr-defined]
            raise_on_failure=raise_on_failure,
            warn_on_failure=warn_on_failure,
            types=types,
            agent_ids=(awi.agent.id,),
        )

    def contains_context(
        self,
        context: Context,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        n_tests: int = NTESTS,
    ) -> bool:
        """
        Checks (by sampling `n_tests` worlds) that every world generated by `context` is valid for this context.

        Remarks:
            - Each world is checked from the point of view of the agents `context` generated for its placeholders.
        """
        for _ in range(n_tests):
            world, agents = context.generate()
            if not self.is_valid_world(
                world,
                raise_on_failure=raise_on_failure,
                warn_on_failure=warn_on_failure,
                agent_ids=[a.id for a in agents] if agents else None,
            ):
                return False
        return True


@define
class GeneralContext(BaseContext):
    """A context that generates oneshot worlds with agents of a given `types` with predetermined structure and settings"""

    # std vs oneshot
    perishable: bool = True
    # negotiation parameters
    price_multiplier: np.ndarray | tuple[float, float] | float = (1.5, 2.0)
    force_signing = True
    # production graph parameters
    n_steps: tuple[int, int] | int = (20, 200)
    n_processes: tuple[int, int] | int = 2
    n_lines: tuple[int, int] | int = 10
    n_agents_per_process: np.ndarray | list[int] | tuple[int, int] | int = (
        min(N_CONSUMERS[0], N_SUPPLIERS[0]),
        max(N_CONSUMERS[-1], N_SUPPLIERS[-1]),
    )
    # profile parameters
    production_costs: np.ndarray | tuple[int, int] | int = (1, 4)
    cash_availability: tuple[float, float] | float = (1.5, 2.5)
    shortfall_penalty: tuple[float, float] | float = (0.2, 1.0)
    shortfall_penalty_dev: tuple[float, float] | float = (0.0, 0.1)
    disposal_cost: tuple[float, float] | float = (0.0, 0.2)
    disposal_cost_dev: tuple[float, float] | float = (0.0, 0.02)
    storage_cost: tuple[float, float] | float = (0.0, 0.02)
    storage_cost_dev: tuple[float, float] | float = 0
    cost_increases_with_level = True
    penalties_scale: str | list[str] = "trading"
    process_inputs: tuple[int, int] | int = 1
    process_outputs: np.ndarray | tuple[int, int] | int = 1
    # exogenous contract generation parameters
    exogenous_generation_method = "profitable"
    profit_means: np.ndarray | tuple[float, float] | float = (0.1, 0.2)
    profit_stddevs: np.ndarray | tuple[float, float] | float = 0.05
    max_productivity: np.ndarray | tuple[float, float] | float = (0.8, 1.0)
    initial_balance: np.ndarray | tuple[int, int] | int | None = None
    exogenous_supply_predictability: tuple[float, float] | float = (0.6, 0.9)
    exogenous_sales_predictability: tuple[float, float] | float = (0.6, 0.9)
    exogenous_control: tuple[float, float] | float = -1
    exogenous_price_dev: tuple[float, float] | float = (0.1, 0.2)
    equal_exogenous_supply = False
    equal_exogenous_sales = False
    cap_exogenous_quantities: bool = True

    def __attrs_post_init__(self):
        from scml.std.world import StdWorld

        if self.perishable:
            assert not issubclass(self.world_type, StdWorld)
        else:
            assert issubclass(self.world_type, StdWorld)
        if getattr(self.world_type, "is_candidate", False):
            # rule variants (see `make_candidate_world`) reach the worlds of general contexts given their type
            _apply_year_generate_defaults(self)

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        nlines = safemin(self.n_lines) if min_values else safemax(self.n_lines)
        app = self.n_agents_per_process
        if not isinstance(app, Iterable):
            nsuppliers = nconsumers = app
        elif isinstance(app, tuple) and len(app) == 2:
            nsuppliers = nconsumers = app[0] if min_values else app[-1]
        else:
            assert isinstance(app, Sequence)
            n_processes = len(app)

            if level is None:
                mn_consumers, mn_suppliers = min(app[1:]), min(app[:-1])
                mx_consumers, mx_suppliers = max(app[1:]), max(app[:-1])
            else:
                mx_consumers = mn_consumers = app[level + 1] if 0 <= level < n_processes - 1 else 0
                mx_suppliers = mn_suppliers = app[level - 1] if level > 0 else 0
            nsuppliers = mn_suppliers if min_values else mx_suppliers
            nconsumers = mn_consumers if min_values else mx_consumers
        if level is None:
            return ContextParams(self.perishable, nlines, nsuppliers, nconsumers)
        if level == 0:
            nsuppliers = 0
        elif level == -1 or not isinstance(self.n_processes, Iterable) and level == self.n_processes - 1:
            nconsumers = 0
        return ContextParams(self.perishable, nlines, nsuppliers, nconsumers)

    def make_predefined_config(
        self,
        agent_types: list[type[OneShotAgent]],
        agent_processes: list[int],
        agent_params: list[dict[str, Any]],
        n_agents_per_process: list[int],
    ) -> dict[str, Any]:
        """Generates a config for a world"""
        if agent_params is None:
            agent_params = [{} for _ in agent_types]

        return self.world_params | self.world_type.generate(
            agent_types=agent_types,  # type: ignore
            agent_params=agent_params,
            agent_processes=agent_processes,
            perishable=self.perishable,
            n_steps=self.n_steps,
            n_processes=len(n_agents_per_process),
            n_lines=self.n_lines,
            n_agents_per_process=np.asarray(n_agents_per_process),
            process_inputs=self.process_inputs,
            process_outputs=self.process_outputs,
            production_costs=self.production_costs,
            profit_means=self.profit_means,
            profit_stddevs=self.profit_stddevs,
            max_productivity=self.max_productivity,
            initial_balance=self.initial_balance,
            exogenous_supply_predictability=self.exogenous_supply_predictability,
            exogenous_sales_predictability=self.exogenous_sales_predictability,
            exogenous_control=self.exogenous_control,
            cash_availability=self.cash_availability,
            shortfall_penalty=self.shortfall_penalty,
            shortfall_penalty_dev=self.shortfall_penalty_dev,
            disposal_cost=self.disposal_cost,
            disposal_cost_dev=self.disposal_cost_dev,
            storage_cost=self.storage_cost,
            storage_cost_dev=self.storage_cost_dev,
            exogenous_price_dev=self.exogenous_price_dev,
            price_multiplier=self.price_multiplier,
            cost_increases_with_level=self.cost_increases_with_level,
            equal_exogenous_supply=self.equal_exogenous_supply,
            equal_exogenous_sales=self.equal_exogenous_sales,
            cap_exogenous_quantities=self.cap_exogenous_quantities,
            force_signing=self.force_signing,
            random_agent_types=False,
            penalties_scale=self.penalties_scale,
            exogenous_generation_method=self.exogenous_generation_method,
        )

    def contains_context(
        self,
        context: Context,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        n_tests: int = NTESTS,
    ) -> bool:
        if isinstance(context, GeneralContext):
            return self.contains_general_context(context)
        return super().contains_context(context, raise_on_failure, warn_on_failure, n_tests)

    def _assign_types(self, n_processes, types, params, levels, n_agents_per_process):
        """Assigns the placeholder `types` to random agents on their `levels`; other agents get `non_competitors` types.

        Returns:
            agent types, agent processes, agent params and, for every placeholder (in `types` order), the
            index of the agent it was assigned to.
        """
        n_agents = sum(n_agents_per_process)
        perlevel = defaultdict(list)
        for k, (i, t, p) in enumerate(zip(levels, types, params, strict=True)):
            perlevel[i].append((k, t, p))
        placeholder_indices = [-1] * len(types)

        agent_types = list(random.choices(self.non_competitors, k=n_agents))
        agent_params: list[dict[str, Any]] = [{} for _ in agent_types]
        agent_processes = np.zeros(n_agents, dtype=int)
        nxt, indx = 0, -1
        rngs = []
        for level in range(n_processes):
            last = nxt + n_agents_per_process[level]
            agent_processes[nxt:last] = level
            rngs.append((nxt, last))
            nxt += n_agents_per_process[level]
        for i, tp in perlevel.items():
            first, last = rngs[i]
            if last - first < len(tp):
                raise ValueError(f"Cannot put {len(tp)} placeholder agents in level {i} which has only {last - first} agents")

            random.shuffle(tp)
            selected = list(range(first, last))
            random.shuffle(selected)
            selected = selected[: len(tp)]
            for indx, (k, my_type, my_params) in zip(selected, tp, strict=True):
                agent_types[indx] = my_type
                placeholder_indices[k] = indx
                if params:
                    agent_params[indx]["controller_params"] = my_params
        return agent_types, agent_processes, agent_params, placeholder_indices

    def _make_config_with_placeholders(self, n_processes, types, params, levels, n_agents_per_process) -> dict[str, Any]:
        """Makes a config and records the agent index of every placeholder in ``config["info"]["placeholder_indices"]``.

        Remarks:
            - ``config["info"]["placeholder_indices"][i]`` is the index (in ``config["agent_params"]``) of the agent
              created for ``placeholder_types[i]``. `generate` uses it to return the agents in `types` order.
        """
        agent_types, agent_processes, agent_params, indices = self._assign_types(n_processes, types, params, levels, n_agents_per_process)
        config = self.make_predefined_config(agent_types, agent_processes, agent_params, n_agents_per_process)
        config.setdefault("info", {})["placeholder_indices"] = [int(_) for _ in indices]
        return config

    def _distribute_agents(self, n_types):
        n_processes = intin(self.n_processes)

        # distribute agents over production levels (processes)
        n_agents_per_process = make_array(self.n_agents_per_process, n_processes, dtype=int, min_total=n_types)
        return n_processes, n_agents_per_process

    def make_config(self) -> dict[str, Any]:
        """Generates a config for a world"""
        types = self.placeholder_types
        params = [{} for _ in types]
        levels = self.placeholder_levels
        n_processes, n_agents_per_process = self._distribute_agents(len(types))
        assert len(n_agents_per_process) == n_processes

        n_agents = sum(n_agents_per_process)
        assert n_agents >= len(types)

        # find my levels
        if not levels:
            levels = tuple(random.randint(0, n_processes - 1) for _ in types)
            if any(levels.count(i) > n for i, n in enumerate(n_agents_per_process)):
                # more placeholders on a level than it has factories: put them in random distinct factories instead
                factory_levels = [i for i, n in enumerate(n_agents_per_process) for _ in range(int(n))]
                levels = tuple(random.sample(factory_levels, len(types)))

        return self._make_config_with_placeholders(n_processes, types, params, levels, n_agents_per_process)

    def is_valid_world(  # type: ignore
        self,
        world: SCMLBaseWorld,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """Checks that the given world could have been generated from this context (see `BaseContext.is_valid_world`)"""
        _ = agent_ids  # no constraints on the position of agents
        if _is(
            world.perishable != self.perishable,
            raise_on_failure,
            warn_on_failure,
            f"{world.perishable=} != {self.perishable=}",
        ):
            return False
        if _not(
            isin(world.n_steps, self.n_steps),
            raise_on_failure,
            warn_on_failure,
            f"not isin({world.n_steps=}, {self.n_steps=})",
        ):
            return False
        if _not(
            isin(world.n_processes, self.n_processes),
            raise_on_failure,
            warn_on_failure,
            "not isin(world.n_processes, self.n_processes)",
        ):
            return False
        if _not(
            isin(world.info["n_lines"], self.n_lines),
            raise_on_failure,
            warn_on_failure,
            'not isin(world.info["n_lines"], self.n_lines)',
        ):
            return False
        if _not(
            all(isin(_, self.n_agents_per_process) for _ in world.info["n_agents_per_process"]),
            raise_on_failure,
            warn_on_failure,
            f"not all( isin(_, self.n_agents_per_process) for _ in world.info['n_agents_per_process'])\n"
            f"{self.n_agents_per_process=}\n{world.info['n_agents_per_process']=}",
        ):
            return False
        if _not(
            isin(world.info["process_inputs_generator"], self.process_inputs),
            raise_on_failure,
            warn_on_failure,
            "not isin(world.info['process_inputs_generator'], self.process_inputs)",
        ):
            return False
        if _not(
            isin(world.info["process_outputs_generator"], self.process_outputs),
            raise_on_failure,
            warn_on_failure,
            "not isin(world.info['process_outputs_generator'], self.process_outputs)",
        ):
            return False
        if _not(
            isin(world.info["production_costs"], self.production_costs),
            raise_on_failure,
            warn_on_failure,
            "not isin(world.info['production_costs'], self.production_costs)",
        ):
            return False
        if _not(
            isinfloat(world.info["profit_means"], self.profit_means),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['profit_means'], self.profit_means)",
        ):
            return False
        if _not(
            isinfloat(world.info["profit_stddevs"], self.profit_stddevs),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['profit_stddevs'], self.profit_stddevs)",
        ):
            return False
        if _not(
            isinfloat(world.info["max_productivity"], self.max_productivity),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['max_productivity'], self.max_productivity)",
        ):
            return False
        if _is(
            self.initial_balance is not None and not isin(world.info["initial_balance"], self.initial_balance),
            raise_on_failure,
            warn_on_failure,
            "self.initial_balance is not None and not isin(world.info['initial_balance'], self.initial_balance)",
        ):
            return False
        if _not(
            isinfloat(
                world.info["exogenous_supply_predictability"],
                self.exogenous_supply_predictability,
            ),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat( world.info['exogenous_supply_predictability'], self.exogenous_supply_predictability,)",
        ):
            return False
        if _not(
            isinfloat(
                world.info["exogenous_sales_predictability"],
                self.exogenous_sales_predictability,
            ),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat( world.info['exogenous_sales_predictability'], self.exogenous_sales_predictability,)",
        ):
            return False
        if _not(
            isinfloat(world.info["exogenous_control"], self.exogenous_control),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['exogenous_control'], self.exogenous_control)",
        ):
            return False
        if _not(
            isinfloat(world.info["cash_availability"], self.cash_availability),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['cash_availability'], self.cash_availability)",
        ):
            return False
        if _not(
            isinfloat(world.info["shortfall_penalty"], self.shortfall_penalty),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['shortfall_penalty'], self.shortfall_penalty)",
        ):
            return False
        if _not(
            isinfloat(world.info["shortfall_penalty_dev"], self.shortfall_penalty_dev),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat( world.info['shortfall_penalty_dev'], self.shortfall_penalty_dev)",
        ):
            return False
        if _not(
            isinfloat(world.info["disposal_cost"], self.disposal_cost),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['disposal_cost'], self.disposal_cost)",
        ):
            return False
        if _not(
            isinfloat(world.info["disposal_cost_dev"], self.disposal_cost_dev),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['disposal_cost_dev'], self.disposal_cost_dev)",
        ):
            return False
        if _not(
            isinfloat(world.info["storage_cost"], self.storage_cost),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['storage_cost'], self.storage_cost)",
        ):
            return False
        if _not(
            isinfloat(world.info["storage_cost_dev"], self.storage_cost_dev),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['storage_cost_dev'], self.storage_cost_dev)",
        ):
            return False
        if _not(
            isinfloat(world.info["exogenous_price_dev"], self.exogenous_price_dev),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['exogenous_price_dev'], self.exogenous_price_dev)",
        ):
            return False
        if _not(
            isinfloat(world.info["price_multiplier"], self.price_multiplier),
            raise_on_failure,
            warn_on_failure,
            "not isinfloat(world.info['price_multiplier'], self.price_multiplier)",
        ):
            return False
        if _is(
            world.info["cost_increases_with_level"] != self.cost_increases_with_level,
            raise_on_failure,
            warn_on_failure,
            "world.info['cost_increases_with_level'] != self.cost_increases_with_level",
        ):
            return False
        if _is(
            world.info["equal_exogenous_supply"] != self.equal_exogenous_supply,
            raise_on_failure,
            warn_on_failure,
            "world.info['equal_exogenous_supply'] != self.equal_exogenous_supply",
        ):
            return False
        if _is(
            world.info["equal_exogenous_sales"] != self.equal_exogenous_sales,
            raise_on_failure,
            warn_on_failure,
            "world.info['equal_exogenous_sales'] != self.equal_exogenous_sales",
        ):
            return False
        if _is(
            world.info["cap_exogenous_quantities"] != self.cap_exogenous_quantities,
            raise_on_failure,
            warn_on_failure,
            "world.info['cap_exogenous_quantities'] != self.cap_exogenous_quantities",
        ):
            return False
        if _is(
            world.info["force_signing"] != self.force_signing,
            raise_on_failure,
            warn_on_failure,
            "world.info['force_signing'] != self.force_signing",
        ):
            return False
        if _is(
            world.info["random_agent_types"] is not False,
            raise_on_failure,
            warn_on_failure,
            "world.info['random_agent_types'] != False",
        ):
            return False
        if _is(
            world.info["penalties_scale"] != self.penalties_scale,
            raise_on_failure,
            warn_on_failure,
            "world.info['penalties_scale'] != self.penalties_scale",
        ):
            return False
        if _is(
            world.info["exogenous_generation_method"] != self.exogenous_generation_method,
            raise_on_failure,
            warn_on_failure,
            "world.info['exogenous_generation_method'] != self.method",
        ):
            return False
        if _not(
            world_type_matches(self.world_type, type(world), getattr(self, "year", None) is not None),
            raise_on_failure,
            warn_on_failure,
            f"world type {type(world).__name__} does not match {self.world_type.__name__}",
        ):
            return False
        if types:
            world_agent_types = [
                type(_._obj)  # type: ignore
                for aid, _ in world.agents.items()
                if not is_system_agent(aid)
            ]
            if _not(
                isinclass(world_agent_types, list(self.non_competitors) + list(types)),
                raise_on_failure,
                warn_on_failure,
                f"not isinclass({world_agent_types=}, {list(self.non_competitors)=}), {types=}",
            ):
                return False
        return True

    def contains_general_context(self, context: "GeneralContext") -> bool:
        """Checks that the any world generated from the given `context` could have been generated from this context"""
        if context.perishable != self.perishable:
            return False
        if not isin(context.n_steps, self.n_steps):
            return False
        if not isin(context.n_processes, self.n_processes):
            return False
        if not isin(context.n_lines, self.n_lines):
            return False
        if not isin(context.n_agents_per_process, self.n_agents_per_process):
            return False
        if not isin(context.process_inputs, self.process_inputs):
            return False
        if not isin(context.process_outputs, self.process_outputs):
            return False
        if not isin(context.production_costs, self.production_costs):
            return False
        if not isinfloat(context.profit_means, self.profit_means):
            return False
        if not isinfloat(context.profit_stddevs, self.profit_stddevs):
            return False
        if not isinfloat(context.max_productivity, self.max_productivity):
            return False
        if (
            self.initial_balance is not None and not isin(context.initial_balance, self.initial_balance)  # type: ignore
        ) or (
            self.initial_balance is not None and not isin(context.initial_balance, self.initial_balance)  # type: ignore
        ):
            return False
        if not isinfloat(
            context.exogenous_supply_predictability,
            self.exogenous_supply_predictability,
        ):
            return False
        if not isinfloat(
            context.exogenous_sales_predictability,
            self.exogenous_sales_predictability,
        ):
            return False
        if not isinfloat(context.exogenous_control, self.exogenous_control):
            return False
        if not isinfloat(context.cash_availability, self.cash_availability):
            return False
        if not isinfloat(context.shortfall_penalty, self.shortfall_penalty):
            return False
        if not isinfloat(context.shortfall_penalty_dev, self.shortfall_penalty_dev):
            return False
        if not isinfloat(context.disposal_cost, self.disposal_cost):
            return False
        if not isinfloat(context.disposal_cost_dev, self.disposal_cost_dev):
            return False
        if not isinfloat(context.storage_cost, self.storage_cost):
            return False
        if not isinfloat(context.storage_cost_dev, self.storage_cost_dev):
            return False
        if not isinfloat(context.exogenous_price_dev, self.exogenous_price_dev):
            return False
        if not isinfloat(context.price_multiplier, self.price_multiplier):
            return False
        if context.cost_increases_with_level != self.cost_increases_with_level:
            return False
        if context.equal_exogenous_supply != self.equal_exogenous_supply:
            return False
        if context.equal_exogenous_sales != self.equal_exogenous_sales:
            return False
        if context.cap_exogenous_quantities != self.cap_exogenous_quantities:
            return False
        if context.force_signing != self.force_signing:
            return False
        # if context.random_agent_types != self.random_agent_types:
        #     return False
        if context.penalties_scale != self.penalties_scale:
            return False
        if context.exogenous_generation_method != self.exogenous_generation_method:
            return False
        if not world_type_matches(self.world_type, context.world_type, getattr(self, "year", None) is not None):
            return False
        return isinclass(list(context.non_competitors), list(self.non_competitors))


@define
class LimitedPartnerNumbersContext(GeneralContext):
    """Generates a world limiting the range of the agent level, production capacity
    and the number of suppliers, consumers, and optionally same-level competitors."""

    level: int = 0
    n_consumers: tuple[int, int] = N_CONSUMERS
    n_suppliers: tuple[int, int] = (0, 0)
    n_competitors: tuple[int, int] = (N_CONSUMERS[0] - 1, N_CONSUMERS[1] - 1)
    buying_strength: Strength | None = None
    selling_strength: Strength | None = None

    def __attrs_post_init__(self):
        max_n_proceses = max(self.n_processes) if isinstance(self.n_processes, Iterable) else self.n_processes
        assert isin(
            tuple(_ + 1 for _ in self.n_competitors),  # type: ignore
            self.n_agents_per_process,  # type: ignore
        ), f"{self.n_competitors=}, {self.n_agents_per_process=}"
        assert not (self.level > 0 and self.level < max_n_proceses - 1) or (self.n_suppliers[-1] > 1 and self.n_consumers[-1] > 1), (
            f"{self.n_suppliers=}, {self.n_consumers=}, {self.level=}, {self.n_processes=}"
        )
        if self.level == 0:
            assert isin(self.n_consumers, self.n_agents_per_process), f"{self.n_consumers=}, {self.n_agents_per_process=}, {self.level=}"
            assert max(self.n_suppliers) < 1, f"{self.n_suppliers=}, {self.level=}"
            assert min(self.n_consumers) > 0, f"{self.n_consumers=}, {self.n_agents_per_process=}, {self.level=}"
        elif self.level == -1 or isinstance(self.n_processes, int) and self.level == max_n_proceses - 1:
            assert self.level < max_n_proceses, f"{max_n_proceses=}, {self.level=}"
            assert isin(self.n_suppliers, self.n_agents_per_process), f"{self.n_suppliers=}, {self.n_agents_per_process=}, {self.level=}"
            assert max(self.n_consumers) < 1, f"{self.n_consumers=}, {self.n_agents_per_process=}, {self.level=}"
            assert min(self.n_suppliers) > 0, f"{self.n_suppliers=}, {self.level=}"
        else:
            assert isin(self.n_consumers, self.n_agents_per_process), f"{self.n_consumers=}, {self.n_agents_per_process=}, {self.level=}"
            assert isin(self.n_suppliers, self.n_agents_per_process), f"{self.n_suppliers=}, {self.n_agents_per_process=}, {self.level=}"

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        assert level is None or level == self.level
        nlines = safemin(self.n_lines) if min_values else safemax(self.n_lines)
        nsuppliers = self.n_suppliers[0 if min_values else -1]
        nconsumers = self.n_consumers[0 if min_values else -1]
        return ContextParams(self.perishable, nlines, int(nsuppliers), int(nconsumers))

    def make_config(self) -> dict[str, Any]:
        """Generates a config"""
        types = self.placeholder_types
        params = [{} for _ in types] if self.placeholder_params is None else self.placeholder_params
        levels = self.placeholder_levels
        assert levels is None or all(_ == self.level for _ in levels), (
            "LimitedPartnerNumbersContext does not allow you to decide the levels of "
            "the agents when creating the config as it uses its internal level "
            "and assigns all placeholder agents to it: {self.level=}, {levels=}"
        )
        levels = tuple(self.level for _ in types)
        if params is None:
            params = tuple({} for _ in types)
        n_processes, n_agents_per_process = self._distribute_agents(len(types))
        # find my level
        my_level = n_processes - 1 if self.level < 0 else self.level
        n_competitors = self.n_competitors
        # Sample n_suppliers and n_consumers from context constraints
        # When strength is specified, use sample_with_strength which considers the constraint
        # Otherwise, sample directly from the context's n_suppliers/n_consumers ranges
        if self.buying_strength is not None:
            n_competitors, n_suppliers = sample_with_strength(n_competitors, self.n_suppliers, self.buying_strength)
        else:
            n_suppliers = intin(self.n_suppliers) if my_level > 0 else 0
        if self.selling_strength is not None:
            n_competitors, n_consumers = sample_with_strength(n_competitors, self.n_consumers, self.selling_strength)
        else:
            n_consumers = intin(self.n_consumers) if my_level < n_processes - 1 else 0
        n_competitors = intin(n_competitors)

        # override the number of consumers and number of suppliers to match my choice
        if my_level == 0:
            n_agents_per_process[1] = n_consumers
        elif my_level == n_processes - 1:
            n_agents_per_process[my_level - 1] = n_suppliers
        else:
            n_agents_per_process[my_level + 1] = n_consumers
            n_agents_per_process[my_level - 1] = n_suppliers
        n_agents_per_process[my_level] = max(len(types), n_competitors + 1)
        for k, n in enumerate(n_agents_per_process):
            assert isin(n, self.n_agents_per_process), (
                f"Level {k} has {n} agents which is not in {self.n_agents_per_process}"
                f": {self.n_suppliers=}, {self.n_competitors=}, {self.n_consumers=}"
                f": {self.selling_strength=}, {self.buying_strength=}\n{n_agents_per_process}"
                f"\n{self.n_agents_per_process}"
                f"\n {n_suppliers=}, {n_competitors=}, {n_consumers=}"
            )

        return self._make_config_with_placeholders(n_processes, types, params, levels, n_agents_per_process)

    def find_test_agents(
        self,
        world: SCMLBaseWorld,
        types: tuple[type[OneShotAgent], ...] | None = None,
    ) -> list[str]:
        if types is None:
            types = self.placeholder_types
        return [aid for aid, agent in world.agents.items() if isinobject(agent._obj, types)]

    def is_valid_world(  # type: ignore
        self,
        world: SCMLBaseWorld,
        types: tuple[type[OneShotAgent], ...] | None = None,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """Checks that the given world could have been generated from this context (see `BaseContext.is_valid_world`)"""
        if agent_ids is None:
            agent_ids = self.find_test_agents(world, types if types is not None else self.placeholder_types)
            if _not(
                bool(agent_ids),
                raise_on_failure,
                warn_on_failure,
                f"Found no agents of types {types if types is not None else self.placeholder_types} to check",
            ):
                return False
        n_processes = world.n_processes
        expected_level = self.level
        # Handle -1 as "last level" (n_processes - 1)
        if expected_level == -1:
            expected_level = n_processes - 1
        for aid in agent_ids:
            my_level = world.agent_profiles[aid].input_product
            if _is(
                my_level != expected_level,
                raise_on_failure,
                warn_on_failure,
                f"Agent {aid} of type {world.agents[aid]._obj.__class__.__name__} "
                f"is on level {my_level} but expected to be on level {expected_level}",
            ):
                return False
            is_first_level = my_level == 0
            is_last_level = my_level == n_processes - 1
            my_suppliers = [_ for _ in world.agent_suppliers[aid] if not is_system_agent(_)]
            my_consumers = [_ for _ in world.agent_consumers[aid] if not is_system_agent(_)]
            my_competitors = world.suppliers[my_level + 1] if not is_last_level else world.suppliers[-1]
            assert aid in my_competitors, f"{aid} not found in its competitors!! {my_competitors=}. My level is {my_level}"
            my_competitors = [_ for _ in my_competitors if _ != aid]
            n_consumers, n_suppliers = len(my_consumers), len(my_suppliers)
            n_competitors = len(my_competitors)
            if _not(
                isin(n_competitors, self.n_competitors),
                raise_on_failure,
                warn_on_failure,
                f"Invalid n_competitors: {n_competitors=} != {self.n_competitors=}",
            ):
                return False
            if self.buying_strength is not None:
                if self.buying_strength == Strength.Strong:
                    if _not(
                        n_suppliers >= n_competitors + 1,
                        raise_on_failure=raise_on_failure,
                        warn_on_failure=warn_on_failure,
                        message=f"Strength {self.buying_strength} but {n_suppliers=} and {n_competitors=}",
                    ):
                        return False
                elif self.buying_strength == Strength.Weak:
                    if _not(
                        n_suppliers <= n_competitors - 1,
                        raise_on_failure=raise_on_failure,
                        warn_on_failure=warn_on_failure,
                        message=f"Strength {self.buying_strength} but {n_suppliers=} and {n_competitors=}",
                    ):
                        return False
                elif self.buying_strength == Strength.Balanced and _not(
                    n_competitors - 1 <= n_suppliers <= n_competitors + 1,
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Strength {self.buying_strength} but {n_suppliers=} and {n_competitors=}",
                ):
                    return False

            if self.selling_strength is not None:
                if self.selling_strength == Strength.Strong:
                    if _not(
                        n_consumers >= n_competitors + 1,
                        raise_on_failure=raise_on_failure,
                        warn_on_failure=warn_on_failure,
                        message=f"Strength {self.selling_strength} but {n_consumers=} and {n_competitors=}",
                    ):
                        return False
                elif self.selling_strength == Strength.Weak:
                    if _not(
                        n_consumers <= n_competitors - 1,
                        raise_on_failure=raise_on_failure,
                        warn_on_failure=warn_on_failure,
                        message=f"Strength {self.selling_strength} but {n_consumers=} and {n_competitors=}",
                    ):
                        return False
                elif self.selling_strength == Strength.Balanced and _not(
                    n_competitors - 1 <= n_consumers <= n_competitors + 1,
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Strength {self.selling_strength} but {n_consumers=} and {n_competitors=}",
                ):
                    return False

            if is_first_level:
                if _not(
                    isin(n_consumers, self.n_consumers),
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Invalid n_consumers: {n_consumers=} != {self.n_consumers=}",
                ):
                    return False
                if _is(
                    n_suppliers != 0,
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=(
                        f"Invalid n_suppliers for {aid} (at level {my_level} "
                        f"[of {world.n_processes} processes]): {len(my_suppliers)=} != 1\nAll Suppliers: {world.suppliers}"
                    ),
                ):
                    return False
            elif is_last_level:
                if _not(
                    isin(n_suppliers, self.n_suppliers),
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Invalid n_suppliers: {n_suppliers=} != {self.n_suppliers=}",
                ):
                    return False
                if _is(
                    n_consumers != 0,
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Invalid n_conumsers: {len(my_consumers)=} != 1",
                ):
                    return False
            else:
                if _not(
                    isin(n_suppliers, self.n_suppliers),
                    raise_on_failure=raise_on_failure,
                    warn_on_failure=warn_on_failure,
                    message=f"Invalid n_suppliers: {n_suppliers=} not in {self.n_suppliers=}",
                ):
                    return False
                if _not(
                    isin(n_consumers, self.n_consumers),
                    raise_on_failure,
                    warn_on_failure,
                    message=f"Invalid n_consumers: {n_consumers=} not in {self.n_consumers=}",
                ):
                    return False
        return super().is_valid_world(world, raise_on_failure=raise_on_failure, warn_on_failure=warn_on_failure, types=types)

    def contains_limited_partner_context(
        self,
        context: "LimitedPartnerNumbersContext",
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
    ) -> bool:
        if _not(
            isin(context.n_processes, self.n_processes),
            raise_on_failure,
            warn_on_failure,
            "not isin(context.n_processes, self.n_processes)",
        ):
            return False
        if _not(
            isin(context.level, self.level),
            raise_on_failure,
            warn_on_failure,
            "not isin(context.level, self.level)",
        ):
            return False
        if _not(
            isin(context.n_consumers, self.n_consumers),
            raise_on_failure,
            warn_on_failure,
            "not isin(context.n_consumers, self.n_consumers)",
        ):
            return False
        if _not(
            isin(context.n_suppliers, self.n_suppliers),
            raise_on_failure,
            warn_on_failure,
            "not isin(context.n_suppliers, self.n_suppliers)",
        ):
            return False
        if _not(
            isin(context.n_competitors, self.n_competitors),
            raise_on_failure,
            warn_on_failure,
            "not isin(context.n_competitors, self.n_competitors)",
        ):
            return False
        for name in ("buying_strength", "selling_strength"):
            mine = getattr(self, name)
            if _is(
                mine is not None and getattr(context, name) != mine,
                raise_on_failure,
                warn_on_failure,
                f"{name}: {getattr(context, name)} is not guaranteed to satisfy {mine}",
            ):
                return False
        return self.contains_general_context(context)

    def contains_context(
        self,
        context: Context,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        n_tests: int = NTESTS,
    ) -> bool:
        """Checks that the any world generated from the given `context` could have been generated from this context

        Remarks:
            - Another `LimitedPartnerNumbersContext` is compared parameter by parameter.
            - Any other context does not constrain the position of its agents: its general parameters (if it is a
              `GeneralContext`) are compared and then `n_tests` sampled worlds are checked (see `BaseContext.contains_context`).
        """
        if isinstance(context, LimitedPartnerNumbersContext):
            return self.contains_limited_partner_context(
                context,
                raise_on_failure=raise_on_failure,
                warn_on_failure=warn_on_failure,
            )
        if isinstance(context, GeneralContext) and not self.contains_general_context(context):
            return False
        return BaseContext.contains_context(self, context, raise_on_failure, warn_on_failure, n_tests)


@define
class FixedPartnerNumbersContext(LimitedPartnerNumbersContext):
    """Generates a world limiting the range of the agent level, production capacity
    and the number of suppliers, consumers, and optionally same-level competitors."""

    level: int = 0
    n_consumers: int = 4  # type: ignore
    n_suppliers: int = 0  # type: ignore
    n_competitors: int = 3  # type: ignore

    def __attrs_post_init__(self):
        object.__setattr__(self, "n_consumers", (self.n_consumers, self.n_consumers))
        object.__setattr__(self, "n_suppliers", (self.n_suppliers, self.n_suppliers))
        object.__setattr__(self, "n_competitors", (self.n_competitors, self.n_competitors))
        super().__attrs_post_init__()
        object.__setattr__(self, "n_consumers", self.n_consumers[0])  # type: ignore
        object.__setattr__(self, "n_suppliers", self.n_suppliers[0])  # type: ignore
        object.__setattr__(self, "n_competitors", self.n_competitors[0])  # type: ignore

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        assert level is None or level == self.level
        nlines = safemin(self.n_lines) if min_values else safemax(self.n_lines)
        nsuppliers = self.n_suppliers
        nconsumers = self.n_consumers
        return ContextParams(self.perishable, nlines, int(nsuppliers), int(nconsumers))


@define
class MonopolicContext(LimitedPartnerNumbersContext):
    """An agent that has no competitors in the same level as themselves"""

    # n_competitors: tuple[int, int] = field(default=(0, 0), converter=lambda _: (0, 0))
    n_competitors: tuple[int, int] = (0, 0)
    n_agents_per_process: np.ndarray | list[int] | tuple[int, int] | int = field(
        default=(1, max(N_CONSUMERS[-1], N_SUPPLIERS[-1])),
        converter=lambda _: (1, max(N_CONSUMERS[-1], N_SUPPLIERS[-1])),
    )

    def __attrs_post_init__(self):
        npp = self.n_agents_per_process
        if isinstance(npp, int):
            assert npp == 1, f"You passed {self.n_agents_per_process=} to a MonopolicContext but this MUST be one in this case"
        elif isinstance(npp, tuple):
            npp = (min(1, npp[0]), npp[1])
        else:
            npp = list(set(list(npp) + [1]))
        object.__setattr__(self, "n_agents_per_process", npp)
        return super().__attrs_post_init__()


@define
class SingleAgentPerLevelConsumerContext(MonopolicContext):
    """A world in which every level has exactly one factory and the agent is a consumer"""

    level: int = -1
    n_consumers: tuple[int, int] = (0, 0)
    n_suppliers: tuple[int, int] = (1, 1)
    n_agents_per_process: np.ndarray | list[int] | tuple[int, int] | int = field(default=1, converter=lambda _: 1)


@define
class SingleAgentPerLevelSupplierContext(MonopolicContext):
    """A world in which every level has exactly one factory and the agent is a supplier"""

    level: int = 0
    n_consumers: tuple[int, int] = (1, 1)
    n_suppliers: tuple[int, int] = (0, 0)
    n_agents_per_process: np.ndarray | list[int] | tuple[int, int] | int = field(default=1, converter=lambda _: 1)


@define
class EutopiaContext(MonopolicContext):
    """An unrealistic context in which the agent is the only one in its level and all other agents are nice."""

    non_competitors: tuple[str | type[OneShotAgent], ...] = field(default=(NiceAgent,), converter=lambda _: (NiceAgent,))


@define
class EutopiaSupplierContext(EutopiaContext):
    """An unrealistic context in which the agent is the only supplier and all consumers are nice."""

    level: int = field(default=0, converter=lambda _: 0)
    n_consumers: tuple[int, int] = N_CONSUMERS
    n_suppliers: tuple[int, int] = (0, 0)


@define
class EutopiaConsumerContext(EutopiaContext):
    """An unrealistic context in which the agent is the only consumer and all suppliers are nice."""

    level: int = field(default=-1, converter=lambda _: -1)
    n_consumers: tuple[int, int] = (0, 0)
    n_suppliers: tuple[int, int] = N_SUPPLIERS


@define
class FixedPartnerNumbersOneShotContext(FixedPartnerNumbersContext): ...


@define
class ANACContext(GeneralContext):
    """Generates a oneshot world with no constraints except compatibility with a specific ANAC competition year."""

    year: int = 2024

    def __attrs_post_init__(self):
        object.__setattr__(self, "world_type", _year_world_type(self, ONESHOT_YEAR_WORLDS[self.year]))
        _apply_year_generate_defaults(self)


@define
class LimitedPartnerNumbersOneShotContext(LimitedPartnerNumbersContext):
    """Generates a oneshot world limiting the range of the agent level, production capacity
    and the number of suppliers, consumers, and optionally same-level competitors."""

    year: int = 2024
    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = ONESHOT_YEAR_WORLDS
    """The world type of every year (std subclasses map years to std worlds)."""

    def __attrs_post_init__(self):
        object.__setattr__(self, "world_type", _year_world_type(self, type(self)._year_worlds[self.year]))
        # the year's sizes and partner ranges first, so that the checks of the base class see them
        _apply_year_generate_defaults(self)
        for strength, partners in ((self.buying_strength, self.n_suppliers), (self.selling_strength, self.n_consumers)):
            if not strength_possible(self.n_competitors, partners, strength):
                raise ValueError(
                    f"{type(self).__name__}(year={self.year}) cannot generate worlds with strength {strength}: "
                    f"{self.n_competitors=}, partners={partners}, {self.n_agents_per_process=}"
                )
        super().__attrs_post_init__()


@define
class ANACOneShotContext(ANACContext):
    """Generates a oneshot world with no constraints except compatibility with a specific ANAC competition year."""

    def __attrs_post_init__(self):
        object.__setattr__(self, "world_type", _year_world_type(self, ONESHOT_YEAR_WORLDS[self.year]))
        _apply_year_generate_defaults(self)


@define
class SupplierContext(LimitedPartnerNumbersOneShotContext):
    """A world context that can generate any world compatible with the observation encoder"""

    def __init__(self, *args, **kwargs):
        n_agents_per_process = (
            min(N_SUPPLIERS[0], N_CONSUMERS[0]),  # type: ignore
            max(N_SUPPLIERS[1], N_CONSUMERS[1]),  # type: ignore
        )
        kwargs |= {
            "n_suppliers": (0, 0),  # suppliers have no suppliers
            "n_consumers": N_CONSUMERS,
            "n_competitors": (N_SUPPLIERS[0] - 1, N_SUPPLIERS[1] - 1),
            "n_agents_per_process": n_agents_per_process,
            "level": 0,  # suppliers are always in the first level
        }
        super().__init__(*args, **kwargs)


@define
class StrongSupplierContext(SupplierContext):
    """A supplier with almost many consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Strong}
        super().__init__(*args, **kwargs)


@define
class BalancedSupplierContext(SupplierContext):
    """A supplier with almost same number of consumers as competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Balanced}
        super().__init__(*args, **kwargs)


@define
class WeakSupplierContext(SupplierContext):
    """A supplier with few consumers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"selling_strength": Strength.Weak}
        super().__init__(*args, **kwargs)


@define
class ConsumerContext(LimitedPartnerNumbersOneShotContext):
    """A world context that can generate any world compatible with the observation encoder"""

    def __init__(self, *args, **kwargs):
        n_agents_per_process = (
            min(N_SUPPLIERS[0], N_CONSUMERS[0]),  # type: ignore
            max(N_SUPPLIERS[1], N_CONSUMERS[1]),  # type: ignore
        )
        kwargs |= {
            "n_suppliers": N_SUPPLIERS,
            "n_consumers": (0, 0),  # consumers have no consumers
            "n_competitors": (N_CONSUMERS[0] - 1, N_CONSUMERS[1] - 1),
            "n_agents_per_process": n_agents_per_process,
            "level": -1,  # consumers are always in the last level
        }
        super().__init__(*args, **kwargs)


@define
class StrongConsumerContext(ConsumerContext):
    """A consumer with almost many suppliers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Strong}
        super().__init__(*args, **kwargs)


@define
class BalancedConsumerContext(ConsumerContext):
    """A consumer with almost same number of suppliers as competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Balanced}
        super().__init__(*args, **kwargs)


@define
class WeakConsumerContext(ConsumerContext):
    """A consumer with few suppliers relative to competitors"""

    def __init__(self, *args, **kwargs):
        kwargs |= {"buying_strength": Strength.Weak}
        super().__init__(*args, **kwargs)


@define
class OneShotContext(GeneralContext):
    """A basic context fixing stationary world config parameters"""


@define
class RepeatingContext(BaseContext):
    """Encapsulates one or more configs and switches between them when asked to generate or make something."""

    configs: tuple[dict[str, Any], ...] = field(factory=lambda: (GeneralContext().make_config(),))
    randomize: bool = True
    rename: bool = True
    _next: int = field(init=False, default=0)

    def __attrs_post_init__(self):
        if not self.configs:
            raise ValueError("RepeatingContext with no configs")

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        nlines, nsuppliers, nconsumers = 0, 0, 0
        nlines = min(get_n_lines(_)[0] for _ in self.configs)
        perishables = {_.get("perishable", None) for _ in self.configs}
        assert len(perishables) == 1, f"Found {perishables} perishables. We cannot combine OneShot and Std worlds here"
        perishable = list(perishables)[0]
        assert len(self.placeholder_types) == 1
        mn_suppliers, mx_suppliers = float("inf"), float("-inf")
        mn_consumers, mx_consumers = float("inf"), float("-inf")
        mn_competitors = float("inf")
        for config in self.configs:
            app = get_n_agents_per_process(config)
            n_processes = len(app)
            existing_types = [_.get("controller_type", None) for _ in config["agent_params"]]
            try:
                agent_indx = existing_types.index(self.placeholder_types[0])
            except ValueError:
                raise ValueError(f"Cannot find {self.placeholder_types[0]=} in {existing_types=}") from None

            my_level = config["profiles"][agent_indx].level
            assert level is None or my_level == level

            mn_suppliers = min(mn_suppliers, app[my_level - 1] if my_level else 0)
            mx_suppliers = max(mx_suppliers, app[my_level - 1] if my_level else 0)
            mn_consumers = min(
                mn_consumers,
                app[my_level + 1] if my_level < n_processes - 1 else 0,
            )
            mx_consumers = max(
                mx_consumers,
                app[my_level + 1] if my_level < n_processes - 1 else 0,
            )
            mn_competitors = min(mn_competitors, app[my_level])
        nsuppliers = mn_suppliers if min_values else mx_suppliers
        nconsumers = mn_consumers if min_values else mx_consumers
        return ContextParams(perishable, nlines, int(nsuppliers), int(nconsumers))

    def make_config(
        self,
        types: tuple[type[OneShotAgent], ...] = DEFAULT_PLACEHOLDER_AGENT_TYPES,
        params: tuple[dict[str, Any], ...] | None = None,
    ) -> dict[str, Any]:
        if not self.configs:
            raise ValueError("No configs to generate from")
        if self.randomize:
            self._next = random.randint(0, len(self.configs) - 1)
        config = self.configs[self._next]
        self._next = (self._next + 1) % len(self.configs)
        config = self.world_type.replace_agents(config, self.placeholder_types, types, params)
        if self.rename:
            config["name"] = unique_name(f"c{self._next}", add_time=False, rand_digits=6, sep="")
        return config

    @classmethod
    def from_context(
        cls: type,
        context: BaseContext,
        n: int = 1,
        types: tuple[type[OneShotAgent]] = DEFAULT_PLACEHOLDER_AGENT_TYPES,
        rename: bool = False,
        randomize: bool = False,
    ):
        return cls(
            configs=tuple(context.make_config() for _ in range(n)),
            placeholder_types=types,
            rename=rename,
            randomize=randomize,
        )

    def contains_repeating_context(
        self,
        context: "RepeatingContext",
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
    ):
        for config in context.configs:
            if any(_config_matches_base(config, base, raise_on_failure, warn_on_failure) for base in self.configs):
                break
        else:
            return False
        return True

    def is_valid_world(
        self,
        world: SCMLBaseWorld,
        raise_on_failure=RAISE_ON_FAILURE,
        warn_on_failure=WARN_ON_FAILURE,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """Checks that the given world could have been generated from this context"""
        _ = agent_ids
        for config in self.configs:
            if _world_matches_config(
                world,
                config,
                expected_types=list(self.non_competitors) + list(types) if types else None,
                expected_world_type=self.world_type,
                raise_on_failure=raise_on_failure,
                warn_on_failure=warn_on_failure,
            ):
                return True
        return False

    def contains_context(
        self,
        context: Context,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        n_tests: int = NTESTS,
    ) -> bool:
        if isinstance(context, RepeatingContext):
            return self.contains_repeating_context(context, raise_on_failure, warn_on_failure)
        return super().contains_context(context, raise_on_failure, warn_on_failure, n_tests)


def seed_construction(seed: int) -> None:
    """Seeds the global random generators that worlds (and fast-simulator markets) draw from when created."""
    random.seed(seed)
    np.random.seed(seed % (2**32))


_GREEDY_DRAWS = {
    "concession_exponent": "_e",
    "step_price_slack": "_step_price_slack",
    "opp_price_slack": "_opp_price_slack",
    "opp_acc_price_slack": "_opp_acc_price_slack",
    "range_slack": "_range_slack",
}
"""Constructor parameters that the built-in greedy agents draw at random when they are not passed -> their attributes."""


def _draws_parameters(agent_type: Any) -> bool:
    """Whether agents of this type draw constructor parameters at random (the built-in greedy agents)."""
    from negmas.helpers import get_class

    from scml.oneshot.agents.greedy import GreedyOneShotAgent
    from scml.std.agents.greedy import GreedyStdAgent

    return (get_class(agent_type) if isinstance(agent_type, str) else agent_type) in (GreedyOneShotAgent, GreedyStdAgent)


BILATERAL_SIDES = ("supplier", "consumer", "either", "both")
"""Where a `BilateralContext` puts its placeholders: the supplier (level 0), the consumer (level 1), either one (drawn
for every world) or both."""


def _generate_default(world_type: type[SCMLBaseWorld], name: str, default: Any = None) -> Any:
    """The value `world_type.generate` uses for the parameter `name` when it is not passed (its ``generate_rules``
    entry, otherwise the default in the signature of the first `generate` in the MRO that declares it)."""
    import inspect

    rules = getattr(world_type, "generate_rules", None) or {}
    if name in rules:
        return rules[name]
    for cls in world_type.__mro__:
        method = cls.__dict__.get("generate")
        if method is None:
            continue
        func = getattr(method, "__func__", method)
        param = inspect.signature(func).parameters.get(name)
        if param is not None and param.default is not inspect.Parameter.empty:
            return param.default
    return default


@define
class BilateralContext(BaseContext):
    """
    Generates worlds with exactly two factories: one supplier (level 0) and one consumer (level 1).

    Args:
        side: Where the placeholders (the controlled factories) are: ``"supplier"``, ``"consumer"``, ``"either"`` (one
              placeholder on a side drawn for every world) or ``"both"`` (two placeholders: the supplier then the
              consumer).
        year: Competition year. The worlds follow its rules (its world type and generation defaults).
        non_competitors: The agent types that may run the factory without a placeholder (one is drawn for every
                         world). Default: the background agents of the year (`scml.utils.default_non_competitors`).
                         A single type fixes the partner. Not used with ``side="both"`` (empty by default).
        non_competitor_params: Constructor parameters of each type in `non_competitors` (optional).
        n_steps: Days per world (an int or a range). ``None``: the default of the year's ``generate``.
        generate_kwargs: Other parameters passed to the world type's ``generate`` (e.g. ``n_lines``).
        repeat_world: Generate ONE config (at the first call of `make_config`) and give every world a copy of it: the
                      same agents, profiles, exogenous contracts and side of the placeholder in every world. Every world
                      is also created from the same random state (`construction_seed`), so what the world draws when
                      created (the per-day penalties) is the same too, in the standard and the fast simulator. The
                      parameters a built-in greedy partner draws when created (e.g. how fast it concedes) are drawn once
                      and kept in the config, so the partner is the same in every world, in both simulators and whatever
                      agent is in the controlled seat. Only what agents draw while running can differ.
        world_seed: Seed of the generated configs (the global random state is restored afterwards). With
                    `repeat_world`, pass it to get the same world in every process (e.g. vector environments).
        world_params: Parameters passed to the world's constructor.
        world_type: A rule variant of the year's world type (see `scml.oneshot.world.make_candidate_world`).
        placeholder_types: The types of the controlled factories (default: `Placeholder`, one per placeholder).

    Remarks:
        - Codecs built on this context have one partner slot per side the controlled factory can be on: one slot for
          ``"supplier"`` / ``"consumer"`` and two (one supplier, one consumer) for ``"either"`` / ``"both"``.
        - ``config["info"]["placeholder_indices"]`` gives the factory (0: supplier, 1: consumer) of every
          placeholder, so `generate` returns the agents in placeholder order.
    """

    side: str = "either"
    year: int = 2027
    non_competitor_params: tuple[dict[str, Any], ...] | None = None
    n_steps: int | tuple[int, int] | None = None
    generate_kwargs: dict[str, Any] = field(factory=dict)
    repeat_world: bool = False
    world_seed: int | None = None
    _repeated_config: dict[str, Any] | None = field(init=False, default=None, eq=False, repr=False)
    _construction_seed: int | None = field(init=False, default=None, eq=False, repr=False)
    _year_worlds: ClassVar[dict[int, type[SCMLBaseWorld]]] = ONESHOT_YEAR_WORLDS
    _oneshot: ClassVar[bool] = True
    codec_from_context: ClassVar[bool] = True
    """Self-play environments over this context (`scml.oneshot.rl.selfplay.make_selfplay_env`) build their default codec
    on it (instead of on the year's tournament context)."""

    def __attrs_post_init__(self):
        if self.side not in BILATERAL_SIDES:
            raise ValueError(f"Unknown side {self.side!r}: use one of {BILATERAL_SIDES}")
        if self.year not in type(self)._year_worlds:
            raise ValueError(f"No world type for {self.year=}: use one of {sorted(type(self)._year_worlds)}")
        explicit = _explicit_fields(self)
        object.__setattr__(self, "world_type", _year_world_type(self, type(self)._year_worlds[self.year]))
        n = 2 if self.side == "both" else 1
        if "placeholder_types" not in explicit:
            from scml.placement import _default_placeholder

            types: tuple = (_default_placeholder(self.world_type),) * n
        else:
            types = tuple(self.placeholder_types)
            if len(types) == 1 and n == 2:
                types = types * 2
        if len(types) != n:
            raise ValueError(f"side={self.side!r} needs {n} placeholder type(s) but got {len(types)}")
        object.__setattr__(self, "placeholder_types", types)
        if self.placeholder_params is not None and len(self.placeholder_params) != n:
            raise ValueError(f"Got {len(self.placeholder_params)} placeholder params for {n} placeholder(s)")
        levels = self._placeholder_levels()
        if "placeholder_levels" in explicit and self.placeholder_levels is not None and tuple(self.placeholder_levels) != levels:
            raise ValueError(f"placeholder_levels must be {levels} for side={self.side!r} (got {self.placeholder_levels})")
        object.__setattr__(self, "placeholder_levels", levels)
        if "non_competitors" not in explicit:
            if self.side == "both":
                pool: tuple = ()
            else:
                from scml.utils import default_non_competitors

                pool = tuple(default_non_competitors(self.year, type(self)._oneshot))
            object.__setattr__(self, "non_competitors", pool)
        if isinstance(self.non_competitors, (type, str)):
            object.__setattr__(self, "non_competitors", (self.non_competitors,))
        object.__setattr__(self, "non_competitors", tuple(self.non_competitors))
        if self.side != "both" and not self.non_competitors:
            raise ValueError(f"side={self.side!r} needs at least one type in non_competitors to run the other factory")
        if self.non_competitor_params is not None and len(self.non_competitor_params) != len(self.non_competitors):
            raise ValueError(f"Got {len(self.non_competitor_params)} non_competitor_params for {len(self.non_competitors)} types")
        bad = [
            k
            for k in ("agent_types", "agent_params", "agent_processes", "n_processes", "n_agents_per_process")
            if k in self.generate_kwargs
        ]
        if bad:
            raise ValueError(f"Cannot pass {bad} in generate_kwargs: the worlds always have one supplier and one consumer")

    def _placeholder_levels(self) -> tuple[int, ...] | None:
        return {"supplier": (0,), "consumer": (1,), "either": None, "both": (0, 1)}[self.side]

    @property
    def n_processes(self) -> int:
        """Number of levels of the generated worlds (always 2)."""
        return 2

    @property
    def n_agents_per_process(self) -> int:
        """Number of factories per level of the generated worlds (always 1)."""
        return 1

    @property
    def n_lines(self) -> int | tuple[int, int]:
        """Production lines per factory of the generated worlds."""
        return self.generate_kwargs.get("n_lines", _generate_default(self.world_type, "n_lines", 10))

    @property
    def level(self) -> int | None:
        """The level of the controlled factory when `side` fixes it (0: supplier, -1: consumer), otherwise ``None``.

        Remarks:
            - Deployed codecs built on this context (`scml.oneshot.rl.marl.deployment_context`) are used only at this
              level, as those of other level-fixed contexts (e.g. `SupplierContext`, `ConsumerContext`).
        """
        return {"supplier": 0, "consumer": -1}.get(self.side)

    @property
    def allowed_levels(self) -> tuple[int, ...]:
        """The levels a placeholder can be on."""
        return {"supplier": (0,), "consumer": (1,)}.get(self.side, (0, 1))

    def extract_context_params(self, min_values: bool, level: int | None = None) -> ContextParams:
        """Parameters used by RL codecs to size their spaces: one partner on every side a placeholder can face."""
        from scml.std.world import StdWorld

        n_lines = self.n_lines
        if isinstance(n_lines, Iterable):
            n_lines = min(n_lines) if min_values else max(n_lines)  # type: ignore[type-var]
        perishable = not issubclass(self.world_type, StdWorld)
        levels = self.allowed_levels if level is None else (level % 2,)
        n_suppliers = 1 if 1 in levels else 0
        n_consumers = 1 if 0 in levels else 0
        return ContextParams(perishable, int(n_lines), n_suppliers, n_consumers)  # type: ignore[arg-type]

    def make_config(self) -> dict[str, Any]:
        """A config with one supplier and one consumer, the placeholders on their sides and partners from `non_competitors`."""
        if self.repeat_world and self._repeated_config is not None:
            config = copy.deepcopy(self._repeated_config)
        elif self.world_seed is None:
            config = self._make_config()
        else:
            from scml.selfplay import preserved_random_state

            with preserved_random_state():
                random.seed(self.world_seed)
                np.random.seed(self.world_seed % (2**32))
                config = self._make_config()
        if self.repeat_world and self._repeated_config is None:
            seed = self.world_seed if self.world_seed is not None else random.randrange(2**31)
            object.__setattr__(self, "_construction_seed", int(seed))
            self._fix_drawn_parameters(config)
            object.__setattr__(self, "_repeated_config", copy.deepcopy(config))
        if self.name:
            config["name"] = unique_name(self.name, add_time=False, rand_digits=4, sep=".")
        return config

    def _fix_drawn_parameters(self, config: dict[str, Any]) -> None:
        """Stores in `config` the parameters its agents draw at random when the repeated world is created.

        Remarks:
            - They are read from one real world created from `construction_seed`. Without them the fast simulator, which
              creates its partners without a world, would draw other ones in every episode, and the standard one would
              draw others when the agent in the controlled seat draws random numbers when created too.
        """
        # agents are wrapped in adapters: their own types and parameters are in the adapters' parameters
        types = [p.get("controller_type", t) for t, p in zip(config["agent_types"], config["agent_params"], strict=True)]
        placeholders = config["info"]["placeholder_indices"]
        drawing = [i for i, t in enumerate(types) if i not in placeholders and _draws_parameters(t)]
        if not drawing:
            return
        from scml.selfplay import preserved_random_state

        with preserved_random_state():
            seed_construction(self.construction_seed)  # type: ignore[arg-type]
            world = super().make_world(config=copy.deepcopy(config))
        ids = [aid for aid in world.agents if not is_system_agent(aid)]
        for i in drawing:
            agent = world.agents[ids[i]]._obj  # type: ignore[attr-defined]
            params = dict(config["agent_params"][i])
            params["controller_params"] = {k: getattr(agent, a) for k, a in _GREEDY_DRAWS.items()} | dict(
                params.get("controller_params") or {}
            )
            config["agent_params"][i] = params

    @property
    def construction_seed(self) -> int | None:
        """The seed every world is created from with `repeat_world` (``None`` otherwise, or before the first config)."""
        return self._construction_seed if self.repeat_world else None

    def make_world(
        self,
        types: tuple[type[OneShotAgent], ...] | None = None,
        params: tuple[dict[str, Any], ...] | None = None,
        config: dict[str, Any] | None = None,
        name: str | None = None,
        one_offer_per_step: bool | None = None,
    ) -> SCMLBaseWorld:
        """Creates a world (see `BaseContext.make_world`); with `repeat_world`, from the random state of `construction_seed`."""
        if not self.repeat_world:
            return super().make_world(types, params, config, name, one_offer_per_step=one_offer_per_step)
        if config is None:
            config = self.make_config()
        from scml.selfplay import preserved_random_state

        with preserved_random_state():
            seed_construction(self.construction_seed)  # type: ignore[arg-type]
            return super().make_world(types, params, config, name, one_offer_per_step=one_offer_per_step)

    def _make_config(self) -> dict[str, Any]:
        levels = self.placeholder_levels if self.placeholder_levels is not None else (random.randint(0, 1),)
        types: list[Any] = [None, None]
        params: list[dict[str, Any]] = [{}, {}]
        for k, level in enumerate(levels):
            types[level] = self.placeholder_types[k]
            p = self.placeholder_params[k] if self.placeholder_params else None
            params[level] = {"controller_params": dict(p)} if p else {}
        for level in (0, 1):
            if types[level] is not None:
                continue
            i = random.randrange(len(self.non_competitors))
            types[level] = self.non_competitors[i]
            p = self.non_competitor_params[i] if self.non_competitor_params else None
            params[level] = {"controller_params": dict(p)} if p else {}
        kwargs = dict(self.generate_kwargs)
        if self.n_steps is not None:
            kwargs["n_steps"] = self.n_steps
        config = self.world_type.generate(types, agent_params=params, agent_processes=[0, 1], **kwargs)
        config.setdefault("info", {})["placeholder_indices"] = [int(_) for _ in levels]
        return config

    def is_valid_world(  # type: ignore
        self,
        world: SCMLBaseWorld,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        types: tuple[str | type[OneShotAgent], ...] | None = None,
        agent_ids: Sequence[str] | None = None,
    ) -> bool:
        """Checks that `world` could have been generated by this context (see `BaseContext.is_valid_world`).

        Remarks:
            - The world must follow the rules of the context's year and have exactly one factory on each of two levels.
            - Every checked agent (`agent_ids`, otherwise those of `types` or of the placeholder types) must be on a
              side allowed by `side`; with ``side="both"`` each side must have one.
            - If `types` is given, every other factory must run one of `non_competitors`.
        """
        from negmas.helpers import get_class

        if _not(
            world_type_matches(self.world_type, type(world), same_year_rules=True),
            raise_on_failure,
            warn_on_failure,
            f"{type(world).__name__} worlds do not follow the rules of {self.world_type.__name__} worlds",
        ):
            return False
        ids = [aid for aid in world.agents if not is_system_agent(aid)]
        levels = {aid: int(world.agent_profiles[aid].input_product) for aid in ids}
        if _not(
            world.n_processes == 2 and sorted(levels.values()) == [0, 1],
            raise_on_failure,
            warn_on_failure,
            f"Expected one supplier and one consumer but the world has {world.n_processes} levels and factories on levels {sorted(levels.values())}",
        ):
            return False
        if self.n_steps is not None and _not(
            isin(world.n_steps, self.n_steps),
            raise_on_failure,
            warn_on_failure,
            f"The world has {world.n_steps} days but the context generates {self.n_steps}",
        ):
            return False
        checked_types = tuple(get_class(t) if isinstance(t, str) else t for t in (types if types is not None else self.placeholder_types))
        if agent_ids is None:
            agent_ids = [aid for aid in ids if isinstance(world.agents[aid]._obj, checked_types)]  # type: ignore[attr-defined]
            if _not(bool(agent_ids), raise_on_failure, warn_on_failure, f"Found no agents of types {checked_types} to check"):
                return False
        for aid in agent_ids:
            if _not(
                aid in levels and levels[aid] in self.allowed_levels,
                raise_on_failure,
                warn_on_failure,
                f"Agent {aid} is on level {levels.get(aid)} but side={self.side!r} allows levels {self.allowed_levels}",
            ):
                return False
        if types is not None:
            allowed = checked_types + tuple(get_class(t) if isinstance(t, str) else t for t in self.non_competitors)
            for aid in ids:
                if _not(
                    isinstance(world.agents[aid]._obj, allowed),  # type: ignore[attr-defined]
                    raise_on_failure,
                    warn_on_failure,
                    f"Agent {aid} of type {type(world.agents[aid]._obj).__name__} is not of {allowed}",  # type: ignore[attr-defined]
                ):
                    return False
            if self.side == "both" and _not(
                len([aid for aid in ids if isinstance(world.agents[aid]._obj, checked_types)]) == 2,  # type: ignore[attr-defined]
                raise_on_failure,
                warn_on_failure,
                "side='both' but the two factories do not both run the controlled types",
            ):
                return False
        return True

    def contains_context(
        self,
        context: Context,
        raise_on_failure: bool = False,
        warn_on_failure: bool = False,
        n_tests: int = NTESTS,
    ) -> bool:
        """Checks that every world of `context` is valid for this context (field by field for another `BilateralContext`)."""
        if not isinstance(context, BilateralContext):
            return super().contains_context(context, raise_on_failure, warn_on_failure, n_tests)
        checks = (
            (world_type_matches(self.world_type, context.world_type, same_year_rules=True), "the world types follow other rules"),
            (set(context.allowed_levels) <= set(self.allowed_levels), f"side {context.side!r} is not within side {self.side!r}"),
            (self.n_steps is None or (context.n_steps is not None and isin(context.n_steps, self.n_steps)), "n_steps is outside the range"),
            (_max_lines(context.n_lines) <= _max_lines(self.n_lines), "more lines than this context generates"),
        )
        return all(not _not(ok, raise_on_failure, warn_on_failure, message) for ok, message in checks)


def _max_lines(x: Any) -> int:
    return int(max(x)) if isinstance(x, Iterable) else int(x)
