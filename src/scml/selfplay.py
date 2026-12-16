"""Self-play evaluation: every factory runs its own, independent copy of one competitor.

In a self-play evaluation a competitor controls *all* factories of a world, but not centrally: every factory
gets a fresh, independent instance of the same agent type that sees only its own AWI. Competitors are compared
by how well such a market of copies does.

The design is paired (common random numbers):

1. `n_configs` world configurations are generated ONCE per track with the year's tournament generator (factory
   counts per level, number of steps, profiles, exogenous contracts, negotiation settings and seeds are fixed).
2. Every competitor plays every configuration, with its own instance in every factory.
3. Every world's metrics are recorded (see `selfplay_metrics`). With a `path`, each finished world is written to
   disk as soon as it ends, so an interrupted evaluation resumes where it stopped.

Main entry points:
    - `selfplay_evaluation`: runs the evaluation and returns `SelfPlayResults` (per world rows, per competitor
      summary with bootstrap confidence intervals, `ranking()`, `pairwise()`, `save()`/`load()`).
    - `selfplay_configs`: the shared configurations (placeholder in every factory).
    - `selfplay_world`: one world of a configuration with a competitor in every factory (with isolation).
    - `selfplay_metrics`: the metrics of a finished world.
    - `fresh_class`, `isolation_roots`, `state_snapshot`, `state_changes`: the isolation machinery.

Isolation (`isolation=`):
    - ``"check"`` (default): copies share Python state as in any world, and every class-level or module-level
      value of the competitor's own classes and modules that changes during a world is reported (the world's
      `isolation_flags`). Flagged competitors are marked, not dropped.
    - ``"process"``: every copy is instantiated from a FRESH import of the competitor's module(s), so the copies
      do not share class attributes or module globals of the competitor's own code. This is NOT operating system
      process isolation (see `fresh_class` for what it does and does not prevent).
    - ``"off"``: nothing is checked or enforced.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import pickle
import random
import sys
import time
import types
import warnings
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from negmas.helpers import get_class, get_full_type_name

from scml.oneshot.common import is_system_agent
from scml.oneshot.world import SCMLBaseWorld
from scml.placement import all_factories_metrics, single_strategy_config

__all__ = [
    "ISOLATION_LEVELS",
    "PRIMARY_METRIC",
    "selfplay_world_type",
    "selfplay_world_size",
    "selfplay_configs",
    "selfplay_config",
    "selfplay_world",
    "selfplay_metrics",
    "preserved_random_state",
    "selfplay_evaluation",
    "SelfPlayResults",
    "isolation_roots",
    "fresh_class",
    "state_snapshot",
    "state_changes",
]

ISOLATION_LEVELS = ("check", "process", "off")
"""The accepted values of `isolation`."""

PRIMARY_METRIC = "mean_factory_score"
"""The metric competitors are ranked by: the mean over factories of the normal SCML score (`world.scores()`)."""

FRAMEWORK_ROOTS = frozenset({"scml", "negmas"})
"""Top-level packages that are never re-imported for isolation (their classes must stay shared)."""

_CONFIG_FILE = "config_{:03d}.pkl"
_META_FILE = "settings.json"
_WORLDS_DIR = "worlds"
_CONFIGS_DIR = "configs"
_SUMMARY_COLUMNS = (
    "mean_factory_score",
    "normalized_welfare",
    "total_profit",
    "min_profit",
    "profit_std",
    "profit_spread",
    "n_bankrupt",
    "agreement_fraction",
    "shortfall_quantity",
    "shortfall_penalty",
    "disposal_cost",
    "storage_cost",
    "idle_line_cost",
    "n_rl_fallbacks",
)


# ---------------------------------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------------------------------


def selfplay_world_type(track: str, year: int) -> type[SCMLBaseWorld]:
    """The world class of a track and year (`SCML<year>OneShotWorld` or `SCML<year>StdWorld`).

    Raises:
        ValueError: for an unknown track or a year without a class of that track derived from `SCMLBaseWorld`
                    (OneShot exists from 2021 on and the OneShot-based Std world from 2024 on).
    """
    track = _check_track(track)
    name = f"scml.oneshot.world.SCML{int(year)}OneShotWorld" if track == "oneshot" else f"scml.std.world.SCML{int(year)}StdWorld"
    try:
        cls = get_class(name)
    except Exception as e:
        raise ValueError(f"No {track} world class for {year} ({name})") from e
    if not isinstance(cls, type) or not issubclass(cls, SCMLBaseWorld):
        raise ValueError(f"{name} is not an SCMLBaseWorld: self-play needs a OneShot-based world")
    return cls


LEGACY_FACTORIES_PER_LEVEL = (4, 6)
"""Factories per level (min, max) of self-play worlds for years whose world class defines no tournament size."""


def selfplay_world_size(
    track: str,
    year: int,
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
) -> tuple[int, int, int | tuple[int, int]]:
    """The world size of self-play worlds: (min factories per level, max factories per level, levels).

    Args:
        track, year: The track and year (their world class, see `selfplay_world_type`).
        min_factories_per_level, max_factories_per_level, n_processes: Explicit values (kept); ``None`` is replaced
            by the year's tournament size (`scml.oneshot.context.year_world_size`, e.g. exactly
            ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories at both levels of 2027 OneShot worlds) or, for years
            without one, `LEGACY_FACTORIES_PER_LEVEL` and 2 levels for OneShot, 2-4 for Std.
    """
    from scml.oneshot.context import year_world_size

    track = _check_track(track)
    size = year_world_size(selfplay_world_type(track, year))
    if size is None:
        lo, hi = LEGACY_FACTORIES_PER_LEVEL
        levels: tuple[int, int] = (2, 2) if track == "oneshot" else (2, 4)
    else:
        (lo, hi), levels = size["n_agents_per_process"], size["n_processes"]
    mn = lo if min_factories_per_level is None else int(min_factories_per_level)
    mx = max(hi, mn) if max_factories_per_level is None else int(max_factories_per_level)
    if n_processes is None:
        n_processes = levels[0] if levels[0] == levels[1] else tuple(levels)
    return mn, mx, n_processes


def _check_track(track: str) -> str:
    track = str(track).lower()
    if track not in ("oneshot", "std"):
        raise ValueError(f"track must be 'oneshot' or 'std' (got {track!r})")
    return track


def _placeholder(track: str) -> type:
    if track == "std":
        from scml.std.agents import StdPlaceholder

        return StdPlaceholder
    from scml.oneshot.agents import Placeholder

    return Placeholder


def _derived_seed(base: int, index: int, what: str) -> int:
    digest = hashlib.sha256(f"{int(base)}:{int(index)}:{what}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def _seed_everything(seed: int) -> None:
    try:
        from negmas.helpers.rand import seed_all
    except ImportError:  # negmas without a global seed
        seed_all = None
    if seed_all is not None:
        seed_all(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))


@contextmanager
def preserved_random_state():
    """A context manager restoring python's, numpy's and negmas' global random state (incl. negmas' global seed) on exit."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        import negmas.helpers.rand as negmas_rand
    except ImportError:  # negmas without global seeding
        negmas_rand = None
    saved = None
    if negmas_rand is not None:
        id_rng = getattr(negmas_rand, "_id_rng", None)
        saved = (getattr(negmas_rand, "_seed", None), id_rng, id_rng.getstate() if id_rng is not None else None)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if negmas_rand is not None and saved is not None:
            seed, id_rng, id_state = saved
            negmas_rand._seed = seed  # type: ignore[attr-defined]
            if id_rng is not None and id_state is not None:
                id_rng.setstate(id_state)
            negmas_rand._id_rng = id_rng  # type: ignore[attr-defined]


def _generate_config(*args, **kwargs) -> dict[str, Any]:
    """`_generate_config_seeded` without changing the caller's global random state (it seeds the generators)."""
    with preserved_random_state():
        return _generate_config_seeded(*args, **kwargs)


def _generate_config_seeded(
    track: str,
    year: int,
    seed: int,
    n_steps: int | tuple[int, int] | None,
    min_factories_per_level: int | None,
    max_factories_per_level: int | None,
    n_processes: int | tuple[int, int] | None,
    generate_kwargs: dict[str, Any],
    agents_per_level: Sequence[int] | None = None,
) -> dict[str, Any]:
    from scml.utils import anac_config_generator_oneshot, anac_config_generator_std

    world_type = selfplay_world_type(track, year)
    placeholder = _placeholder(track)
    _seed_everything(seed)
    if agents_per_level is not None:
        agents_per_level = tuple(int(_) for _ in agents_per_level)
        n_processes = len(agents_per_level)
    min_factories_per_level, max_factories_per_level, n_processes = selfplay_world_size(
        track, year, min_factories_per_level, max_factories_per_level, n_processes
    )
    gen = anac_config_generator_oneshot if track == "oneshot" else anac_config_generator_std
    kwargs = {
        "year": int(year),
        "n_competitors": 0,
        "n_agents_per_competitor": 1,
        "agent_names_reveal_type": False,
        "non_competitors": (placeholder,),
        "min_factories_per_level": min_factories_per_level,
        "max_factories_per_level": max_factories_per_level,
        "n_processes": n_processes,
        "compact": True,
        "publish_exogenous_summary": True,
        "publish_trading_prices": True,
    }
    if n_steps is not None:
        kwargs["n_steps"] = n_steps
    kwargs |= generate_kwargs
    # The year's tournament generator samples the world size and settings (and generates a world that we drop:
    # `single_strategy_config` below generates the same kind of world with the placeholder in every factory).
    world_params = gen(**kwargs)[0]["world_params"]
    world_params = {k: v for k, v in world_params.items() if k not in ("__exact_params", "__context", "agent_types", "agent_params")}
    world_params.pop("name", None)
    world_params.pop("random_agent_types", None)
    if agents_per_level is not None:  # a pinned world size: everything else as sampled by the generator
        world_params["agent_processes"] = [lvl for lvl, k in enumerate(agents_per_level) for _ in range(k)]
        world_params["n_processes"] = len(agents_per_level)
    _seed_everything(seed)
    config = single_strategy_config(world_type, placeholder, **world_params)
    for p in config["profiles"]:  # as the tournament generator does
        p.cost = int(p.cost)
    config["info"]["selfplay_world_type"] = get_full_type_name(world_type)
    config["info"]["selfplay_seed"] = int(seed)
    return config


def selfplay_configs(
    n_configs: int = 20,
    track: str = "oneshot",
    year: int = 2027,
    n_steps: int | tuple[int, int] | None = None,
    seed: int | None = None,
    path: str | Path | None = None,
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    **generate_kwargs,
) -> list[dict[str, Any]]:
    """The shared world configurations of a self-play evaluation (a placeholder in every factory).

    Args:
        n_configs: Number of configurations.
        track: ``"oneshot"`` or ``"std"``.
        year: Competition year (its world class and tournament generator are used).
        n_steps: Simulation length (an int or a range to sample from). ``None`` uses the year's tournament range.
        seed: Base seed. Configuration ``i`` is generated from a seed derived from ``(seed, i)``, so it does not
              depend on `n_configs`. ``None`` draws a random base seed.
        path: If given, configuration ``i`` is loaded from ``path/config_00i.pkl`` when that file exists and saved
              there otherwise.
        min_factories_per_level, max_factories_per_level, n_processes: Factories per level and number of production
            levels (an int or a range). ``None``: the year's tournament size (see `selfplay_world_size`).
        **generate_kwargs: Passed to the year's tournament config generator (e.g. ``n_lines``).

    Returns:
        A list of configs: pass one to `selfplay_world`. ``config["info"]["selfplay_seed"]`` is its seed.
    """
    track = _check_track(track)
    if seed is None:
        seed = random.SystemRandom().randrange(2**31 - 1)
    folder = Path(path) if path is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    configs = []
    for i in range(int(n_configs)):
        file = folder / _CONFIG_FILE.format(i) if folder is not None else None
        if file is not None and file.exists():
            with open(file, "rb") as f:
                configs.append(pickle.load(f))
            continue
        config = _generate_config(
            track,
            year,
            _derived_seed(seed, i, "config"),
            n_steps,
            min_factories_per_level,
            max_factories_per_level,
            n_processes,
            generate_kwargs,
        )
        config["info"]["selfplay_index"] = i
        config["info"]["selfplay_hash"] = hashlib.sha1(pickle.dumps(config)).hexdigest()
        if file is not None:
            _atomic_write(file, pickle.dumps(config))
        configs.append(config)
    return configs


def selfplay_config(
    seed: int,
    track: str = "oneshot",
    year: int = 2027,
    n_steps: int | tuple[int, int] | None = None,
    agents_per_level: Sequence[int] | None = None,
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    **generate_kwargs,
) -> dict[str, Any]:
    """ONE configuration of the kind `selfplay_configs` generates (a placeholder in every factory), from `seed`.

    Args:
        seed: The seed of this configuration (the same seed gives the same configuration).
        track, year, n_steps, min_factories_per_level, max_factories_per_level, n_processes, generate_kwargs: As in
            `selfplay_configs`.
        agents_per_level: If given, the number of factories at every level (e.g. ``(4, 5)``), which also fixes the
                          number of levels. Every other setting is sampled by the year's tournament generator as in
                          the evaluation. RL self-play training uses it to train on worlds of one size
                          (`scml.oneshot.rl.selfplay.SelfPlayTrainingContext`).

    Remarks:
        - Seeds python's and numpy's global generators (as every configuration of `selfplay_configs`).
    """
    return _generate_config(
        _check_track(track),
        year,
        int(seed),
        n_steps,
        min_factories_per_level,
        max_factories_per_level,
        n_processes,
        generate_kwargs,
        agents_per_level=agents_per_level,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------------------------------------------------


def _root(module: str) -> str:
    return module.split(".")[0]


def _is_framework(module: str) -> bool:
    root = _root(module)
    return root in FRAMEWORK_ROOTS or root in sys.stdlib_module_names or root in ("builtins", "__main__")


def isolation_roots(cls: type, extra: Iterable[str] = ()) -> tuple[str, ...]:
    """The modules that hold the competitor's own state (what `fresh_class` re-imports and `check` watches).

    Args:
        cls: The competitor class.
        extra: More module or package names to include (e.g. a helper package of the competitor's).

    Returns:
        The top-level package of the class's module, or only the module itself when that package is part of the
        framework (`FRAMEWORK_ROOTS`, e.g. the built-in agents in ``scml.oneshot.agents``) or the standard library.
        A name covers its submodules.
    """
    module = cls.__module__
    roots = [module if _is_framework(module) else _root(module)]
    for name in extra:
        if name not in roots:
            roots.append(name)
    return tuple(roots)


def _covered(name: str, roots: Sequence[str]) -> bool:
    return any(name == r or name.startswith(r + ".") for r in roots)


def _resolve(module: types.ModuleType, qualname: str) -> Any:
    obj: Any = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _clone_class(cls: type) -> type:
    """A subclass of `cls` with its own copy of every class-level data attribute (fallback of `fresh_class`)."""
    ns: dict[str, Any] = {"__module__": cls.__module__, "__qualname__": cls.__qualname__, "__doc__": cls.__doc__}
    for klass in reversed(cls.__mro__):
        if _is_framework(klass.__module__) and klass is not cls:
            continue
        for k, v in vars(klass).items():
            if _is_data(k, v) and not k.startswith("_abc_"):
                try:
                    ns[k] = copy.deepcopy(v)
                except Exception:
                    try:
                        ns[k] = copy.copy(v)
                    except Exception:  # not copyable: stays shared
                        continue
    return type(cls.__name__, (cls,), ns)


def fresh_class(cls: type | str, extra_modules: Iterable[str] = ()) -> type:
    """A new class object for `cls` loaded from a FRESH import of the competitor's own modules.

    The modules named by `isolation_roots` are removed from `sys.modules`, the class's module is imported again
    (executing it and every module of those roots that it imports), and `sys.modules` (and the parent packages'
    attributes) are restored. The returned class, its base classes from the same roots and their module globals are
    new objects that nothing else uses: two copies of a competitor made this way do not share class attributes or
    module-level variables of the competitor's code.

    What it does NOT prevent (it is not operating system process isolation):
        - sharing through modules outside the roots: scml, negmas, the standard library and other third-party
          packages (pass a helper package in `extra_modules` to re-import it too), ``builtins``, ``sys``;
        - files, environment variables, sockets, shared memory or any other operating system resource;
        - reaching other objects through references (e.g. from the AWI to the world, or with `gc`).

    Re-importing re-executes the modules, so their import-time side effects (registering something with another
    library, reading files, loading models) happen once per copy.

    A class whose module cannot be imported again (defined in ``__main__``, in a notebook or inside a function)
    is copied instead: the copy is a subclass with its own copy of every class-level data attribute, which
    separates class attributes used through ``self``/``type(self)`` but not module globals or code that names the
    original class explicitly. A warning is issued in that case.
    """
    cls = get_class(cls) if isinstance(cls, str) else cls
    module_name = cls.__module__
    module = sys.modules.get(module_name)
    importable = (
        module_name != "__main__"
        and "<locals>" not in cls.__qualname__
        and module is not None
        and getattr(module, "__spec__", None) is not None
        and getattr(module, "__file__", None) is not None
    )
    if not importable:
        warnings.warn(
            f"{cls.__qualname__} cannot be imported again (module {module_name}): every copy is a subclass with its own "
            "class attributes instead (module globals stay shared)",
            stacklevel=2,
        )
        return _clone_class(cls)
    roots = isolation_roots(cls, extra_modules)
    saved = {k: m for k, m in sys.modules.items() if _covered(k, roots)}
    # remember the attributes of parents outside the roots (importing a submodule rebinds them)
    parents: dict[str, tuple[types.ModuleType, str, Any]] = {}
    for name in saved:
        parent, _, child = name.rpartition(".")
        if parent and parent in sys.modules and not _covered(parent, roots):
            pmod = sys.modules[parent]
            parents[name] = (pmod, child, pmod.__dict__.get(child, _MISSING))
    for k in saved:
        del sys.modules[k]
    fresh: dict[str, types.ModuleType] = {}
    try:
        new_module = importlib.import_module(module_name)
        new_cls = _resolve(new_module, cls.__qualname__)
    finally:
        fresh = {k: m for k, m in sys.modules.items() if _covered(k, roots)}
        for k in fresh:
            del sys.modules[k]
        sys.modules.update(saved)
        for pmod, child, value in parents.values():
            if value is _MISSING:
                pmod.__dict__.pop(child, None)
            else:
                setattr(pmod, child, value)
    if new_cls is cls or not isinstance(new_cls, type):
        raise ValueError(f"Could not import a fresh copy of {get_full_type_name(cls)}")
    return new_cls


class _Missing:
    pass


_MISSING = _Missing()


def _is_data(name: str, value: Any) -> bool:
    if name.startswith("__") and name.endswith("__"):
        return False
    if isinstance(
        value,
        (
            types.FunctionType,
            types.BuiltinFunctionType,
            types.MethodType,
            types.ModuleType,
            staticmethod,
            classmethod,
            property,
            type,
            types.MemberDescriptorType,
            types.GetSetDescriptorType,
        ),
    ):
        return False
    # functools wrappers (lru_cache, ...) are code, not data
    return not (callable(value) and hasattr(value, "__wrapped__"))


def _fingerprint(value: Any, depth: int = 0) -> str:
    """A deep, cheap summary of a value: equal for unchanged values, different after (most) in-place changes."""
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return repr(value)
    if depth > 8:
        return f"<{type(value).__name__}@{id(value)}>"
    if isinstance(value, np.ndarray):
        return f"nd{value.shape}{value.dtype}:{hashlib.sha1(np.ascontiguousarray(value).tobytes()).hexdigest()}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[" + ",".join(_fingerprint(_, depth + 1) for _ in value) + "]"
    if isinstance(value, (set, frozenset)):
        return f"{type(value).__name__}{{" + ",".join(sorted(_fingerprint(_, depth + 1) for _ in value)) + "}"
    if isinstance(value, dict):
        items = sorted(f"{_fingerprint(k, depth + 1)}:{_fingerprint(v, depth + 1)}" for k, v in value.items())
        return f"{type(value).__name__}{{" + ",".join(items) + "}"
    if isinstance(value, (types.FunctionType, types.MethodType, type, types.ModuleType)):
        return f"<{type(value).__name__}:{getattr(value, '__qualname__', getattr(value, '__name__', ''))}@{id(value)}>"
    d = getattr(value, "__dict__", None)
    if isinstance(d, dict):
        return f"{type(value).__qualname__}@{id(value)}(" + _fingerprint(d, depth + 1) + ")"
    try:
        return f"{type(value).__qualname__}:{hashlib.sha1(pickle.dumps(value)).hexdigest()}"
    except Exception:
        return f"<{type(value).__qualname__}@{id(value)}>"


def _digest(value: Any) -> str:
    return hashlib.sha1(_fingerprint(value).encode("utf-8", "backslashreplace")).hexdigest()


def state_snapshot(cls: type, extra_modules: Iterable[str] = ()) -> dict[str, str]:
    """A digest of every class-level and module-level data value of the competitor's own code.

    Watched: the class-level data attributes of `cls`, of its base classes that are not framework classes and of
    every class defined in a watched module, and the module-level variables of every loaded module under
    `isolation_roots(cls, extra_modules)` (functions, modules, descriptors and dunder names are skipped).

    Returns:
        Maps ``"<module>.<Class>.<attr>"`` or ``"<module>:<var>"`` to a digest of its value. Compare two snapshots
        with `state_changes`.
    """
    snap: dict[str, str] = {}
    for klass in cls.__mro__:
        if klass is not cls and _is_framework(klass.__module__):
            continue
        for k, v in list(vars(klass).items()):
            if _is_data(k, v):
                snap[f"{klass.__module__}.{klass.__qualname__}.{k}"] = _digest(v)
    roots = isolation_roots(cls, extra_modules)
    for name, module in list(sys.modules.items()):
        if module is None or not _covered(name, roots):
            continue
        for k, v in list(vars(module).items()):
            if _is_data(k, v):
                snap[f"{name}:{k}"] = _digest(v)
            elif isinstance(v, type) and v.__module__ == name:  # helper classes defined here (not imported ones)
                for a, x in list(vars(v).items()):
                    if _is_data(a, x):
                        snap[f"{name}.{v.__qualname__}.{a}"] = _digest(x)
    return snap


def state_changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """What changed between two `state_snapshot` results (``"name (changed|added|removed)"``), sorted."""
    out = []
    for k in sorted(set(before) | set(after)):
        if k not in before:
            out.append(f"{k} (added)")
        elif k not in after:
            out.append(f"{k} (removed)")
        elif before[k] != after[k]:
            out.append(f"{k} (changed)")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One world
# ---------------------------------------------------------------------------------------------------------------------


def _check_isolation(isolation: str) -> str:
    isolation = str(isolation).lower()
    if isolation not in ISOLATION_LEVELS:
        raise ValueError(f"isolation must be one of {ISOLATION_LEVELS} (got {isolation!r})")
    return isolation


def selfplay_world(
    config: dict[str, Any],
    competitor: type | str,
    params: dict[str, Any] | None = None,
    isolation: str = "off",
    world_type: type[SCMLBaseWorld] | str | None = None,
    world_params: dict[str, Any] | None = None,
    extra_modules: Iterable[str] = (),
) -> SCMLBaseWorld:
    """A world of `config` in which every factory runs its own, new instance of `competitor`.

    Args:
        config: A config from `selfplay_configs` (or any config of the world class). It is not modified.
        competitor: The agent class (or its full name).
        params: Constructor parameters (every factory gets its own deep copy).
        isolation: ``"process"`` instantiates every factory from its own `fresh_class` of the competitor.
                   ``"check"`` and ``"off"`` use the competitor class itself (checking is done by the caller).
        world_type: The world class. Defaults to ``config["info"]["selfplay_world_type"]``.
        world_params: Extra world constructor parameters (e.g. ``name``).
        extra_modules: More modules to re-import with ``isolation="process"`` (see `fresh_class`).
    """
    isolation = _check_isolation(isolation)
    if world_type is None:
        world_type = (config.get("info") or {}).get("selfplay_world_type")
        if world_type is None:
            raise ValueError("Pass world_type: the config does not record its world class")
    world_type = get_class(world_type) if isinstance(world_type, str) else world_type
    cls = get_class(competitor) if isinstance(competitor, str) else competitor
    n = len(config["agent_params"])
    config = world_type.replace_agents_at(config, dict.fromkeys(range(n), (cls, params)))
    for i in range(n):
        # class objects (not names): a fresh class has the same name as the original, and a class pickled by value
        # into a worker may not be importable by name
        config["agent_params"][i]["controller_type"] = fresh_class(cls, extra_modules) if isolation == "process" else cls
    world = world_type(**(config | (world_params or {})))
    agents = [world.agents[aid]._obj for aid in world.non_system_agent_ids if not is_system_agent(aid)]  # type: ignore
    name = (cls.__module__, cls.__qualname__)
    bad = [type(a) for a in agents if (type(a).__module__, type(a).__qualname__) != name]
    if bad:
        raise ValueError(f"Some factories do not run {cls.__qualname__}: {bad}")
    if len({id(a) for a in agents}) != len(agents):
        raise ValueError("Two factories share one agent instance")
    if isolation == "process" and len({id(type(a)) for a in agents}) != len(agents):
        raise ValueError("isolation='process' but two factories share a class object")
    return world


def _idle_line_cost(world: SCMLBaseWorld, ids: Sequence[str]) -> float:
    total = 0.0
    for aid in ids:
        profile = world.agent_profiles[aid]
        cost = float(getattr(profile, "idle_line_cost", 0.0) or 0.0)
        if cost <= 0:
            continue
        productivity = world.stats.get(f"productivity_{aid}", [])
        bankrupt = world.stats.get(f"bankrupt_{aid}", [False] * len(productivity))
        for p, b in zip(productivity, bankrupt, strict=False):
            if b:  # the world never charges a bankrupt factory for idle lines
                continue
            total += cost * max(0, profile.n_lines - int(round(p * profile.n_lines)))
    return total


def _n_rl_fallbacks(world: SCMLBaseWorld, ids: Sequence[str]) -> int:
    n = 0
    for aid in ids:
        agent = getattr(world.agents[aid], "_obj", world.agents[aid])
        check = getattr(agent, "has_no_valid_model", None)
        n += bool(callable(check) and check())
    return n


def selfplay_metrics(world: SCMLBaseWorld) -> dict[str, Any]:
    """The metrics of a finished self-play world.

    Returns:
        Everything `scml.placement.all_factories_metrics` returns, plus:

        - `mean_factory_score` (PRIMARY): the mean over factories of `world.scores()`, i.e. exactly the score a
          factory earns in a normal tournament (final balance / initial balance).
        - `min_factory_score`, `factory_score_std`.
        - `normalized_welfare`: `total_profit` (sum over factories of final - initial balance) divided by the
          generator's expected welfare of the configuration (``world.info["expected_welfare"]``: the sum over
          factories and days of the income from producing every exogenously required item at catalog prices minus
          production costs). NaN if unknown or not positive. Never normalized by other competitors.
        - `profit_std`, `profit_spread` (max - min): fairness between the factories (with `min_profit`).
        - `idle_line_cost`: total cost of idle production lines (Std 2027 middle levels; 0 otherwise). It is
          already part of every profit and score; it is derived from the daily productivity of every factory.
        - `expected_welfare`: the reference used for `normalized_welfare`.
        - `n_rl_fallbacks`: factories run by an RL agent that did not use its model but its fallback agent (its
          codec rejected the world). 0 for other agents. Scores of such worlds are not the model's.
    """
    m = all_factories_metrics(world)
    ids = [aid for aid in world.non_system_agent_ids if not is_system_agent(aid)]
    profits = np.asarray([float(world.current_balance(aid) - world.initial_balances[aid]) for aid in ids])  # type: ignore
    scores = world.scores()
    s = np.asarray([scores[aid] for aid in ids], dtype=float)
    expected = (world.info or {}).get("expected_welfare", None)
    expected = float(expected) if expected is not None else math.nan
    m.update(
        {
            "mean_factory_score": float(s.mean()) if len(s) else math.nan,
            "min_factory_score": float(s.min()) if len(s) else math.nan,
            "factory_score_std": float(s.std()) if len(s) else math.nan,
            "expected_welfare": expected,
            "normalized_welfare": (m["total_profit"] / expected) if expected > 0 else math.nan,
            "profit_std": float(profits.std()) if len(profits) else math.nan,
            "profit_spread": float(profits.max() - profits.min()) if len(profits) else math.nan,
            "idle_line_cost": _idle_line_cost(world, ids),
            "n_rl_fallbacks": _n_rl_fallbacks(world, ids),
        }
    )
    m.pop("relative_welfare", None)  # same as normalized_welfare (which is NaN instead of None when unknown)
    return m


def _run_one(task: dict[str, Any]) -> dict[str, Any]:
    """Runs one (competitor, config) world. Executed in worker processes in parallel mode."""
    with preserved_random_state():  # serial runs happen in the caller's process: do not leave the world's seed behind
        return _run_one_seeded(task)


def _run_one_seeded(task: dict[str, Any]) -> dict[str, Any]:
    for p in task.get("sys_path", ()):  # worker processes do not see sys.path changes of the parent
        if p not in sys.path:
            sys.path.append(p)
    competitor = task["competitor"]
    isolation = task["isolation"]
    extra = task.get("extra_modules", ())
    row: dict[str, Any] = {
        "competitor": task["label"],
        "competitor_type": competitor if isinstance(competitor, str) else get_full_type_name(competitor),
        "config": int(task["config_index"]),
        "seed": int(task["seed"]),
        "config_hash": (task["config"].get("info") or {}).get("selfplay_hash", ""),
        "isolation": isolation,
        "isolation_flags": "",
        "flagged": False,
    }
    _t0 = time.perf_counter()
    cls, before = None, None
    try:
        cls = get_class(competitor) if isinstance(competitor, str) else competitor
        _seed_everything(task["seed"])
        before = state_snapshot(cls, extra) if isolation == "check" else None
        world = selfplay_world(
            task["config"],
            cls,
            task.get("params"),
            isolation=isolation,
            world_params=task.get("world_params"),
            extra_modules=extra,
        )
        world.run()
        row.update(selfplay_metrics(world))
        row["error"] = ""
    except Exception as e:  # recorded, not raised: one broken competitor must not stop the evaluation
        row["error"] = f"{type(e).__name__}: {e}"
    row["time"] = time.perf_counter() - _t0
    if before is not None and cls is not None:
        changes = state_changes(before, state_snapshot(cls, extra))
        row["isolation_flags"] = "; ".join(changes)
        row["flagged"] = bool(changes)
    return row


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------


def _bootstrap_means(values: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap means of every column of `values` (configs x columns), resampling configs jointly."""
    n = values.shape[0]
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    return values[idx].mean(axis=1)


def _holm(p: Sequence[float]) -> list[float]:
    p = list(p)
    order = sorted(range(len(p)), key=lambda i: (math.isnan(p[i]), p[i]))
    adjusted = [math.nan] * len(p)
    running = 0.0
    m = sum(not math.isnan(_) for _ in p)
    for rank, i in enumerate(order):
        if math.isnan(p[i]):
            continue
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def _wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    diff = diff[~np.isnan(diff)]
    if len(diff) == 0:
        return math.nan, math.nan
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    from scipy.stats import wilcoxon

    res = wilcoxon(diff)
    return float(res.statistic), float(res.pvalue)


# ---------------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------------


class SelfPlayResults:
    """The results of a self-play evaluation.

    Attributes:
        worlds: One row per (competitor, config) world with every metric of `selfplay_metrics` and the columns
                `competitor`, `competitor_type`, `config`, `config_hash` (identifies the config), `seed`,
                `isolation`, `isolation_flags`, `flagged`,
                `error` and `time` (seconds).
        settings: The evaluation settings (track, year, seeds, ...).
        path: Where the results are saved (or None).
    """

    def __init__(self, worlds: pd.DataFrame, settings: dict[str, Any] | None = None, path: str | Path | None = None):
        self.worlds = worlds.reset_index(drop=True)
        self.settings = dict(settings or {})
        self.path = Path(path) if path is not None else None

    def __repr__(self) -> str:
        return f"SelfPlayResults({len(self.worlds)} worlds, competitors={self.competitors})"

    @property
    def competitors(self) -> list[str]:
        """Competitor labels in the order they were given."""
        order = self.settings.get("competitors")
        found = list(dict.fromkeys(self.worlds["competitor"])) if len(self.worlds) else []
        if order:
            return [c for c in order if c in found] + [c for c in found if c not in order]
        return found

    def _ok(self) -> pd.DataFrame:
        w = self.worlds
        if "error" in w.columns:
            w = w[w["error"].fillna("") == ""]
        return w

    def matrix(self, metric: str = PRIMARY_METRIC, paired: bool = True) -> pd.DataFrame:
        """A configs x competitors table of `metric`. With `paired`, only configs that every competitor finished."""
        w = self._ok()
        m = w.pivot_table(index="config", columns="competitor", values=metric, aggfunc="mean")
        m = m.reindex(columns=[c for c in self.competitors if c in m.columns])
        return m.dropna() if paired else m

    def summary(
        self,
        metric: str = PRIMARY_METRIC,
        confidence: float = 0.95,
        n_bootstrap: int = 2000,
        seed: int = 0,
    ) -> pd.DataFrame:
        """One row per competitor (also one whose worlds all failed, with NaN metrics): main metrics over paired configs.

        `metric` also gets a bootstrap confidence interval (`<metric>_low`, `<metric>_high`; configs are resampled).
        The other columns: `n_configs` (paired configs used), `n_failed` (worlds that raised), `flagged` (any world
        flagged by ``isolation="check"``) and `isolation_flags` (everything flagged).
        """
        w = self._ok()
        mat = self.matrix(metric)
        configs = set(mat.index)
        alpha = (1.0 - confidence) / 2.0
        rng = np.random.default_rng(seed)
        boot = _bootstrap_means(mat.to_numpy(), n_bootstrap, rng) if len(mat) else np.zeros((0, mat.shape[1]))
        rows = []
        columns = list(mat.columns)
        for c in self.competitors:
            k = columns.index(c) if c in columns else None
            sub = w[(w["competitor"] == c) & (w["config"].isin(configs))]
            allw = self.worlds[self.worlds["competitor"] == c]
            flags = sorted({f for s in allw.get("isolation_flags", pd.Series(dtype=str)).fillna("") for f in s.split("; ") if f})
            row: dict[str, Any] = {"competitor": c, "n_configs": len(sub)}
            for col in dict.fromkeys((metric, *_SUMMARY_COLUMNS)):
                if col in w.columns:
                    row[col] = float(sub[col].mean()) if len(sub) else math.nan
            if len(boot) and k is not None:
                row[f"{metric}_low"] = float(np.quantile(boot[:, k], alpha))
                row[f"{metric}_high"] = float(np.quantile(boot[:, k], 1 - alpha))
            else:
                row[f"{metric}_low"] = row[f"{metric}_high"] = math.nan
            row["n_failed"] = int((allw.get("error", pd.Series(dtype=str)).fillna("") != "").sum())
            row["flagged"] = bool(flags)
            row["isolation_flags"] = "; ".join(flags)
            row["mean_time"] = float(allw["time"].mean()) if "time" in allw and len(allw) else math.nan
            rows.append(row)
        return pd.DataFrame(rows)

    def ranking(self, metric: str = PRIMARY_METRIC, **kwargs) -> pd.DataFrame:
        """`summary` sorted by `metric` (best first) with a `rank` column (1 is best)."""
        s = self.summary(metric, **kwargs).sort_values(metric, ascending=False, kind="stable").reset_index(drop=True)
        s.insert(0, "rank", range(1, len(s) + 1))
        return s

    def pairwise(
        self,
        metric: str = PRIMARY_METRIC,
        confidence: float = 0.95,
        n_bootstrap: int = 2000,
        seed: int = 0,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Paired comparison of every two competitors on `metric` (configs both finished).

        Columns: `a`, `b`, `n` (paired configs), `mean_diff` (a - b) with its bootstrap interval (`diff_low`,
        `diff_high`), `a_wins`/`b_wins`/`ties` (per config), the Wilcoxon signed-rank `statistic` and `p_value`,
        `p_holm` (Holm-Bonferroni correction over all pairs) and `significant` (``p_holm < alpha``). When every
        difference is zero the p-value is 1.
        """
        mat = self.matrix(metric, paired=False)
        rng = np.random.default_rng(seed)
        q = (1.0 - confidence) / 2.0
        rows = []
        for a, b in combinations(list(mat.columns), 2):
            pair = mat[[a, b]].dropna()
            d = (pair[a] - pair[b]).to_numpy(dtype=float)
            if len(d):
                boot = _bootstrap_means(d.reshape(-1, 1), n_bootstrap, rng)[:, 0]
                lo, hi = float(np.quantile(boot, q)), float(np.quantile(boot, 1 - q))
            else:
                lo = hi = math.nan
            stat, p = _wilcoxon(d)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "n": len(d),
                    "mean_diff": float(d.mean()) if len(d) else math.nan,
                    "diff_low": lo,
                    "diff_high": hi,
                    "a_wins": int((d > 0).sum()),
                    "b_wins": int((d < 0).sum()),
                    "ties": int((d == 0).sum()),
                    "statistic": stat,
                    "p_value": p,
                }
            )
        df = pd.DataFrame(
            rows, columns=["a", "b", "n", "mean_diff", "diff_low", "diff_high", "a_wins", "b_wins", "ties", "statistic", "p_value"]
        )
        df["p_holm"] = _holm(df["p_value"].tolist()) if len(df) else []
        df["significant"] = df["p_holm"] < alpha
        return df

    def save(self, path: str | Path | None = None) -> Path:
        """Saves `worlds.csv`, `summary.csv`, `pairwise.csv` and the settings to `path` (default: `self.path`)."""
        path = Path(path) if path is not None else self.path
        if path is None:
            raise ValueError("No path to save to")
        path.mkdir(parents=True, exist_ok=True)
        self.worlds.to_csv(path / "worlds.csv", index=False)
        if len(self._ok()):
            self.ranking().to_csv(path / "summary.csv", index=False)
            self.pairwise().to_csv(path / "pairwise.csv", index=False)
        _atomic_write(path / _META_FILE, json.dumps(self.settings, indent=2, default=str).encode())
        self.path = path
        return path

    @classmethod
    def load(cls, path: str | Path) -> SelfPlayResults:
        """Loads results saved by `save` (or the finished worlds of an interrupted evaluation in `path`)."""
        path = Path(path)
        settings = json.loads((path / _META_FILE).read_text(encoding="utf-8")) if (path / _META_FILE).exists() else {}
        rows = _load_rows(path)
        if rows:
            worlds = _rows_frame(rows)
        elif (path / "worlds.csv").exists():
            worlds = pd.read_csv(path / "worlds.csv", keep_default_na=False, na_values=[""])
            for c in ("error", "isolation_flags"):
                if c in worlds.columns:
                    worlds[c] = worlds[c].fillna("")
        else:
            raise FileNotFoundError(f"No self-play results in {path}")
        return cls(worlds, settings, path)


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------


def _atomic_write(file: Path, data: bytes) -> None:
    tmp = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, file)


def _world_file(path: Path, label: str, config_index: int) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:60]
    tag = hashlib.sha1(label.encode()).hexdigest()[:8]
    return path / _WORLDS_DIR / f"{config_index:03d}__{safe}__{tag}.json"


def _load_rows(path: Path) -> list[dict[str, Any]]:
    folder = path / _WORLDS_DIR
    if not folder.exists():
        return []
    rows = []
    for f in sorted(folder.glob("*.json")):
        try:
            rows.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:  # a partially written file (atomic writes make this unlikely): rerun that world
            continue
    return rows


def _rows_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["config", "competitor"], kind="stable").reset_index(drop=True)
    return df


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in row.items():
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        out[k] = v
    return out


def _normalize_competitors(
    competitors: Sequence[type | str],
    params: Sequence[dict[str, Any] | None] | None,
    track: str,
    names_: Sequence[str | None] | None = None,
) -> list[tuple[str, type | str, dict[str, Any] | None]]:
    if isinstance(competitors, (str, type)):
        competitors = [competitors]
    competitors = list(competitors)
    if not competitors:
        raise ValueError("No competitors")
    params = list(params) if params is not None else [None] * len(competitors)
    if len(params) != len(competitors):
        raise ValueError(f"Got {len(params)} competitor params for {len(competitors)} competitors")
    prefix = "scml.oneshot.agents." if track == "oneshot" else "scml.std.agents."
    resolved = []
    for c in competitors:
        if isinstance(c, str) and "." not in c:
            c = prefix + c
        resolved.append(c)
    names = [c.split(".")[-1] if isinstance(c, str) else c.__name__ for c in resolved]
    if names_given := list(names_ or []):
        if len(names_given) != len(competitors):
            raise ValueError(f"Got {len(names_given)} competitor names for {len(competitors)} competitors")
        names = [str(g) if g else n for g, n in zip(names_given, names, strict=True)]
    labels = []
    for i, n in enumerate(names):
        label = n if names.count(n) == 1 else f"{n}#{names[:i].count(n) + 1}"
        labels.append(label)
    return list(zip(labels, resolved, params, strict=True))


def _parse_parallelism(parallelism: str, n_jobs: int | None) -> int:
    p = str(parallelism).lower()
    if p == "serial":
        return 1
    if p.startswith("parallel"):
        if ":" in p:
            return max(1, int(p.split(":")[1]))
        return int(n_jobs) if n_jobs else -1
    raise ValueError(f"parallelism must be 'serial', 'parallel' or 'parallel:<n_jobs>' (got {parallelism!r})")


def selfplay_evaluation(
    competitors: Sequence[type | str],
    competitor_params: Sequence[dict[str, Any] | None] | None = None,
    track: str = "oneshot",
    year: int = 2027,
    n_configs: int = 20,
    n_steps: int | tuple[int, int] | None = None,
    isolation: str = "check",
    parallelism: str = "parallel",
    path: str | Path | None = None,
    seed: int | None = None,
    n_jobs: int | None = None,
    min_factories_per_level: int | None = None,
    max_factories_per_level: int | None = None,
    n_processes: int | tuple[int, int] | None = None,
    world_params: dict[str, Any] | None = None,
    extra_modules: Iterable[str] = (),
    progress_callback: Callable[[dict[str, Any], int, int], None] | None = None,
    verbose: bool = False,
    competitor_names: Sequence[str | None] | None = None,
    **generate_kwargs,
) -> SelfPlayResults:
    """Self-play evaluation: every competitor runs in every factory (independent copies) of the same worlds.

    Args:
        competitors: Agent classes or full class names (a bare name is looked up in ``scml.oneshot.agents`` or
                     ``scml.std.agents``). The same class may appear twice with different params.
        competitor_params: Constructor parameters, one dict (or None) per competitor.
        track: ``"oneshot"`` or ``"std"``.
        year: Competition year: its world class (``SCML<year>OneShotWorld``/``SCML<year>StdWorld``) and its
              tournament config generator are used.
        n_configs: Number of shared world configurations (every competitor plays all of them).
        n_steps: Simulation length (int or range). ``None`` uses the year's tournament range (50-200 days).
        isolation: ``"check"`` (default), ``"process"`` or ``"off"`` (see the module documentation).
        parallelism: ``"parallel"`` (a process pool, one world per task), ``"parallel:<n>"`` or ``"serial"``.
        path: Folder for the configs, one JSON file per finished world, and the final CSV files. An evaluation
              started again with the same path loads the saved configs and runs only the missing worlds.
        seed: Base seed of the configs and runs (``None``: random, recorded in ``settings["seed"]``). Every world
              of config ``i`` is run with the same seed for every competitor.
        n_jobs: Number of worker processes in parallel mode (default: all cores).
        min_factories_per_level, max_factories_per_level, n_processes: World size (see `selfplay_configs`).
        world_params: Extra world constructor parameters for every world.
        extra_modules: Extra modules to re-import (``"process"``) or watch (``"check"``) for every competitor.
        progress_callback: Called with (row, n_done, n_total) after every world.
        verbose: Print progress.
        competitor_names: Optional labels, one per competitor (``None`` keeps the class name). Use them to tell apart
                          competitors of the same class, e.g. RL agents running different models (see
                          `scml.oneshot.rl.selfplay.rl_competitor`).
        **generate_kwargs: Passed to the year's tournament config generator.

    Returns:
        `SelfPlayResults` (also saved to `path` if given).

    Remarks:
        - The configs, not the worlds, are shared: competitor results within a config are paired, which is what the
          paired bootstrap intervals and Wilcoxon tests of `SelfPlayResults` use.
        - With a `path`, a resumed evaluation must use the same track and year; `n_configs` may grow (configs
          depend only on the seed and their index).
        - Worlds that raise are recorded with an `error` and are not saved, so a resumed run tries them again.
        - A resumed run matches saved worlds by competitor label (the class name, ``#k`` for repeated classes) and
          config index: use a new `path` after changing a competitor's code or params.
        - An RL agent (`scml.oneshot.rl.OneShotRLAgent` or `scml.std.rl.StdRLAgent`) can compete: pass the class and
          its parameters (`scml.oneshot.rl.selfplay.rl_competitor` builds both from a trained model). The column
          `n_rl_fallbacks` counts the factories of a world in which it did NOT use its model but its fallback agent.
    """
    track = _check_track(track)
    isolation = _check_isolation(isolation)
    world_type = selfplay_world_type(track, year)
    min_factories_per_level, max_factories_per_level, n_processes = selfplay_world_size(
        track, year, min_factories_per_level, max_factories_per_level, n_processes
    )
    jobs = _parse_parallelism(parallelism, n_jobs)
    comps = _normalize_competitors(competitors, competitor_params, track, competitor_names)
    for label, comp, _ in comps:
        if isinstance(comp, str):
            try:
                get_class(comp)
            except Exception as e:
                raise ValueError(f"Cannot import competitor {label} ({comp}): {e}") from e
    folder = Path(path).expanduser().absolute() if path is not None else None
    settings: dict[str, Any] = {}
    if folder is not None and (folder / _META_FILE).exists():
        settings = json.loads((folder / _META_FILE).read_text(encoding="utf-8"))
        for k, v in (("track", track), ("year", int(year))):
            if settings.get(k) != v:
                raise ValueError(f"{folder} holds a self-play evaluation with {k}={settings.get(k)!r}, not {v!r}")
        if seed is not None and settings.get("seed") != seed:
            raise ValueError(f"{folder} was generated with seed {settings.get('seed')}, not {seed}")
        seed = settings["seed"]
    if seed is None:
        seed = random.SystemRandom().randrange(2**31 - 1)
    labels = [c[0] for c in comps]
    settings.update(
        {
            "track": track,
            "year": int(year),
            "world_type": get_full_type_name(world_type),
            "seed": int(seed),
            "n_configs": int(n_configs),
            "n_steps": n_steps if not isinstance(n_steps, tuple) else list(n_steps),
            "isolation": isolation,
            "min_factories_per_level": min_factories_per_level,
            "max_factories_per_level": max_factories_per_level,
            "competitors": labels + [c for c in settings.get("competitors", []) if c not in labels],
            "competitor_types": dict(settings.get("competitor_types", {}))
            | {lbl: (c if isinstance(c, str) else get_full_type_name(c)) for lbl, c, _ in comps},
        }
    )
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / _WORLDS_DIR).mkdir(exist_ok=True)
        _atomic_write(folder / _META_FILE, json.dumps(settings, indent=2, default=str).encode())

    configs = selfplay_configs(
        n_configs,
        track,
        year,
        n_steps=n_steps,
        seed=seed,
        path=folder / _CONFIGS_DIR if folder is not None else None,
        min_factories_per_level=min_factories_per_level,
        max_factories_per_level=max_factories_per_level,
        n_processes=n_processes,
        **generate_kwargs,
    )

    done: dict[tuple[str, int], dict[str, Any]] = {}
    if folder is not None:
        for row in _load_rows(folder):
            done[(row["competitor"], int(row["config"]))] = row
    tasks = []
    for i, config in enumerate(configs):
        for label, comp, params in comps:
            if (label, i) in done:
                continue
            tasks.append(
                {
                    "label": label,
                    "competitor": comp,
                    "params": params,
                    "config": config,
                    "config_index": i,
                    "seed": _derived_seed(seed, i, "run"),
                    "isolation": isolation,
                    "world_params": world_params,
                    "extra_modules": tuple(extra_modules),
                    "sys_path": list(sys.path),
                }
            )
    rows = [done[(label, i)] for i in range(len(configs)) for label, _, _ in comps if (label, i) in done]
    n_total = len(tasks)
    if verbose:
        print(f"Self-play {track} {year}: {len(comps)} competitors x {len(configs)} configs ({len(rows)} done, {n_total} to run)")

    def _finished(row: dict[str, Any], k: int) -> None:
        row = _jsonable(row)
        rows.append(row)
        if folder is not None and not row.get("error"):
            _atomic_write(_world_file(folder, row["competitor"], row["config"]), json.dumps(row).encode())
        if verbose:
            err = f" ERROR {row['error']}" if row.get("error") else ""
            print(f"[{k}/{n_total}] {row['competitor']} config {row['config']}: score {row.get('mean_factory_score')}{err}")
        if progress_callback is not None:
            progress_callback(row, k, n_total)

    if jobs == 1 or n_total <= 1:
        for k, task in enumerate(tasks, 1):
            _finished(_run_one(task), k)
    elif n_total:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(_run_one)(t) for t in tasks)
        for k, row in enumerate(results, 1):
            _finished(row, k)

    keep = set(labels)
    worlds = _rows_frame([r for r in rows if r["competitor"] in keep and int(r["config"]) < len(configs)])
    results = SelfPlayResults(worlds, settings, folder)
    if folder is not None:
        results.save()
    return results
