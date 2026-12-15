"""
Worlds with exactly one supplier and one consumer (two levels with one factory each), under the rules of a year.

Example:
    One line per world::

        from scml.oneshot import bilateral_world
        from scml.oneshot.agents import GreedyOneShotAgent

        world = bilateral_world(GreedyOneShotAgent, n_steps=20)  # the consumer is drawn from the year's background agents
        world.run()

    `scml.oneshot.context.BilateralContext` generates the same worlds for RL (single agent, MARL and self-play).
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from negmas.helpers import get_class

from scml.oneshot.world import SCMLBaseWorld

__all__ = ["bilateral_config", "bilateral_world", "bilateral_pool"]

AgentSpec = type | str | tuple[type | str, dict[str, Any] | None]
"""An agent: its type (or full type name), optionally with its constructor parameters as ``(type, params)``."""

TRACKS = ("oneshot", "std")


def _year_worlds(track: str) -> dict[int, type[SCMLBaseWorld]]:
    if track == "oneshot":
        from scml.oneshot.context import ONESHOT_YEAR_WORLDS

        return ONESHOT_YEAR_WORLDS
    if track == "std":
        from scml.std.context import STD_YEAR_WORLDS

        return STD_YEAR_WORLDS
    raise ValueError(f"Unknown track {track!r}: use one of {TRACKS}")


def bilateral_pool(year: int = 2027, track: str = "oneshot") -> tuple[type, ...]:
    """The agents a side left unspecified is drawn from by default: the background agents of the year's tournaments
    (`scml.utils.default_non_competitors`)."""
    from scml.utils import default_non_competitors

    _year_worlds(track)
    return tuple(default_non_competitors(year, track == "oneshot"))


def _spec(x: AgentSpec) -> tuple[type, dict[str, Any]]:
    """``(type, params)`` of an agent specification."""
    if isinstance(x, tuple):
        if len(x) != 2:
            raise ValueError(f"An agent is a type or a (type, params) pair: got {x}")
        t, p = x
    else:
        t, p = x, None
    t = get_class(t) if isinstance(t, str) else t
    if not isinstance(t, type):
        raise ValueError(f"Not an agent type: {t!r}")
    return t, dict(p or {})


def _generate_parameters(world_type: type[SCMLBaseWorld]) -> set[str]:
    """Names of the parameters that the ``generate`` of `world_type` (or of a base class it delegates to) declares."""
    names: set[str] = set()
    for cls in world_type.__mro__:
        method = cls.__dict__.get("generate")
        if method is None:
            continue
        func = getattr(method, "__func__", method)
        names |= {
            n for n, p in inspect.signature(func).parameters.items() if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and n != "cls"
        }
    return names


def _draw(spec: AgentSpec | None, pool: Sequence[AgentSpec]) -> tuple[type, dict[str, Any]]:
    if spec is not None:
        return _spec(spec)
    if not pool:
        raise ValueError("A side is not given and the pool is empty")
    return _spec(pool[random.randrange(len(pool))])


def bilateral_config(
    supplier: AgentSpec | None = None,
    consumer: AgentSpec | None = None,
    *,
    year: int = 2027,
    pool: Sequence[AgentSpec] | None = None,
    n_steps: int | tuple[int, int] | None = None,
    seed: int | None = None,
    world_type: type[SCMLBaseWorld] | None = None,
    track: str = "oneshot",
    **kwargs: Any,
) -> dict[str, Any]:
    """
    The configuration of a world with exactly one supplier (level 0) and one consumer (level 1).

    Args:
        supplier: The supplier's agent (a type, a full type name or ``(type, params)``). ``None``: drawn from `pool`.
        consumer: The consumer's agent, as `supplier`.
        year: Competition year: the world follows its rules (its world type and the defaults of its ``generate``).
        pool: The agents a side left as ``None`` is drawn from (each side independently, uniformly). Default: the
              background agents of the year (`bilateral_pool`).
        n_steps: Days (an int or a range to draw from). ``None``: the default of the year's ``generate``.
        seed: If given, the draws (agents and world) use it and the global random state is restored afterwards.
        world_type: A rule variant of the year's world type (e.g. from `scml.oneshot.world.make_candidate_world`).
        track: ``"oneshot"`` or ``"std"`` (see also `scml.std.bilateral_config`).
        **kwargs: Parameters of the world type's ``generate`` (e.g. ``n_lines``) and of the world's constructor (e.g.
                  ``neg_n_steps``, ``no_logs``): each goes where its name belongs.

    Returns:
        A configuration: ``world_type(**config)`` creates the world (see `bilateral_world`).
    """
    worlds = _year_worlds(track)
    if year not in worlds:
        raise ValueError(f"No {track} world type for {year=}: use one of {sorted(worlds)}")
    year_type = worlds[year]
    if world_type is None:
        world_type = year_type
    elif not issubclass(world_type, year_type):
        raise ValueError(f"{world_type.__name__} is not a variant of {year_type.__name__} (the {year} {track} world type)")
    bad = sorted({"agent_types", "agent_params", "agent_processes", "n_processes", "n_agents_per_process"} & set(kwargs))
    if bad:
        raise ValueError(f"Cannot pass {bad}: the world always has one supplier and one consumer")
    gen_names = _generate_parameters(world_type)
    gen_kwargs = {k: v for k, v in kwargs.items() if k in gen_names}
    world_params = {k: v for k, v in kwargs.items() if k not in gen_names}
    if n_steps is not None:
        gen_kwargs["n_steps"] = n_steps
    if pool is None:
        pool = bilateral_pool(year, track)

    def _make() -> dict[str, Any]:
        agents = [_draw(supplier, pool), _draw(consumer, pool)]
        types = [t for t, _ in agents]
        params = [{"controller_params": p} if p else {} for _, p in agents]
        return world_type.generate(types, agent_params=params, agent_processes=[0, 1], **gen_kwargs)  # type: ignore[arg-type]

    if seed is None:
        config = _make()
    else:
        from scml.selfplay import preserved_random_state

        with preserved_random_state():
            random.seed(seed)
            np.random.seed(seed % (2**32))
            config = _make()
    return config | world_params


def bilateral_world(
    supplier: AgentSpec | None = None,
    consumer: AgentSpec | None = None,
    *,
    year: int = 2027,
    pool: Sequence[AgentSpec] | None = None,
    n_steps: int | tuple[int, int] | None = None,
    seed: int | None = None,
    world_type: type[SCMLBaseWorld] | None = None,
    track: str = "oneshot",
    **kwargs: Any,
) -> SCMLBaseWorld:
    """
    A ready-to-run world with exactly one supplier (level 0) and one consumer (level 1) under the rules of `year`.

    The arguments are those of `bilateral_config`. A side left as ``None`` is drawn from `pool` (default: the year's
    background agents). With `seed`, the world is also created from that seed: two calls with the same arguments and
    seed give the same world (agents, profiles, exogenous contracts and per-day penalties).

    Example:
        >>> from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent
        >>> world = bilateral_world(GreedyOneShotAgent, RandDistOneShotAgent, n_steps=5, seed=1)
        >>> [world.agent_profiles[a].level for a in world.non_system_agent_ids]
        [0, 1]
    """
    config = bilateral_config(
        supplier, consumer, year=year, pool=pool, n_steps=n_steps, seed=seed, world_type=world_type, track=track, **kwargs
    )
    if world_type is None:
        world_type = _year_worlds(track)[year]
    if seed is None:
        return world_type(**config)
    from scml.oneshot.context import seed_construction
    from scml.selfplay import preserved_random_state

    # the world draws its per-day penalties when created: the same seed gives the same world
    with preserved_random_state():
        seed_construction(seed)
        return world_type(**config)
