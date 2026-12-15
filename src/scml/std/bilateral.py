"""
Std worlds with exactly one supplier and one consumer (two levels with one factory each), under the rules of a year.

The std counterparts of `scml.oneshot.bilateral` (same arguments). `scml.std.context.BilateralStdContext` generates
the same worlds for RL.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from scml.oneshot.bilateral import AgentSpec
from scml.oneshot.bilateral import bilateral_config as _bilateral_config
from scml.oneshot.bilateral import bilateral_pool as _bilateral_pool
from scml.oneshot.bilateral import bilateral_world as _bilateral_world
from scml.oneshot.world import SCMLBaseWorld

__all__ = ["bilateral_config", "bilateral_world", "bilateral_pool"]


def bilateral_pool(year: int = 2027) -> tuple[type, ...]:
    """The std agents a side left unspecified is drawn from by default: the year's std background agents."""
    return _bilateral_pool(year, track="std")


def bilateral_config(
    supplier: AgentSpec | None = None,
    consumer: AgentSpec | None = None,
    *,
    year: int = 2027,
    pool: Sequence[AgentSpec] | None = None,
    n_steps: int | tuple[int, int] | None = None,
    seed: int | None = None,
    world_type: type[SCMLBaseWorld] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """The configuration of a std world with one supplier and one consumer (see `scml.oneshot.bilateral_config`)."""
    return _bilateral_config(
        supplier, consumer, year=year, pool=pool, n_steps=n_steps, seed=seed, world_type=world_type, track="std", **kwargs
    )


def bilateral_world(
    supplier: AgentSpec | None = None,
    consumer: AgentSpec | None = None,
    *,
    year: int = 2027,
    pool: Sequence[AgentSpec] | None = None,
    n_steps: int | tuple[int, int] | None = None,
    seed: int | None = None,
    world_type: type[SCMLBaseWorld] | None = None,
    **kwargs: Any,
) -> SCMLBaseWorld:
    """A ready-to-run std world with one supplier and one consumer (see `scml.oneshot.bilateral_world`)."""
    return _bilateral_world(
        supplier, consumer, year=year, pool=pool, n_steps=n_steps, seed=seed, world_type=world_type, track="std", **kwargs
    )
