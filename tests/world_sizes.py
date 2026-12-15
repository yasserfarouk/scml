"""Helpers for tests of the world sizes (factories per level) of the year world classes."""

from __future__ import annotations

from collections import Counter

import scml.oneshot.world as oneshot_world
from scml.oneshot.world import SCML2027_ONESHOT_FACTORIES_PER_LEVEL, SCML2027_ONESHOT_GENERATE_RULES

__all__ = ["FACTORIES_PER_LEVEL_VALUES", "set_oneshot_2027_factories_per_level", "factories_per_level_of", "levels_of"]

FACTORIES_PER_LEVEL_VALUES = (SCML2027_ONESHOT_FACTORIES_PER_LEVEL, SCML2027_ONESHOT_FACTORIES_PER_LEVEL + 1)
"""The 2027 OneShot factories per level the tests run with: the real value and an overridden one."""


def set_oneshot_2027_factories_per_level(monkeypatch, n: int) -> int:
    """Makes 2027 OneShot worlds have `n` factories per level for the rest of the test (as if
    ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` were `n`)."""
    monkeypatch.setattr(oneshot_world, "SCML2027_ONESHOT_FACTORIES_PER_LEVEL", n)
    monkeypatch.setitem(SCML2027_ONESHOT_GENERATE_RULES, "n_agents_per_process", (n, n))
    return n


def levels_of(world) -> list[int]:
    """The level of every factory of the world."""
    return [int(world.agent_profiles[aid].level) for aid in world.non_system_agent_ids]


def factories_per_level_of(world) -> list[int]:
    """The number of factories at every level of the world."""
    counts = Counter(levels_of(world))
    return [counts[i] for i in range(max(counts) + 1)]
