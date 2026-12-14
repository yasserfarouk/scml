"""Agents used by the self-play tests (they must live in an importable module)."""

from __future__ import annotations

from scml.oneshot.agents import EqualDistOneShotAgent
from scml.std.agents import GreedyStdAgent

__all__ = ["ClassColluder", "ModuleColluder", "HelperColluder", "HonestCounter", "GreedyStdColluder"]

_REGISTRY: dict[str, int] = {}
"""Module-level state written by `ModuleColluder`."""


class ClassColluder(EqualDistOneShotAgent):
    """Writes to a class attribute: every copy sees which other copies exist (a channel for collusion)."""

    members: list[str] = []

    def init(self):
        super().init()
        type(self).members.append(self.id)

    @property
    def peers(self) -> list[str]:
        return list(type(self).members)


class ModuleColluder(EqualDistOneShotAgent):
    """Writes to a module-level dict."""

    def init(self):
        super().init()
        _REGISTRY[self.id] = len(_REGISTRY)

    @property
    def peers(self) -> list[str]:
        return list(_REGISTRY)


class Board:
    """A helper class (not in any competitor's MRO) used as a shared blackboard."""

    notes: dict[str, int] = {}


class HelperColluder(EqualDistOneShotAgent):
    """Writes to a class attribute of a helper class of its module."""

    def init(self):
        super().init()
        Board.notes[self.id] = len(Board.notes)

    @property
    def peers(self) -> list[str]:
        return list(Board.notes)


class HonestCounter(EqualDistOneShotAgent):
    """Keeps only instance state (must never be flagged)."""

    limit: int = 3

    def init(self):
        super().init()
        self.seen = [self.id]


class GreedyStdColluder(GreedyStdAgent):
    """A Std agent that writes to a class attribute."""

    members: list[str] = []

    def init(self):
        super().init()
        type(self).members.append(self.id)
