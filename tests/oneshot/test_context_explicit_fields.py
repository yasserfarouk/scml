"""Year contexts keep the fields a caller passes explicitly (also when equal to the field's default)."""

from __future__ import annotations

import attrs
import numpy as np
import pytest

from scml.oneshot.context import ANACOneShotContext, year_world_size
from scml.oneshot.rl.marl import deployment_context, make_marl_context
from scml.oneshot.world import SCML2027OneShotWorld
from scml.placement import agent_levels


def _year_per_level():
    return tuple(year_world_size(SCML2027OneShotWorld)["n_agents_per_process"])


def _explicit():
    """A per-level range that is not the 2027 size (the generic 2024 default range)."""
    explicit = (4, 8)
    assert explicit != _year_per_level()
    return explicit


def test_default_year_context_uses_the_year_size():
    assert tuple(make_marl_context(1, year=2027).n_agents_per_process) == _year_per_level()
    assert tuple(ANACOneShotContext(year=2027).n_agents_per_process) == _year_per_level()


def test_explicit_size_equal_to_the_field_default_is_kept():
    context = make_marl_context(1, year=2027, n_agents_per_process=_explicit())
    assert tuple(context.n_agents_per_process) == _explicit()
    context = ANACOneShotContext(year=2027, n_agents_per_process=_explicit())
    assert tuple(context.n_agents_per_process) == _explicit()


@pytest.mark.parametrize("explicit", [False, True])
def test_deployment_copy_keeps_the_size(explicit):
    kwargs = {"n_agents_per_process": _explicit()} if explicit else {}
    context = make_marl_context(1, year=2027, **kwargs)
    assert deployment_context(context).n_agents_per_process == context.n_agents_per_process
    assert attrs.evolve(context).n_agents_per_process == context.n_agents_per_process


def test_size_set_after_construction_survives_evolve():
    context = make_marl_context(1, year=2027)
    object.__setattr__(context, "n_agents_per_process", _explicit())
    assert tuple(attrs.evolve(context).n_agents_per_process) == _explicit()
    assert tuple(deployment_context(context).n_agents_per_process) == _explicit()


def test_explicit_size_generates_worlds_of_that_size():
    lo, hi = _explicit()
    context = make_marl_context(1, year=2027, n_agents_per_process=_explicit())
    for _ in range(5):
        world, _agents = context.generate()
        counts = np.bincount(agent_levels(world)).tolist()
        assert all(lo <= c <= hi for c in counts), counts
