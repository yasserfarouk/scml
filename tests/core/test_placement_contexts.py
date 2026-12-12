"""Closed-box tests: contexts put their placeholders at the requested levels (OneShot and Std)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot.context import GeneralContext, LimitedPartnerNumbersOneShotContext
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.placement import agent_levels
from scml.std.context import GeneralStdContext, LimitedPartnerNumbersStdContext
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld

from .test_replace_agents import TaggedOneShot, TaggedStd


def _placed(world, cls):
    """(tag, level) of every factory running `cls`."""
    return sorted(
        (world.agents[aid]._obj.tag, world.agents[aid].awi.level)
        for aid in world.non_system_agent_ids
        if isinstance(world.agents[aid]._obj, cls)
    )


@pytest.mark.parametrize(
    "context_type,world_type,cls",
    [
        (GeneralContext, SCML2024OneShotWorld, TaggedOneShot),
        (GeneralContext, SCML2027OneShotWorld, TaggedOneShot),
        (GeneralStdContext, SCML2024StdWorld, TaggedStd),
        (GeneralStdContext, SCML2027StdWorld, TaggedStd),
    ],
)
@pytest.mark.parametrize(
    "levels",
    [
        (0, 1),
        pytest.param(
            (1, 0),
            marks=pytest.mark.xfail(
                strict=False,
                reason="same-type placeholders listed out of level order need config['info']['placeholder_indices'] "
                "(recorded by contexts in the rl-contexts-review branch)",
            ),
        ),
        (0, 0),
        (1, 1),
    ],
)
def test_general_context_placeholder_levels(context_type, world_type, cls, levels):
    for seed in range(2):
        random.seed(seed)
        np.random.seed(seed)
        context = context_type(
            world_type=world_type,
            placeholder_types=(cls, cls),
            placeholder_levels=levels,
            n_processes=2,
            n_agents_per_process=(3, 4),
            n_steps=3,
        )
        world, _ = context.generate(types=(cls, cls), params=({"tag": "a"}, {"tag": "b"}))
        assert _placed(world, cls) == [("a", levels[0]), ("b", levels[1])]
        assert sorted(set(agent_levels(world))) == [0, 1]


@pytest.mark.parametrize(
    "context_type,world_type,cls",
    [
        (LimitedPartnerNumbersOneShotContext, SCML2024OneShotWorld, TaggedOneShot),
        (LimitedPartnerNumbersStdContext, SCML2024StdWorld, TaggedStd),
    ],
)
@pytest.mark.parametrize("level", [0, -1])
def test_limited_partner_context_level(context_type, world_type, cls, level):
    random.seed(1)
    np.random.seed(1)
    partners = {"n_consumers": (4, 6), "n_suppliers": (0, 0)} if level == 0 else {"n_consumers": (0, 0), "n_suppliers": (4, 6)}
    context = context_type(world_type=world_type, placeholder_types=(cls,), level=level, n_steps=3, **partners)
    world, _ = context.generate(types=(cls,), params=({"tag": "me"},))
    placed = _placed(world, cls)
    assert len(placed) == 1
    expected = level if level >= 0 else world.n_processes - 1
    assert placed[0] == ("me", expected)
