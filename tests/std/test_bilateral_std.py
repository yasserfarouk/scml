"""Std bilateral worlds (one supplier, one consumer) and `BilateralStdContext`."""

from __future__ import annotations

import pytest

from scml.oneshot.context import BilateralContext
from scml.std import bilateral_pool, bilateral_world
from scml.std.agents import GreedyStdAgent, RandomStdAgent, StdPlaceholder
from scml.std.context import STD_YEAR_WORLDS, BilateralStdContext
from scml.utils import default_non_competitors


@pytest.mark.parametrize("year", sorted(STD_YEAR_WORLDS))
def test_std_bilateral_world(year):
    world = bilateral_world(GreedyStdAgent, n_steps=4, seed=year, year=year)
    assert type(world) is STD_YEAR_WORLDS[year]
    assert [int(world.agent_profiles[a].level) for a in world.non_system_agent_ids] == [0, 1]
    types = [type(world.agents[a]._obj) for a in world.non_system_agent_ids]  # type: ignore[attr-defined]
    assert types[0] is GreedyStdAgent and types[1] in bilateral_pool(year)
    world.run()
    assert world.current_step == 4


def test_std_pool_and_rules():
    assert bilateral_pool(2027) == tuple(default_non_competitors(2027, False))
    world = bilateral_world(RandomStdAgent, GreedyStdAgent, n_steps=3)
    for k, v in STD_YEAR_WORLDS[2027].world_rules.items():  # type: ignore[attr-defined]
        assert getattr(world, k) == v, k


@pytest.mark.parametrize("side", ["supplier", "consumer", "either", "both"])
def test_std_context(side):
    context = BilateralStdContext(side=side, n_steps=4)
    assert context.world_type is STD_YEAR_WORLDS[2027]
    assert context.non_competitors == (() if side == "both" else tuple(default_non_competitors(2027, False)))
    assert set(context.placeholder_types) == {StdPlaceholder}
    world, agents = context.generate()
    assert len(agents) == (2 if side == "both" else 1)
    assert context.is_valid_world(world, raise_on_failure=True)
    assert not context.extract_context_params(False).perishable
    # oneshot contexts reject std worlds and the other way round
    assert not BilateralContext(side="either", n_steps=4).is_valid_world(world)
    oneshot_world, _ = BilateralContext(side="either", n_steps=4).generate()
    assert not context.is_valid_world(oneshot_world)


def test_std_repeat_world_repeats_the_partners_drawn_parameters():
    context = BilateralStdContext(side="supplier", non_competitors=(GreedyStdAgent,), n_steps=4, repeat_world=True, world_seed=0)
    seen = set()
    for t in (StdPlaceholder, RandomStdAgent):
        world, (agent,) = context.generate(types=(t,))
        (partner,) = (world.agents[a]._obj for a in world.non_system_agent_ids if a != agent.id)
        assert type(partner) is GreedyStdAgent
        seen.add((partner._e, partner._range_slack, partner._step_price_slack, partner._opp_price_slack, partner._opp_acc_price_slack))
    assert len(seen) == 1
    (explicit,) = (p["controller_params"] for p in context.make_config()["agent_params"] if p.get("controller_params"))
    assert explicit["concession_exponent"] == next(iter(seen))[0]
