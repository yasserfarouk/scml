"""Bilateral worlds (one supplier, one consumer): the world helpers and `BilateralContext`."""

from __future__ import annotations

import pickle
import random

import attrs
import numpy as np
import pytest

from scml.oneshot import bilateral_config, bilateral_pool, bilateral_world
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, Placeholder, RandDistOneShotAgent
from scml.oneshot.agents.rand import NiceAgent
from scml.oneshot.context import ONESHOT_YEAR_WORLDS, ANACOneShotContext, BilateralContext
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld, make_candidate_world
from scml.utils import default_non_competitors


class OtherGreedy(GreedyOneShotAgent):
    """A greedy agent that is not a partner type: it draws random numbers when created, as a greedy partner does."""


def _types(world) -> list[type]:
    return [type(world.agents[a]._obj) for a in world.non_system_agent_ids]  # type: ignore[attr-defined]


def _levels(world) -> list[int]:
    return [int(world.agent_profiles[a].level) for a in world.non_system_agent_ids]


# ---------------------------------------------------------------------------------------------- world helpers


def test_both_sides_given():
    world = bilateral_world(GreedyOneShotAgent, RandDistOneShotAgent, n_steps=5)
    assert type(world) is SCML2027OneShotWorld
    assert world.n_processes == 2
    assert _levels(world) == [0, 1]
    assert _types(world) == [GreedyOneShotAgent, RandDistOneShotAgent]
    world.run()
    assert world.current_step == 5


def test_follows_the_year_rules():
    world = bilateral_world(GreedyOneShotAgent, GreedyOneShotAgent, n_steps=5)
    for k, v in SCML2027OneShotWorld.world_rules.items():
        if k != "single_price":  # a positive price band replaces the single price
            assert getattr(world, k) == v, k
    lo, hi = SCML2027OneShotWorld.generate_rules["production_costs"]
    assert lo <= world.agent_profiles[world.non_system_agent_ids[0]].cost <= hi  # level 0 (costs increase with the level)
    # the year's generator, two levels: the same exogenous markup as the year's two-level worlds
    assert world.info["profit_means"] == ANACOneShotContext(year=2027).profit_means


@pytest.mark.parametrize("year", sorted(set(ONESHOT_YEAR_WORLDS) - {2020}))
def test_every_year(year):
    world = bilateral_world(year=year, n_steps=3, seed=year)
    assert type(world) is ONESHOT_YEAR_WORLDS[year]
    assert _levels(world) == [0, 1]
    assert set(_types(world)) <= set(default_non_competitors(year, True))


def test_missing_sides_come_from_the_pool():
    assert bilateral_pool(2027) == tuple(default_non_competitors(2027, True))
    seen = set()
    for seed in range(30):
        world = bilateral_world(GreedyOneShotAgent, seed=seed, n_steps=3)
        supplier, consumer = _types(world)
        assert supplier is GreedyOneShotAgent
        seen.add(consumer)
    assert seen == set(bilateral_pool(2027))
    world = bilateral_world(consumer=NiceAgent, pool=(RandDistOneShotAgent,), n_steps=3)
    assert _types(world) == [RandDistOneShotAgent, NiceAgent]


def test_seed_is_reproducible_and_restores_the_global_state():
    random.seed(11)
    np.random.seed(11)
    state = (random.getstate(), np.random.get_state()[1].copy())
    a = bilateral_config(seed=5, n_steps=(3, 30))
    b = bilateral_config(seed=5, n_steps=(3, 30))
    assert random.getstate() == state[0] and np.array_equal(np.random.get_state()[1], state[1])
    assert a["agent_types"] == b["agent_types"] and a["n_steps"] == b["n_steps"]
    assert [p.cost for p in a["profiles"]] == [p.cost for p in b["profiles"]]
    assert np.array_equal(a["catalog_prices"], b["catalog_prices"])
    assert any(bilateral_config(seed=s, n_steps=(3, 30))["n_steps"] != a["n_steps"] for s in range(6, 12))


def test_agent_specs_and_parameter_routing():
    world = bilateral_world(
        (GreedyOneShotAgent, {"concession_exponent": 0.3}), "scml.oneshot.agents.EqualDistOneShotAgent", n_steps=3, n_lines=5, neg_n_steps=7
    )
    supplier = world.agents[world.non_system_agent_ids[0]]._obj  # type: ignore[attr-defined]
    assert isinstance(supplier, GreedyOneShotAgent)
    assert _types(world)[1] is EqualDistOneShotAgent
    assert all(world.agent_profiles[a].n_lines == 5 for a in world.non_system_agent_ids)  # generate parameter
    assert world.neg_n_steps == 7  # world parameter


def test_rule_variant_and_errors():
    variant = make_candidate_world(SCML2027OneShotWorld, "BilateralVariant", world_rules={"price_band": 2})
    world = bilateral_world(GreedyOneShotAgent, GreedyOneShotAgent, n_steps=3, world_type=variant)
    assert type(world) is variant and world.price_band == 2
    with pytest.raises(ValueError):
        bilateral_world(world_type=SCML2024OneShotWorld)
    with pytest.raises(ValueError):
        bilateral_world(n_agents_per_process=3)
    with pytest.raises(ValueError):
        bilateral_world(year=1999)
    with pytest.raises(ValueError):
        bilateral_world(pool=())


# ---------------------------------------------------------------------------------------------- context


@pytest.mark.parametrize("side", ["supplier", "consumer", "either", "both"])
def test_context_generates_valid_bilateral_worlds(side):
    context = BilateralContext(side=side, n_steps=5)
    assert context.world_type is SCML2027OneShotWorld
    n = 2 if side == "both" else 1
    assert context.placeholder_types == (Placeholder,) * n
    assert context.non_competitors == (() if side == "both" else tuple(default_non_competitors(2027, True)))
    for _ in range(5):
        world, agents = context.generate()
        assert len(agents) == n
        assert _levels(world) == [0, 1]
        assert world.n_steps == 5
        assert context.is_valid_world(world, raise_on_failure=True)
        assert context.is_valid_world(world, types=context.placeholder_types, raise_on_failure=True)
        levels = [int(world.agent_profiles[a.id].level) for a in agents]
        if side == "supplier":
            assert levels == [0]
        elif side == "consumer":
            assert levels == [1]
        elif side == "both":
            assert levels == [0, 1]
        for a in agents:
            assert context.is_valid_awi(world.agents[a.id].awi, raise_on_failure=True)


def test_either_side_draws_both_sides():
    context = BilateralContext(side="either", n_steps=3)
    levels = set()
    for _ in range(30):
        world, (agent,) = context.generate()
        levels.add(int(world.agent_profiles[agent.id].level))
    assert levels == {0, 1}


@pytest.mark.parametrize(
    "side,expected",
    [("supplier", (0, 1)), ("consumer", (1, 0)), ("either", (1, 1)), ("both", (1, 1))],
)
def test_context_params_size_codecs_for_one_partner(side, expected):
    p = BilateralContext(side=side).extract_context_params(False)
    assert (p.nsuppliers, p.nconsumers) == expected
    assert p.perishable and p.nlines == 10
    assert BilateralContext(side=side, generate_kwargs={"n_lines": 6}).extract_context_params(True).nlines == 6


def test_fixed_partner_and_partner_params():
    context = BilateralContext(side="supplier", non_competitors=GreedyOneShotAgent, non_competitor_params=({"concession_exponent": 0.3},))
    assert context.non_competitors == (GreedyOneShotAgent,)
    world, (agent,) = context.generate()
    partner = world.agents[world.non_system_agent_ids[1]]._obj  # type: ignore[attr-defined]
    assert isinstance(partner, GreedyOneShotAgent) and world.agent_profiles[agent.id].level == 0


def test_context_rejects_other_worlds():
    context = BilateralContext(side="supplier", n_steps=5, non_competitors=(GreedyOneShotAgent,))
    # a three-factories-per-level world
    world, _ = ANACOneShotContext(year=2027, n_steps=5).generate()
    assert not context.is_valid_world(world)
    with pytest.raises(AssertionError):
        context.is_valid_world(world, raise_on_failure=True)
    # another year's rules
    world, _ = BilateralContext(side="supplier", year=2024, n_steps=5, non_competitors=(GreedyOneShotAgent,)).generate()
    assert not context.is_valid_world(world)
    # the placeholder on the other side
    world, _ = BilateralContext(side="consumer", n_steps=5, non_competitors=(GreedyOneShotAgent,)).generate()
    assert not context.is_valid_world(world)
    assert BilateralContext(side="either", n_steps=5).is_valid_world(world)
    # another number of days
    world, _ = BilateralContext(side="supplier", n_steps=6, non_competitors=(GreedyOneShotAgent,)).generate()
    assert not context.is_valid_world(world)
    # a partner outside the pool (checked only when the controlled types are given)
    world, _ = BilateralContext(side="supplier", n_steps=5, non_competitors=(NiceAgent,)).generate()
    assert context.is_valid_world(world)
    assert not context.is_valid_world(world, types=(Placeholder,))


def test_contains_context():
    either = BilateralContext(side="either", n_steps=(5, 10))
    assert either.contains_context(BilateralContext(side="supplier", n_steps=6))
    assert either.contains_context(BilateralContext(side="both", n_steps=(5, 7)))
    assert not BilateralContext(side="supplier").contains_context(either)
    assert not either.contains_context(BilateralContext(side="supplier", year=2024, n_steps=6))
    assert not either.contains_context(BilateralContext(side="supplier", n_steps=20))
    assert either.contains_context(either)


def test_context_copies_and_pickles():
    for side in ("supplier", "either", "both"):
        context = BilateralContext(side=side, n_steps=4, year=2027)
        copied = attrs.evolve(context)
        restored = pickle.loads(pickle.dumps(context))
        for c in (copied, restored):
            assert (c.side, c.placeholder_levels, c.non_competitors, c.world_type, c.n_steps) == (
                context.side,
                context.placeholder_levels,
                context.non_competitors,
                context.world_type,
                context.n_steps,
            )
    variant = make_candidate_world(SCML2027OneShotWorld, "BilateralVariant2", generate_rules={"production_costs": (3, 3)})
    context = BilateralContext(side="supplier", world_type=variant, n_steps=3)
    assert context.world_type is variant and attrs.evolve(context).world_type is variant
    world, _ = context.generate()
    assert type(world) is variant and world.agent_profiles[world.non_system_agent_ids[0]].cost == 3


def test_context_errors():
    with pytest.raises(ValueError):
        BilateralContext(side="middle")
    with pytest.raises(ValueError):
        BilateralContext(side="both", placeholder_types=(Placeholder,) * 3)
    with pytest.raises(ValueError):
        BilateralContext(side="supplier", non_competitors=())
    with pytest.raises(ValueError):
        BilateralContext(side="supplier", placeholder_levels=(1,))
    with pytest.raises(ValueError):
        BilateralContext(generate_kwargs={"n_processes": 3})
    with pytest.raises(ValueError):
        BilateralContext(non_competitors=(GreedyOneShotAgent,), non_competitor_params=({}, {}))
    assert BilateralContext(side="both", placeholder_types=(Placeholder,)).placeholder_types == (Placeholder, Placeholder)


def _penalties(world) -> np.ndarray:
    ids = world.non_system_agent_ids
    return np.concatenate(
        [np.concatenate([world.agent_shortfall_penalty[a], world.agent_disposal_cost[a], world.agent_storage_cost[a]]) for a in ids]
    )


def test_repeat_world_repeats_exactly():
    from scml.oneshot.rl.fastsim.market import FastMarket

    context = BilateralContext(side="either", non_competitors=(GreedyOneShotAgent,), n_steps=6, repeat_world=True)
    configs = [context.make_config() for _ in range(3)]
    assert configs[0] is not configs[1]
    for c in configs[1:]:
        assert c["agent_types"] == configs[0]["agent_types"]
        assert c["profiles"] == configs[0]["profiles"]
        assert c["exogenous_contracts"] == configs[0]["exogenous_contracts"]
        assert c["info"]["placeholder_indices"] == configs[0]["info"]["placeholder_indices"]
    assert context.construction_seed is not None
    worlds = [context.generate()[0] for _ in range(2)]
    # the per-day penalties drawn when the world is created are the same too (the year's deviations are not changed)
    assert np.array_equal(_penalties(worlds[0]), _penalties(worlds[1]))
    assert len(set(worlds[0].agent_shortfall_penalty[worlds[0].non_system_agent_ids[0]])) > 1
    for w in worlds:
        w.run()
    assert worlds[0].scores() == worlds[1].scores()
    # the fast simulator's markets are the same world
    markets = [FastMarket.from_context(context) for _ in range(2)]
    assert np.array_equal(markets[0].shortfall_penalties, markets[1].shortfall_penalties)
    aid = worlds[0].non_system_agent_ids[0]
    assert np.allclose(markets[0].shortfall_penalties[0], worlds[0].agent_shortfall_penalty[aid])
    # the same world in every copy (e.g. other processes) needs a seed
    a = BilateralContext(repeat_world=True, world_seed=3).make_config()
    b = pickle.loads(pickle.dumps(BilateralContext(repeat_world=True, world_seed=3))).make_config()
    assert a["agent_types"] == b["agent_types"] and a["profiles"] == b["profiles"]
    # without repeat_world, every world is new
    fresh = BilateralContext(side="supplier", n_steps=6)
    assert len({tuple(p.cost for p in fresh.make_config()["profiles"]) for _ in range(10)}) > 1


@pytest.mark.parametrize("side", ["supplier", "consumer"])
def test_repeat_world_repeats_the_partner_in_both_simulators(side):
    """What a greedy partner draws when created is the same in every world, simulator and for any agent facing it."""
    from scml.oneshot.rl import make_rl_env

    names = ("_e", "_range_slack", "_step_price_slack", "_opp_price_slack", "_opp_acc_price_slack")
    context = BilateralContext(side=side, non_competitors=(GreedyOneShotAgent,), n_steps=4, repeat_world=True, world_seed=0)
    seen = set()
    env = make_rl_env(context, fast=True)
    for seed in range(3):
        env.reset(seed=seed)
        (partner,) = (p for p in env.unwrapped.sim.partners if p is not None)
        seen.add(tuple(getattr(partner, k) for k in names))
    for t in (RandDistOneShotAgent, OtherGreedy):
        world, (agent,) = context.generate(types=(t,))
        (partner,) = (world.agents[a]._obj for a in world.non_system_agent_ids if a != agent.id)
        assert type(partner) is GreedyOneShotAgent
        seen.add(tuple(getattr(partner, k) for k in names))
    assert len(seen) == 1
    # parameters given explicitly are kept, and partners of worlds that are not repeated still differ
    given = BilateralContext(
        side=side,
        non_competitors=(GreedyOneShotAgent,),
        non_competitor_params=({"concession_exponent": 0.5},),
        n_steps=4,
        repeat_world=True,
    )
    env = make_rl_env(given, fast=True)
    env.reset(seed=0)
    assert [p._e for p in env.unwrapped.sim.partners if p is not None] == [0.5]
    fresh = make_rl_env(BilateralContext(side=side, non_competitors=(GreedyOneShotAgent,), n_steps=4), fast=True)
    draws = set()
    for seed in range(3):
        fresh.reset(seed=seed)
        draws |= {p._e for p in fresh.unwrapped.sim.partners if p is not None}
    assert len(draws) == 3


def test_seeded_helper_worlds_are_identical():
    a = bilateral_world(GreedyOneShotAgent, seed=4, n_steps=10)
    b = bilateral_world(GreedyOneShotAgent, seed=4, n_steps=10)
    assert np.array_equal(_penalties(a), _penalties(b))
    assert not np.array_equal(_penalties(a), _penalties(bilateral_world(GreedyOneShotAgent, seed=5, n_steps=10)))
