"""Tests for controlling the placement of agents in OneShot and Std worlds.

Covers every supported way to decide which agent type runs in which factory/level:

- `generate(agent_types, agent_processes=...)`: an explicit level per agent.
- `generate(agent_types, n_agents_per_process=...)` with `random_agent_types` True/False.
- `generate(agent_type)`: a single type for every factory.
- `replace_agents(config, old_types, types, params)`: swapping types (and params) in a config.

Most tests only build configurations (cheap). A few build or run tiny worlds to check that the
configuration really becomes the world (closed box: the agents' `_obj` types and levels).
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scml.oneshot.agents import (
    GreedyOneShotAgent,
    RandomOneShotAgent,
    SyncRandomOneShotAgent,
)
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.std.agents import GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld

ONESHOT_WORLDS = [SCML2024OneShotWorld, SCML2027OneShotWorld]
STD_WORLDS = [SCML2024StdWorld, SCML2027StdWorld]
ALL_WORLDS = ONESHOT_WORLDS + STD_WORLDS
AGENTS = {
    True: (RandomOneShotAgent, GreedyOneShotAgent, SyncRandomOneShotAgent),
    False: (RandomStdAgent, GreedyStdAgent, SyncRandomStdAgent),
}


def _agents_for(world_type):
    return AGENTS[world_type in ONESHOT_WORLDS]


def _type_of(p) -> type:
    from negmas.helpers import get_class

    return get_class(p["controller_type"])


def _placement(config) -> list[tuple[type, int]]:
    """(controller type, level) for every factory in a config, in config order."""
    return [(_type_of(p), prof.level) for p, prof in zip(config["agent_params"], config["profiles"], strict=True)]


def _world_placement(world) -> list[tuple[type, int]]:
    """(agent type, level) for every non-system agent of a world, in id order."""
    return [(type(world.agents[aid]._obj), world.agents[aid].awi.level) for aid in world.non_system_agent_ids]


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_in_level_order(world_type):
    a, b, _ = _agents_for(world_type)
    types = [a, b, b, a]
    config = world_type.generate(types, agent_processes=[0, 0, 1, 1], n_processes=2, n_steps=5)
    assert _placement(config) == [(a, 0), (b, 0), (b, 1), (a, 1)]


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_unsorted_are_honoured(world_type):
    a, b, c = _agents_for(world_type)
    types = [a, b, c, a]
    processes = [1, 0, 2, 0]
    config = world_type.generate(types, agent_processes=processes, n_processes=3, n_steps=5)
    placement = _placement(config)
    assert sorted(placement, key=lambda x: (x[1], x[0].__name__)) == sorted(
        zip(types, processes, strict=True), key=lambda x: (x[1], x[0].__name__)
    )
    # stable: agents keep their relative order inside a level
    assert placement == [(b, 0), (a, 0), (a, 1), (c, 2)]


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_params_follow_their_agents(world_type):
    a, b, c = _agents_for(world_type)
    types = [a, b, c, a]
    processes = [1, 0, 2, 0]
    params = [{"name": f"agent{i}"} for i in range(4)]
    config = world_type.generate(types, agent_params=params, agent_processes=processes, n_processes=3, n_steps=5)
    got = [(_type_of(p), p.get("name"), prof.level) for p, prof in zip(config["agent_params"], config["profiles"], strict=True)]
    assert got == [(b, "agent1", 0), (a, "agent3", 0), (a, "agent0", 1), (c, "agent2", 2)]


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_world_matches_config(world_type):
    a, b, c = _agents_for(world_type)
    types = [c, a, b, a, b]
    processes = [2, 1, 0, 1, 0]
    config = world_type.generate(types, agent_processes=processes, n_processes=3, n_steps=3)
    world = world_type(**config)
    got = _world_placement(world)
    assert sorted(got, key=lambda x: (x[1], x[0].__name__)) == sorted(
        zip(types, processes, strict=True), key=lambda x: (x[1], x[0].__name__)
    )
    assert world.n_processes == 3


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_defines_n_processes(world_type):
    a, b, _ = _agents_for(world_type)
    # n_processes is not given: it must follow agent_processes (the default would be a different number)
    config = world_type.generate([a, b, a], agent_processes=[0, 1, 2], n_steps=5)
    assert len(config["catalog_prices"]) == 4
    assert [prof.level for prof in config["profiles"]] == [0, 1, 2]


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_agent_processes_inconsistent_n_processes_raises(world_type):
    a, b, _ = _agents_for(world_type)
    with pytest.raises(ValueError, match="n_processes"):
        world_type.generate([a, b, a], agent_processes=[0, 1, 2], n_processes=2, n_steps=5)


@pytest.mark.parametrize(
    "processes,match",
    [
        ([0, 2], "agent_processes"),  # a gap (no agent at level 1)
        ([1, 1], "agent_processes"),  # no agent at level 0
        ([0, -1], "agent_processes"),  # negative level
    ],
)
@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_invalid_agent_processes_raise_value_error(world_type, processes, match):
    a, b, _ = _agents_for(world_type)
    with pytest.raises(ValueError, match=match):
        world_type.generate([a, b], agent_processes=processes, n_steps=5)


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_agent_processes_length_mismatch_raises(world_type):
    a, b, _ = _agents_for(world_type)
    with pytest.raises(ValueError, match="Length"):
        world_type.generate([a, b], agent_processes=[0], n_steps=5)


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_agent_processes_with_random_types_raises(world_type):
    a, b, _ = _agents_for(world_type)
    with pytest.raises(ValueError, match="random_agent_types"):
        world_type.generate([a, b], agent_processes=[0, 1], random_agent_types=True, n_steps=5)


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_params_length_mismatch_raises(world_type):
    a, b, _ = _agents_for(world_type)
    with pytest.raises(ValueError, match="agent_params"):
        world_type.generate([a, b], agent_params=[{}, {}, {}], agent_processes=[0, 1], n_steps=5)


@pytest.mark.parametrize("world_type", ALL_WORLDS)
def test_single_type_fills_every_factory(world_type):
    a, _, _ = _agents_for(world_type)
    config = world_type.generate(a, n_agents_per_process=[2, 3], n_processes=2, n_steps=5)
    assert _placement(config) == [(a, 0), (a, 0), (a, 1), (a, 1), (a, 1)]


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_single_type_given_as_string(world_type):
    from negmas.helpers import get_full_type_name

    a, _, _ = _agents_for(world_type)
    config = world_type.generate(get_full_type_name(a), n_agents_per_process=[2, 2], n_processes=2, n_steps=5)
    assert [_type_of(p) for p in config["agent_params"]] == [a] * 4


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_single_type_params_are_copied_per_agent(world_type):
    a, _, _ = _agents_for(world_type)
    params = {"controller_params": {"x": [1]}}
    config = world_type.generate(a, agent_params=params, n_agents_per_process=[2, 2], n_processes=2, n_steps=5)
    cps = [p["controller_params"] for p in config["agent_params"]]
    assert all(cp == {"x": [1]} for cp in cps)
    assert len({id(cp) for cp in cps}) == 4
    assert params == {"controller_params": {"x": [1]}}, "the caller's params must not be modified"


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_shared_params_dict_does_not_alias_types(world_type):
    a, b, _ = _agents_for(world_type)
    shared = {}
    config = world_type.generate([a, b, b], agent_params=[shared, shared, shared], agent_processes=[0, 0, 1], n_steps=5)
    assert [_type_of(p) for p in config["agent_params"]] == [a, b, b]
    assert shared == {}, "the caller's params must not be modified"


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_fixed_order_when_types_match_agent_count(world_type):
    """With `random_agent_types=False` and one type per factory, types are used in order (as documented)."""
    a, b, c = _agents_for(world_type)
    types = [a, b, c, b, a]
    for seed in range(3):
        random.seed(seed)
        np.random.seed(seed)
        config = world_type.generate(types, n_agents_per_process=[2, 3], n_processes=2, n_steps=5)
        assert _placement(config) == [(a, 0), (b, 0), (c, 1), (b, 1), (a, 1)]


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_random_agent_types_samples_from_given_types(world_type):
    a, b, _ = _agents_for(world_type)
    seen = set()
    for seed in range(5):
        random.seed(seed)
        np.random.seed(seed)
        config = world_type.generate([a, b], n_agents_per_process=[3, 3], n_processes=2, random_agent_types=True, n_steps=5)
        got = [t for t, _ in _placement(config)]
        assert len(got) == 6 and set(got) <= {a, b}
        seen |= set(got)
    assert seen == {a, b}


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_n_agents_per_process_counts_honoured(world_type):
    a, b, _ = _agents_for(world_type)
    config = world_type.generate([a, b], n_agents_per_process=[3, 1, 2], n_processes=3, random_agent_types=True, n_steps=5)
    levels = [prof.level for prof in config["profiles"]]
    assert levels == [0, 0, 0, 1, 2, 2]
    assert len(config["catalog_prices"]) == 4


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_generation_is_reproducible_with_seeds(world_type):
    a, b, c = _agents_for(world_type)

    def make(seed):
        random.seed(seed)
        np.random.seed(seed)
        return world_type.generate([a, b, c], random_agent_types=True, n_steps=5)

    c1, c2, c3 = make(7), make(7), make(8)
    assert _placement(c1) == _placement(c2)
    assert [e.quantity for e in c1["exogenous_contracts"]] == [e.quantity for e in c2["exogenous_contracts"]]
    assert np.all(c1["catalog_prices"] == c2["catalog_prices"])
    assert _placement(c1) != _placement(c3) or [e.quantity for e in c1["exogenous_contracts"]] != [
        e.quantity for e in c3["exogenous_contracts"]
    ]


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    processes=st.lists(st.integers(0, 3), min_size=2, max_size=9),
    oneshot=st.booleans(),
    data=st.data(),
)
def test_hypothesis_agent_processes_placement(processes, oneshot, data):
    """Any valid `agent_processes` puts each requested type (with its params) on its requested level."""
    levels = sorted(set(processes))
    # make the levels contiguous from zero
    processes = [levels.index(p) for p in processes]
    n_processes = len(levels)
    if n_processes < 2:
        processes = processes + [1]
        n_processes = 2
    world_type = SCML2024OneShotWorld if oneshot else SCML2024StdWorld
    pool = _agents_for(world_type)
    types = [data.draw(st.sampled_from(pool)) for _ in processes]
    params = [{"name": f"a{i}"} for i in range(len(types))]
    config = world_type.generate(types, agent_params=params, agent_processes=processes, n_steps=3)
    got = sorted((p["name"], _type_of(p), prof.level) for p, prof in zip(config["agent_params"], config["profiles"], strict=True))
    expected = sorted((f"a{i}", t, lvl) for i, (t, lvl) in enumerate(zip(types, processes, strict=True)))
    assert got == expected
    assert len(config["catalog_prices"]) == n_processes + 1
    # the config is level-sorted (the world assumes it)
    assert [prof.level for prof in config["profiles"]] == sorted(processes)


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_deep_chain_in_short_world(world_type):
    """More processes than steps used to crash the catalog price calculation."""
    a, _, _ = _agents_for(world_type)
    config = world_type.generate(a, n_processes=4, n_agents_per_process=1, n_steps=2)
    assert len(config["catalog_prices"]) == 5
    assert all(p > 0 for p in config["catalog_prices"])


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_n_agents_per_process_wrong_length_warns(world_type):
    a, _, _ = _agents_for(world_type)
    with pytest.warns(UserWarning, match="n_agents_per_process"):
        world_type.generate(a, n_agents_per_process=[2, 3, 4], n_processes=2, n_steps=3)


def _2027_two_level_markup(config):
    from scml.oneshot.world import SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS

    return list(config["info"]["profit_means"]) == list(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS)


@pytest.mark.parametrize(
    "kwargs,two_levels",
    [
        ({"agent_processes": [0, 0, 1, 1]}, True),
        ({"agent_processes": [0, 1, 2]}, False),
        ({"agent_processes": [0, 1, 2], "n_processes": None}, False),
        ({"agent_processes": [0, 0, 1], "n_processes": None}, True),
        ({"n_agents_per_process": [2, 2], "n_processes": 2}, True),
        ({"n_agents_per_process": [2, 2, 2], "n_processes": 3}, False),
    ],
)
def test_2027_oneshot_generate_defaults_apply_with_placement(kwargs, two_levels):
    """The 2027 generate() defaults (profiles, two-level markup) must survive placement arguments."""
    from scml.oneshot.world import SCML2027_ONESHOT_GENERATE_RULES

    n = len(kwargs["agent_processes"]) if "agent_processes" in kwargs else sum(kwargs["n_agents_per_process"])
    config = SCML2027OneShotWorld.generate([GreedyOneShotAgent] * n, n_steps=3, **kwargs)
    for k, v in SCML2027_ONESHOT_GENERATE_RULES.items():
        assert config["info"][k] == v, k
    assert _2027_two_level_markup(config) == two_levels


def test_2027_oneshot_single_strategy_keeps_generate_defaults():
    from scml.oneshot.world import SCML2027_ONESHOT_GENERATE_RULES

    config = SCML2027OneShotWorld.single_strategy_config(GreedyOneShotAgent, n_steps=3, agent_processes=[0, 1, 1])
    assert all(config["info"][k] == v for k, v in SCML2027_ONESHOT_GENERATE_RULES.items())
    assert _2027_two_level_markup(config)


@pytest.mark.xfail(strict=True, reason="SCMLBaseWorld.__init__ names every agent with the world's name (fixed in the next commit)")
@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_world_with_one_agent_params_dict_for_all_agents(world_type):
    """`agent_params` with one entry for several agents: each agent gets its own name (was the world's `name`)."""
    a, b, _ = _agents_for(world_type)
    config = world_type.generate([a, b, a, b], agent_processes=[0, 0, 1, 1], n_steps=2)
    config["agent_params"] = config["agent_params"][:1]
    world = world_type(**config, name="myworld")
    ids = world.non_system_agent_ids
    assert len(ids) == 4 and len(set(ids)) == 4
    assert "myworld" not in ids
    objs = [world.agents[aid]._obj for aid in ids]
    assert len({id(o) for o in objs}) == 4
    world.run()
