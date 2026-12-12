"""Tests for worlds fully populated by a single strategy (per-factory copies and centralized control)."""

from __future__ import annotations

import pytest
from negmas import SAOResponse
from negmas.helpers import get_full_type_name

from scml.oneshot.agents import GreedyOneShotAgent, RandomOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.centralized import CentralizedController, CentralizedProxy, ChainPlannerController
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.placement import (
    AllFactoriesContext,
    agent_indices_at_level,
    agent_levels,
    all_factories_metrics,
    centralized_world,
    placement,
    single_strategy_config,
)
from scml.std.agents import GreedyStdAgent, SyncRandomStdAgent
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld

from .test_replace_agents import TaggedOneShot, TaggedStd

ONESHOT = [SCML2024OneShotWorld, SCML2027OneShotWorld]
STD = [SCML2024StdWorld, SCML2027StdWorld]
WORLDS = ONESHOT + STD
METRIC_KEYS = {
    "n_factories",
    "total_profit",
    "mean_profit",
    "total_score",
    "n_negotiated_contracts",
    "negotiated_quantity",
    "n_exogenous_contracts",
    "agreement_fraction",
    "shortfall_quantity",
    "shortfall_penalty",
    "disposal_cost",
    "storage_cost",
    "n_bankrupt",
}


def _agent(world_type, sync=False):
    if world_type in ONESHOT:
        return SyncRandomOneShotAgent if sync else GreedyOneShotAgent
    return SyncRandomStdAgent if sync else GreedyStdAgent


def _objs(world):
    return [world.agents[aid]._obj for aid in world.non_system_agent_ids]


# ------------------------------------------------------------- per-factory copies
@pytest.mark.parametrize("world_type", WORLDS)
def test_single_strategy_every_factory_runs_its_own_copy(world_type):
    atype = _agent(world_type)
    world = world_type.single_strategy(atype, n_steps=3, n_processes=3, n_agents_per_process=[2, 3, 2])
    objs = _objs(world)
    assert len(objs) == 7
    assert all(type(o) is atype for o in objs)
    assert len({id(o) for o in objs}) == 7
    assert sorted(agent_levels(world)) == [0, 0, 1, 1, 1, 2, 2]
    world.run()
    m = all_factories_metrics(world)
    assert set(m) >= METRIC_KEYS
    assert m["n_factories"] == 7
    assert m["n_exogenous_contracts"] > 0


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_single_strategy_params_reach_every_instance(world_type):
    world = world_type.single_strategy(RandomOneShotAgent, params={"p_end": 0.125}, n_steps=2)
    assert all(o.p_end == 0.125 for o in _objs(world))


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_single_strategy_config_is_serializable_and_complete(world_type):
    atype = _agent(world_type)
    config = world_type.single_strategy_config(atype, n_steps=2, agent_processes=[0, 0, 1, 2])
    assert config["info"]["single_strategy"] == get_full_type_name(atype)
    assert placement(config) == [(get_full_type_name(atype), lvl) for lvl in (0, 0, 1, 2)]
    assert agent_indices_at_level(config, 0) == [0, 1]
    assert agent_indices_at_level(config, 2) == [3]


@pytest.mark.parametrize("bad", ["agent_types", "random_agent_types"])
def test_single_strategy_rejects_other_types(bad):
    with pytest.raises(ValueError, match=bad):
        single_strategy_config(SCML2024OneShotWorld, GreedyOneShotAgent, **{bad: [RandomOneShotAgent]})


# ------------------------------------------------------------------ centralized
class RecordingController(ChainPlannerController):
    def __init__(self):
        super().__init__()
        self.calls = []

    def init(self):
        self.calls.append(("init", None))

    def before_step(self):
        # all factories have had before_step and the negotiations exist
        assert all(len(a.current_negotiation_details["buy"]) + len(a.current_negotiation_details["sell"]) for a in self.awis.values())
        self.calls.append(("before_step", self.world.current_step))
        super().before_step()

    def step(self):
        self.calls.append(("step", self.world.current_step))

    def first_proposals(self, factory):
        self.calls.append(("first_proposals", factory))
        return super().first_proposals(factory)

    def counter_all(self, factory, offers, states):
        self.calls.append(("counter_all", factory))
        return super().counter_all(factory, offers, states)


@pytest.mark.parametrize("world_type", WORLDS)
def test_centralized_one_controller_for_all_factories(world_type):
    controller = RecordingController()
    world = world_type.centralized(controller, n_steps=3, n_agents_per_process=[2, 3], n_processes=2)
    objs = _objs(world)
    assert all(type(o) is CentralizedProxy for o in objs)
    assert all(o.controller is controller for o in objs)
    assert world.controller is controller
    assert set(controller.factories) == set(world.non_system_agent_ids)
    world.run()
    kinds = [c[0] for c in controller.calls]
    assert kinds.count("init") == 1
    assert [c[1] for c in controller.calls if c[0] == "before_step"] == [0, 1, 2]
    assert [c[1] for c in controller.calls if c[0] == "step"] == [0, 1, 2]
    called = {c[1] for c in controller.calls if c[0] in ("first_proposals", "counter_all")}
    assert called == set(world.non_system_agent_ids)
    m = all_factories_metrics(world)
    assert set(m) >= METRIC_KEYS


@pytest.mark.parametrize("world_type", WORLDS)
def test_chain_planner_trades_internally(world_type):
    world = world_type.centralized(ChainPlannerController, n_steps=4, n_agents_per_process=[2, 2], n_processes=2)
    world.run()
    m = all_factories_metrics(world)
    assert m["n_negotiated_contracts"] > 0
    assert m["negotiated_quantity"] > 0


def test_unattached_proxy_raises_clear_error():
    config = SCML2024OneShotWorld.single_strategy_config(CentralizedProxy, n_steps=2)
    world = SCML2024OneShotWorld(**config)
    with pytest.raises(Exception, match="not attached"):
        world.run()


def test_attach_requires_all_factories():
    config = SCML2024OneShotWorld.generate([CentralizedProxy, GreedyOneShotAgent], agent_processes=[0, 1], n_steps=2)
    world = SCML2024OneShotWorld(**config)
    with pytest.raises(ValueError, match="not controlled"):
        ChainPlannerController().attach(world)
    ChainPlannerController().attach(world, require_all=False)


def test_controller_cannot_attach_twice():
    controller = ChainPlannerController()
    centralized_world(SCML2024OneShotWorld, controller, n_steps=2)
    with pytest.raises(ValueError, match="already attached"):
        centralized_world(SCML2024OneShotWorld, controller, n_steps=2)


def test_custom_controller_interface():
    class EndAll(CentralizedController):
        def first_proposals(self, factory):
            return dict.fromkeys(self.proxies[factory].negotiators)

        def counter_all(self, factory, offers, states):
            from negmas import ResponseType

            return {p: SAOResponse(ResponseType.END_NEGOTIATION, None) for p in offers}

    world = SCML2024OneShotWorld.centralized(EndAll(), n_steps=2)
    world.run()
    assert all_factories_metrics(world)["n_negotiated_contracts"] == 0


# ------------------------------------------------------------ all-factories context
@pytest.mark.parametrize("world_type", WORLDS)
def test_all_factories_context(world_type):
    context = AllFactoriesContext(world_type=world_type, agents_per_level=(2, 1, 2), generate_kwargs={"n_steps": 3})
    assert context.placeholder_levels == (0, 0, 1, 2, 2)
    assert len(context.placeholder_types) == 5
    tagged = TaggedOneShot if world_type in ONESHOT else TaggedStd
    types = (tagged,) * 5
    world, agents = context.generate(types=types, params=tuple({"tag": f"f{i}"} for i in range(5)))
    assert [type(a) for a in agents] == list(types)
    # factory i got types[i] / params[i]
    assert [a.tag for a in agents] == [f"f{i}" for i in range(5)]
    assert agent_levels(world) == [0, 0, 1, 2, 2]
    assert [world.agents[aid]._obj.tag for aid in world.non_system_agent_ids] == [f"f{i}" for i in range(5)]
    assert context.is_valid_world(world, types=types)
    world.step()


def test_all_factories_context_validation():
    with pytest.raises(ValueError):
        AllFactoriesContext(agents_per_level=(2,))
    with pytest.raises(ValueError):
        AllFactoriesContext(agents_per_level=(2, 0))
    with pytest.raises(ValueError):
        AllFactoriesContext(agents_per_level=(1, 1), placeholder_types=(GreedyOneShotAgent,) * 3)
    with pytest.raises(ValueError):
        AllFactoriesContext(agents_per_level=(1, 1), generate_kwargs={"agent_processes": [0, 1]})


@pytest.fixture
def restore_global_seed():
    """Undo `seed_all`: restore negmas' recorded seed and the random/numpy states, so later tests stay unseeded."""
    import copy
    import random

    import numpy as np
    from negmas.helpers import rand

    saved = rand._seed, copy.deepcopy(rand._id_rng), random.getstate(), np.random.get_state()
    yield
    rand._seed, rand._id_rng = saved[0], saved[1]
    random.setstate(saved[2])
    np.random.set_state(saved[3])


@pytest.mark.parametrize("mode", ["self-play", "centralized"])
@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2024StdWorld])
def test_seeded_runs_are_reproducible(world_type, mode, restore_global_seed):
    from negmas.helpers.rand import seed_all

    def once():
        seed_all(3)
        if mode == "self-play":
            world = world_type.single_strategy(_agent(world_type), n_steps=3)
        else:
            world = world_type.centralized(ChainPlannerController, n_steps=3)
        world.run()
        return all_factories_metrics(world)

    assert once() == once()


@pytest.mark.parametrize("oneshot", [True, False])
def test_all_factories_context_in_marl_env(oneshot):
    """Every factory is a learning agent of a multi-agent environment."""
    if oneshot:
        from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager
        from scml.oneshot.rl import OneShotMAEnv as Env

        world_type = SCML2024OneShotWorld
    else:
        from scml.std.rl import FlexibleActionManager, FlexibleObservationManager
        from scml.std.rl import StdMAEnv as Env

        world_type = SCML2024StdWorld
    context = AllFactoriesContext(world_type=world_type, agents_per_level=(2, 2), generate_kwargs={"n_steps": 2})
    env = Env(
        action_managers=FlexibleActionManager(context),
        observation_managers=FlexibleObservationManager(context),
        context=context,
    )
    assert len(env.possible_agents) == 4
    _, infos = env.reset(seed=1)
    for _ in range(3):
        if not env.agents:
            break
        actions = {a: env.action_space(a).sample() for a in env.agents if infos[a]["active"]}
        _, _, _, _, infos = env.step(actions)
    p = context.extract_context_params(True, level=0)
    assert (p.nsuppliers, p.nconsumers, p.perishable) == (0, 2, oneshot)


def test_centralized_names_are_exported():
    import scml.oneshot as oneshot
    from scml.oneshot import centralized

    for name in centralized.__all__:
        assert getattr(oneshot, name) is getattr(centralized, name)
        assert name in oneshot.__all__
    assert not any(t.endswith("CentralizedProxy") for t in oneshot.builtin_agent_types(as_str=True))
