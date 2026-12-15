from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot.agents import (
    EqualDistOneShotAgent,
    GreedyOneShotAgent,
    GreedySyncAgent,
    RandDistOneShotAgent,
    RandomOneShotAgent,
    SyncRandomOneShotAgent,
)
from scml.oneshot.world import SCML2027OneShotWorld
from scml.std.agents import GreedyStdAgent
from scml.std.world import SCML2027StdWorld


def _seed(s=0):
    random.seed(s)
    np.random.seed(s)


def _run(n_steps=10, agent_types=(RandomOneShotAgent,), **params):
    # a fresh (identically seeded) configuration for every run: a configuration is consumed by the world
    _seed()
    config = SCML2027OneShotWorld.generate(agent_types=list(agent_types), n_steps=n_steps, n_processes=2)
    _seed(1)
    world = SCML2027OneShotWorld(**config, save_negotiations=True, **params)
    world.run()
    return world


def _summary(world):
    scores = {k: round(float(v), 9) for k, v in world.scores().items()}
    contracts = sorted(
        ((c.get("buyer"), c.get("seller"), c.get("quantity"), c.get("unit_price"), c.get("delivery_time")) for c in world.saved_contracts),
        key=repr,
    )
    negs = [(r["partner_ids"], r["agreement"], r["step"]) for r in world.saved_negotiations]
    return scores, contracts, negs


def _agreements(world):
    return [r for r in world.saved_negotiations if not r["failed"]]


def _mean_rounds(world):
    return np.mean([r["step"] for r in world.saved_negotiations])


def _failure_share(world):
    return np.mean([r["failed"] for r in world.saved_negotiations])


def test_default_equals_no_parameter():
    a = _run()
    b = _run(negotiation_breakdown_probability=0.0)
    assert a.negotiation_breakdown_probability == 0.0
    assert a.bulletin_board.read("settings", "negotiation_breakdown_probability") == 0.0
    assert a._breakdown_rng is None
    assert _summary(a) == _summary(b)


def test_breakdown_ends_negotiations_early_and_keeps_agreements():
    base = _run(n_steps=15)
    world = _run(n_steps=15, negotiation_breakdown_probability=0.3)
    assert world.bulletin_board.read("settings", "negotiation_breakdown_probability") == 0.3
    assert world.info["negotiation_breakdown_probability"] == 0.3
    records = world.saved_negotiations
    # some negotiations end (broken, not timed out) without agreement before the last round
    assert any(r["failed"] and r["broken"] and not r["timedout"] and r["step"] < 20 for r in records)
    assert _mean_rounds(world) < _mean_rounds(base)
    assert _failure_share(world) > _failure_share(base) + 0.2
    # agreements still happen and none is removed: each has its contract
    assert _agreements(world)
    contracts = {
        (c.get("buyer"), c.get("seller"), c.get("quantity"), c.get("unit_price"), c.get("delivery_time")) for c in world.saved_contracts
    }
    for r in _agreements(world):
        quantity, time, price = r["agreement_neg"]
        key = (r["buyer"], r["seller"], quantity, price, time)
        assert key in contracts
        assert not r["running"]


def test_failed_breakdown_is_reported_to_agents():
    seen = []

    class Recorder(RandomOneShotAgent):
        def on_negotiation_failure(self, partners, annotation, mechanism, state):
            seen.append((state.broken, state.agreement, state.running))
            return super().on_negotiation_failure(partners, annotation, mechanism, state)

    _run(agent_types=(Recorder,), negotiation_breakdown_probability=0.5)
    assert seen
    assert any(b and a is None and not r for b, a, r in seen)


def test_same_seed_same_run_and_global_streams_untouched():
    a = _run(negotiation_breakdown_probability=0.3)
    b = _run(negotiation_breakdown_probability=0.3)
    assert _summary(a) == _summary(b)
    # constructing the world does not advance the global generators
    states = []
    for p in (0.0, 0.3):
        _seed()
        config = SCML2027OneShotWorld.generate(agent_types=[RandDistOneShotAgent], n_steps=3, n_processes=2)
        _seed(1)
        SCML2027OneShotWorld(**config, negotiation_breakdown_probability=p)
        states.append((random.getstate(), np.random.get_state()[1].tolist()))
    assert states[0] == states[1]


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5, "0.2", None, True])
def test_invalid_probability_raises(p):
    _seed()
    config = SCML2027OneShotWorld.generate(agent_types=[RandDistOneShotAgent], n_steps=3, n_processes=2)
    with pytest.raises(ValueError):
        SCML2027OneShotWorld(**config, negotiation_breakdown_probability=p)


@pytest.mark.parametrize(
    "params",
    [{"single_price": True}, {"price_band": 1}, {"negotiation_initiator": "random"}],
)
def test_awi_property_and_combinations(params):
    world = _run(n_steps=6, negotiation_breakdown_probability=0.25, **params)
    agent = next(iter(world.agents.values()))
    assert agent.awi.negotiation_breakdown_probability == 0.25
    assert _agreements(world)


def test_works_in_std_world():
    _seed()
    config = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=4, n_processes=2)
    _seed(1)
    world = SCML2027StdWorld(**config, negotiation_breakdown_probability=0.3, save_negotiations=True)
    world.run()
    agent = next(iter(world.agents.values()))
    assert agent.awi.negotiation_breakdown_probability == 0.3
    assert world.saved_negotiations
    assert not any(r["running"] for r in world.saved_negotiations)


def test_awi_default_is_zero():
    world = _run(n_steps=2)
    assert next(iter(world.agents.values())).awi.negotiation_breakdown_probability == 0.0


def test_mixed_sync_and_async_agents_finish_every_negotiation():
    types = [GreedyOneShotAgent, GreedySyncAgent, SyncRandomOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent]
    _seed()
    config = SCML2027OneShotWorld.generate(agent_types=types, n_steps=10, n_processes=2, random_agent_types=True)
    _seed(1)
    world = SCML2027OneShotWorld(**config, save_negotiations=True, negotiation_breakdown_probability=0.2)
    world.run()
    records = world.saved_negotiations
    assert records
    assert not any(r["has_error"] for r in records)
    assert not any(r["running"] for r in records)
    assert sum(world.n_negotiator_exceptions.values()) == 0
    assert any(not r["failed"] for r in records)
    assert any(r["broken"] and r["failed"] for r in records)
