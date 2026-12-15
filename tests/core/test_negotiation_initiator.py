from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot.agents import RandDistOneShotAgent
from scml.oneshot.world import SCML2027OneShotWorld
from scml.std.agents import GreedyStdAgent
from scml.std.world import SCML2027StdWorld


def _seed(s=0):
    random.seed(s)
    np.random.seed(s)


def _config(n_steps=10, **kwargs):
    _seed()
    return SCML2027OneShotWorld.generate(agent_types=[RandDistOneShotAgent], n_steps=n_steps, n_processes=2, **kwargs)


def _run(n_steps=10, **params):
    # a fresh (identically seeded) configuration for every run: a configuration is consumed by the world
    config = _config(n_steps)
    _seed(1)
    world = SCML2027OneShotWorld(**config, save_negotiations=True, **params)
    world.run()
    return world


def _first(record):
    """The agent making the first offer in a negotiation (None if no offer was made)."""
    for state in record["history"]:
        if state["new_offerer_agents"]:
            return state["new_offerer_agents"][0]
    return None


def _summary(world):
    stats = world.stats_df
    scores = {k: round(float(v), 9) for k, v in world.scores().items()}
    contracts = [
        (c.get("buyer"), c.get("seller"), c.get("quantity"), c.get("unit_price"), c.get("delivery_time")) for c in world.saved_contracts
    ]
    # exogenous contracts are not recorded in a deterministic order
    contracts.sort(key=repr)
    negs = [(r["partner_ids"], r["agreement"], r["step"]) for r in world.saved_negotiations]
    return scores, contracts, negs, len(stats)


def test_default_is_buyer_and_identical_to_no_parameter():
    a = _run()
    b = _run(negotiation_initiator="buyer")
    assert a.negotiation_initiator == "buyer"
    assert a.bulletin_board.read("settings", "negotiation_initiator") == "buyer"
    assert _summary(a) == _summary(b)
    assert all(r["partner_ids"][0] == r["caller"] == r["buyer"] for r in a.saved_negotiations)


def test_seller_is_first_in_every_negotiation():
    world = _run(negotiation_initiator="seller")
    records = world.saved_negotiations
    assert records
    assert all(r["partner_ids"][0] == r["seller"] for r in records)
    assert all(r["caller"] == r["buyer"] for r in records)
    firsts = [(_first(r), r["seller"]) for r in records if _first(r)]
    assert firsts and all(f == s for f, s in firsts)


def test_random_is_about_half_and_reproducible():
    a = _run(negotiation_initiator="random")
    b = _run(negotiation_initiator="random")
    assert _summary(a) == _summary(b)
    records = [r for r in a.saved_negotiations if _first(r)]
    assert len(records) > 20
    frac = np.mean([_first(r) == r["seller"] for r in records])
    assert 0.3 <= frac <= 0.7
    # the order of the partners follows the first proposer
    assert all((r["partner_ids"][0] == r["seller"]) == (_first(r) == r["seller"]) for r in records)


def test_random_does_not_change_other_random_streams():
    _seed(5)
    SCML2027OneShotWorld(**_config(n_steps=3), negotiation_initiator="buyer")
    a = (random.random(), np.random.rand())
    _seed(5)
    SCML2027OneShotWorld(**_config(n_steps=3), negotiation_initiator="random")
    assert a == (random.random(), np.random.rand())


@pytest.mark.parametrize("value", ["", "both", "Buyer", None, 1])
def test_invalid_value_is_rejected(value):
    with pytest.raises(ValueError):
        SCML2027OneShotWorld(**_config(n_steps=2), negotiation_initiator=value)


@pytest.mark.parametrize("initiator", ["buyer", "seller", "random"])
@pytest.mark.parametrize("rules", [{"single_price": True}, {"price_band": 1}])
def test_works_with_price_rules(initiator, rules):
    world = _run(4, negotiation_initiator=initiator, **rules)
    assert world.saved_negotiations
    assert world.bulletin_board.read("settings", "negotiation_initiator") == initiator


@pytest.mark.parametrize("initiator", ["buyer", "seller", "random"])
def test_works_in_std_world(initiator):
    _seed()
    config = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=4, n_processes=2)
    _seed(1)
    world = SCML2027StdWorld(**config, negotiation_initiator=initiator, save_negotiations=True)
    world.run()
    assert world.negotiation_initiator == initiator
    records = [r for r in world.saved_negotiations if _first(r)]
    assert records
    if initiator == "seller":
        assert all(_first(r) == r["seller"] for r in records)


@pytest.mark.parametrize("initiator", ["buyer", "seller", "random"])
def test_mixed_sync_and_async_agents_finish_every_negotiation(initiator):
    """Sync agents negotiating with each other (and with non-sync agents) from either side finish without errors."""
    from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, GreedySyncAgent, SyncRandomOneShotAgent

    types = [GreedyOneShotAgent, GreedySyncAgent, SyncRandomOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent]
    _seed()
    config = SCML2027OneShotWorld.generate(agent_types=types, n_steps=10, n_processes=2, random_agent_types=True)
    _seed(1)
    world = SCML2027OneShotWorld(**config, save_negotiations=True, negotiation_initiator=initiator)
    world.run()
    records = world.saved_negotiations
    assert records
    assert not any(r["has_error"] for r in records)
    assert not any(r["running"] for r in records)
    assert sum(world.n_negotiator_exceptions.values()) == 0
    assert any(not r["failed"] for r in records)
