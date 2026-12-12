import random

import numpy as np
import pytest

from scml.std import SCML2024StdWorld
from scml.std.agents import GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent


def _world(seed, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024StdWorld.generate(
        agent_types=[GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent] * 3,
        agent_processes=[0, 0, 0, 1, 1, 1, 2, 2, 2],
        n_processes=3,
        n_steps=12,
        random_agent_types=False,
    )
    random.seed(seed + 1)
    np.random.seed(seed + 1)
    return SCML2024StdWorld(**cfg, **kwargs)


@pytest.mark.parametrize("seed", [0, 1])
def test_inventory_is_consumed_by_default(seed):
    """Using stock for production removes it (a bug fix for every year); False only reproduces the old bug."""
    w1 = _world(seed)
    assert w1.conserve_inventory
    w1.run()
    w2 = _world(seed, conserve_inventory=True)
    w2.run()
    assert w1.scores() == pytest.approx(w2.scores())


@pytest.mark.parametrize("conserve", [False, True])
def test_conserve_inventory_stock_balance(conserve):
    w = _world(3, conserve_inventory=conserve)
    w.run()
    received = dict.fromkeys(w.agent_profiles, 0)
    for c in w.saved_contracts:
        if c["executed_at"] >= 0 and c["nullified_at"] < 0 and c["buyer"] in received:
            received[c["buyer"]] += c["quantity"]
    balanced = []
    for aid, profile in w.agent_profiles.items():
        produced = int(np.round(np.asarray(w.stats[f"productivity_{aid}"]) * profile.n_lines).sum())
        inventory = w.stats[f"inventory_input_{aid}"][-1]
        balanced.append(inventory == received[aid] - produced)
    if conserve:
        # stock is conserved: final inventory = everything received - everything used in production
        assert all(balanced)
    else:
        # SCML 2024 behaviour: units produced from stock are never removed from it
        assert not all(balanced)


def test_price_range_anchor_default_is_unchanged():
    w1 = _world(4)
    w1.run()
    w2 = _world(4, price_range_anchor="trading")
    w2.run()
    assert w1.scores() == pytest.approx(w2.scores())


def test_price_range_anchor_catalog_keeps_range_fixed():
    w = _world(5, price_range_anchor="catalog")
    expected = {}
    for p in range(1, w.n_products - 1):
        c = float(w.catalog_prices[p])
        expected[p] = (max(1, round(c * 0.9)), max(1, round(c * 1.1)))
    for _ in range(w.n_steps):
        w.step()
        for p, (lo, hi) in expected.items():
            issue = w._current_issues[p][2]
            assert (issue.min_value, issue.max_value) == (lo, hi)
    with pytest.raises(ValueError):
        _world(5, price_range_anchor="bogus")


def test_idle_line_cost_default_is_unchanged():
    w1 = _world(6)
    w1.run()
    w2 = _world(6, idle_line_cost_fraction=0.0)
    w2.run()
    assert w1.scores() == pytest.approx(w2.scores())


def test_idle_line_cost_charges_idle_lines():
    from scml.std.agents.nothing import StdDoNothingAgent

    random.seed(8)
    np.random.seed(8)
    cfg = SCML2024StdWorld.generate(
        agent_types=[GreedyStdAgent, GreedyStdAgent, StdDoNothingAgent, GreedyStdAgent, GreedyStdAgent, GreedyStdAgent],
        agent_processes=[0, 0, 1, 1, 2, 2],
        n_processes=3,
        n_steps=10,
        random_agent_types=False,
    )
    w = SCML2024StdWorld(**cfg, idle_line_cost_fraction=0.01)
    w.run()
    idle = [a for a in w.agent_profiles if w.agents[a].type_name.endswith("DoNothingAgent")]
    assert len(idle) == 1
    aid = idle[0]
    profile = w.agent_profiles[aid]
    expected = 1 - w.n_steps * profile.n_lines * 0.01 * float(w.catalog_prices[profile.output_product]) / w.initial_balances[aid]
    assert w.scores()[aid] == pytest.approx(expected)
    with pytest.raises(ValueError):
        _world(6, idle_line_cost_fraction=-1)


def test_idle_line_cost_only_charges_middle_levels():
    from scml.std.agents.nothing import StdDoNothingAgent

    scores = []
    for c in (0.0, 0.05):
        random.seed(9)
        np.random.seed(9)
        cfg = SCML2024StdWorld.generate(
            agent_types=[StdDoNothingAgent] * 6,
            agent_processes=[0, 0, 1, 1, 2, 2],
            n_processes=3,
            n_steps=8,
            random_agent_types=False,
        )
        w = SCML2024StdWorld(**cfg, idle_line_cost_fraction=c)
        w.run()
        scores.append({a: (w.agent_profiles[a].input_product, s) for a, s in w.scores().items()})
    for aid, (inp, s0) in scores[0].items():
        s1 = scores[1][aid][1]
        if inp == 1:
            assert s1 < s0
        else:
            assert s1 == pytest.approx(s0)
