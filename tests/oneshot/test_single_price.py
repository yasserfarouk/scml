"""Tests for the optional ``single_price`` world flag."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.common import is_system_agent


def _world(single: bool, n_steps=15, seed=5):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024OneShotWorld.generate([EqualDistOneShotAgent, RandDistOneShotAgent, GreedyOneShotAgent], n_steps=n_steps)
    return SCML2024OneShotWorld(**cfg, single_price=single)


def test_single_price_off_by_default_keeps_two_prices():
    w = _world(False)
    assert w.single_price is False
    w.step()
    for aid, a in w.agents.items():
        if not is_system_agent(aid) and a.awi.is_first_level:
            issue = a.awi.current_output_issues[2]
            assert issue.max_value == issue.min_value + 1
            assert a.awi.price_range == 2
            break


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_single_price_gives_one_price_at_the_trading_price(seed):
    w = _world(True, seed=seed)
    for _ in range(5):
        w.step()
        tp = w.trading_prices[1]
        for aid, a in w.agents.items():
            if is_system_agent(aid) or not a.awi.is_first_level:
                continue
            issue = a.awi.current_output_issues[2]
            assert issue.min_value == issue.max_value
            assert issue.min_value == max(1, int(round(tp)))
            assert a.awi.price_range == 1


def test_single_price_world_runs_and_all_contracts_use_that_price():
    w = _world(True, n_steps=20)
    w.run()
    contracts = [c for c in w.saved_contracts if c.get("signed_at", -1) >= 0 and c.get("product_name") == "p1"]
    assert contracts
    for c in contracts:
        issue = c["issues"][2]
        assert issue.min_value == issue.max_value == c["unit_price"]
