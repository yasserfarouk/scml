"""The ``price_aware`` option of the built-in OneShot agents (SyncRandom family and Greedy)."""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest
from negmas import ResponseType
from negmas.outcomes import make_issue

from scml.oneshot import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE


def _issues(lo, hi):
    return [make_issue((1, 10), "quantity"), make_issue((0, 0), "time"), make_issue((lo, hi), "unit_price")]


@pytest.mark.parametrize(
    "selling,t,exp,expected",
    [
        (True, 0.0, 1.0, 16),
        (True, 0.5, 1.0, 15),
        (True, 1.0, 1.0, 14),
        (False, 0.0, 1.0, 14),
        (False, 0.5, 1.0, 15),
        (False, 1.0, 1.0, 16),
        (True, 0.5, 3.0, 16),  # conceding late
        (True, 0.5, 0.2, 14),  # conceding early
    ],
)
def test_aspiration_price_goes_from_best_to_worst_price(selling, t, exp, expected):
    agent = SyncRandomOneShotAgent(price_aware=True, price_concession_exp=exp)
    assert agent.aspiration_price(_issues(14, 16), selling, t) == expected


@pytest.mark.parametrize("selling", [True, False])
@pytest.mark.parametrize("t", [0.0, 0.3, 1.0])
def test_aspiration_price_with_a_single_price_is_that_price(selling, t):
    assert SyncRandomOneShotAgent(price_aware=True).aspiration_price(_issues(15, 15), selling, t) == 15


@pytest.mark.parametrize("atype", [RandDistOneShotAgent, EqualDistOneShotAgent, SyncRandomOneShotAgent, GreedyOneShotAgent])
def test_price_aware_is_off_by_default(atype):
    assert atype().price_aware is False


def _world(world_type, types, price_aware: bool, seed: int, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    cfg = world_type.generate(agent_types=types, n_steps=8, **kwargs)
    cfg = copy.deepcopy(cfg)
    if price_aware:
        for p in cfg["agent_params"]:
            if p.get("controller_type") is not None and issubclass(p["controller_type"], (SyncRandomOneShotAgent, GreedyOneShotAgent)):
                p["controller_params"] = dict(p.get("controller_params", {})) | {"price_aware": True}
    random.seed(seed)
    np.random.seed(seed)
    world = world_type(**cfg)
    world.run()
    return world


def test_price_aware_changes_nothing_with_a_single_price():
    types = [RandDistOneShotAgent, EqualDistOneShotAgent, GreedyOneShotAgent]
    off = _world(SCML2027OneShotWorld, types, False, 3)
    on = _world(SCML2027OneShotWorld, types, True, 3)
    assert off.scores() == on.scores()


class RecordingSyncRandom(RandDistOneShotAgent):
    """Checks every response of a price-aware agent against its aspiration price at that time."""

    checked = 0

    def counter_all(self, offers, states):
        responses = super().counter_all(offers, states)
        t = min(_.relative_time for _ in states.values())
        for k, r in responses.items():
            selling = k in self.awi.my_consumers
            issues = self.awi.current_output_issues if selling else self.awi.current_input_issues
            asp = self.aspiration_price(issues, selling, t)
            if r.response == ResponseType.ACCEPT_OFFER and offers[k][TIME] == self.awi.current_step:
                p = offers[k][UNIT_PRICE]
                assert (p >= asp) if selling else (p <= asp), (selling, p, asp)
                type(self).checked += 1
            elif r.response == ResponseType.REJECT_OFFER and r.outcome is not None and r.outcome[QUANTITY] > 0:
                assert r.outcome[UNIT_PRICE] == asp
                type(self).checked += 1
        return responses


def test_price_aware_sync_random_accepts_and_offers_only_at_its_aspiration_price():
    RecordingSyncRandom.checked = 0
    world = _world(SCML2027OneShotWorld, [RecordingSyncRandom, EqualDistOneShotAgent, GreedyOneShotAgent], True, 5, price_band=1)
    assert world.price_band == 1
    assert RecordingSyncRandom.checked > 0
    assert not any(world.invalid_offers.values())


class SellerGreedy(GreedyOneShotAgent):
    second_round_prices: list[tuple[int, int]] = []

    def propose(self, negotiator_id, state, source=None):
        o = super().propose(negotiator_id, state, source)
        nmi = self.get_nmi(negotiator_id)
        if o is not None and state.step == 1 and self._is_selling(nmi):
            type(self).second_round_prices.append((o[UNIT_PRICE], nmi.issues[UNIT_PRICE].max_value))
        return o


@pytest.mark.parametrize("price_aware", [False, True])
def test_price_aware_greedy_seller_keeps_its_best_price_in_the_second_round(price_aware):
    SellerGreedy.second_round_prices = []
    _world(SCML2024OneShotWorld, [SellerGreedy, RandDistOneShotAgent], price_aware, 11, n_agents_per_process=(3, 3))
    prices = SellerGreedy.second_round_prices
    assert prices, "no second-round seller offer: the test does not exercise the path"
    at_best = [p == hi for p, hi in prices]
    if price_aware:
        assert all(at_best)
    else:
        assert not all(at_best)
