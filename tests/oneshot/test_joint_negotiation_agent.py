"""`JointNegotiationOneShotAgent`: all negotiations as one, conducted by any negmas negotiator."""

from __future__ import annotations

import random

import pytest
from negmas import ResponseType, make_issue
from negmas.sao import BoulwareTBNegotiator, CABNegotiator, MiCRONegotiator, NaiveTitForTatNegotiator

import scml.oneshot.world as worlds
from scml.oneshot.agents import EqualDistOneShotAgent, JointNegotiationOneShotAgent, SyncRandomOneShotAgent

ISSUES = [make_issue((1, 10), "quantity"), make_issue((0, 0), "time"), make_issue((9, 11), "unit_price")]


class _AWI:
    current_step = 0
    current_output_issues = current_input_issues = ISSUES

    def __init__(self, selling):
        self.is_first_level = selling


def acceptable(selling, needs, offers, t, **params):
    agent = JointNegotiationOneShotAgent(**params)
    agent._awi = _AWI(selling)
    # 5 for every unit I need and -3 for every unit I do not, minus (or plus) the price above 10
    sign = 1 if selling else -1
    agent._utility = lambda x: (
        5 * min(needs, q := sum(o[0] for o in x.values())) - 3 * max(0, q - needs) + sign * sum(o[0] * (o[2] - 10) for o in x.values())
    )
    return set(agent.acceptable_offers({k: (q, 0, p) for k, (q, p) in offers.items()}, needs, t))


@pytest.mark.parametrize("selling", [True, False])
def test_acceptable_price_depends_on_time(selling):
    best, worst = (11, 9) if selling else (9, 11)
    offers = {"best": (1, best), "mid": (1, 10), "worst": (1, worst)}
    assert acceptable(selling, 10, offers, 0.1, mid_price_time=1 / 3) == {"best"}
    assert acceptable(selling, 10, offers, 0.5, mid_price_time=1 / 3) == {"best", "mid"}
    assert acceptable(selling, 10, offers, 0.9) == {"best", "mid", "worst"}
    assert acceptable(selling, 10, offers, 0.1, mid_price_time=0, worst_price_time=0) == {"best", "mid", "worst"}


def test_accepts_only_what_is_needed_before_the_extra_quantity_time():
    offers = {"a": (5, 9), "b": (4, 11), "c": (3, 10)}
    assert acceptable(True, 7, offers, 0.9, extra_quantity_time=1) == {"b", "c"}
    assert acceptable(True, 3, offers, 0.9, extra_quantity_time=1) == {"c"}
    assert acceptable(True, 0, offers, 0.9, extra_quantity_time=1) == set()


def test_accepts_more_than_needed_if_better_than_not_having_it():
    for q, better in ((6, True), (10, True), (11, False)):  # the utility is 5 * 4 - 3 * (q - 4)
        assert acceptable(True, 4, {"a": (q, 10)}, 0.9) == ({"a"} if better else set())
        assert acceptable(True, 4, {"a": (q, 10)}, 0.9, extra_quantity_time=0.95) == set()
    # enough already from the best price: nothing more
    assert acceptable(True, 4, {"a": (4, 11), "b": (2, 10)}, 0.9) == {"a"}


def _run(world_type, negotiator_type, n_steps=5, others=(SyncRandomOneShotAgent, EqualDistOneShotAgent)):
    params = [{"controller_params": {"negotiator_type": negotiator_type}}] + [{}] * len(others)
    config = world_type.generate([JointNegotiationOneShotAgent, *others], agent_params=params, n_steps=n_steps)
    world = world_type(**config, ignore_agent_exceptions=False, ignore_negotiation_exceptions=False)
    world.run()
    mine = {i for i, a in world.agents.items() if isinstance(getattr(a, "_obj", None), JointNegotiationOneShotAgent)}
    assert mine
    assert not {a: v[:3] for a, v in world.invalid_offers.items() if v and a in mine}
    return [c for c in world.saved_contracts if {c["seller_name"], c["buyer_name"]} & mine]


@pytest.mark.parametrize("negotiator_type", [BoulwareTBNegotiator, MiCRONegotiator, CABNegotiator, NaiveTitForTatNegotiator])
def test_runs_with_any_negotiator(negotiator_type):
    random.seed(1)
    assert _run(worlds.SCML2027OneShotWorld, negotiator_type)


class Accepter(BoulwareTBNegotiator):
    """Accepts the first joint offer."""

    def respond(self, state, source=None):
        return ResponseType.ACCEPT_OFFER


def test_accepts_all_offers_if_the_negotiator_accepts(monkeypatch):
    random.seed(3)
    replies = []
    counter_all = JointNegotiationOneShotAgent.counter_all

    def record(self, offers, states):
        replies.append((needs := self._needs(), set(offers), counter_all(self, offers, states)))
        assert needs == replies[-1][0]
        return replies[-1][2]

    monkeypatch.setattr(JointNegotiationOneShotAgent, "counter_all", record)
    _run(worlds.SCML2027OneShotWorld, Accepter)
    assert any(needs > 0 for needs, _, _ in replies)
    for needs, partners, responses in replies:
        if needs > 0:
            assert {k for k, r in responses.items() if r.response == ResponseType.ACCEPT_OFFER} == partners


def test_a_smaller_side_negotiation_starts_when_partners_leave(monkeypatch):
    random.seed(2)
    start, started = JointNegotiationOneShotAgent._start, []

    def record(self, partners, needs, *args, **kwargs):
        start(self, partners, needs, *args, **kwargs)
        assert self._mechanism.nmi.n_outcomes == 33 ** len(partners)
        started.append((self.id, self.awi.current_step, partners, needs, self._mechanism.nmi.n_steps))

    monkeypatch.setattr(JointNegotiationOneShotAgent, "_start", record)
    _run(worlds.SCML2027OneShotWorld, BoulwareTBNegotiator, n_steps=10)
    again = 0
    last = {}
    for agent, day, partners, needs, n_steps in started:
        if (agent, day) in last:
            old_partners, old_needs, old_n_steps = last[agent, day]
            assert set(partners) < set(old_partners)
            assert needs <= old_needs
            assert n_steps <= old_n_steps
            again += 1
        last[agent, day] = partners, needs, n_steps
    assert again


def test_first_offers_are_what_i_need(monkeypatch):
    """The first joint offer of a side negotiation asks for exactly what I still need, with one unit or more for everyone."""
    random.seed(4)
    start, my_offers, checked = JointNegotiationOneShotAgent._start, JointNegotiationOneShotAgent._my_offers, []

    def record(self, partners, needs, *args, **kwargs):
        self._new = needs
        return start(self, partners, needs, *args, **kwargs)

    def check(self, state):
        offers, needs = my_offers(self, state), self._new
        if needs:
            assert len(offers) == min(needs, len(self._joint_partners))
            assert sum(o[0] for o in offers.values()) == needs
            checked.append(len(self._joint_partners))
            self._new = None
        return offers

    monkeypatch.setattr(JointNegotiationOneShotAgent, "_start", record)
    monkeypatch.setattr(JointNegotiationOneShotAgent, "_my_offers", check)
    _run(worlds.SCML2027OneShotWorld, BoulwareTBNegotiator, n_steps=10)
    assert 3 in checked
    assert min(checked) < 3
