"""Invalid offers are discarded as before, and now recorded (world log, `world.invalid_offers`, `awi.invalid_offers`)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from negmas import ResponseType

from scml.oneshot import OneShotAgent, SCML2024OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent
from scml.oneshot.common import QUANTITY, UNIT_PRICE

SEEN_BY_PARTNERS = []


class OffPriceAgent(OneShotAgent):
    """Always offers one unit above the highest allowed price and rejects everything."""

    def propose(self, negotiator_id, state, source=None):
        nmi = self.get_nmi(negotiator_id)
        return (min(3, nmi.issues[QUANTITY].max_value), self.awi.current_step, nmi.issues[UNIT_PRICE].max_value + 1)

    def respond(self, negotiator_id, state, source=None):
        return ResponseType.REJECT_OFFER


class WatchingAgent(EqualDistOneShotAgent):
    def counter_all(self, offers, states):
        for k, o in offers.items():
            if o is not None and o[UNIT_PRICE] > self.get_nmi(k).issues[UNIT_PRICE].max_value:
                SEEN_BY_PARTNERS.append(o)
        return super().counter_all(offers, states)


def _world(single_price, seed=3):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024OneShotWorld.generate([OffPriceAgent, WatchingAgent], n_steps=4, random_agent_types=False, n_agents_per_process=(4, 4))
    return SCML2024OneShotWorld(**cfg, single_price=single_price)


@pytest.mark.parametrize("single_price", [False, True])
def test_invalid_offers_are_discarded_and_recorded(single_price):
    SEEN_BY_PARTNERS.clear()
    w = _world(single_price)
    w.run()
    probes = [aid for aid, a in w.agents.items() if isinstance(getattr(a, "_obj", a), OffPriceAgent)]
    assert probes
    # outcome unchanged: never seen by partners, never agreed, every negotiation of a probe ends in round 1
    assert not SEEN_BY_PARTNERS
    for n in w.saved_negotiations:
        if any(p in probes for p in n["partners"]) and not any(is_sys(p) for p in n["partners"]):
            assert n["broken"] and n["step"] == 1
    assert not any(
        c["seller"] in probes or c["buyer"] in probes for c in w.saved_contracts if not (is_sys(c["seller"]) or is_sys(c["buyer"]))
    )
    # recorded, for the offending agent only, and visible through its AWI
    for aid in probes:
        recs = w.invalid_offers[aid]
        assert recs
        step, neg_id, round_, partner, offer = recs[0]
        assert 0 <= step < w.n_steps and partner != aid and round_ == 0
        assert offer[UNIT_PRICE] > 0
        assert w.agents[aid].awi.invalid_offers == recs
    assert all(aid in probes for aid, recs in w.invalid_offers.items() if recs)


def is_sys(aid):
    return aid.startswith("SELLER") or aid.startswith("BUYER")


def test_no_records_without_invalid_offers():
    random.seed(1)
    np.random.seed(1)
    w = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate([EqualDistOneShotAgent], n_steps=4))
    w.run()
    assert sum(len(v) for v in w.invalid_offers.values()) == 0


def _mechanism(recording: bool):
    from negmas import make_issue
    from negmas.sao import SAOMechanism, SAONegotiator

    from scml.oneshot.world import _recording_safe_counter

    class _Silent(SAONegotiator):
        def propose(self, state, dest=None):
            return None

        def respond(self, state, source=None):
            return ResponseType.REJECT_OFFER

    issues = [make_issue((1, 10), "quantity"), make_issue((5, 5), "time"), make_issue((15, 15), "unit_price")]
    m = SAOMechanism(issues=issues, n_steps=20, check_offers=True, enforce_issue_types=True, cast_offers=True, end_on_no_response=True)
    neg = _Silent()
    m.add(neg)
    if recording:
        import types

        m._scml_invalid_offers = []
        m._safe_counter = types.MethodType(_recording_safe_counter, m)
    return m, neg


OFFERS = [
    (3, 5, 15),  # valid
    (10, 5, 15),  # valid, quantity at the bound
    (3, 5, 16),  # price above the single price
    (3, 5, 14),  # price below
    (0, 5, 15),  # quantity below range
    (11, 5, 15),  # quantity above range
    (3, 4, 15),  # wrong time
    (3, 6, 15),  # wrong time
    (3.0, 5.0, 15.0),  # floats of valid values
    (3.5, 5, 15),  # non-integer quantity inside the range
    (3, 5, 15.5),  # non-integer price outside the single value
    ("3", 5, 15),  # wrong type
    (3, 5),  # too short
    (3, 5, 15, 1),  # too long
    None,  # no offer
]


@pytest.mark.parametrize("offer", OFFERS, ids=[repr(o) for o in OFFERS])
@pytest.mark.parametrize("response", [ResponseType.REJECT_OFFER, ResponseType.ACCEPT_OFFER, ResponseType.END_NEGOTIATION])
def test_recorder_matches_negmas_offer_checks(offer, response):
    """The recorder re-implements NegMAS' offer checks: both must make the same decision for every offer."""
    from collections import defaultdict

    from negmas import SAOResponse

    def drive(recording):
        m, neg = _mechanism(recording)
        given = SAOResponse(response, offer)
        try:
            out = m._safe_counter(neg, m._current_state, defaultdict(float), {neg.id: given}, defaultdict(list), None)
        except Exception as e:  # noqa: BLE001
            return ("raised", type(e).__name__), m
        resp, flag = out
        return (resp.response if resp else None, None if resp is None or resp.outcome is None else tuple(resp.outcome), flag), m

    plain, _ = drive(False)
    recorded, m = drive(True)
    assert recorded == plain, f"{offer=}: NegMAS {plain} vs recorder {recorded}"
    discarded = plain[0] != "raised" and offer is not None and plain[1] is None
    assert bool(m._scml_invalid_offers) == discarded
