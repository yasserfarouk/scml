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
