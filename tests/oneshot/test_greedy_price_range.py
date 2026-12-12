"""GreedyOneShotAgent must only offer allowed prices, also when it counters after round 0."""

from __future__ import annotations

import random

import numpy as np
import pytest
from negmas import ResponseType

from scml.oneshot import OneShotAgent, SCML2024OneShotWorld
from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.common import QUANTITY, UNIT_PRICE

N_LATER = []


class CountingGreedy(GreedyOneShotAgent):
    def propose(self, negotiator_id, state, source=None):
        o = super().propose(negotiator_id, state, source)
        if o is not None and state.step > 0:
            N_LATER.append(o)
        return o


class Demanding(OneShotAgent):
    """Rejects everything and asks for the largest quantity, so Greedy has to counter."""

    def propose(self, negotiator_id, state, source=None):
        nmi = self.get_nmi(negotiator_id)
        selling = nmi.annotation["seller"] == self.id
        p = nmi.issues[UNIT_PRICE].max_value if selling else nmi.issues[UNIT_PRICE].min_value
        return (nmi.issues[QUANTITY].max_value, self.awi.current_step, p)

    def respond(self, negotiator_id, state, source=None):
        return ResponseType.REJECT_OFFER


@pytest.mark.parametrize("single_price", [False, True])
def test_greedy_counters_are_never_discarded(single_price):
    N_LATER.clear()
    random.seed(60)
    np.random.seed(60)
    cfg = SCML2024OneShotWorld.generate([CountingGreedy, Demanding], n_steps=6, random_agent_types=False, n_agents_per_process=(4, 4))
    w = SCML2024OneShotWorld(**cfg, single_price=single_price)
    w.run()
    assert N_LATER, "Greedy never countered after round 0; the test does not exercise the counter path"
    greedy = [aid for aid, a in w.agents.items() if isinstance(getattr(a, "_obj", a), CountingGreedy)]
    assert all(not w.invalid_offers.get(aid) for aid in greedy), {aid: w.invalid_offers.get(aid) for aid in greedy}
