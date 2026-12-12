from __future__ import annotations

import random

import numpy as np
import pytest

from scml.std import GreedyStdAgent, SCML2024StdWorld

QUANTITY, TIME, UNIT_PRICE = 0, 1, 2


class _CheckedGreedy(GreedyStdAgent):
    """Greedy agent that records every proposal outside the negotiation's issues"""

    invalid: list = []
    n_offers = 0

    def propose(self, negotiator_id, state, source=None):
        offer = super().propose(negotiator_id, state, source)
        if offer is not None:
            type(self).n_offers += 1
            issues = self.get_nmi(negotiator_id).issues
            if not all(issue.is_valid(v) for issue, v in zip(issues, offer, strict=True)):
                type(self).invalid.append((offer, [(i.min_value, i.max_value) for i in issues]))
        return offer


@pytest.mark.parametrize("seed", [0, 1])
def test_greedy_std_never_proposes_outside_the_issues(seed):
    _CheckedGreedy.invalid, _CheckedGreedy.n_offers = [], 0
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024StdWorld.generate(agent_types=[_CheckedGreedy], n_steps=20, n_processes=3)
    world = SCML2024StdWorld(**cfg)
    world.run()
    assert _CheckedGreedy.n_offers > 0
    assert not _CheckedGreedy.invalid, _CheckedGreedy.invalid[:5]


class _FuturePriceGreedy(GreedyStdAgent):
    """Greedy agent that records where its future-delivery proposals fall in the price range (0 = min, 1 = max)"""

    buying: list = []
    selling: list = []

    def propose(self, negotiator_id, state, source=None):
        offer = super().propose(negotiator_id, state, source)
        if offer is not None and offer[TIME] > self.awi.current_step:
            nmi = self.get_nmi(negotiator_id)
            lo, hi = nmi.issues[UNIT_PRICE].min_value, nmi.issues[UNIT_PRICE].max_value
            if hi > lo:
                rel = (offer[UNIT_PRICE] - lo) / (hi - lo)
                (type(self).selling if self._is_selling(nmi) else type(self).buying).append(rel)
        return offer


def test_greedy_std_asks_good_prices_for_future_deliveries():
    """Buying for a future day, Greedy asks a price near the minimum; selling, near the maximum."""
    _FuturePriceGreedy.buying, _FuturePriceGreedy.selling = [], []
    random.seed(3)
    np.random.seed(3)
    cfg = SCML2024StdWorld.generate(agent_types=[_FuturePriceGreedy], n_steps=20, n_processes=3)
    SCML2024StdWorld(**cfg, price_range_fraction=0.25).run()
    buying, selling = _FuturePriceGreedy.buying, _FuturePriceGreedy.selling
    assert buying and selling
    # before the fix, buying for a future day used the seller's rule and asked about 0.9 x the maximum price
    assert np.mean(buying) < 0.4, np.mean(buying)
    assert np.mean(selling) > 0.6, np.mean(selling)
