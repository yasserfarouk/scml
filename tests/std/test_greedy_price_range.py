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
