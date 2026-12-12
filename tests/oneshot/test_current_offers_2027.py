"""awi.current_offers is the same AWI API under the 2027 rules as under the 2024 rules.

A started negotiation without a standing offer maps to None in both (e.g. when first_proposals runs). The 2027 world
flags do not change what honest agents see.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent, RandomOneShotAgent

TRACE: list = []


def _record(agent, where):
    offers = agent.awi.current_offers
    expected = {
        p: i.nmi.state.current_offer
        for side in ("buy", "sell")
        for p, i in agent.awi.current_negotiation_details[side].items()
        if i.nmi.state.running and i.nmi.state.started
    }
    assert offers == expected
    TRACE.append((agent.id, agent.awi.current_step, where, tuple(sorted(offers.items(), key=lambda x: x[0]))))


class SyncSpy(EqualDistOneShotAgent):
    def first_proposals(self):
        _record(self, "first_proposals")
        return super().first_proposals()

    def counter_all(self, offers, states):
        _record(self, "counter_all")
        return super().counter_all(offers, states)


class Spy(RandomOneShotAgent):
    def propose(self, negotiator_id, state):
        _record(self, "propose")
        return super().propose(negotiator_id, state)

    def respond(self, negotiator_id, state, source=None):
        _record(self, "respond")
        return super().respond(negotiator_id, state, source)


TYPES = [SyncSpy, Spy, GreedyOneShotAgent, RandDistOneShotAgent]


def _config(W, seed):
    random.seed(seed)
    np.random.seed(seed)
    return W.generate(TYPES, n_steps=6, n_processes=2, n_agents_per_process=(4, 4))


def _trace(W, cfg, **flags):
    TRACE.clear()
    random.seed(0)
    np.random.seed(0)
    W(**copy.deepcopy(cfg), **flags).run()
    return list(TRACE)


@pytest.mark.parametrize("W", [SCML2024OneShotWorld, SCML2027OneShotWorld])
@pytest.mark.parametrize("seed", [1, 2])
def test_started_negotiations_without_an_offer_map_to_none_in_both_years(W, seed):
    trace = _trace(W, _config(W, seed))
    first = [offers for _, _, where, offers in trace if where == "first_proposals"]
    assert first and any(v is None for offers in first for _, v in offers)
    assert any(v is not None for _, _, _, offers in trace for _, v in offers)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize(
    "flags",
    [
        {"isolate_agent_exceptions": True},
        {"private_scoring_ufun": True},
        {"isolate_agent_exceptions": True, "private_scoring_ufun": True},
    ],
)
def test_2027_world_flags_do_not_change_current_offers(seed, flags):
    cfg = _config(SCML2024OneShotWorld, seed)
    assert _trace(SCML2024OneShotWorld, cfg) == _trace(SCML2024OneShotWorld, cfg, **flags)
