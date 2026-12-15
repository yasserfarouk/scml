"""Breaches in OneShot worlds count every executed unit once (exogenous contracts included)."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pytest

from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.common import is_system_agent
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld


@pytest.mark.parametrize("world_type", [SCML2024OneShotWorld, SCML2027OneShotWorld])
@pytest.mark.parametrize("seed", [0, 1])
def test_breaches_count_exogenous_contracts_once(world_type, seed):
    random.seed(seed)
    np.random.seed(seed)
    world = world_type(**world_type.generate([RandDistOneShotAgent, GreedyOneShotAgent], n_steps=15))
    assert world.perishable  # no inventory: a breach depends on the day's executed quantities only
    world.run()
    # (agent, day) -> executed quantity, exogenous included, and its exogenous part; each contract counted once
    qin, qout, exin, exout = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    executed = {c.id: c for cs in world.agent_contracts.values() for c in cs if c.executed_at >= 0 and c.nullified_at < 0}
    for c in executed.values():
        q, buyer, seller, day = c.agreement["quantity"], c.annotation["buyer"], c.annotation["seller"], c.executed_at
        qin[buyer, day] += q
        qout[seller, day] += q
        if is_system_agent(seller):
            exin[buyer, day] += q
        if is_system_agent(buyer):
            exout[seller, day] += q
    differs_from_double_counting = 0
    for aid in world.agents:
        if is_system_agent(aid):
            continue
        lines = world.agent_profiles[aid].n_lines
        for day, breached in enumerate(world._breaches_of[aid]):
            i, o = qin[aid, day], qout[aid, day]
            assert breached == (o > min(i, lines)), f"{aid} day {day}: in {i} out {o} lines {lines}"
            # the old accounting added the exogenous quantities a second time
            differs_from_double_counting += breached != (o + exout[aid, day] > min(i + exin[aid, day], lines))
    assert differs_from_double_counting > 0, "the worlds did not exercise the case the fix changes"
