"""Tests for the optional ``isolate_agent_exceptions`` world flag (OneShot and Std)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent
from scml.std import SCML2024StdWorld
from scml.std.agents import SyncRandomStdAgent


class FaultyProposeOneShot(EqualDistOneShotAgent):
    def propose(self, negotiator_id, state):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().propose(negotiator_id, state)


class FaultyCounterAllOneShot(EqualDistOneShotAgent):
    def counter_all(self, offers, states):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().counter_all(offers, states)


class FaultyStepOneShot(EqualDistOneShotAgent):
    def step(self):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().step()


class FaultyBeforeStepOneShot(EqualDistOneShotAgent):
    def before_step(self):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().before_step()


class FaultyCounterAllStd(SyncRandomStdAgent):
    def counter_all(self, offers, states):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().counter_all(offers, states)


class FaultyStepStd(SyncRandomStdAgent):
    def step(self):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().step()


def _oneshot(types, flag, seed=7, n_steps=8):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024OneShotWorld.generate(types, n_steps=n_steps, random_agent_types=False, n_agents_per_process=(4, 4))
    return SCML2024OneShotWorld(**cfg, isolate_agent_exceptions=flag)


def _std(types, flag, seed=7, n_steps=8):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024StdWorld.generate(types, n_steps=n_steps, n_processes=2, random_agent_types=False, n_agents_per_process=(4, 4))
    return SCML2024StdWorld(**cfg, isolate_agent_exceptions=flag)


def _trace(w):
    # sorted: released negmas signs contracts in set order, so the log order may differ between identical runs
    return sorted(
        (c["seller"], c["buyer"], c["quantity"], c["unit_price"], c["delivery_time"])
        for c in w.saved_contracts
        if c.get("signed_at", -1) >= 0
    )


def test_flag_off_by_default():
    w = _oneshot([EqualDistOneShotAgent], False)
    assert w.isolate_agent_exceptions is False


@pytest.mark.parametrize(
    "make,faulty,honest",
    [
        (_oneshot, FaultyProposeOneShot, EqualDistOneShotAgent),
        (_oneshot, FaultyCounterAllOneShot, EqualDistOneShotAgent),
        (_oneshot, FaultyStepOneShot, EqualDistOneShotAgent),
        (_oneshot, FaultyBeforeStepOneShot, EqualDistOneShotAgent),
        (_std, FaultyCounterAllStd, SyncRandomStdAgent),
        (_std, FaultyStepStd, SyncRandomStdAgent),
    ],
)
def test_faulty_agent_aborts_without_flag_and_not_with_it(make, faulty, honest):
    types = [faulty] + [honest] * 7
    w = make(types, False)
    with pytest.raises(RuntimeError, match="boom"):
        w.run()
    w = make(types, True)
    w.run()
    assert w.current_step == w.n_steps
    n_exc = sum(len(v) for v in w.agent_exceptions.values()) + sum(len(v) for v in w.negotiator_exceptions.values())
    assert n_exc > 0


@pytest.mark.parametrize("make,types", [(_oneshot, [EqualDistOneShotAgent, RandDistOneShotAgent]), (_std, [SyncRandomStdAgent])])
def test_flag_changes_nothing_without_faulty_agents(make, types):
    off = make(types, False)
    off.run()
    on = make(types, True)
    on.run()
    assert off.scores() == on.scores()
    assert _trace(off) == _trace(on)
