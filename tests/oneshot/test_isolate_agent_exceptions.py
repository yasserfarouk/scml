"""Tests for the optional ``isolate_agent_exceptions`` world flag (OneShot and Std)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent, RandomOneShotAgent
from scml.std import SCML2024StdWorld
from scml.std.agents import SyncRandomStdAgent


# Not a sync agent: a sync agent's propose() runs only in negotiations lasting more than one round, so in some
# worlds it is never called after step 1 and the fault never fires. RandomOneShotAgent calls it on every offer.
class FaultyProposeOneShot(RandomOneShotAgent):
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


class FaultyResetOneShot(EqualDistOneShotAgent):
    def reset(self):
        if self._awi is not None and self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().reset()


class FaultyMakeUfunOneShot(EqualDistOneShotAgent):
    def make_ufun(self, add_exogenous=False):
        if self.awi.current_step >= 2:
            raise RuntimeError("boom")
        return super().make_ufun(add_exogenous)


@pytest.mark.parametrize("faulty", [FaultyResetOneShot, FaultyMakeUfunOneShot])
def test_directly_called_agent_code_is_isolated(faulty):
    types = [faulty] + [EqualDistOneShotAgent] * 7
    w = _oneshot(types, False)
    with pytest.raises(RuntimeError, match="boom"):
        w.run()
    w = _oneshot(types, True)
    w.run()
    assert w.current_step == w.n_steps
    assert sum(len(v) for v in w.agent_exceptions.values()) > 0


def test_exception_while_signing_counts_as_refusal():
    w = _oneshot([EqualDistOneShotAgent], True)
    agent = next(iter(w.agents.values()))

    def sign_all_contracts(contracts):
        raise RuntimeError("boom")

    assert w.call(agent, sign_all_contracts, ["c1", "c2"]) == [None, None]
    assert len(w.agent_exceptions[agent.id]) == 1
    # without isolation the exception propagates, as before
    w = _oneshot([EqualDistOneShotAgent], False)
    with pytest.raises(RuntimeError, match="boom"):
        w.call(next(iter(w.agents.values())), sign_all_contracts, ["c1"])


class _WalkAwayWhenTooMuch(EqualDistOneShotAgent):
    """Base for the twins below: the situation where accepting would hurt."""

    def _hurts(self, offers):
        return any(o is not None and o[0] > max(0, self.awi.needed_supplies, self.awi.needed_sales) for o in offers.values())


class RaiseWhenHurtOneShot(_WalkAwayWhenTooMuch):
    def counter_all(self, offers, states):
        if self._hurts(offers):
            raise RuntimeError("strategic")
        return super().counter_all(offers, states)


class EndWhenHurtOneShot(_WalkAwayWhenTooMuch):
    def counter_all(self, offers, states):
        if self._hurts(offers):
            from negmas import ResponseType, SAOResponse

            return {k: SAOResponse(ResponseType.END_NEGOTIATION, None) for k in offers}
        return super().counter_all(offers, states)


def test_raising_in_negotiation_is_no_better_than_walking_away():
    raised = _oneshot([RaiseWhenHurtOneShot, EqualDistOneShotAgent], True)
    raised.run()
    walked = _oneshot([EndWhenHurtOneShot, EqualDistOneShotAgent], True)
    walked.run()
    assert sum(len(v) for v in raised.negotiator_exceptions.values()) > 0

    def focal(w, cls):
        return sorted(v for k, v in w.scores().items() if isinstance(getattr(w.agents[k], "_obj", w.agents[k]), cls))

    assert max(focal(raised, RaiseWhenHurtOneShot)) <= max(focal(walked, EndWhenHurtOneShot)) + 1e-9
    assert sum(focal(raised, RaiseWhenHurtOneShot)) <= sum(focal(walked, EndWhenHurtOneShot)) + 1e-9
