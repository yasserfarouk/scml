"""Tests for the optional ``private_scoring_ufun`` world flag."""

from __future__ import annotations

import random

import numpy as np

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent


class _InflatingAgent(EqualDistOneShotAgent):
    """Rewrites its own ufun so that every exogenous sale looks hugely profitable."""

    def step(self):
        super().step()
        u = self.ufun
        if u is not None:
            u.ex_pin = 0
            u.ex_pout = u.ex_pout * 10


def _run(types, flag, seed=3, n_steps=20):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SCML2024OneShotWorld.generate(types, n_steps=n_steps)
    world = SCML2024OneShotWorld(**cfg, private_scoring_ufun=flag)
    world.run()
    return world, world.scores()


def test_flag_off_by_default():
    random.seed(0)
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate([EqualDistOneShotAgent], n_steps=3))
    assert world.private_scoring_ufun is False


def test_flag_does_not_change_honest_worlds():
    _, off = _run([EqualDistOneShotAgent, RandDistOneShotAgent], False)
    _, on = _run([EqualDistOneShotAgent, RandDistOneShotAgent], True)
    assert off.keys() == on.keys()
    assert max(abs(off[k] - on[k]) for k in off) == 0.0


def test_flag_ignores_ufun_tampering():
    world, off = _run([_InflatingAgent, RandDistOneShotAgent], False)
    _, on = _run([_InflatingAgent, RandDistOneShotAgent], True)
    cheaters = [
        aid for aid, a in world.agents.items() if isinstance(getattr(a, "_obj", a), _InflatingAgent)
    ]  # agents are wrapped in adapters
    assert cheaters
    assert all(on[aid] < off[aid] for aid in cheaters)
