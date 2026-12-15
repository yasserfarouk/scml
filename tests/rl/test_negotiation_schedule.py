"""Contexts generate worlds on the tournament's negotiation schedule (a full round per mechanism step), encoders count
negotiation time in rounds whatever the schedule, and the real and fast environments agree for a policy that keeps
negotiating (it reads the negotiation time)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
from negmas import SAOMechanism

from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.driver import remove_time_limits
from scml.oneshot.rl.env import make_rl_env
from scml.oneshot.rl.fastsim.engine import FastSim
from scml.oneshot.rl.fastsim.market import FastMarket
from scml.oneshot.rl.observation import negotiation_rounds, negotiation_time, notify_negotiation_end
from scml.oneshot.rl.onesided import GENERAL_FEATURES, make_onesided_codec
from scml.oneshot.rl.single_price import make_price_band_context
from scml.oneshot.world import SCML2027OneShotWorld

from .test_fastsim import _RecordingRLAgent, _ScriptedPartner, _scripts

ROLES = [SupplierContext, ConsumerContext]
NEG_TIME = GENERAL_FEATURES.index("negotiation_time")
SIM_TIME = GENERAL_FEATURES.index("simulation_time")


def _hold_out(context_type, late: bool, n_partners: int) -> np.ndarray:
    """Counter-offer 2 units at the agent's best price (highest when selling, lowest when buying); accept when late."""
    best = 2 if context_type is SupplierContext else 0
    return np.asarray([1 if late else 2, 1, best] * n_partners)


def _half_rounds(world) -> bool:
    """Whether the world's negotiations take one offer per mechanism step."""
    return bool(world.mechanisms["negmas.sao.SAOMechanism"].get("one_offer_per_step", False))


def test_tournament_worlds_take_a_full_round_per_step():
    """Tournament worlds are built from the world type's ``generate`` config, which leaves the schedule at its default."""
    config = SCML2027OneShotWorld.generate(GreedyOneShotAgent, n_steps=5)
    assert "one_offer_per_step" not in config
    assert not _half_rounds(SCML2027OneShotWorld(**config))


@pytest.mark.parametrize("context_type", [ANACOneShotContext, *ROLES])
def test_context_worlds_use_the_tournament_schedule(context_type, monkeypatch):
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    context = make_price_band_context(context_type, year=2027, n_steps=20)
    world, _ = context.generate()
    assert not _half_rounds(world)
    rounds = int(world.neg_n_steps)
    world.step()
    assert mechanisms
    assert all(int(m.nmi.n_steps) == rounds and not m.nmi.one_offer_per_step for m in mechanisms)


def test_half_round_stepping_is_an_explicit_opt_in():
    context = make_price_band_context(SupplierContext, year=2027, n_steps=20)
    default, _ = context.generate()
    half, _ = context.generate(one_offer_per_step=True)
    assert not _half_rounds(default) and _half_rounds(half)
    assert half.neg_n_steps == 2 * default.neg_n_steps


def test_negotiation_time_is_counted_in_rounds():
    """With one offer per step a negotiation of ``n`` rounds has ``2n`` steps; its time is that of the round."""
    n = 20
    for step in range(2 * n):
        half = negotiation_time(
            SimpleNamespace(step=step, relative_time=(step + 1) / (2 * n + 1)), SimpleNamespace(n_steps=2 * n, one_offer_per_step=True)
        )
        r = step // 2
        full = negotiation_time(
            SimpleNamespace(step=r, relative_time=(r + 1) / (n + 1)), SimpleNamespace(n_steps=n, one_offer_per_step=False)
        )
        assert half == pytest.approx(full)
    not_started = SimpleNamespace(step=0, relative_time=0.0, started=False)
    assert negotiation_time(not_started, SimpleNamespace(n_steps=2 * n, one_offer_per_step=True)) == 0.0
    assert negotiation_rounds(SimpleNamespace(n_steps=2 * n, one_offer_per_step=True)) == n
    assert negotiation_rounds(SimpleNamespace(n_steps=n, one_offer_per_step=False)) == n


@pytest.mark.parametrize("context_type", ROLES)
def test_onesided_negotiation_time_is_the_same_in_both_schedules(context_type):
    """The first decision of a day is in round 0 on both schedules: the encoder gives it the same negotiation time."""
    first: dict[bool, list[float]] = {}
    for half in (False, True):
        random.seed(3)
        np.random.seed(3)
        context = make_price_band_context(context_type, year=2027, n_steps=20, non_competitors=(GreedyOneShotAgent,))
        enc, dec = make_onesided_codec(context)
        seen: list[tuple[int, float]] = []

        def model(obs, seen=seen, dec=dec):
            seen.append((round(float(obs[SIM_TIME]), 6), float(obs[NEG_TIME])))
            return np.asarray([2, 0, 0] * dec.n_partners)

        params = {"models": [model], "observation_encoders": [enc], "action_decoders": [dec]}
        world, (agent,) = context.generate(types=(_RecordingRLAgent,), params=(params,), one_offer_per_step=half or None)
        remove_time_limits(world)
        for _ in range(3):
            world.step()
        days: dict[float, float] = {}
        for day, t in seen:
            days.setdefault(day, t)
        first[half] = [days[d] for d in sorted(days)]
    assert first[False] and first[False] == pytest.approx(first[True])


@pytest.mark.parametrize("context_type", ROLES)
@pytest.mark.parametrize("seed", [0, 1])
def test_a_world_generated_by_the_context_replays_identically_in_the_fast_simulator(context_type, seed, monkeypatch):
    """A real world generated by the context (default schedule) with a deployed one-sided agent that keeps negotiating
    until late rounds: the fast simulator replays it with identical observations and responses."""
    random.seed(seed)
    np.random.seed(seed)
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    context = make_price_band_context(context_type, year=2027, n_steps=20, non_competitors=(GreedyOneShotAgent,))
    enc, dec = make_onesided_codec(context)
    log: list = []

    def model(obs):
        action = _hold_out(context_type, obs[NEG_TIME] > 0.8, dec.n_partners)
        log.append((np.array(obs, copy=True), action))
        return action

    params = {"models": [model], "observation_encoders": [enc], "action_decoders": [dec]}
    world, (agent,) = context.generate(types=(_RecordingRLAgent,), params=(params,))
    remove_time_limits(world)
    world.run()
    monkeypatch.setattr(SAOMechanism, "__init__", original)
    assert not _half_rounds(world)
    scripts = _scripts(world, mechanisms)
    sim = FastSim(
        FastMarket.from_world(world, rl_id=agent.id), partner_factory=lambda t, awi, n, p: _ScriptedPartner(awi, n, scripts[awi.agent.id])
    )
    om, am = make_onesided_codec(context)
    sim.end_listener = lambda i, partner, agreement: notify_negotiation_end(om, sim.awis[i], partner, agreement)
    sim.reset()
    call = 0
    while sim.needs_action:
        obs = om.encode(sim.rl_awi)
        expected, action = log[call]
        assert np.array_equal(obs, expected), f"call {call}: features {np.flatnonzero(obs != expected)} differ"
        responses = am.decode(sim.rl_awi, action)
        assert {k: (v.response, v.outcome) for k, v in responses.items()} == agent.calls[call]["responses"], f"call {call}"
        sim.act(responses)
        call += 1
    assert call == len(log)
    assert max(float(o[NEG_TIME]) for o, _ in log) > 0.8, "the policy never reached late rounds"


@pytest.mark.parametrize("context_type", ROLES)
def test_fast_and_real_environments_agree_for_a_policy_that_reads_the_negotiation_time(context_type):
    """Mean returns and episode lengths of the same deterministic policy (counter at the best price, accept late) in
    the fast and the real environment over the same seeds."""

    def run(fast: bool) -> tuple[float, float]:
        context = make_price_band_context(context_type, year=2027, n_steps=20, non_competitors=(GreedyOneShotAgent,))
        enc, dec = make_onesided_codec(context)
        env = make_rl_env(context=context, fast=fast, observation_encoder=enc, action_decoder=dec)
        returns, lengths = [], []
        for seed in range(8):
            obs, _ = env.reset(seed=seed)
            ret, n, done = 0.0, 0, False
            while not done:
                obs, r, terminated, truncated, _ = env.step(_hold_out(context_type, obs[NEG_TIME] > 0.8, dec.n_partners))
                ret, n, done = ret + float(r), n + 1, terminated or truncated
            returns.append(ret)
            lengths.append(n)
        return float(np.mean(returns)), float(np.mean(lengths))

    (fast_return, fast_length), (real_return, real_length) = run(True), run(False)
    assert real_return == pytest.approx(fast_return, abs=0.02)
    assert real_length == pytest.approx(fast_length, rel=0.15)
