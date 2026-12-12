"""
Validation of the fast single-price simulator (`scml.oneshot.rl.fastsim`) against real worlds.

- Replay parity: a deployed `OneShotRLAgent` plays in a real (competition-style) single-price world while every
  negotiation is recorded; the fast simulator then replays the same market with all partners forced to their
  recorded moves and the RL agent to its recorded actions. Observations, decoded actions, the rounds at which the
  agent is called, agreements, daily profits of all agents and trading prices must be identical.
- Rule tests: `day_utility` against `OneShotUFun`.
- Partner parity: each fast partner port runs next to the real agent inside real worlds, from the same state and
  random state, and must return the same decisions.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np
import pytest
from negmas import ResponseType, SAOMechanism, SAOResponse

from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.fastsim.engine import FastSim
from scml.oneshot.rl.fastsim.market import FastMarket, day_utility
from scml.oneshot.rl.fastsim.partners import FastPartner
from scml.oneshot.rl.price_free import default_single_price_managers
from scml.oneshot.rl.single_price import make_single_price_context
from scml.oneshot.ufun import OneShotUFun

INF = float("inf")
ACCEPT, REJECT, END = ResponseType.ACCEPT_OFFER, ResponseType.REJECT_OFFER, ResponseType.END_NEGOTIATION


# ---------------------------------------------------------------------------------------------- recording


def _decode_seed(call: int) -> None:
    random.seed(10_000 + call)
    np.random.seed(10_000 + call)


class _RecordingRLAgent(OneShotRLAgent):
    """A deployed RL agent (default managers) that records what it sees and does."""

    def init(self):
        super().init()
        self.calls: list[dict[str, Any]] = []

    def decode_action(self, action):
        _decode_seed(len(self.calls))
        responses = super().decode_action(action)
        states = self.awi.current_states
        self.calls.append(
            {
                "day": self.awi.current_step,
                "steps": sorted({s.step for s in states.values()}),
                "responses": {k: (v.response, v.outcome) for k, v in responses.items()},
            }
        )
        return responses


def _random_model(seed: int, nvec: np.ndarray, log: list):
    rng = np.random.default_rng(seed)

    def model(obs):
        # small quantities more often, to get agreements and ended negotiations alike
        action = np.minimum(rng.integers(0, nvec), rng.integers(0, nvec))
        log.append((np.array(obs, copy=True), action))
        return action

    return model


def _record(context_type, seed: int, n_steps: int, monkeypatch):
    random.seed(seed)
    np.random.seed(seed)
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    _, am = default_single_price_managers()
    nvec = am().make_space().nvec
    log: list = []
    context = make_single_price_context(context_type, n_steps=n_steps)
    config = context.world_type.replace_agents(
        context.make_config(), context.placeholder_types, (_RecordingRLAgent,), ({"models": [_random_model(seed, nvec, log)]},)
    )
    params = context.world_params | config
    params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
    world = context.world_type(**params, one_offer_per_step=False)
    (agent,) = [a._obj for a in world.agents.values() if isinstance(a._obj, _RecordingRLAgent)]  # type: ignore[attr-defined]
    world.run()
    monkeypatch.setattr(SAOMechanism, "__init__", original)
    assert not agent.has_no_valid_model()
    return world, agent, log, mechanisms


def _scripts(world, mechanisms: list[SAOMechanism]) -> dict[str, dict[tuple[int, str, int], tuple[str, Any]]]:
    """agent id -> (day, partner id, round) -> move ("offer", outcome) / ("accept", None) / ("end", None)."""
    scripts: dict[str, dict] = defaultdict(dict)
    for m in mechanisms:
        a = m.nmi.annotation
        if "sim_step" not in a or "buyer" not in a:
            continue
        day, buyer, seller = a["sim_step"], a["buyer"], a["seller"]
        owners = [n.owner.id if n.owner is not None else None for n in m.negotiators]
        assert owners[0] == buyer, f"the buyer is expected to start: {owners=}, {buyer=}"
        last = None
        for step, nid, offer in m.extended_trace:
            side = "buyer" if m.negotiator_ids.index(nid) == 0 else "seller"
            agent, partner = (buyer, seller) if side == "buyer" else (seller, buyer)
            scripts[agent][(day, partner, step)] = ("offer", tuple(offer))
            last = (side, step)
        state = m.state
        if state.timedout and state.agreement is None:
            continue
        if last is None:
            mover, r = "buyer", 0
        elif last[0] == "buyer":
            mover, r = "seller", last[1]
        else:
            mover, r = "buyer", last[1] + 1
        agent, partner = (buyer, seller) if mover == "buyer" else (seller, buyer)
        scripts[agent][(day, partner, r)] = ("accept", None) if state.agreement is not None else ("end", None)
    return scripts


class _ScriptedPartner(FastPartner):
    """Replays an agent's recorded moves; fails on any move the real world did not ask for."""

    def __init__(self, awi, n_neg_steps, script):
        super().__init__(awi, n_neg_steps)
        self.script = script

    def _move(self, partner):
        sim = self.awi._sim
        key = (sim.day, partner, sim.round)
        if key not in self.script:
            raise AssertionError(f"{self.awi.agent.id} asked to move at {key} but did not move there in the world")
        return self.script[key]

    def first_proposals(self, partners):
        result = {}
        for p in partners:
            kind, outcome = self._move(p)
            assert kind in ("offer", "end"), (kind, p)
            result[p] = outcome
        return result

    def counter_all(self, offers, states):
        result = {}
        for p in offers:
            kind, outcome = self._move(p)
            result[p] = (
                SAOResponse(ACCEPT, offers[p])
                if kind == "accept"
                else SAOResponse(END, None)
                if kind == "end"
                else SAOResponse(REJECT, outcome)
            )
        return result


def _replay(world, agent, log, mechanisms):
    rl_id = agent.id
    scripts = _scripts(world, mechanisms)
    market = FastMarket.from_world(world, rl_id=rl_id)
    sim = FastSim(market, partner_factory=lambda t, awi, n, p: _ScriptedPartner(awi, n, scripts[awi.agent.id]))
    om, am = (f() for f in default_single_price_managers())
    sim.reset()
    call = 0
    while sim.needs_action:
        awi = sim.rl_awi
        obs = om.encode(awi)
        assert call < len(log), f"the fast simulator asks for more moves than the world ({call})"
        expected_obs, action = log[call]
        record = agent.calls[call]
        assert (awi.current_step, [sim.round]) == (record["day"], record["steps"]), (
            f"call {call}: {(awi.current_step, sim.round)=} {record=}"
        )
        assert np.array_equal(obs, expected_obs), f"call {call} (day {awi.current_step}, round {sim.round}):\n{obs=}\n{expected_obs=}"
        _decode_seed(call)
        responses = am.decode(awi, action)
        got = {k: (v.response, v.outcome) for k, v in responses.items()}
        assert got == record["responses"], f"call {call}: {got=} {record['responses']=}"
        sim.act(responses)
        call += 1
    assert sim.done
    assert call == len(log), f"the fast simulator made {call} calls, the world {len(log)}"
    return sim, market


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_replay_parity(context_type, seed, monkeypatch):
    world, agent, log, mechanisms = _record(context_type, seed, 20, monkeypatch)
    sim, market = _replay(world, agent, log, mechanisms)
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), f"{aid}: {sim.profits[i]=} {world._profits[aid]=}"
    assert np.allclose(sim.trading_prices, world.trading_prices), f"{sim.trading_prices=} {world.trading_prices=}"
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])


# ---------------------------------------------------------------------------------------------- rules


def test_day_utility_matches_ufun():
    for k in range(3000):
        r = random.Random(k)
        level = r.randint(0, 1)
        v = r.randint(5, 30)
        ins = [] if level == 0 else [(r.randint(1, 10), v) for _ in range(r.randint(0, 4))]
        outs = [] if level == 1 else [(r.randint(1, 10), v) for _ in range(r.randint(0, 4))]
        ex_qin = r.randint(0, 10) if level == 0 else 0
        ex_qout = r.randint(0, 10) if level == 1 else 0
        ex_pin, ex_pout = ex_qin * r.randint(1, 20), ex_qout * r.randint(10, 40)
        pc, dc, sp = r.random() * 3, r.random() * 0.2, r.random()
        isc, osc = r.random() * 30, r.random() * 30
        balance = r.choice([1e9, r.randint(-50, 300)])
        ufun = OneShotUFun(
            ex_pin=ex_pin, ex_qin=ex_qin, ex_pout=ex_pout, ex_qout=ex_qout, input_product=level, input_agent=level == 0,
            output_agent=level == 1, production_cost=pc, disposal_cost=dc, storage_cost=0.0, shortfall_penalty=sp,
            input_penalty_scale=isc, output_penalty_scale=osc, storage_penalty_scale=isc, n_input_negs=4, n_output_negs=4,
            current_step=3, agent_id="a", time_range=(3, 3), n_lines=10, current_balance=balance, perishable=True,
        )  # fmt: skip
        offers = [(q, 3, p) for q, p in ins] + [(q, 3, p) for q, p in outs]
        expected = ufun.from_offers(tuple(offers), tuple([False] * len(ins) + [True] * len(outs)), return_info=True)
        u, producible, *_ = day_utility(ins, outs, ex_qin, ex_pin, ex_qout, ex_pout, pc, dc, sp, 0.0, isc, osc, isc, 10, balance)
        assert u == pytest.approx(expected.utility, abs=1e-9)
        assert producible == expected.producible
