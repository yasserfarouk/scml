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

import itertools
import random
from collections import defaultdict
from typing import Any

import numpy as np
import pytest
from negmas import ResponseType, SAOMechanism, SAOResponse

from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.fastsim.engine import FastSim
from scml.oneshot.rl.fastsim.market import FastMarket, day_utility
from scml.oneshot.rl.fastsim.partners import FastGreedy, FastPartner, FastSyncRandom
from scml.oneshot.rl.price_free import PriceFreeObservationEncoder, default_price_band_codec, default_single_price_codec
from scml.oneshot.rl.single_price import context_price_band, make_single_price_context
from scml.oneshot.ufun import OneShotUFun

from .band_world import band_context

INF = float("inf")
ACCEPT, REJECT, END = ResponseType.ACCEPT_OFFER, ResponseType.REJECT_OFFER, ResponseType.END_NEGOTIATION


# ---------------------------------------------------------------------------------------------- recording


def _decode_seed(call: int) -> None:
    random.seed(10_000 + call)
    np.random.seed(10_000 + call)


class _RecordingRLAgent(OneShotRLAgent):
    """A deployed RL agent (default codec) that records what it sees and does."""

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
                "awi": _awi_members(self.awi),
            }
        )
        return responses


_AWI_MEMBERS = (
    "current_step",
    "n_steps",
    "relative_time",
    "level",
    "n_competitors",
    "my_suppliers",
    "my_consumers",
    "needed_sales",
    "needed_supplies",
    "total_sales",
    "total_supplies",
    "current_exogenous_input_quantity",
    "current_exogenous_input_price",
    "current_exogenous_output_quantity",
    "current_exogenous_output_price",
    "current_disposal_cost",
    "current_shortfall_penalty",
    "current_storage_cost",
    "production_capacities",
    "current_balance",
    "current_score",
    "allow_zero_quantity",
    "is_first_level",
    "is_last_level",
)


def _awi_members(awi) -> dict[str, Any]:
    values: dict[str, Any] = {k: getattr(awi, k) for k in _AWI_MEMBERS}
    values["sales"] = {k: v for k, v in awi.sales.items() if v}
    values["supplies"] = {k: v for k, v in awi.supplies.items() if v}
    values["trading_prices"] = [float(x) for x in awi.trading_prices]
    values["exogenous_contract_summary"] = [(float(a), float(b)) for a, b in awi.exogenous_contract_summary]
    for side in ("input", "output"):
        issues = getattr(awi, f"current_{side}_issues")
        values[f"{side}_issues"] = [(int(i.min_value), int(i.max_value)) for i in issues]
    values["offers"] = dict(awi.current_offers)
    values["running"] = sorted(awi.current_states)
    # negotiation ids differ (fast ids vs mechanism ids): compare the rest
    # (and the order within one round, which follows the mechanisms' order in the world)
    values["invalid_offers"] = sorted((d, r, p, tuple(o)) for d, _, r, p, o in awi.invalid_offers)
    values["penalty_multipliers"] = (float(awi.penalty_multiplier(True, None)), float(awi.penalty_multiplier(False, None)))
    return values


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=1e-12, atol=1e-12))
    return a == b


def _random_model(seed: int, nvec: np.ndarray, log: list):
    rng = np.random.default_rng(seed)

    def model(obs):
        # small quantities more often, to get agreements and ended negotiations alike
        action = np.minimum(rng.integers(0, nvec), rng.integers(0, nvec))
        log.append((np.array(obs, copy=True), action))
        return action

    return model


TWO = "two"
"""Stands for the 2024-2026 price rule where tests take a price band (2026 worlds: two prices per day)."""


def _two_price_codec(quantity_multiplier: float = 1.0):
    """A price-aware codec of 2026 worlds (2 price indices)."""
    from scml.oneshot.rl.action import FlexibleActionDecoder
    from scml.oneshot.rl.marl import deployment_context
    from scml.oneshot.rl.observation import FlexibleObservationEncoder

    world_params = {"quantity_multiplier": quantity_multiplier} if quantity_multiplier != 1.0 else {}
    ctx = deployment_context(ANACOneShotContext(year=2026, world_params=world_params))
    return lambda: FlexibleObservationEncoder(context=ctx, n_prices=2), lambda: FlexibleActionDecoder(context=ctx, n_prices=2)


def _codec(price_band: int | str = 0, quantity_multiplier: float = 1.0):
    """The default codec of a deployed agent: price-free (single price) or price-aware (price band, 2026 prices)."""
    if price_band == TWO:
        return _two_price_codec(quantity_multiplier)
    if price_band:
        return default_price_band_codec(price_band, quantity_multiplier)
    return default_single_price_codec(quantity_multiplier) if quantity_multiplier != 1.0 else default_single_price_codec()


def _context(context_type, price_band: int = 0, quantity_multiplier: float = 1.0, initiator: str = "buyer", **kwargs):
    world_params = dict(kwargs.pop("world_params", None) or {})
    if quantity_multiplier != 1.0:
        world_params["quantity_multiplier"] = quantity_multiplier
    if initiator != "buyer":
        world_params["negotiation_initiator"] = initiator
    if world_params:
        kwargs["world_params"] = world_params
    if price_band == TWO:
        return context_type(year=2026, **kwargs)
    return band_context(context_type, price_band=price_band, **kwargs) if price_band else make_single_price_context(context_type, **kwargs)


def _record(
    context_type,
    seed: int,
    n_steps: int,
    monkeypatch,
    price_band: int = 0,
    quantity_multiplier: float = 1.0,
    initiator: str = "buyer",
    codec=None,
):
    random.seed(seed)
    np.random.seed(seed)
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    om, am = codec or _codec(price_band, quantity_multiplier)
    nvec = am().make_space().nvec
    log: list = []
    context = _context(context_type, price_band, quantity_multiplier, initiator, n_steps=n_steps)
    params = {"models": [_random_model(seed, nvec, log)]}
    if price_band == TWO or codec is not None:  # a deployed agent has no default codec for 2026 worlds
        params |= {"observation_encoders": [om()], "action_decoders": [am()]}
    config = context.world_type.replace_agents(context.make_config(), context.placeholder_types, (_RecordingRLAgent,), (params,))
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
        assert sorted(owners) == sorted((buyer, seller)), f"{owners=}, {buyer=}, {seller=}"
        # the first negotiator (buyer or seller, depending on negotiation_initiator) makes the first offer
        first, second = owners
        last = None
        for step, nid, offer in m.extended_trace:
            side = 0 if m.negotiator_ids.index(nid) == 0 else 1
            agent, partner = (first, second) if side == 0 else (second, first)
            scripts[agent][(day, partner, step)] = ("offer", tuple(offer))
            last = (side, step)
        state = m.state
        if state.timedout and state.agreement is None:
            continue
        if last is None:
            mover, r = 0, 0
        elif last[0] == 0:
            mover, r = 1, last[1]
        else:
            mover, r = 0, last[1] + 1
        agent, partner = (first, second) if mover == 0 else (second, first)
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


def _replay(world, agent, log, mechanisms, price_band: int = 0, quantity_multiplier: float = 1.0, codec=None):
    rl_id = agent.id
    scripts = _scripts(world, mechanisms)
    market = FastMarket.from_world(world, rl_id=rl_id)
    assert (market.price_rule, market.price_band) == (("two", 0) if price_band == TWO else ("band" if price_band else "single", price_band))
    sim = FastSim(market, partner_factory=lambda t, awi, n, p: _ScriptedPartner(awi, n, scripts[awi.agent.id]))
    om, am = (f() for f in (codec or _codec(price_band, quantity_multiplier)))
    from scml.oneshot.rl.fastsim.env import notify_negotiation_end

    # as the training environments: the encoder hears how every negotiation of the RL agent ends
    sim.end_listener = lambda i, partner, agreement: notify_negotiation_end(om, sim.awis[i], partner, agreement)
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
        members = _awi_members(awi)
        diff = {k: (members[k], v) for k, v in record["awi"].items() if not _same(members[k], v)}
        assert not diff, f"call {call}: AWI members differ (fast, world): {diff}"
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


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_replay_parity_two_prices(context_type, seed, monkeypatch):
    """The fast simulator replays a 2026 world (two prices per day, 4-8 factories per level) exactly."""
    world, agent, log, mechanisms = _record(context_type, seed, 20, monkeypatch, price_band=TWO)
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
    assert all(i[2].max_value - i[2].min_value <= 1 for i in world._current_issues if i)
    prices = {o[2] for c in agent.calls for _, o in c["responses"].values() if o is not None}
    assert len(prices) > 1, prices
    sim, market = _replay(world, agent, log, mechanisms, price_band=TWO)
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), f"{aid}: {sim.profits[i]=} {world._profits[aid]=}"
    assert np.allclose(sim.trading_prices, world.trading_prices), f"{sim.trading_prices=} {world.trading_prices=}"
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1])
def test_replay_parity_price_band(context_type, seed, monkeypatch):
    """The fast simulator replays a price-band world (b = 1) exactly: issues, offers, AWI, utility, trading prices."""
    world, agent, log, mechanisms = _record(context_type, seed, 10, monkeypatch, price_band=1)
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
    # a band world: the RL agent used the price-aware band codec and offered several prices
    assert not isinstance(agent._obs_encoders[agent._valid_index], PriceFreeObservationEncoder)
    prices = {o[2] for c in agent.calls for _, o in c["responses"].values() if o is not None}
    assert len(prices) > 1, prices
    sim, market = _replay(world, agent, log, mechanisms, price_band=1)
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), f"{aid}: {sim.profits[i]=} {world._profits[aid]=}"
    assert np.allclose(sim.trading_prices, world.trading_prices), f"{sim.trading_prices=} {world.trading_prices=}"
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])


@pytest.mark.parametrize("price_band", [0, 1, TWO])
@pytest.mark.parametrize("context_type", [SupplierContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1])
def test_replay_parity_quantity_multiplier(context_type, seed, price_band, monkeypatch):
    """With ``quantity_multiplier = 0.5`` the fast simulator builds the world's quantity issue and replays it exactly."""
    world, agent, log, mechanisms = _record(context_type, seed, 10, monkeypatch, price_band=price_band, quantity_multiplier=0.5)
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
    qmax = max(1, int(world._max_n_lines * 0.5 + 0.5))
    # the RL agent never offers more than the issue allows (a price-aware decoder may still offer a zero quantity)
    assert all(offer[4][0] <= qmax for offer in world.invalid_offers.get(agent.id, []))
    assert all(i[0].max_value == qmax for i in world._current_issues if i)
    sim, market = _replay(world, agent, log, mechanisms, price_band=price_band, quantity_multiplier=0.5)
    assert market.quantity_range == (1, qmax)
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), f"{aid}: {sim.profits[i]=} {world._profits[aid]=}"
    assert np.allclose(sim.trading_prices, world.trading_prices)
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])


# ---------------------------------------------------------------------------------------------- partner parity


def _rng_state():
    return random.getstate(), np.random.get_state()


def _set_rng_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])


def _as_tuple(r):
    return (r.response, tuple(r.outcome) if r.outcome is not None else None)


class _Checks:
    n = 0
    failures: list = []


def _check(name, expected, got, context):
    _Checks.n += 1
    if expected != got:
        _Checks.failures.append((name, context, expected, got))


class _CheckedSyncRandomMixin:
    def init(self):
        super().init()  # type: ignore[misc]
        # from the initialized agent: mismatch_max is already scaled by n_lines
        self._port = FastSyncRandom.from_agent(self, self.awi, self.awi._world.neg_n_steps)  # type: ignore[attr-defined]

    def first_proposals(self):
        self._port.negotiators = set(self.negotiators)  # type: ignore[attr-defined]
        state = _rng_state()
        expected = self._port.first_proposals()
        _set_rng_state(state)
        got = super().first_proposals()  # type: ignore[misc]
        _check(type(self).__name__ + ".first_proposals", expected, got, self.awi.current_step)  # type: ignore[attr-defined]
        return got

    def counter_all(self, offers, states):
        self._port.negotiators = set(self.negotiators)  # type: ignore[attr-defined]
        state = _rng_state()
        expected = {k: _as_tuple(v) for k, v in self._port.counter_all(dict(offers), states).items()}
        _set_rng_state(state)
        got = super().counter_all(offers, states)  # type: ignore[misc]
        _check(type(self).__name__ + ".counter_all", expected, {k: _as_tuple(v) for k, v in got.items()}, offers)
        return got


class _CheckedRandDist(_CheckedSyncRandomMixin, RandDistOneShotAgent):
    pass


class _CheckedEqualDist(_CheckedSyncRandomMixin, EqualDistOneShotAgent):
    pass


class _CheckedGreedy(GreedyOneShotAgent):
    def init(self):
        super().init()
        self._port = FastGreedy.from_agent(self, self.awi, self.awi._world.neg_n_steps)  # type: ignore[attr-defined]
        self._port.init()

    def before_step(self):
        super().before_step()
        self._port.before_step()

    def on_negotiation_success(self, contract, mechanism):
        super().on_negotiation_success(contract, mechanism)
        selling = contract.annotation["product"] == self.awi.my_output_product
        partner = contract.annotation["buyer"] if selling else contract.annotation["seller"]
        a = contract.agreement
        self._port.on_agreement(partner, (a["quantity"], a["time"], a["unit_price"]), selling)

    def propose(self, negotiator_id, state, source=None):
        rng = _rng_state()
        expected = self._port.propose(negotiator_id, state.step)
        _set_rng_state(rng)
        got = super().propose(negotiator_id, state, source)
        _check("Greedy.propose", expected, got, (negotiator_id, state.step))
        return got

    def respond(self, negotiator_id, state, source=None):
        expected = self._port.respond(negotiator_id, state.current_offer, state.step)
        got = super().respond(negotiator_id, state, source)
        _check("Greedy.respond", expected, got, (negotiator_id, state.step, state.current_offer))
        return got


_CHECKED = {RandDistOneShotAgent: _CheckedRandDist, EqualDistOneShotAgent: _CheckedEqualDist, GreedyOneShotAgent: _CheckedGreedy}


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("price_band", [0, 1, TWO])
@pytest.mark.parametrize("initiator", ["buyer", "seller"])
def test_partner_parity(context_type, seed, price_band, initiator):
    random.seed(seed)
    np.random.seed(seed)
    context = _context(context_type, price_band, initiator=initiator, n_steps=20 if not price_band else 10)
    config = context.make_config()
    placeholders = tuple(context.placeholder_types)
    for p in config["agent_params"]:
        t = p.get("controller_type", None)
        if t is None:
            continue
        if issubclass(t, placeholders):
            t = GreedyOneShotAgent
        p["controller_type"] = _CHECKED.get(t, t)
    params = context.world_params | config
    params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
    world = context.world_type(**params, one_offer_per_step=False)
    _Checks.n, _Checks.failures = 0, []
    world.run()
    assert _Checks.n > 100, _Checks.n
    assert not _Checks.failures, f"{len(_Checks.failures)} of {_Checks.n} decisions differ, e.g. {_Checks.failures[:3]}"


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


# ---------------------------------------------------------------------------------------------- environment and deployment


def test_env_passes_gymnasium_checks():
    from gymnasium.utils.env_checker import check_env

    from scml.oneshot.rl.fastsim import FastOneShotEnv

    check_env(FastOneShotEnv(), skip_render_check=True)


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
def test_env_episodes(context_type):
    from scml.oneshot.rl.fastsim import FastOneShotEnv

    env = FastOneShotEnv(context=make_single_price_context(context_type, n_steps=20))
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    episodes = steps = 0
    rewards = 0.0
    while episodes < 3:
        assert env.observation_space.contains(obs)
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        rewards += reward
        steps += 1
        assert not truncated
        if terminated:
            sim = env.sim
            assert sim is not None and sim.day == sim.market.n_steps
            # the rewards add up to the change of the agent's score
            assert rewards == pytest.approx(info["score"] - 1.0)
            episodes += 1
            rewards = 0.0
            obs, _ = env.reset()
    assert steps > 3


@pytest.mark.parametrize("year", [2021, 2022, 2023])
def test_env_rejects_multi_price_contexts(year):
    """Worlds before 2024 (wider price ranges or other rules) stay in the standard simulator; 2024-2026 run fast."""
    from scml.oneshot.rl.env import fast_simulator_unsupported
    from scml.oneshot.rl.fastsim import FastOneShotEnv

    with pytest.raises(ValueError):
        FastOneShotEnv(context=ANACOneShotContext(year=year))
    assert fast_simulator_unsupported(ANACOneShotContext(year=year)) is not None
    for supported in (2024, 2025, 2026, 2027):
        assert fast_simulator_unsupported(ANACOneShotContext(year=supported)) is None


def _band_codec(band: int):
    """The default codec of a deployed agent in worlds with the price band `band` (0: single price)."""
    return default_price_band_codec(band) if band else default_single_price_codec()


@pytest.mark.parametrize("single_price", [False, True])
def test_policy_trained_on_fast_env_deploys_with_default_managers(single_price):
    """The fast env's spaces are those of a deployed OneShotRLAgent's defaults; such an agent runs its model in a real world."""
    from scml.oneshot.rl.fastsim import FastOneShotEnv

    context = make_single_price_context(ANACOneShotContext, n_steps=20) if single_price else ANACOneShotContext(year=2027, n_steps=20)
    env = FastOneShotEnv() if not single_price else FastOneShotEnv(context=context)
    om, am = (f() for f in _band_codec(context_price_band(context)))
    assert env.observation_space == om.make_space()
    assert env.action_space == am.make_space()
    seen = []

    def model(obs):
        seen.append(obs)
        assert env.observation_space.contains(obs)
        return np.ones(env.action_space.shape, dtype=np.int64)

    config = context.world_type.replace_agents(context.make_config(), context.placeholder_types, (OneShotRLAgent,), ({"models": [model]},))
    world = context.world_type(**(context.world_params | config), one_offer_per_step=False)
    (agent,) = [a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)]  # type: ignore[attr-defined]
    world.run()
    assert not agent.has_no_valid_model()
    assert seen


# ---------------------------------------------------------------------------------------------- distributions


def _market_stats(scores: dict[str, float], levels: dict[str, int], n_agreements: int, n_negotiations: int, prices: list[float]):
    return (
        float(np.mean([s for a, s in scores.items() if levels[a] == 0])),
        float(np.mean([s for a, s in scores.items() if levels[a] == 1])),
        n_agreements / max(1, n_negotiations),
        # agreed price relative to the day's band minimum (always 0 with a single price)
        float(np.mean(prices)) if prices else 0.0,
    )


@pytest.mark.parametrize("price_band", [0, 1, TWO])
def test_distributions_match_real_worlds(price_band):
    """Partners-only markets: the same worlds run in real worlds and in the fast simulator give the same statistics.

    The schedule and the partner ports are exact, so only the order of random draws differs; per-world results
    differ, their means over worlds must agree within sampling noise.
    """
    real, fast = [], []
    for seed in range(8):
        random.seed(seed)
        np.random.seed(seed)
        context = _context(ANACOneShotContext, price_band, n_steps=20)
        config = context.make_config()
        placeholders = tuple(context.placeholder_types)
        for p in config["agent_params"]:
            if issubclass(p.get("controller_type", object), placeholders):
                p["controller_type"] = GreedyOneShotAgent
        params = context.world_params | config
        params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
        world = context.world_type(**params, one_offer_per_step=False)
        market = FastMarket.from_world(world)
        lows: dict[int, int] = {}
        make_issues = world._make_issues

        def _recording_make_issues(product, world=world, make_issues=make_issues, lows=lows):
            result = make_issues(product)
            if product == 1:
                lows[world.current_step] = int(result[0][0])
            return result

        world._make_issues = _recording_make_issues  # type: ignore[method-assign]
        world.run()
        levels = {a: int(lv) for a, lv in zip(market.agent_ids, market.levels, strict=True)}
        contracts = [c for c in world.saved_contracts if c["product_name"] == "p1"]
        n_negotiations = sum(int((market.levels == 0).sum() * (market.levels == 1).sum()) for _ in range(market.n_steps))
        scores = {a: s for a, s in world.scores().items() if a in levels}
        real_prices = [float(c["unit_price"]) - lows[int(c["signed_at"])] for c in contracts]
        real.append(_market_stats(scores, levels, len(contracts), n_negotiations, real_prices))
        sim = FastSim(market)
        fast_prices: list[float] = []
        agree = sim._agree

        def _recording_agree(k, outcome, sim=sim, agree=agree, fast_prices=fast_prices):
            fast_prices.append(float(outcome[2]) - sim.issues[1][2].min_value)
            agree(k, outcome)

        sim._agree = _recording_agree  # type: ignore[method-assign]
        sim.reset()
        assert sim.done
        stats = _market_stats(
            {a: sim.score(i) for i, a in enumerate(market.agent_ids)}, levels, sim.n_agreements, n_negotiations, fast_prices
        )
        fast.append(stats)
    real_a, fast_a = np.asarray(real), np.asarray(fast)
    diff = fast_a - real_a
    se = diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
    for j, name in enumerate(("level-0 score", "level-1 score", "agreement rate", "agreed price above the band minimum")):
        assert abs(diff[:, j].mean()) <= 3 * se[j] + 0.01, (
            f"{name}: real {real_a[:, j].mean():.4f} fast {fast_a[:, j].mean():.4f} (se {se[j]:.4f})"
        )


# ---------------------------------------------------------------------------------------------- several controlled agents


class _LoggingRLAgent(_RecordingRLAgent):
    """A recording agent that also logs its own (observation, action) pairs (models may be copied per agent)."""

    def init(self):
        super().init()
        self.log: list = []

    def act(self, state):
        action = super().act(state)
        self.log.append((np.array(state, copy=True), np.array(action, copy=True)))
        return action


def _record_many(n_agents: int, seed: int, monkeypatch, context=None):
    from scml.oneshot.agents import Placeholder

    random.seed(seed)
    np.random.seed(seed)
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    if context is None:
        context = make_single_price_context(ANACOneShotContext, n_steps=20, placeholder_types=(Placeholder,) * n_agents)
    from scml.oneshot.rl.single_price import is_two_price_context

    two = is_two_price_context(context)
    om, am = _two_price_codec() if two else _band_codec(context_price_band(context))
    params = {"models": [_random_model(seed, am().make_space().nvec, [])]}
    if two:
        params |= {"observation_encoders": [om()], "action_decoders": [am()]}
    config = context.world_type.replace_agents(context.make_config(), (Placeholder,), (_LoggingRLAgent,), (params,))
    params = context.world_params | config
    params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
    world = context.world_type(**params, one_offer_per_step=False)
    agents = [a._obj for a in world.agents.values() if isinstance(a._obj, _LoggingRLAgent)]  # type: ignore[attr-defined]
    assert len(agents) == n_agents
    world.run()
    monkeypatch.setattr(SAOMechanism, "__init__", original)
    assert all(not a.has_no_valid_model() for a in agents)
    return world, agents, mechanisms


@pytest.mark.parametrize("n_agents", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("year_rules", [False, True, 2026])
def test_replay_parity_several_controlled_agents(n_agents, seed, year_rules, monkeypatch):
    from scml.oneshot.agents import Placeholder

    # year_rules: the 2027 worlds themselves (price band) or the 2026 ones (two prices); otherwise a single-price variant
    year = 2027 if year_rules is True else year_rules
    context = ANACOneShotContext(year=year, n_steps=20, placeholder_types=(Placeholder,) * n_agents) if year_rules else None
    world, agents, mechanisms = _record_many(n_agents, seed, monkeypatch, context=context)
    _check_replay_parity(world, agents, mechanisms)


@pytest.mark.parametrize("size", [(4, 4), (5, 6)])
@pytest.mark.parametrize("seed", [0, 1])
def test_replay_parity_every_factory_controlled(size, seed, monkeypatch):
    """Self-play training worlds: RL agents in every factory, no built-in partner."""
    from scml.oneshot.rl.selfplay import SelfPlayTrainingContext

    context = SelfPlayTrainingContext(agents_per_level=size, n_steps=10)
    world, agents, mechanisms = _record_many(sum(size), seed, monkeypatch, context=context)
    assert len(agents) == len(world.non_system_agent_ids)
    _check_replay_parity(world, agents, mechanisms)


def _check_replay_parity(world, agents, mechanisms):
    scripts = _scripts(world, mechanisms)
    market = FastMarket.from_world(world, rl_ids=tuple(a.id for a in agents))
    sim = FastSim(market, partner_factory=lambda t, awi, n, p: _ScriptedPartner(awi, n, scripts[awi.agent.id]))
    from scml.oneshot.rl.single_price import is_two_price_world

    codec = _two_price_codec() if not world.price_band and is_two_price_world(world) else _band_codec(world.price_band)
    codecs = [tuple(f() for f in codec) for _ in agents]
    calls = [0] * len(agents)
    sim.reset()
    n_shared = 0
    while sim.needs_action:
        for i in sorted(sim.pending):
            j = market.rl_indices.index(i)
            agent, (om, am), c = agents[j], codecs[j], calls[j]
            awi = sim.awis[i]
            obs = om.encode(awi)
            assert c < len(agent.log), f"{agent.id}: the fast simulator asks for more moves than the world"
            expected_obs, action = agent.log[c]
            record = agent.calls[c]
            assert (awi.current_step, [sim.round]) == (record["day"], record["steps"]), f"{agent.id} call {c}"
            assert np.array_equal(obs, expected_obs), f"{agent.id} call {c}:\n{obs=}\n{expected_obs=}"
            members = _awi_members(awi)
            diff = {k: (members[k], v) for k, v in record["awi"].items() if not _same(members[k], v)}
            assert not diff, f"{agent.id} call {c}: AWI members differ (fast, world): {diff}"
            n_shared += len(set(awi.current_offers) & {a.id for a in agents})
            _decode_seed(c)
            responses = am.decode(awi, action)
            assert {k: (v.response, v.outcome) for k, v in responses.items()} == record["responses"], f"{agent.id} call {c}"
            sim.act(i, responses)
            calls[j] += 1
    assert sim.done
    assert calls == [len(a.log) for a in agents]
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), aid
    assert np.allclose(sim.trading_prices, world.trading_prices)
    if any(a.awi.level != agents[0].awi.level for a in agents):
        # controlled agents on both levels negotiate with each other
        assert n_shared > 0


def test_ma_env_api_and_episodes():
    from scml.oneshot.agents import Placeholder
    from scml.oneshot.rl.fastsim import FastOneShotMAEnv

    env = FastOneShotMAEnv(context=make_single_price_context(ANACOneShotContext, n_steps=20, placeholder_types=(Placeholder,) * 3))
    assert env.possible_agents == ["agent_0", "agent_1", "agent_2"]
    obs, infos = env.reset(seed=0)
    assert set(obs) == set(infos) == set(env.possible_agents)
    totals = dict.fromkeys(env.possible_agents, 0.0)
    episodes = steps = 0
    while episodes < 2:
        active = env.active_agents
        assert active and all(infos[k]["active"] == (k in active) for k in env.possible_agents)
        for k in env.possible_agents:
            assert env.observation_space(k).contains(obs[k])
        with pytest.raises(ValueError):
            env.step({})
        actions = {k: env.action_space(k).sample() for k in env.possible_agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        steps += 1
        for k in env.possible_agents:
            totals[k] += rewards[k]
        assert not any(truncs.values())
        if all(terms.values()):
            assert env.agents == []
            for k in env.possible_agents:
                assert totals[k] == pytest.approx(infos[k]["score"] - 1.0)
            episodes += 1
            totals = dict.fromkeys(env.possible_agents, 0.0)
            obs, infos = env.reset()
    assert steps > 2


def test_ma_env_matches_one_shot_ma_env_agent_mapping():
    """agent_k controls the k-th placeholder (placeholder order, honouring placeholder_levels), as in OneShotMAEnv."""
    from scml.oneshot.agents import Placeholder

    class P0(Placeholder):
        pass

    class P1(Placeholder):
        pass

    context = make_single_price_context(ANACOneShotContext, n_steps=20, placeholder_types=(P1, P0), placeholder_levels=(1, 0))
    for seed in range(3):
        random.seed(seed)
        np.random.seed(seed)
        market = FastMarket.from_context(context)
        assert [int(market.levels[i]) for i in market.rl_indices] == [1, 0]


# ---------------------------------------------------------------------------------------------- negotiation initiator


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("price_band", [0, 1, TWO])
def test_replay_parity_seller_initiator(context_type, seed, price_band, monkeypatch):
    """Sellers make the first offers (``negotiation_initiator="seller"``): the fast simulator replays the world exactly."""
    world, agent, log, mechanisms = _record(context_type, seed, 10, monkeypatch, price_band=price_band, initiator="seller")
    assert world.negotiation_initiator == "seller"
    sim, market = _replay(world, agent, log, mechanisms, price_band=price_band)
    assert market.negotiation_initiator == "seller"
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), f"{aid}: {sim.profits[i]=} {world._profits[aid]=}"
    assert np.allclose(sim.trading_prices, world.trading_prices)
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])


@pytest.mark.parametrize("seed", [0, 1])
def test_replay_parity_seller_initiator_several_controlled_agents(seed, monkeypatch):
    from scml.oneshot.agents import Placeholder

    context = make_single_price_context(
        ANACOneShotContext, n_steps=10, placeholder_types=(Placeholder,) * 3, world_params={"negotiation_initiator": "seller"}
    )
    world, agents, mechanisms = _record_many(3, seed, monkeypatch, context=context)
    assert world.negotiation_initiator == "seller"
    _check_replay_parity(world, agents, mechanisms)


def test_random_initiator_is_rejected():
    """The fast simulator does not simulate ``negotiation_initiator="random"``: it refuses it and "auto" falls back."""
    from scml.oneshot.rl.env import fast_simulator_unsupported, use_fast_simulator
    from scml.oneshot.rl.fastsim import FastOneShotEnv

    for initiator, supported in (("buyer", True), ("seller", True), ("random", False)):
        context = _context(ANACOneShotContext, initiator=initiator, n_steps=5)
        reason = fast_simulator_unsupported(context)
        assert (reason is None) == supported, reason
        assert use_fast_simulator(context, "auto") == supported
        if supported:
            assert FastMarket.from_context(context).negotiation_initiator == initiator
            continue
        assert "negotiation_initiator" in reason
        with pytest.raises(ValueError, match="negotiation_initiator"):
            use_fast_simulator(context, True)
        with pytest.raises(ValueError, match="negotiation_initiator"):
            FastMarket.from_context(context)
        with pytest.raises(ValueError, match="negotiation_initiator"):
            FastOneShotEnv(context=context).reset(seed=0)
        world = context.world_type(**(context.world_params | context.make_config()))
        with pytest.raises(ValueError, match="negotiation_initiator"):
            FastMarket.from_world(world)


# ---------------------------------------------------------------------------------------------- training markets


_MARKET_FIELDS = [
    "levels",
    "n_lines",
    "costs",
    "initial_balances",
    "ex_qin",
    "ex_pin",
    "ex_qout",
    "ex_pout",
    "exogenous_summary",
    "catalog_prices",
    "n_steps",
    "neg_n_steps",
    "quantity_range",
    "trading_price_discount",
    "catalog_quantities",
    "penalties_scale",
    "bankruptcy_limit",
    "penalize_bankrupt_for_future_contracts",
    "publish_trading_prices",
    "publish_exogenous_summary",
    "allow_zero_quantity",
    "price_band",
    "negotiation_initiator",
    "rl_indices",
    "disposal_costs",
    "storage_costs",
    "shortfall_penalties",
]


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("price_band", [0, 1])
@pytest.mark.parametrize("quantity_multiplier", [1.0, 0.5])
@pytest.mark.parametrize("initiator", ["buyer", "seller"])
def test_from_context_matches_the_world(context_type, price_band, quantity_multiplier, initiator):
    """A training market (`from_context`) is the world the context builds from the same seed: data, penalties, partners."""
    from scml.oneshot.rl.fastsim.partners import make_fast_partner

    context = _context(context_type, price_band, quantity_multiplier, initiator, n_steps=8)
    random.seed(3)
    np.random.seed(3)
    market = FastMarket.from_context(context)
    random.seed(3)
    np.random.seed(3)
    world = context.world_type(**(context.world_params | context.make_config()), one_offer_per_step=False)
    placeholders = tuple(context.placeholder_types)
    expected = FastMarket.from_world(world, rl_ids=tuple(a for a, x in world.agents.items() if isinstance(x._obj, placeholders)))  # type: ignore[attr-defined]
    for name in _MARKET_FIELDS:
        a, b = getattr(market, name), getattr(expected, name)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            assert np.asarray(a).shape == np.asarray(b).shape and np.allclose(np.asarray(a, float), np.asarray(b, float)), name
        else:
            assert a == b, (name, a, b)
    assert market.profiles == expected.profiles
    assert market.controller_types == expected.controller_types
    sim = FastSim(market)
    for i, aid in enumerate(expected.agent_ids):
        t = market.controller_types[i]
        if t is None:
            continue
        agent = world.agents[aid]._obj  # type: ignore[attr-defined]
        port = make_fast_partner(t, sim.awis[i], market.neg_n_steps, market.controller_params[i])
        if t is GreedyOneShotAgent:
            assert port._acc_price_slack == agent._acc_price_slack
            continue
        port.init()
        for k in ("equal_distribution", "overordering_max", "overordering_min", "overordering_exp", "mismatch_exp"):
            assert getattr(port, k) == getattr(agent, k), k
        # the real agent scales it by its number of lines in init()
        assert port.mismatch_max == (agent.mismatch_max * market.n_lines[i] if 0 < agent.mismatch_max < 1 else agent.mismatch_max)
    sim.day = 0
    sim.trading_prices = market.catalog_prices.astype(float)
    assert [(int(i.min_value), int(i.max_value)) for i in sim._make_issues(1)] == [(int(a), int(b)) for a, b in world._make_issues(1)][::-1]


# ---------------------------------------------------------------------------------------------- bankruptcies


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("penalize", [True, False])
@pytest.mark.parametrize("price_band", [0, 1, TWO])
def test_replay_parity_with_bankruptcies(context_type, penalize, price_band, monkeypatch):
    """Worlds with low balances: most agents go bankrupt and the replay stays exact.

    The only possible difference is the profit of an agent that cannot pay for all its inputs on a day when several
    of them have the same price (see `day_utility`): the first such difference must be reproducible by reordering
    that day's inputs (later ones follow from it through balances).
    """
    import scml.oneshot.rl.fastsim.engine as engine

    make = _context

    def low_balances(*args, **kwargs):
        context = make(*args, **kwargs)
        make_config = context.make_config

        def config(*a, **k):
            c = make_config(*a, **k)
            b = c["initial_balance"]
            c["initial_balance"] = [max(1, int(x * 0.02)) for x in b] if isinstance(b, (list, tuple)) else max(1, int(b * 0.02))
            c["penalize_bankrupt_for_future_contracts"] = penalize
            return c

        context.make_config = config  # type: ignore[method-assign]
        return context

    monkeypatch.setattr(f"{__name__}._context", low_balances)
    world, agent, log, mechanisms = _record(context_type, 1, 10, monkeypatch, price_band=price_band)
    monkeypatch.setattr(f"{__name__}._context", make)
    assert sum(bool(v) for v in world.is_bankrupt.values()) > 2
    calls: list = []
    original = engine.day_utility

    def recording(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(engine, "day_utility", recording)
    sim, market = _replay(world, agent, log, mechanisms, price_band=price_band)
    assert np.allclose(sim.trading_prices, world.trading_prices)
    k = 0
    for d in range(market.n_steps):
        for i, aid in enumerate(market.agent_ids):
            if d >= len(sim.profits[i]):
                continue
            args = calls[k]
            k += 1
            real = world._profits[aid][d] if d < len(world._profits[aid]) else None
            if real is not None and np.isclose(real, sim.profits[i][d]):
                continue
            assert real is not None and any(np.isclose(original(list(p), *args[1:])[0], real) for p in itertools.permutations(args[0])), (
                f"{aid} day {d}: {sim.profits[i][d]=} {real=} inputs {args[0]}"
            )
            return


@pytest.mark.parametrize("context", ["anac", "supplier", "consumer", "bilateral", "marl"])
def test_2026_training_envs_use_the_fast_simulator(context):
    """2026 contexts (two prices per day) train in the fast simulator, single- and multi-agent, bilateral included."""
    from scml.oneshot.agents import Placeholder
    from scml.oneshot.context import BilateralContext
    from scml.oneshot.rl import make_rl_env
    from scml.oneshot.rl.env import fast_simulator_unsupported
    from scml.oneshot.rl.fastsim import FastOneShotEnv
    from scml.oneshot.rl.marl import make_marl_env

    if context == "marl":
        ctx = ANACOneShotContext(year=2026, n_steps=5, placeholder_types=(Placeholder,) * 4, placeholder_levels=(0, 0, 1, 1))
    else:
        types = {"anac": ANACOneShotContext, "supplier": SupplierContext, "consumer": ConsumerContext}
        ctx = BilateralContext(side="supplier", year=2026, n_steps=5) if context == "bilateral" else types[context](year=2026, n_steps=5)
    assert fast_simulator_unsupported(ctx) is None
    om, am = (f() for f in _two_price_codec())
    if context == "marl":
        env = make_marl_env(context=ctx, fast=True, observation_encoder=om, action_decoder=am, check_context=False)
        obs, infos = env.reset(seed=0)
        assert len(env.possible_agents) == 4 and set(obs) <= set(env.possible_agents)
        return
    if context == "bilateral":
        from scml.oneshot.rl.marl import deployment_context
        from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder

        om, am = make_observation_encoder(deployment_context(ctx)), make_action_decoder(deployment_context(ctx))
    env = make_rl_env(ctx, fast=True, observation_encoder=om, action_decoder=am)
    assert isinstance(env.unwrapped, FastOneShotEnv)
    obs, _ = env.reset(seed=0)
    done, n = False, 0
    while not done:
        obs, _, terminated, truncated, info = env.step(env.action_space.sample())
        done, n = terminated or truncated, n + 1
    assert n > 0 and info["score"] is not None


def _onesided_codec(price_band):
    """The one-sided codec: one encoder-decoder pair (they share a memory), for one agent."""
    from scml.oneshot.rl.marl import deployment_context
    from scml.oneshot.rl.onesided import make_onesided_codec

    ctx = deployment_context(_context(SupplierContext, price_band, n_steps=10))
    pair = make_onesided_codec(ctx, market=True, others=True, financial=True)
    return lambda: pair[0], lambda: pair[1]


@pytest.mark.parametrize("price_band", [0, 1, TWO])
@pytest.mark.parametrize("seed", [0, 1])
def test_replay_parity_with_another_codec(price_band, seed, monkeypatch):
    """Whatever its codec, a deployed agent is asked when the fast simulator asks (one decision per round): with the
    one-sided codec too, in single-price, price-band and 2026 worlds."""
    codec = _onesided_codec(price_band)
    world, agent, log, mechanisms = _record(SupplierContext, seed, 15, monkeypatch, price_band=price_band, codec=codec)
    sim, market = _replay(world, agent, log, mechanisms, price_band=price_band, codec=_onesided_codec(price_band))
    for i, aid in enumerate(market.agent_ids):
        assert np.allclose(sim.profits[i], world._profits[aid]), aid
    assert sim.score(market.agent_ids.index(agent.id)) == pytest.approx(world.scores()[agent.id])
