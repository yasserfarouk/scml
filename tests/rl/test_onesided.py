"""The one-sided codec (`scml.oneshot.rl.onesided`): spaces, values, memory, and identical observations and responses in
real worlds and in the fast simulator (record and replay)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from negmas import ResponseType, SAOMechanism

from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.env import make_rl_env
from scml.oneshot.rl.fastsim.engine import FastSim
from scml.oneshot.rl.fastsim.market import FastMarket
from scml.oneshot.rl.observation import notify_negotiation_end
from scml.oneshot.rl.onesided import GENERAL_FEATURES, OTHERS_FEATURES, OneSidedActionDecoder, make_onesided_codec
from scml.oneshot.rl.single_price import make_price_band_context, make_single_price_context

from .test_fastsim import _awi_members, _decode_seed, _RecordingRLAgent, _same, _ScriptedPartner, _scripts

ROLES = [SupplierContext, ConsumerContext]
INF = float("inf")


def _ctx(context_type, band: int = 1, n_steps: int = 12, **kwargs):
    if band:
        return make_price_band_context(context_type, price_band=band, year=2027, n_steps=n_steps, **kwargs)
    return make_single_price_context(context_type, year=2027, n_steps=n_steps, **kwargs)


@pytest.mark.parametrize("band", [0, 1])
@pytest.mark.parametrize("context_type", ROLES)
@pytest.mark.parametrize("fast", [True, False])
def test_observations_are_in_the_space_and_actions_decode(context_type, band, fast):
    ctx = _ctx(context_type, band)
    enc, dec = make_onesided_codec(ctx, extra_checks=True)
    env = make_rl_env(context=ctx, fast=fast, observation_encoder=enc, action_decoder=dec)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.shape == (len(GENERAL_FEATURES) + enc.n_partners * len(enc.partner_features),)
    assert env.action_space.nvec.tolist() == [3, dec.max_quantity, dec.n_prices] * dec.n_partners
    assert dec.n_prices == (3 if band else 1)
    done, n = False, 0
    while not done:
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done, n = terminated or truncated, n + 1
    assert n > 0


def test_slots_cover_only_the_active_side():
    for context_type in ROLES:
        ctx = _ctx(context_type)
        p = ctx.extract_context_params(False)
        enc, dec = make_onesided_codec(ctx)
        assert enc.n_partners == dec.n_partners == max(p.nsuppliers, p.nconsumers)


def test_middle_level_agents_are_rejected():
    world, _ = make_single_price_context(ANACOneShotContext, year=2027, n_steps=3, n_processes=3).generate(types=(GreedyOneShotAgent,))
    middle = [world.agents[aid] for aid in world.agent_profiles if 0 < world.agent_profiles[aid].level < world.n_processes - 1]
    if not middle:
        pytest.skip("no middle-level agent generated")
    enc, _ = make_onesided_codec(_ctx(SupplierContext))
    with pytest.raises(ValueError, match="one-sided"):
        enc.encode(middle[0].awi)


def test_continuous_actions_round_trip():
    ctx = _ctx(SupplierContext)
    enc, dec = make_onesided_codec(ctx, continuous_actions=True)
    assert isinstance(dec, OneSidedActionDecoder) and dec.make_space().shape == (3 * dec.n_partners,)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    env.reset(seed=0)
    awi = env.unwrapped.sim.rl_awi
    responses = dec.decode(awi, env.action_space.sample())
    again = dec.decode(awi, dec.encode(awi, responses))
    assert {k: v.response for k, v in again.items()} == {k: v.response for k, v in responses.items()}


def test_memory_learns_partner_statistics_across_days():
    ctx = _ctx(SupplierContext, n_steps=20)
    enc, dec = make_onesided_codec(ctx)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    obs, _ = env.reset(seed=3)
    accept_all = np.asarray([1, 0, 0] * dec.n_partners)  # accept every offer
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(accept_all)
        done = terminated or truncated
    assert enc.memory.stats, "no partner statistics after 20 days"
    for partner, w in enc.memory.weights.items():
        rate = enc.memory.stats[partner][1] / w[1]
        assert rate > 0.5, f"accepting every offer gave an agreement rate of {rate} with {partner}"


def _record(context_type, seed: int, n_steps: int, monkeypatch, **codec):
    random.seed(seed)
    np.random.seed(seed)
    mechanisms: list[SAOMechanism] = []
    original = SAOMechanism.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        mechanisms.append(self)

    monkeypatch.setattr(SAOMechanism, "__init__", init)
    context = _ctx(context_type, n_steps=n_steps)
    enc, dec = make_onesided_codec(context, **codec)
    nvec = dec.make_space().nvec
    rng = np.random.default_rng(seed)
    log: list = []

    def model(obs):
        action = np.minimum(rng.integers(0, nvec), rng.integers(0, nvec))
        action[0::3] = rng.choice(3, size=len(action) // 3, p=[0.1, 0.3, 0.6])
        log.append((np.array(obs, copy=True), action))
        return action

    params = {"models": [model], "observation_encoders": [enc], "action_decoders": [dec]}
    config = context.world_type.replace_agents(context.make_config(), context.placeholder_types, (_RecordingRLAgent,), (params,))
    world_params = context.world_params | config
    world_params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
    world = context.world_type(**world_params, one_offer_per_step=False)
    (agent,) = [a._obj for a in world.agents.values() if isinstance(a._obj, _RecordingRLAgent)]  # type: ignore[attr-defined]
    world.run()
    monkeypatch.setattr(SAOMechanism, "__init__", original)
    assert not agent.has_no_valid_model()
    return world, agent, log, mechanisms, context


ALL_OPTIONS = {"market": True, "others": True, "financial": True}


@pytest.mark.parametrize("options", [{}, ALL_OPTIONS], ids=["original", "all-options"])
@pytest.mark.parametrize("context_type", ROLES)
@pytest.mark.parametrize("seed", [0, 1])
def test_fast_and_real_world_observations_and_responses_are_identical(context_type, seed, options, monkeypatch):
    """Replays a real world in the fast simulator: every one-sided observation (including the memory over past days,
    the other negotiations, the market and the partners' financial reports) and every decoded response is identical."""
    world, agent, log, mechanisms, context = _record(context_type, seed, 15, monkeypatch, **options)
    scripts = _scripts(world, mechanisms)
    market = FastMarket.from_world(world, rl_id=agent.id)
    sim = FastSim(market, partner_factory=lambda t, awi, n, p: _ScriptedPartner(awi, n, scripts[awi.agent.id]))
    om, am = make_onesided_codec(context, **options)
    sim.end_listener = lambda i, partner, agreement: notify_negotiation_end(om, sim.awis[i], partner, agreement)
    sim.reset()
    call, agreements = 0, 0
    while sim.needs_action:
        awi = sim.rl_awi
        obs = om.encode(awi)
        expected_obs, action = log[call]
        record = agent.calls[call]
        assert np.array_equal(obs, expected_obs), f"call {call} (day {awi.current_step}):\n{np.flatnonzero(obs != expected_obs)=}"
        members = _awi_members(awi)
        diff = {k: (members[k], v) for k, v in record["awi"].items() if not _same(members[k], v)}
        assert not diff, f"call {call}: AWI members differ (fast, world): {diff}"
        _decode_seed(call)
        responses = am.decode(awi, action)
        assert {k: (v.response, v.outcome) for k, v in responses.items()} == record["responses"], f"call {call}"
        agreements += sum(v.response == ResponseType.ACCEPT_OFFER for v in responses.values())
        sim.act(responses)
        call += 1
    assert call == len(log) and call > 0
    assert om.memory.stats, "the memory never closed a day"


@pytest.mark.parametrize("context_type", ROLES)
def test_the_encoder_hears_every_agreement_in_real_and_fast_envs(context_type):
    """The training environments tell the encoder how each negotiation ended (as a deployed agent's callbacks do)."""
    for fast in (False, True):
        ctx = _ctx(context_type, n_steps=8)
        enc, dec = make_onesided_codec(ctx)
        heard: list = []
        original = type(enc).on_negotiation_end

        def hook(self, awi, partner, agreement, heard=heard, original=original):
            heard.append((awi.current_step, partner, agreement))
            return original(self, awi, partner, agreement)

        type(enc).on_negotiation_end = hook
        try:
            env = make_rl_env(context=ctx, fast=fast, observation_encoder=enc, action_decoder=dec)
            env.reset(seed=4)
            accept_all, done = np.asarray([1, 0, 0] * dec.n_partners), False
            while not done:
                _, _, terminated, truncated, _ = env.step(accept_all)
                done = terminated or truncated
        finally:
            type(enc).on_negotiation_end = original
        agreements = [h for h in heard if h[2] is not None]
        assert agreements, f"{fast=}: no agreement heard"
        assert all(len(a[2]) == 3 and a[2][0] > 0 for a in agreements)
        assert len({(d, p) for d, p, _ in heard}) == len(heard), f"{fast=}: a negotiation was reported twice"
        assert enc.memory.stats, f"{fast=}: the memory never closed a day"


def test_partner_set_policy_trains_exports_and_matches_ppo(tmp_path):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO

    from scml.oneshot.rl.networks import PartnerSetPolicy, SetPolicy, export_set_policy, set_policy_kwargs
    from scml.oneshot.rl.pretrained import load_policy

    ctx = _ctx(SupplierContext, n_steps=5)
    enc, dec = make_onesided_codec(ctx)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    kwargs = set_policy_kwargs(len(GENERAL_FEATURES), enc.n_partners, 16)
    model = PPO(PartnerSetPolicy, env, seed=0, n_steps=64, batch_size=32, policy_kwargs=kwargs)
    model.learn(128)
    export_set_policy(model, tmp_path / "set.npz", meta={"role": "seller"})
    policy = load_policy(tmp_path / "set.npz")
    assert isinstance(policy, SetPolicy) and policy.meta == {"role": "seller"}
    obs, _ = env.reset(seed=1)
    for _ in range(50):
        action = model.predict(obs, deterministic=True)[0]
        assert np.array_equal(policy(obs), action)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()


def _invalid_offers(env, fast: bool) -> int:
    if fast:
        return sum(len(_) for _ in env.unwrapped._sim.invalid_offers)
    return sum(len(_) for _ in env.unwrapped._world.invalid_offers.values())


@pytest.mark.parametrize("context_type", ROLES)
@pytest.mark.parametrize("fast", [False, True], ids=["standard", "fast"])
def test_onesided_actions_never_make_invalid_offers(context_type, fast):
    """The lowest quantity index (with a non-zero price index) and random actions give only valid offers: the decoder
    never offers a quantity below the negotiation's minimum."""
    ctx = _ctx(context_type, n_steps=5)
    enc, dec = make_onesided_codec(ctx)
    env = make_rl_env(context=ctx, fast=fast, observation_encoder=enc, action_decoder=dec)
    lowest = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    lowest[0::3] = 2  # counter-offer
    lowest[2::3] = 1  # quantity index 0 and a non-zero price index
    for seed, sample in ((1, False), (2, True)):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample() if sample else lowest)
            done = terminated or truncated
        assert _invalid_offers(env, fast) == 0


def test_options_off_give_the_original_observation_and_on_add_their_features():
    from scml.oneshot.rl.onesided import FINANCIAL_FEATURES, MARKET_FEATURES, OTHERS_FEATURES, PARTNER_FEATURES

    ctx = _ctx(SupplierContext)
    base, _ = make_onesided_codec(ctx)
    off, _ = make_onesided_codec(ctx, market=False, others=False, financial=False)
    assert base.n_features == off.n_features == len(GENERAL_FEATURES) + base.n_partners * len(PARTNER_FEATURES)
    assert base.partner_features == PARTNER_FEATURES and base.general_features == GENERAL_FEATURES
    on, _ = make_onesided_codec(ctx, **ALL_OPTIONS)
    assert on.general_features == GENERAL_FEATURES + MARKET_FEATURES
    assert on.partner_features == PARTNER_FEATURES + OTHERS_FEATURES + FINANCIAL_FEATURES
    assert on.n_features == len(on.general_features) + on.n_partners * len(on.partner_features)
    # the same world gives the same original features with and without the options
    for fast in (True, False):
        values = {}
        for name, options in (("off", {}), ("on", ALL_OPTIONS)):
            enc, dec = make_onesided_codec(ctx, continuous_actions=True, **options)
            env = make_rl_env(context=ctx, fast=fast, observation_encoder=enc, action_decoder=dec)
            obs, _ = env.reset(seed=4)
            rows = [obs]
            for _ in range(30):
                obs, _, te, tr, _ = env.step(np.full(9, 0.8, dtype=np.float32))
                rows.append(obs)
                if te or tr:
                    break
            values[name] = (np.asarray(rows), enc)
        (a, ea), (b, eb) = values["off"], values["on"]
        g, k = len(GENERAL_FEATURES), len(PARTNER_FEATURES)
        assert np.array_equal(a[:, :g], b[:, :g])
        for slot in range(ea.n_partners):
            start = eb.n_general + slot * len(eb.partner_features)
            assert np.array_equal(a[:, g + slot * k : g + (slot + 1) * k], b[:, start : start + k])


def test_fast_simulator_publishes_financial_reports_on_the_world_schedule():
    ctx = _ctx(ConsumerContext, n_steps=12)
    enc, dec = make_onesided_codec(ctx, continuous_actions=True, financial=True)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, te, tr, _ = env.step(np.full(9, 0.8, dtype=np.float32))
        done = te or tr
    sim = env._sim if hasattr(env, "_sim") else env.sim
    period = sim.market.financial_report_period
    assert period == 5
    for i, reports in enumerate(sim.reports):
        assert sorted(reports) == [d for d in range(12) if d % period == 0], i
        assert all(r.agent_id == sim.market.agent_ids[i] for r in reports.values())


@pytest.mark.parametrize("context_type", ROLES)
def test_hold_prior_middle_action_counters_at_the_best_price_and_round_trips(context_type):
    from negmas import ResponseType as R

    from scml.oneshot.common import UNIT_PRICE

    ctx = _ctx(context_type)
    enc, dec = make_onesided_codec(ctx, continuous_actions=True, hold_prior=True)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    env.reset(seed=0)
    awi = env.unwrapped.sim.rl_awi
    selling = context_type is SupplierContext
    responses = dec.decode(awi, np.full(env.action_space.shape, 0.5, dtype=np.float32))
    assert responses
    for partner, r in responses.items():
        issues = awi.current_nmis[partner].outcome_space.issues
        best = issues[UNIT_PRICE].max_value if selling else issues[UNIT_PRICE].min_value
        assert r.response == R.REJECT_OFFER and r.outcome[UNIT_PRICE] == best
    rng = np.random.default_rng(0)
    for _ in range(20):
        responses = dec.decode(awi, rng.random(env.action_space.shape).astype(np.float32))
        again = dec.decode(awi, dec.encode(awi, responses))
        assert {k: (v.response, v.outcome if v.response == R.REJECT_OFFER else None) for k, v in again.items()} == {
            k: (v.response, v.outcome if v.response == R.REJECT_OFFER else None) for k, v in responses.items()
        }
    with pytest.raises(ValueError, match="continuous"):
        make_onesided_codec(ctx, hold_prior=True)


@pytest.mark.parametrize("fast", [True, False])
def test_hold_prior_random_actions_make_valid_offers(fast):
    ctx = _ctx(SupplierContext, n_steps=5)
    enc, dec = make_onesided_codec(ctx, continuous_actions=True, hold_prior=True)
    env = make_rl_env(context=ctx, fast=fast, observation_encoder=enc, action_decoder=dec)
    env.reset(seed=1)
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
    assert _invalid_offers(env, fast) == 0


def test_hold_prior_is_recorded_in_the_policy_meta():
    from scml.oneshot.rl.pretrained import onesided_policy_meta, policy_codec

    ctx = _ctx(SupplierContext)
    enc, dec = make_onesided_codec(ctx, continuous_actions=True, hold_prior=True, **ALL_OPTIONS)
    meta = onesided_policy_meta(enc, dec, "seller")
    assert meta["action_decoder"]["hold_prior"] is True
    enc2, dec2 = policy_codec(meta)
    assert dec2.hold_prior and dec2.continuous and enc2.n_features == enc.n_features and dec2.memory is enc2.memory


@pytest.mark.parametrize("context_type", ROLES)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.filterwarnings("ignore::scml.oneshot.rl.common.GroupingWarning")
def test_others_features_follow_their_definition(context_type, grouped):
    """`OTHERS_FEATURES` of every slot, computed from the AWI by their definition (with several partners per slot too)."""
    ctx = context_type(year=2026, n_steps=8)
    codec_ctx = ANACOneShotContext(year=2026, n_steps=8, n_agents_per_process=(3, 3)) if grouped else ctx
    enc, dec = make_onesided_codec(codec_ctx, continuous_actions=True, hold_prior=True, others=True)
    env = make_rl_env(context=ctx, fast=True, observation_encoder=enc, action_decoder=dec)
    enc = env.unwrapped._obs_encoder
    obs, _ = env.reset(seed=3)
    env.action_space.seed(3)
    selling = context_type is SupplierContext
    done, checked, largest = False, 0, 0
    while not done:
        awi = env.unwrapped.sim.rl_awi
        partners = awi.my_consumers if selling else awi.my_suppliers
        states, agreed, mine = awi.current_states, awi.sales if selling else awi.supplies, enc.memory.mine
        price = (awi.current_output_issues if selling else awi.current_input_issues)[2]
        lo, hi = price.min_value, price.max_value
        squash = lambda q, n=awi.n_lines: np.tanh(1.5 * q / n)  # noqa: E731
        for slot, group in enumerate(enc.groups(awi)):
            rest = [p for p in partners if p not in group]
            expected = [0.0] * len(OTHERS_FEATURES)
            if group and rest:
                offers = [states[p].current_offer for p in rest if p in states and states[p].current_offer is not None]
                offers = [(q, (u - lo) / (hi - lo) if hi > lo else 0.5) for q, _, u in offers]
                total = sum(q for q, _ in offers)
                prices = [x for _, x in offers]
                expected = [
                    sum(p in states for p in rest) / len(rest),
                    squash(sum(agreed.get(p, 0) for p in rest)),
                    squash(total),
                    sum(q * x for q, x in offers) / total if total else 0.0,
                    (max(prices) if selling else 1 - min(prices)) if prices else 0.0,
                    squash(sum(mine[p][0] for p in rest if p in mine and p in states)),
                ]
                checked, largest = checked + bool(offers), max(largest, len(group))
            end = enc.n_general + (slot + 1) * len(enc.partner_features)
            assert obs[end - len(OTHERS_FEATURES) : end] == pytest.approx(expected, abs=1e-6)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
    assert checked and (largest > 1) == grouped
