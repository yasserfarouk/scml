"""Tests of the situation-aware observation encoders (scml.oneshot.rl.situation)."""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from scml.oneshot.agents import Placeholder
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.fastsim import FastOneShotEnv
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.price_free import PriceFreeObservationEncoder
from scml.oneshot.rl.single_price import context_price_band, make_single_price_context, price_band_n_prices
from scml.oneshot.rl.situation import (
    N_CONTEXT_IDS,
    AnyOneShotWorldContext,
    MixtureEnv,
    PriceFreeSituationObservationEncoder,
    SituationFeatures,
    SituationObservationEncoder,
    SituationWrapper,
    coarse_context_id,
    make_situation_codec,
    situation_training_context,
)

from . import test_fastsim as fs


def _rollout(env, n_episodes=2, seed=0):
    rng = np.random.default_rng(seed)
    n = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        assert env.observation_space.contains(obs), obs
        done = False
        while not done:
            nvec = env.action_space.nvec
            obs, _, done, _, _ = env.step(np.minimum(rng.integers(0, nvec), rng.integers(0, nvec)))
            assert env.observation_space.contains(obs), obs
            n += 1
    return n


@pytest.mark.parametrize("year,price_band", [(2027, None), (2027, 0), (2024, None)])
@pytest.mark.parametrize("context_id", [False, True])
def test_spaces_do_not_depend_on_the_world(year, price_band, context_id):
    obs_spaces = set()
    for _ in range(2):
        o, a = make_situation_codec(year, include_context_id=context_id, price_band=price_band)
        obs_spaces.add((o.make_space().shape, a.make_space().shape))
    assert len(obs_spaces) == 1
    o, a = make_situation_codec(year, include_context_id=context_id, price_band=price_band)
    # the year's own rules: price-aware in 2024 and with the 2027 band, price-free only for the single-price variant
    single = price_band == 0 or (year == 2027 and context_price_band(situation_training_context(year)) == 0)
    assert isinstance(o, PriceFreeSituationObservationEncoder if single else SituationObservationEncoder)
    assert single == isinstance(o, PriceFreeObservationEncoder)
    if year == 2027 and not single:
        assert o.n_prices == a.n_prices == price_band_n_prices(context_price_band(situation_training_context(year)))
    assert len(o.feature_names()) == o.make_space().shape[0]
    assert ("context_0" in o.feature_names()) == context_id
    assert ("output_price_min" in o.feature_names()) == (not single)


@pytest.mark.parametrize("context_type", [ANACOneShotContext, SupplierContext, ConsumerContext])
def test_fast_env_episodes(context_type):
    o, a = make_situation_codec(2027, price_band=0)
    env = FastOneShotEnv(action_decoder=a, observation_encoder=o, context=make_single_price_context(context_type, n_steps=15))
    assert _rollout(env) > 0


def test_real_env_episodes_2024():
    o, a = make_situation_codec(2024, deployment=False)
    env = OneShotEnv(action_decoder=a, observation_encoder=o, context=situation_training_context(2024, n_steps=(20, 25)))
    assert _rollout(env, n_episodes=1) > 0


def test_mixture_env_samples_all_envs():
    def make(c):
        o, a = make_situation_codec(2027, price_band=0)
        return FastOneShotEnv(action_decoder=a, observation_encoder=o, context=make_single_price_context(c, n_steps=10))

    env = MixtureEnv([make(SupplierContext), make(ConsumerContext)])
    seen = set()
    for s in range(12):
        _, info = env.reset(seed=s)
        seen.add(info["mixture_index"])
        level = env.envs[info["mixture_index"]].sim.rl_awi.level
        assert level == (0 if info["mixture_index"] == 0 else 1)
    assert seen == {0, 1}


def test_mixture_env_rejects_different_spaces():
    o, a = make_situation_codec(2027, price_band=0)
    o2, a2 = make_situation_codec(2027, price_band=0, include_context_id=True)
    with pytest.raises(ValueError):
        MixtureEnv([FastOneShotEnv(action_decoder=a, observation_encoder=o), FastOneShotEnv(action_decoder=a2, observation_encoder=o2)])


@pytest.mark.parametrize("year", [2027, 2024])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_one_model_runs_in_any_world_without_fallback(year, seed):
    """No fallback (fallback_type=None raises): both levels, 4-8 partners, days outside the training range."""
    random.seed(seed)
    np.random.seed(seed)
    o, a = make_situation_codec(year)
    space, calls = o.make_space(), []

    def model(obs):
        calls.append(space.contains(obs))
        return a.make_space().sample()

    context = situation_training_context(year, n_steps=8)
    params = {"models": [model], "observation_encoders": [o], "action_decoders": [a], "fallback_type": None}
    config = context.world_type.replace_agents(context.make_config(), context.placeholder_types, (OneShotRLAgent,), (params,))
    world = context.world_type(**(context.world_params | config), one_offer_per_step=False)
    (agent,) = [x._obj for x in world.agents.values() if isinstance(x._obj, OneShotRLAgent)]  # type: ignore[attr-defined]
    world.run()
    assert not agent.has_no_valid_model()
    assert calls and all(calls)


def test_any_world_context_rejects_std_and_explicitly_too_large_worlds():
    from scml.std.context import ANACStdContext

    c = AnyOneShotWorldContext()
    w, _ = ANACStdContext().generate()
    assert not c.is_valid_world(w)
    w, _ = ANACOneShotContext(n_agents_per_process=10, n_steps=5).generate()
    assert c.is_valid_world(w)  # larger worlds are accepted by default (the codec groups partners with a warning)
    limited = AnyOneShotWorldContext(max_agents_per_level=8)
    assert not limited.is_valid_world(w)
    with pytest.raises(ValueError):
        limited.is_valid_world(w, raise_on_failure=True)
    w, _ = ANACOneShotContext(n_steps=3).generate()
    assert c.is_valid_world(w)


def test_managers_are_deepcopy_safe_and_reset():
    o, a = make_situation_codec(2027, price_band=0)
    env = FastOneShotEnv(action_decoder=a, observation_encoder=o, context=make_single_price_context(ANACOneShotContext, n_steps=12))
    first, _ = env.reset(seed=3)
    for _ in range(30):
        _, _, done, _, _ = env.step(env.action_space.sample())
        if done:
            break
    c = copy.deepcopy(o)
    assert c.situation is not o.situation
    assert c.situation._slot_agreed == o.situation._slot_agreed
    again, _ = env.reset(seed=3)
    assert np.array_equal(first, again)


def test_features_detect_a_new_episode_without_reset():
    """A deployed agent never calls make_first_observation: day going back resets the summaries."""
    o, a = make_situation_codec(2027, price_band=0)
    f = SituationFeatures(n_suppliers=o.n_suppliers, n_consumers=o.n_consumers)
    env = FastOneShotEnv(action_decoder=a, observation_encoder=o, context=make_single_price_context(ANACOneShotContext, n_steps=12))
    env.reset(seed=1)
    v1 = f(env.sim.rl_awi)
    done = False
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        if not done:
            f(env.sim.rl_awi)
    env.reset(seed=1)
    assert np.array_equal(f(env.sim.rl_awi), v1)


def test_coarse_context_id():
    env = FastOneShotEnv(context=make_single_price_context(SupplierContext, n_steps=10))
    env.reset(seed=0)
    cid = coarse_context_id(env.sim.rl_awi)
    assert 0 <= cid < 3
    env = FastOneShotEnv(context=make_single_price_context(ConsumerContext, n_steps=10))
    env.reset(seed=0)
    assert 6 <= coarse_context_id(env.sim.rl_awi) < N_CONTEXT_IDS


def test_wrapper_wraps_any_manager():
    from scml.oneshot.rl.price_free import make_observation_encoder

    context = make_single_price_context(ANACOneShotContext, n_steps=10)
    base = make_observation_encoder(context)
    w = SituationWrapper(base, SituationFeatures(n_suppliers=base.n_suppliers, n_consumers=base.n_consumers, include_prices=False))
    env = FastOneShotEnv(observation_encoder=w, context=context)
    assert _rollout(env, n_episodes=1) > 0
    obs, _ = env.reset(seed=0)
    assert w.get_offers(env.sim.rl_awi, obs).keys() == base.get_offers(env.sim.rl_awi, base.encode(env.sim.rl_awi)).keys()


def test_wrapper_rejects_features_with_other_slots():
    from scml.oneshot.rl.price_free import make_observation_encoder

    base = make_observation_encoder(make_single_price_context(ANACOneShotContext, n_steps=10))
    assert SituationWrapper(base).situation.n_suppliers == base.n_suppliers
    with pytest.raises(ValueError, match="slots differ"):
        SituationWrapper(base, SituationFeatures(n_suppliers=base.n_suppliers - 1, n_consumers=base.n_consumers))


def test_marl_env_accepts_situation_managers():
    context = make_single_price_context(ANACOneShotContext, n_steps=5, placeholder_types=(Placeholder, Placeholder))
    o, a = make_situation_codec(2027, price_band=0, deployment=False)
    env = OneShotMAEnv(action_decoders=a, observation_encoders=o, context=context, check_context=False)
    observations, _ = env.reset(seed=0)
    assert set(observations) == {"agent_0", "agent_1"}
    n = 0
    while env.agents and n < 200:
        observations, *_ = env.step({k: env.action_space(k).sample() for k in env.agents})
        for k, v in observations.items():
            assert env.observation_space(k).contains(v)
        n += 1


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext, ANACOneShotContext])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("price_band", [0, 1])
def test_fast_and_real_world_observations_are_identical(context_type, seed, price_band, monkeypatch):
    """Replays a real world in the fast simulator: every situation-aware observation is identical."""

    def codec(*args, **kwargs):
        o, a = make_situation_codec(2027, price_band=price_band)
        return (lambda: o), (lambda: a)

    import scml.oneshot.rl.price_free as price_free

    name = "default_price_band_codec" if price_band else "default_single_price_codec"
    monkeypatch.setattr(price_free, name, codec)
    monkeypatch.setattr(fs, name, codec)
    world, agent, log, mechanisms = fs._record(context_type, seed, 15, monkeypatch, price_band=price_band)
    monkeypatch.setattr(fs, name, codec)
    expected = PriceFreeSituationObservationEncoder if not price_band else SituationObservationEncoder
    assert isinstance(agent._obs_encoders[0], expected)
    assert isinstance(agent._obs_encoders[0], PriceFreeObservationEncoder) == (not price_band)
    fs._replay(world, agent, log, mechanisms, price_band=price_band)


def test_module_docstring_example():
    import doctest

    import scml.oneshot.rl.situation as situation

    result = doctest.testmod(situation, optionflags=doctest.ELLIPSIS)
    assert result.attempted > 0 and result.failed == 0


def test_accept_any_agent_type_keeps_the_single_price_world():
    from scml.oneshot.rl.price_free import PriceFreeActionDecoder
    from scml.oneshot.rl.situation import accept_any_agent_type

    for c in (SupplierContext, ConsumerContext, ANACOneShotContext):
        ctx = make_single_price_context(c)
        wide = accept_any_agent_type(ctx)
        assert wide.world_type is ctx.world_type
        assert PriceFreeActionDecoder(context=wide).make_space() == PriceFreeActionDecoder(context=ctx).make_space()


def test_any_world_context_accepts_extra_keywords():
    w, agents = ANACOneShotContext(n_steps=3).generate()
    assert AnyOneShotWorldContext().is_valid_world(w, agent_ids=[a.id for a in agents])


def test_reset_clears_history():
    o, a = make_situation_codec(2027, price_band=0)
    env = FastOneShotEnv(action_decoder=a, observation_encoder=o, context=make_single_price_context(ANACOneShotContext, n_steps=10))
    first, _ = env.reset(seed=5)
    for _ in range(10):
        env.step(env.action_space.sample())
    o.reset()
    assert o.situation._day == -1 and not any(o._previous_offers)
