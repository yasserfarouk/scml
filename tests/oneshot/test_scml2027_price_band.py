"""The price band of SCML 2027 OneShot worlds, its single-price / other-band rule variants and the RL defaults derived
from them. Values are read from the rule dicts, so these tests follow the rules if they change."""

from __future__ import annotations

import pickle
import random
import warnings

import attrs
import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld, SCML2026OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent
from scml.oneshot.common import UNIT_PRICE
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import fast_simulator_unsupported, make_rl_env
from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv
from scml.oneshot.rl.marl import make_marl_context, make_marl_env, rl_agent_params
from scml.oneshot.rl.observation import FlexibleObservationEncoder
from scml.oneshot.rl.price_free import (
    PriceFreeActionDecoder,
    PriceFreeObservationEncoder,
    make_action_decoder,
    make_observation_encoder,
)
from scml.oneshot.rl.selfplay import selfplay_codec
from scml.oneshot.rl.single_price import (
    context_price_band,
    is_price_band_context,
    is_single_price_context,
    make_price_band_context,
    make_single_price_context,
    price_band_n_prices,
    price_band_world_type,
)
from scml.oneshot.rl.situation import make_situation_codec, situation_training_context
from scml.oneshot.world import SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS, SCML2027_ONESHOT_WORLD_RULES, WorldRuleOverrideWarning

BAND = int(SCML2027_ONESHOT_WORLD_RULES["price_band"])
"""The price band of 2027 OneShot worlds (from the rules)."""
OTHER_BAND = BAND + 1
"""A band that 2027 worlds do not use (rule variant)."""


def _cfg(cls, seed=11, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    return cls.generate([EqualDistOneShotAgent, RandDistOneShotAgent], n_steps=6, n_processes=2, **kwargs)


def _issue_ranges(world):
    world.step()
    return [(i[UNIT_PRICE].min_value, i[UNIT_PRICE].max_value) for i in world._current_issues if i]


# ------------------------------------------------------------------------------------------------- world rules


def test_2027_rules_set_a_positive_price_band():
    assert BAND > 0
    w = SCML2027OneShotWorld(**_cfg(SCML2027OneShotWorld))
    assert w.price_band == BAND and not w.single_price
    for lo, hi in _issue_ranges(w):
        assert hi - lo <= 2 * BAND and lo >= 1


def test_2027_generated_worlds_use_the_rule_profit_means():
    cfg = _cfg(SCML2027OneShotWorld)
    assert list(cfg["info"]["profit_means"]) == list(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS)
    assert len(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS) == 2


def test_2026_worlds_are_unchanged():
    """2026 keeps the 2024 rules: no band, several prices per negotiation, the 2024 generation defaults."""
    assert not getattr(SCML2026OneShotWorld, "world_rules", None)
    w = SCML2026OneShotWorld(**_cfg(SCML2026OneShotWorld))
    assert w.price_band == 0 and not w.single_price
    assert any(hi > lo for lo, hi in _issue_ranges(w))
    c26, c24 = _cfg(SCML2026OneShotWorld, 3), _cfg(SCML2024OneShotWorld, 3)
    assert list(c26["info"]["profit_means"]) == list(c24["info"]["profit_means"])
    assert [p.cost for p in c26["profiles"]] == [p.cost for p in c24["profiles"]]
    assert list(c26["catalog_prices"]) == list(c24["catalog_prices"])
    ctx = ANACOneShotContext(year=2026)
    assert ctx.world_type is SCML2026OneShotWorld
    assert not is_single_price_context(ctx) and not is_price_band_context(ctx)


# ------------------------------------------------------------------------------------------------- rule variants


@pytest.mark.parametrize("band", [0, OTHER_BAND])
def test_rule_variants_of_2027_have_their_band(band):
    t = price_band_world_type(SCML2027OneShotWorld, band)
    assert issubclass(t, SCML2027OneShotWorld) and t.world_rules["price_band"] == band
    assert price_band_world_type(SCML2027OneShotWorld, band) is t
    assert pickle.loads(pickle.dumps(t)) is t
    w = t(**_cfg(t))
    assert w.price_band == band and w.single_price == (band == 0)
    for lo, hi in _issue_ranges(w):
        assert (hi == lo) if band == 0 else hi - lo <= 2 * band


def test_the_year_band_needs_no_variant():
    assert price_band_world_type(SCML2027OneShotWorld, BAND) is SCML2027OneShotWorld
    assert price_band_world_type(SCML2024OneShotWorld, 3) is SCML2024OneShotWorld


@pytest.mark.parametrize("context_type", [ANACOneShotContext, SupplierContext, ConsumerContext])
def test_year_contexts_follow_the_2027_band(context_type):
    c = context_type(year=2027)
    assert c.world_type is SCML2027OneShotWorld
    assert is_price_band_context(c) and not is_single_price_context(c) and context_price_band(c) == BAND
    s = make_single_price_context(context_type)
    assert is_single_price_context(s) and context_price_band(s) == 0
    assert issubclass(s.world_type, SCML2027OneShotWorld)
    # copies keep the variant
    assert attrs.evolve(s).world_type is s.world_type
    assert pickle.loads(pickle.dumps(s)).world_type is s.world_type
    b = make_price_band_context(context_type, price_band=OTHER_BAND)
    assert context_price_band(b) == OTHER_BAND
    world, _ = b.generate()
    assert world.price_band == OTHER_BAND


def test_year_contexts_ignore_variants_of_other_years():
    c = ANACOneShotContext(year=2026, world_type=SCML2027OneShotWorld)
    assert c.world_type is SCML2026OneShotWorld


# ------------------------------------------------------------------------------------------------- RL defaults


def _n_prices(coder):
    return getattr(coder, "n_prices", None)


def test_default_codecs_of_2027_contexts_are_price_aware():
    expected = price_band_n_prices(BAND)
    for context in (
        ANACOneShotContext(year=2027),
        make_marl_context(2),
        situation_training_context(2027),
    ):
        o, a = make_observation_encoder(context), make_action_decoder(context)
        assert not isinstance(o, PriceFreeObservationEncoder) and not isinstance(a, PriceFreeActionDecoder)
        assert _n_prices(o) == _n_prices(a) == expected
    o, a = selfplay_codec("oneshot", 2027)
    assert _n_prices(o) == _n_prices(a) == expected
    so, sa = make_situation_codec(2027)
    assert isinstance(sa, FlexibleActionDecoder) and _n_prices(sa) == expected
    params = rl_agent_params(lambda obs: 0)
    assert _n_prices(params["action_decoders"][0]) == expected


def test_single_price_codecs_still_work():
    s = make_single_price_context()
    assert isinstance(make_observation_encoder(s), PriceFreeObservationEncoder)
    assert isinstance(make_action_decoder(s), PriceFreeActionDecoder)
    o, a = make_situation_codec(2027, price_band=0)
    assert isinstance(a, PriceFreeActionDecoder)
    o, a = make_situation_codec(2027, single_price=True)
    assert isinstance(a, PriceFreeActionDecoder)


def test_fast_simulator_is_used_for_2027_contexts():
    assert fast_simulator_unsupported(ANACOneShotContext(year=2027)) is None
    env = make_rl_env(fast="auto", n_steps=4)
    assert isinstance(env, FastOneShotEnv)
    assert _n_prices(env._action_decoder) == price_band_n_prices(BAND)
    assert isinstance(FastOneShotEnv()._action_decoder, FlexibleActionDecoder)
    assert isinstance(FastOneShotMAEnv(n_agents=2), FastOneShotMAEnv)
    menv = make_marl_env(n_agents=2, fast="auto", n_steps=4)
    obs, _ = menv.reset(seed=0)
    assert set(obs)


@pytest.mark.parametrize("band", [0, OTHER_BAND])
@pytest.mark.parametrize("fast", [True, False])
def test_variant_bands_train_and_deploy_end_to_end(band, fast):
    context = make_price_band_context(ANACOneShotContext, price_band=band, n_steps=4)
    env = make_rl_env(context, fast=fast)
    decoder = env._action_decoder
    if band:
        assert isinstance(decoder, FlexibleActionDecoder) and decoder.n_prices == price_band_n_prices(band)
        assert isinstance(env._obs_encoder, FlexibleObservationEncoder)
    else:
        assert isinstance(decoder, PriceFreeActionDecoder)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    # a deployed agent without a codec picks the same one from the world
    space = env.action_space
    world, (agent,) = context.generate(types=(OneShotRLAgent,), params=({"models": [lambda o: space.sample()], "fallback_type": None},))
    world.step()
    deployed = agent._action_decoders[0]
    assert type(deployed) is type(decoder)
    assert _n_prices(deployed) == _n_prices(decoder)
    assert not agent.has_no_valid_model()


def test_band_codec_rejects_worlds_with_another_band():
    params = rl_agent_params(lambda obs: 0)
    context = params["action_decoders"][0].context
    for band, ok in ((BAND, True), (OTHER_BAND, False), (0, False)):
        world, _ = make_price_band_context(ANACOneShotContext, price_band=band, n_steps=4).generate()
        assert context.is_valid_world(world) == ok, band


def test_selfplay_codec_follows_world_params_replacing_a_rule():
    with pytest.warns(WorldRuleOverrideWarning, match="price_band"):
        o, a = selfplay_codec("oneshot", 2027, world_params={"price_band": OTHER_BAND})
    assert _n_prices(a) == price_band_n_prices(OTHER_BAND)
    with warnings.catch_warnings():
        warnings.simplefilter("error", WorldRuleOverrideWarning)
        o, a = selfplay_codec("oneshot", 2027, world_type=price_band_world_type(SCML2027OneShotWorld, OTHER_BAND))
    assert _n_prices(a) == price_band_n_prices(OTHER_BAND)
