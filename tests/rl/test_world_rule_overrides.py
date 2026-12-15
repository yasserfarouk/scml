"""Parameters passed to 2027 worlds replace the year's world rules (with a `WorldRuleOverrideWarning`): the worlds,
contexts, codecs, both simulators, self-play, tournaments and deployment follow the passed values. Values are derived
from the rule dicts."""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

from scml.oneshot.agents import RandDistOneShotAgent, RandomOneShotAgent
from scml.oneshot.common import UNIT_PRICE
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import fast_simulator_unsupported, make_rl_env
from scml.oneshot.rl.fastsim import FastOneShotEnv
from scml.oneshot.rl.marl import rl_agent_params
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.selfplay import make_selfplay_env, rl_competitor, selfplay_codec
from scml.oneshot.rl.single_price import (
    context_price_band,
    is_price_band_context,
    price_band_n_prices,
    world_price_band,
)
from scml.oneshot.world import SCML2027_ONESHOT_WORLD_RULES, SCML2027OneShotWorld, WorldRuleOverrideWarning
from scml.std.agents import GreedyStdAgent
from scml.std.context import ANACStdContext, GeneralStdContext
from scml.std.world import SCML2027_STD_WORLD_RULES, SCML2027StdWorld
from scml.utils import anac_assigner_oneshot, anac_config_generator_oneshot, anac_oneshot_world_generator

BAND = int(SCML2027_ONESHOT_WORLD_RULES["price_band"])
"""The price band of the 2027 OneShot world rules."""
OVERRIDE = BAND + 1
"""A band passed to 2027 OneShot worlds in place of the rule's."""
PRF = float(SCML2027_STD_WORLD_RULES["price_range_fraction"])
"""The price-range fraction of the 2027 Std world rules."""
PRF_OVERRIDE = round(PRF + 0.05, 2)
"""A price-range fraction passed to 2027 Std worlds in place of the rule's."""
N_STEPS = 4


def _seed(seed: int = 3) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _context(**kwargs) -> ANACOneShotContext:
    return ANACOneShotContext(year=2027, n_steps=N_STEPS, world_params={"price_band": OVERRIDE}, **kwargs)


def _price_ranges(world) -> list[tuple[int, int]]:
    return [(i[UNIT_PRICE].min_value, i[UNIT_PRICE].max_value) for i in world._current_issues if i]


def _check_band(world, band: int) -> None:
    assert world_price_band(world) == band and not world.single_price
    ranges = _price_ranges(world)
    assert ranges
    for lo, hi in ranges:
        assert lo >= 1 and hi - lo <= 2 * band
    assert any(hi - lo > 2 * BAND for lo, hi in ranges)


def _check_offers_in_range(agent) -> int:
    """Decodes random actions of the deployed agent and checks every offer against its open negotiations' issues."""
    awi = agent.awi
    decoder = agent._action_decoders[0]
    n = 0
    for _ in range(5):
        responses = decoder.decode(awi, decoder.make_space().sample())
        for partner, response in responses.items():
            offer = response.outcome
            if offer is None:
                continue
            nmi = awi.current_nmis.get(partner)
            if nmi is None:
                continue
            assert nmi.issues[UNIT_PRICE].min_value <= offer[UNIT_PRICE] <= nmi.issues[UNIT_PRICE].max_value
            n += 1
    return n


def test_rules_apply_without_warning_when_nothing_is_passed():
    _seed()
    with warnings.catch_warnings():
        warnings.simplefilter("error", WorldRuleOverrideWarning)
        w = SCML2027OneShotWorld(**SCML2027OneShotWorld.generate([RandDistOneShotAgent], n_steps=N_STEPS))
        s = SCML2027StdWorld(**SCML2027StdWorld.generate([GreedyStdAgent], n_steps=N_STEPS))
        ANACOneShotContext(year=2027, n_steps=N_STEPS).generate()
        ANACStdContext(year=2027, n_steps=N_STEPS).generate()
        GeneralStdContext(world_type=SCML2027StdWorld, n_steps=N_STEPS).generate()
    assert w.price_band == BAND and s.price_range_fraction == PRF


def test_generate_and_world_use_a_passed_band():
    _seed()
    with pytest.warns(WorldRuleOverrideWarning, match=f"price_band={OVERRIDE}"):
        w = SCML2027OneShotWorld(**SCML2027OneShotWorld.generate([RandDistOneShotAgent], n_steps=N_STEPS, price_band=OVERRIDE))
    w.step()
    _check_band(w, OVERRIDE)


def test_context_and_codecs_follow_a_passed_band():
    context = _context()
    assert context_price_band(context) == OVERRIDE and is_price_band_context(context)
    assert make_action_decoder(context).n_prices == price_band_n_prices(OVERRIDE)
    assert make_observation_encoder(context).n_prices == price_band_n_prices(OVERRIDE)
    assert fast_simulator_unsupported(context) is None
    _seed()
    with pytest.warns(WorldRuleOverrideWarning):
        world, _ = context.generate()
    assert context.is_valid_world(world)
    world.step()
    _check_band(world, OVERRIDE)


def test_fast_and_real_envs_have_the_same_spaces_with_a_passed_band():
    context = _context()
    fast, real = make_rl_env(context, fast=True), make_rl_env(context, fast=False)
    assert isinstance(fast, FastOneShotEnv) and not isinstance(real, FastOneShotEnv)
    assert fast.action_space == real.action_space
    assert fast.observation_space == real.observation_space
    fast.reset(seed=0)
    assert fast.sim.market.price_band == OVERRIDE


@pytest.mark.parametrize("fast", [True, False])
def test_a_passed_band_trains_and_deploys(fast):
    context = _context()
    env = make_rl_env(context, fast=fast)
    decoder = env._action_decoder
    assert isinstance(decoder, FlexibleActionDecoder) and decoder.n_prices == price_band_n_prices(OVERRIDE)
    env.reset(seed=0)
    for _ in range(10):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    if not fast:
        _check_band(env._world, OVERRIDE)
    # deployed without a codec: the agent picks the same one from the world
    space = env.action_space
    _seed()
    world, (agent,) = context.generate(types=(OneShotRLAgent,), params=({"models": [lambda o: space.sample()], "fallback_type": None},))
    # one negotiation round: the day's negotiations are still open
    world.step(1)
    deployed = agent._action_decoders[0]
    assert type(deployed) is type(decoder) and deployed.n_prices == decoder.n_prices
    assert not agent.has_no_valid_model()
    assert _check_offers_in_range(agent) > 0
    # deployed with the training context's codec
    _seed()
    world, (agent,) = context.generate(types=(OneShotRLAgent,), params=(rl_agent_params(lambda o: space.sample(), context=context),))
    world.step(1)
    assert not agent.has_no_valid_model()
    assert _check_offers_in_range(agent) > 0


def test_the_default_2027_codec_rejects_worlds_with_a_passed_band():
    codec_context = rl_agent_params(lambda obs: 0)["action_decoders"][0].context
    _seed()
    world, _ = _context().generate()
    assert not codec_context.is_valid_world(world)
    band_context = rl_agent_params(lambda obs: 0, context=_context())["action_decoders"][0].context
    assert band_context.is_valid_world(world)
    default_world, _ = ANACOneShotContext(year=2027, n_steps=N_STEPS).generate()
    assert not band_context.is_valid_world(default_world)


@pytest.mark.parametrize("fast", [True, False])
def test_selfplay_follows_a_passed_band(fast):
    params = {"price_band": OVERRIDE}
    with pytest.warns(WorldRuleOverrideWarning, match="price_band"):
        env = make_selfplay_env(fast=fast, n_steps=N_STEPS, world_params=params)
    with pytest.warns(WorldRuleOverrideWarning):
        _, decoder = selfplay_codec("oneshot", 2027, world_params=params)
    assert decoder.n_prices == price_band_n_prices(OVERRIDE)
    obs, _ = env.reset(seed=0)
    for _ in range(N_STEPS):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, _, terms, truncs, _ = env.step(actions)
        if all(terms.values()) or all(truncs.values()):
            break
    with pytest.warns(WorldRuleOverrideWarning):
        _, cparams = rl_competitor(lambda o: 0, world_params=params)
    codec_context = cparams["action_decoders"][0].context
    assert codec_context.is_valid_world(_context().generate()[0])


def test_fast_and_real_selfplay_spaces_match_with_a_passed_band():
    params = {"price_band": OVERRIDE}
    with pytest.warns(WorldRuleOverrideWarning):
        fast = make_selfplay_env(fast=True, n_steps=N_STEPS, world_params=params)
        real = make_selfplay_env(fast=False, n_steps=N_STEPS, world_params=params)
    agent = fast.possible_agents[0]
    assert fast.action_space(agent) == real.action_space(agent)
    assert fast.observation_space(agent) == real.observation_space(agent)


def test_tournament_worlds_use_a_passed_band():
    _seed()
    configs = anac_config_generator_oneshot(2027, n_competitors=1, n_agents_per_competitor=1, n_steps=N_STEPS, price_band=OVERRIDE)
    assigned = anac_assigner_oneshot(configs, 1, competitors=[RandomOneShotAgent], params=None, fair=False)[0][0]
    with pytest.warns(WorldRuleOverrideWarning):
        world = anac_oneshot_world_generator(year=2027, **assigned)
    assert isinstance(world, SCML2027OneShotWorld)
    world.step()
    _check_band(world, OVERRIDE)


# ------------------------------------------------------------------------------------------------- Std


def test_std_world_and_contexts_use_a_passed_price_range_fraction():
    assert PRF_OVERRIDE != PRF
    _seed()
    with pytest.warns(WorldRuleOverrideWarning, match="price_range_fraction"):
        w = SCML2027StdWorld(**SCML2027StdWorld.generate([GreedyStdAgent], n_steps=N_STEPS, price_range_fraction=PRF_OVERRIDE))
    assert w.price_range_fraction == PRF_OVERRIDE
    w.step()
    with pytest.warns(WorldRuleOverrideWarning):
        world, _ = ANACStdContext(year=2027, n_steps=N_STEPS, world_params={"price_range_fraction": PRF_OVERRIDE}).generate()
    assert world.price_range_fraction == PRF_OVERRIDE
    with pytest.warns(WorldRuleOverrideWarning):
        world, _ = GeneralStdContext(world_type=SCML2027StdWorld, n_steps=N_STEPS, price_range_fraction=PRF_OVERRIDE).generate()
    assert world.price_range_fraction == PRF_OVERRIDE
    world.step()


def test_std_selfplay_follows_a_passed_price_range_fraction():
    params = {"price_range_fraction": PRF_OVERRIDE}
    with pytest.warns(WorldRuleOverrideWarning, match="price_range_fraction"):
        env = make_selfplay_env(track="std", n_steps=N_STEPS, world_params=params)
    env.reset(seed=0)
    for _ in range(N_STEPS):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        _, _, terms, truncs, _ = env.step(actions)
        if all(terms.values()) or all(truncs.values()):
            break
    with pytest.warns(WorldRuleOverrideWarning):
        _, cparams = rl_competitor(lambda o: 0, track="std", world_params=params)
    codec_context = cparams["action_decoders"][0].context
    world, _ = ANACStdContext(year=2027, n_steps=N_STEPS, world_params=params).generate()
    assert world.price_range_fraction == PRF_OVERRIDE
    assert codec_context.is_valid_world(world)


@pytest.mark.parametrize("fast", [True, False])
def test_a_model_trained_with_a_passed_band_deploys_in_its_worlds(fast):
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.selfplay import train_selfplay_policy
    from scml.selfplay import selfplay_configs, selfplay_world

    params = {"price_band": OVERRIDE}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WorldRuleOverrideWarning)
        model = train_selfplay_policy(
            128, n_steps=N_STEPS, fast=fast, world_params=params, algorithm_params={"n_steps": 16, "batch_size": 32}
        )
        obs, act = selfplay_codec("oneshot", 2027, world_params=params)
        agent_type, cparams = rl_competitor(model, world_params=params)
        assert repr(model.observation_space) == repr(obs.make_space())
        assert repr(model.action_space) == repr(act.make_space())
        for config in selfplay_configs(1, "oneshot", n_steps=N_STEPS, seed=5):
            world = selfplay_world(config, agent_type, cparams, world_params=params)
            assert world_price_band(world) == OVERRIDE
            world.run()
            agents = [world.agents[aid]._obj for aid in world.non_system_agent_ids]
            assert agents and not any(a.has_no_valid_model() for a in agents)
