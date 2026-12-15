"""
RL and MARL under a price band and world variants (small worlds, a few steps each).

- OneShot: single price and a price band ``b = 1`` (prices ``max(1, v - 1) .. v + 1``). The band world is
  `BandOneShotWorld` (a test stand-in for a base world accepting ``price_band``); the fast simulator needs no
  world class (it reads ``world_params["price_band"]``).
- Std: 2027 worlds and a 2024 Std world with an arbitrary horizon and price range around the catalog price (passed
  as explicit world parameters, since `SCML2027StdWorld` forces its own price range).
"""

from __future__ import annotations

import numpy as np
import pytest

from scml.oneshot.agents import Placeholder
from scml.oneshot.context import ANACOneShotContext, SupplierContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv, fast_simulator_unsupported
from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv
from scml.oneshot.rl.helpers import decode_offers_no_time, index_to_price, price_to_index
from scml.oneshot.rl.marl import make_marl_env
from scml.oneshot.rl.observation import FlexibleObservationEncoder
from scml.oneshot.rl.price_free import (
    PriceFreeActionDecoder,
    PriceFreeObservationEncoder,
    default_price_band_codec,
    default_single_price_codec,
    make_action_decoder,
    make_observation_encoder,
)
from scml.oneshot.rl.selfplay import make_selfplay_env, rl_competitor, selfplay_codec
from scml.oneshot.rl.single_price import (
    band_price_range,
    is_price_band_context,
    is_price_band_world,
    is_single_price_context,
    is_single_price_world,
    make_price_band_context,
    make_single_price_context,
    world_price_band,
)
from scml.oneshot.rl.situation import make_situation_codec
from scml.oneshot.world import WorldRuleOverrideWarning
from scml.selfplay import selfplay_world_size
from scml.std.agents.nothing import StdPlaceholder
from scml.std.context import ANACStdContext, FixedPartnerNumbersStdContext
from scml.std.world import SCML2027_STD_WORLD_RULES, STD_DEFAULT_PARAMS, SCML2024StdWorld

from .band_world import NATIVE_PRICE_BAND, BandForcedWorld, BandOneShotWorld, band_context

N_STEPS = 4
N_PER_LEVEL = selfplay_world_size("oneshot", 2027)[0]
"""Factories per level of 2027 OneShot self-play worlds."""


def _run_env(env, n: int = 25, seed: int = 0):
    obs, _ = env.reset(seed=seed)
    assert env.observation_space.contains(obs), obs
    for _ in range(n):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        if terminated or truncated:
            obs, _ = env.reset()
        assert env.observation_space.contains(obs), obs
    return env


# ---------------------------------------------------------------------------------------------- price decoding


@pytest.mark.parametrize("n_values", [1, 2, 3, 5, 13])
@pytest.mark.parametrize("n_prices", [1, 2, 3, 5])
def test_every_price_index_decodes_to_an_integer_price_in_the_issue(n_values, n_prices):
    lo, hi = 7, 7 + n_values - 1
    decoded_prices = set()
    for index in range(n_prices):
        offers = decode_offers_no_time([(2, index)], 1, 0, [["a"]], [], 0, False, lo, 0, hi, 0, n_prices=n_prices)
        price = offers["a"][2]
        assert lo <= price <= hi and price == int(price), (index, price)
        decoded_prices.add(price)
        assert index_to_price(index, n_prices, lo, hi) == price
    # the extremes are always reachable; with as many indices as prices, every price is
    assert {lo, hi} <= decoded_prices or n_prices == 1
    if n_prices == n_values:
        assert decoded_prices == set(range(lo, hi + 1))


@pytest.mark.parametrize(
    "fraction", sorted({STD_DEFAULT_PARAMS["price_range_fraction"], 0.25, SCML2027_STD_WORLD_RULES["price_range_fraction"]})
)
@pytest.mark.parametrize("n_prices", [2, 3, 5])
def test_observed_price_index_round_trips_through_decoding(fraction, n_prices):
    """Std-like ranges (the default, +-25% and the 2027 fraction around the catalog price): observing a decoded price
    gives back its index."""
    for catalog in (10, 17, 25, 43):
        lo, hi = max(1, round(catalog * (1 - fraction))), max(1, round(catalog * (1 + fraction)))
        for index in range(n_prices):
            price = index_to_price(index, n_prices, lo, hi)
            observed = price_to_index(price - lo, n_prices, lo, hi)
            assert 0 <= observed <= n_prices - 1
            assert index_to_price(observed, n_prices, lo, hi) == price, (lo, hi, index, price, observed)


# ---------------------------------------------------------------------------------------------- detection


def test_band_contexts_are_not_single_price_and_get_price_aware_codec():
    single = make_single_price_context(ANACOneShotContext)
    band = make_price_band_context(ANACOneShotContext, price_band=1)
    zero = make_price_band_context(ANACOneShotContext, price_band=0)
    assert is_single_price_context(single) and not is_price_band_context(single)
    assert is_price_band_context(band) and not is_single_price_context(band)
    assert is_single_price_context(zero) and not is_price_band_context(zero)
    assert not is_single_price_context(ANACOneShotContext()) and not is_price_band_context(ANACOneShotContext())
    assert isinstance(make_observation_encoder(single), PriceFreeObservationEncoder)
    assert isinstance(make_action_decoder(single), PriceFreeActionDecoder)
    om, am = make_observation_encoder(band), make_action_decoder(band)
    assert type(om) is FlexibleObservationEncoder and type(am) is FlexibleActionDecoder
    assert om.n_prices == am.n_prices == 3
    assert make_action_decoder(band, n_prices=5).n_prices == 5
    # earlier years keep the original default
    assert make_action_decoder(ANACOneShotContext()).n_prices == 2
    bo, ba = (f() for f in default_price_band_codec(2))
    assert bo.n_prices == ba.n_prices == 5 and is_price_band_context(bo.context)
    assert fast_simulator_unsupported(band) is None
    assert band_price_range(1.2, 1) == (1, 2) and band_price_range(10.4, 1) == (9, 11) and band_price_range(10.4, 0) == (10, 10)


def test_situation_codec_for_a_price_band():
    om, am = make_situation_codec(year=2027, price_band=1)
    assert not isinstance(om, PriceFreeObservationEncoder) and om.n_prices == am.n_prices == 3
    assert is_price_band_context(om.context)
    om0, am0 = make_situation_codec(year=2027, price_band=0)
    assert isinstance(om0, PriceFreeObservationEncoder) and isinstance(am0, PriceFreeActionDecoder)


# ---------------------------------------------------------------------------------------------- OneShot envs


@pytest.mark.parametrize("fast", [False, True])
def test_oneshot_single_price_env_reset_step(fast):
    context = make_single_price_context(SupplierContext, n_steps=N_STEPS)
    om, am = make_observation_encoder(context), make_action_decoder(context)
    env_type = FastOneShotEnv if fast else OneShotEnv
    env = _run_env(env_type(action_decoder=am, observation_encoder=om, context=context))
    assert isinstance(om, PriceFreeObservationEncoder)
    if not fast:
        assert is_single_price_world(env._world) and not is_price_band_world(env._world)


@pytest.mark.parametrize("fast", [False, True])
def test_oneshot_price_band_env_reset_step(fast):
    context = band_context(SupplierContext, price_band=1, n_steps=N_STEPS)
    om, am = make_observation_encoder(context), make_action_decoder(context)
    env_type = FastOneShotEnv if fast else OneShotEnv
    env = _run_env(env_type(action_decoder=am, observation_encoder=om, context=context), n=40)
    if fast:
        sim = env.sim
        issue = sim.issues[1][2]
        assert issue.max_value - issue.min_value + 1 in (2, 3)
        assert env.sim.rl_awi.price_range == 3
    else:
        world = env._world
        assert is_price_band_world(world) and not is_single_price_world(world)
        widths = {i[2].max_value - i[2].min_value for i in world._current_issues if i}
        assert widths <= {1, 2} and 2 in widths, widths
        assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())


def test_fast_band_env_is_a_band_of_the_single_price_world():
    """Same seed, same market: the band is (max(1, v - 1), v + 1) around the single price of the single-price simulator."""
    single = FastOneShotEnv(context=make_single_price_context(SupplierContext, n_steps=N_STEPS))
    band = FastOneShotEnv(context=make_price_band_context(SupplierContext, price_band=1, n_steps=N_STEPS))
    single.reset(seed=3)
    band.reset(seed=3)
    v = single.sim.issues[1][2].min_value
    issue = band.sim.issues[1][2]
    assert (issue.min_value, issue.max_value) == (max(1, v - 1), v + 1)


# ---------------------------------------------------------------------------------------------- deployment


class _RecordingRLAgent(OneShotRLAgent):
    """Records the prices of the offers its model makes."""

    def init(self):
        super().init()
        self.prices: set[int] = set()

    def decode_action(self, action):
        responses = super().decode_action(action)
        self.prices |= {r.outcome[2] for r in responses.values() if r.outcome is not None}
        return responses


def _world_with_rl_agent(params):
    context = band_context(SupplierContext, price_band=1, n_steps=N_STEPS)
    world, (agent,) = context.generate(types=(_RecordingRLAgent,), params=(params,))
    return world, agent


def test_deployed_agent_uses_band_codec_in_a_band_world():
    _, am = default_price_band_codec(1)
    nvec = am().make_space().nvec
    rng = np.random.default_rng(0)
    world, agent = _world_with_rl_agent({"models": [lambda obs: rng.integers(0, nvec)]})
    world.run()
    assert not agent.has_no_valid_model()
    om = agent._obs_encoders[agent._valid_index]
    assert type(om) is FlexibleObservationEncoder and om.n_prices == 3
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
    assert len(agent.prices) > 1, agent.prices


def test_deployed_agent_with_price_free_codec_falls_back_in_a_band_world():
    om, am = (f() for f in default_single_price_codec())
    world, agent = _world_with_rl_agent(
        {"models": [lambda obs: np.zeros(am.make_space().shape, dtype=int)], "observation_encoders": [om], "action_decoders": [am]}
    )
    world.run()
    assert agent.id in world.agents
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
    # the model was skipped (the price-free codec cannot encode several prices): the fallback agent ran
    assert not isinstance(world.agents[agent.id]._obj, OneShotRLAgent)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------------------- MARL / self-play


@pytest.mark.parametrize("fast", [True, False])
def test_marl_env_with_a_price_band(fast):
    if fast:
        # the fast simulator needs no band world class: the context's world_params are enough
        env = make_marl_env(n_agents=2, fast=True, n_steps=N_STEPS, world_params={"price_band": 1})
        assert isinstance(env, FastOneShotMAEnv)
    else:
        context = band_context(ANACOneShotContext, price_band=1, n_steps=N_STEPS, placeholder_types=(Placeholder,) * 2)
        env = make_marl_env(context=context)
    om = env._obs_encoders[0]
    assert not isinstance(om, PriceFreeObservationEncoder) and om.n_prices == 3
    observations, _ = env.reset(seed=1)
    if not fast:
        assert is_price_band_world(env._world)
    else:
        assert env._sim.market.price_band == 1
    for _ in range(10):
        if not env.agents:
            break
        actions = {a: env.action_space(a).sample() for a in env.agents}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        for a, o in observations.items():
            assert env.observation_space(a).contains(o)


def test_selfplay_with_a_price_band_fast():
    obs, act = selfplay_codec("oneshot", 2027, world_params={"price_band": 1})
    assert obs.n_prices == act.n_prices == 3 and is_price_band_context(obs.context)
    env = make_selfplay_env(fast=True, agents_per_level=(N_PER_LEVEL, N_PER_LEVEL), n_steps=N_STEPS, world_params={"price_band": 1})
    env.reset(seed=0)
    assert isinstance(env.inner, FastOneShotMAEnv) and env.inner._sim.market.price_band == 1
    assert env.inner._obs_encoders[0].n_prices == 3
    for _ in range(5):
        if not env.agents:
            break
        env.step({a: env.action_space(a).sample() for a in env.agents})


# ---------------------------------------------------------------------------------------------- Std


def _std_env(context):
    from scml.oneshot.rl.marl import _default_codec
    from scml.std.rl import StdEnv

    om, am = _default_codec(context, {}, {})
    return StdEnv(action_decoder=am, observation_encoder=om, context=context)


def test_std_2027_env_reset_step():
    env = _run_env(_std_env(ANACStdContext(year=2027, placeholder_types=(StdPlaceholder,), n_steps=N_STEPS)), n=15)
    world = env._world
    assert world.horizon == 10 and world.price_range_fraction == pytest.approx(SCML2027_STD_WORLD_RULES["price_range_fraction"])


@pytest.mark.parametrize("level", [0, 1, None])
def test_std_2027_default_codec_slots_follow_the_tournament_size(level):
    from scml.oneshot.rl.marl import _default_codec
    from scml.std.context import ConsumerStdContext, MiddleManStdContext, SupplierStdContext
    from scml.std.world import SCML2027_STD_TOURNAMENT_SIZE

    hi = SCML2027_STD_TOURNAMENT_SIZE["n_agents_per_process"][1]
    make = {0: SupplierStdContext, 1: MiddleManStdContext, None: ANACStdContext}[level]
    context = make(year=2027, placeholder_types=(StdPlaceholder,))
    expected = {0: (0, hi), 1: (hi, hi), None: (hi, hi)}[level]
    for codec in _default_codec(context, {}, {}):
        assert (codec.n_suppliers, codec.n_consumers) == expected
    consumer = _default_codec(ConsumerStdContext(year=2027, placeholder_types=(StdPlaceholder,)), {}, {})
    assert all((c.n_suppliers, c.n_consumers) == (hi, 0) for c in consumer)


def test_std_custom_horizon_and_price_range_env_reset_step():
    context = FixedPartnerNumbersStdContext(
        world_type=SCML2024StdWorld,
        n_steps=8,
        world_params={"horizon": 4, "price_range_fraction": 0.20, "price_range_anchor": "catalog"},
    )
    env = _run_env(_std_env(context), n=15)
    world = env._world
    assert world.horizon == 4 and world.price_range_fraction == pytest.approx(0.20)
    for product, issues in enumerate(world._current_issues):
        if not issues:
            continue
        p = float(world.catalog_prices[product])
        assert (issues[2].min_value, issues[2].max_value) == (max(1, round(p * 0.8)), max(1, round(p * 1.2)))
        assert issues[1].max_value - issues[1].min_value <= 4


def test_std_context_fields_reach_the_world():
    world = ANACStdContext(year=2024, n_steps=N_STEPS, horizon=4, price_range_fraction=0.15).make_world()
    assert world.horizon == 4 and world.price_range_fraction == pytest.approx(0.15)
    # world_params win over the fields
    world = ANACStdContext(year=2024, n_steps=N_STEPS, world_params={"horizon": 3}).make_world()
    assert world.horizon == 3


def test_std_selfplay_with_a_shorter_horizon():
    env = make_selfplay_env(track="std", agents_per_level=(4, 4), n_steps=N_STEPS, world_params={"horizon": 4})
    env.reset(seed=0)
    assert env.inner._world.horizon == 4
    for _ in range(3):
        if not env.agents:
            break
        env.step({a: env.action_space(a).sample() for a in env.agents})


def test_band_world_stand_in_matches_the_band_formula():
    context = band_context(SupplierContext, price_band=1, n_steps=N_STEPS)
    world = context.make_world()
    assert NATIVE_PRICE_BAND or isinstance(world, BandOneShotWorld)
    assert is_price_band_world(world) and not world.single_price
    for product, issues in enumerate(world._current_issues):
        if not issues:
            continue
        assert (issues[2].min_value, issues[2].max_value) == band_price_range(world.trading_prices[product], 1)


def test_a_band_in_the_world_rules_is_detected_without_world_params():
    context = make_single_price_context(SupplierContext, n_steps=N_STEPS)
    object.__setattr__(context, "world_type", BandForcedWorld)
    assert is_price_band_context(context) and not is_single_price_context(context)
    assert make_action_decoder(context).n_prices == 3
    world = context.make_world()
    assert is_price_band_world(world) and not world.single_price and not is_single_price_world(world)
    env = FastOneShotEnv(context=context)
    env.reset(seed=0)
    assert env.sim.market.price_band == 1
    # world_params replace the class rules (with a warning), as in the world itself
    object.__setattr__(context, "world_params", {"price_band": 0, "single_price": True})
    assert not is_price_band_context(context) and is_single_price_context(context)
    with pytest.warns(WorldRuleOverrideWarning, match="price_band=0"):
        world = context.make_world()
    assert world_price_band(world) == 0 and world.single_price
    env = FastOneShotEnv(context=context)
    env.reset(seed=0)
    assert env.sim.market.price_band == 0


def test_std_selfplay_with_a_forcing_world_type():
    """A world type forcing std parameters reaches self-play training worlds."""
    from scml.std.world import SCML2027StdWorld

    class _StdForced(SCML2027StdWorld):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.horizon, self.price_range_fraction = 4, 0.20

    env = make_selfplay_env(track="std", agents_per_level=(4, 4), n_steps=N_STEPS, world_type=_StdForced)
    env.reset(seed=0)
    world = env.inner._world
    assert isinstance(world, _StdForced) and world.horizon == 4
    env.step({a: env.action_space(a).sample() for a in env.agents})


def test_selfplay_with_a_band_world_type_fast():
    obs, act = selfplay_codec("oneshot", 2027, world_type=BandForcedWorld)
    assert obs.n_prices == act.n_prices == 3
    env = make_selfplay_env(fast=True, agents_per_level=(N_PER_LEVEL, N_PER_LEVEL), n_steps=N_STEPS, world_type=BandForcedWorld)
    env.reset(seed=0)
    assert env.inner._sim.market.price_band == 1


def _variant_context(variant: str):
    if variant == "oneshot-single":
        return make_single_price_context(SupplierContext, n_steps=N_STEPS)
    if variant == "oneshot-band":
        return band_context(SupplierContext, price_band=1, n_steps=N_STEPS)
    if variant == "std-2027":
        return ANACStdContext(year=2027, placeholder_types=(StdPlaceholder,), n_steps=N_STEPS)
    return FixedPartnerNumbersStdContext(
        world_type=SCML2024StdWorld,
        n_steps=N_STEPS,
        world_params={"horizon": 4, "price_range_fraction": 0.20, "price_range_anchor": "catalog"},
    )


@pytest.mark.parametrize("variant", ["oneshot-single", "oneshot-band", "std-2027", "std-custom"])
def test_a_policy_deploys_without_fallback_under_every_variant(variant):
    """rl_agent_params + evaluate_single_factory (the smoke script's deployment check) with a random policy."""
    from scml.oneshot.rl.marl import evaluate_single_factory, rl_agent_params

    context = _variant_context(variant)
    params = rl_agent_params(lambda obs: obs, context=context)
    space = params["action_decoders"][0].make_space()
    rng = np.random.default_rng(0)
    params["models"] = [lambda obs: rng.integers(0, space.nvec)]
    track = "std" if variant.startswith("std") else "oneshot"
    result = evaluate_single_factory({"rl": params}, n_worlds=1, context=context, track=track)["rl"]
    assert result["fallbacks"] == 0, result
    assert np.isfinite(result["mean"])


def test_rl_competitor_deploys_in_a_band_world():
    agent_type, params = rl_competitor(lambda obs: obs, world_params={"price_band": 1})
    om, am = params["observation_encoders"][0], params["action_decoders"][0]
    assert not isinstance(om, PriceFreeObservationEncoder) and am.n_prices == 3
    space = am.make_space()
    rng = np.random.default_rng(0)
    params["models"] = [lambda obs: rng.integers(0, space.nvec)]
    world, (agent,) = band_context(SupplierContext, price_band=1, n_steps=N_STEPS).generate(types=(agent_type,), params=(params,))
    world.run()
    assert not agent.has_no_valid_model()
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())
