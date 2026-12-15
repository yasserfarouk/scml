"""The RL stack follows the world's ``quantity_multiplier`` (the quantity issue is ``(1, max(1, int(max_lines * m + 0.5)))``)."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from scml.oneshot.context import ANACOneShotContext, SupplierContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.fastsim import FastOneShotEnv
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
from scml.oneshot.rl.single_price import (
    context_quantity_multiplier,
    make_single_price_context,
    max_issue_quantity,
    world_quantity_multiplier,
)
from scml.oneshot.world import SCML2027OneShotWorld

from .band_world import band_context

N_STEPS = 4


class _HalfQuantityWorld(SCML2027OneShotWorld):
    """A world type whose class-level rules set ``quantity_multiplier = 0.5``."""

    world_rules: ClassVar[dict[str, Any]] = dict(SCML2027OneShotWorld.world_rules) | {"price_band": 0, "quantity_multiplier": 0.5}


def _context(qm: float, band: int = 0, context_type=SupplierContext):
    params = {"quantity_multiplier": qm} if qm != 1.0 else {}
    if band:
        return band_context(context_type, price_band=band, n_steps=N_STEPS, world_params=params)
    return make_single_price_context(context_type, n_steps=N_STEPS, world_params=params)


def _qmax(world) -> int:
    return max(1, int(world._max_n_lines * world.quantity_multiplier + 0.5))


def test_helpers():
    assert max_issue_quantity(10) == 10 and max_issue_quantity(10, 0.5) == 5 and max_issue_quantity(1, 0.1) == 1
    context = make_single_price_context(ANACOneShotContext)
    assert context_quantity_multiplier(context) == 1.0
    assert context_quantity_multiplier(_context(0.5)) == 0.5
    # the world type's rules apply unless world_params set the parameter, as in the world
    forced = _context(1.0)
    object.__setattr__(forced, "world_type", _HalfQuantityWorld)
    assert context_quantity_multiplier(forced) == 0.5
    passed = _context(2.0)
    object.__setattr__(passed, "world_type", _HalfQuantityWorld)
    assert context_quantity_multiplier(passed) == 2.0
    assert world_quantity_multiplier(_context(0.5).make_world()) == 0.5


@pytest.mark.parametrize("band", [0, 1])
@pytest.mark.parametrize("capacity_multiplier", [1, 2])
def test_codec_sizes_quantities_by_the_multiplier(band, capacity_multiplier):
    full = _context(1.0, band)
    half = _context(0.5, band)
    nlines = full.extract_context_params(False).nlines
    kw = {"capacity_multiplier": capacity_multiplier}
    am_full, am_half = make_action_decoder(full, **kw), make_action_decoder(half, **kw)
    om_full, om_half = make_observation_encoder(full, **kw), make_observation_encoder(half, **kw)
    assert am_full.max_quantity == om_full.max_quantity == capacity_multiplier * nlines  # unchanged by default
    assert am_half.max_quantity == om_half.max_quantity == capacity_multiplier * max_issue_quantity(nlines, 0.5)
    assert len(am_half.make_space().nvec) == len(am_full.make_space().nvec)
    assert am_half.make_space().nvec[0] == am_half.max_quantity + 1 < am_full.make_space().nvec[0]
    assert (PriceFreeActionDecoder if not band else FlexibleActionDecoder) is type(am_half)
    assert isinstance(om_half, PriceFreeObservationEncoder if not band else FlexibleObservationEncoder)


def test_default_codec_follow_the_multiplier():
    for factory, args in ((default_single_price_codec, ()), (default_price_band_codec, (1,))):
        om1, am1 = (f() for f in factory(*args))
        om5, am5 = (f() for f in factory(*args, 0.5))
        assert am5.max_quantity == om5.max_quantity == max_issue_quantity(am1.max_quantity, 0.5) < am1.max_quantity


def test_a_world_type_forcing_the_multiplier_is_followed_without_world_params():
    context = make_single_price_context(SupplierContext, n_steps=N_STEPS)
    object.__setattr__(context, "world_type", _HalfQuantityWorld)
    nlines = context.extract_context_params(False).nlines
    assert make_action_decoder(context).max_quantity == max_issue_quantity(nlines, 0.5)
    env = FastOneShotEnv(context=context)
    env.reset(seed=0)
    assert env.sim.market.quantity_range[1] == max_issue_quantity(env.sim.market.n_lines.max(), 0.5)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("band", [0, 1])
def test_env_offers_stay_in_the_quantity_issue(fast, band):
    context = _context(0.5, band)
    am, om = make_action_decoder(context), make_observation_encoder(context)
    env = (FastOneShotEnv if fast else OneShotEnv)(action_decoder=am, observation_encoder=om, context=context)
    obs, _ = env.reset(seed=0)
    for _ in range(40):
        assert env.observation_space.contains(obs), obs
        obs, reward, done, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        if done or truncated:
            obs, _ = env.reset()
    if fast:
        assert env.sim.market.quantity_range == (1, am.max_quantity)
    else:
        world = env._world
        assert am.max_quantity == _qmax(world)
        assert all(i[0].max_value == am.max_quantity for i in world._current_issues if i)


@pytest.mark.parametrize("fast", [False, True])
def test_marl_env_under_a_quantity_multiplier(fast):
    env = make_marl_env(n_agents=2, n_steps=N_STEPS, fast=fast, world_params={"quantity_multiplier": 0.5})
    env.reset(seed=0)
    for _ in range(15):
        if not env.agents:
            env.reset()
        env.step({a: env.action_space(a).sample() for a in env.agents})


class _LoggingRLAgent(OneShotRLAgent):
    """Counts the offers it makes that exceed the quantity issue."""

    def init(self):
        super().init()
        self.too_large = 0
        self.n_offers = 0

    def decode_action(self, action):
        responses = super().decode_action(action)
        nmis = self.awi.current_nmis
        for k, r in responses.items():
            if r.outcome is not None and k in nmis:
                self.n_offers += 1
                self.too_large += r.outcome[0] > nmis[k].outcome_space.issues[0].max_value
        return responses


def _assert_no_oversized_invalid_offers(world, agent):
    """The agent has no invalid offers other than zero quantities (which a price-aware decoder can still decode)."""
    bad = [o for o in world.invalid_offers.get(agent.id, []) if o[4][0] != 0]
    assert not bad, bad
    assert all(o[4][0] <= _qmax(world) for o in world.invalid_offers.get(agent.id, []))


def _deploy(world_context, codec=None, seed=0):
    om, am = (f() for f in codec) if codec else (None, None)
    nvec = (am or make_action_decoder(world_context)).make_space().nvec
    rng = np.random.default_rng(seed)
    params: dict[str, Any] = {"models": [lambda obs: rng.integers(0, nvec)]}
    if am is not None:
        params |= {"observation_encoders": [om], "action_decoders": [am]}
    world, (agent,) = world_context.generate(types=(_LoggingRLAgent,), params=(params,))
    world.run()
    return world, agent


@pytest.mark.parametrize("band", [0, 1])
def test_deployed_agent_with_default_codec_sends_valid_offers(band):
    """The default codec follows the world; a model sized for the multiplier deploys without fallback."""
    context = _context(0.5, band)
    codec = default_price_band_codec(band, 0.5) if band else default_single_price_codec(0.5)
    world, agent = _deploy(context, codec)
    assert not agent.has_no_valid_model()
    assert agent.n_offers > 0 and agent.too_large == 0
    _assert_no_oversized_invalid_offers(world, agent)
    assert not any(world.agent_exceptions.values()) and not any(world.negotiator_exceptions.values())


@pytest.mark.parametrize("band", [0, 1])
def test_agent_picking_default_codec_from_the_world(band):
    """No codec is given: the agent builds it from the world (multiplier and band), so a model of that size runs."""
    context = _context(0.5, band)
    om, am = (f() for f in (default_price_band_codec(band, 0.5) if band else default_single_price_codec(0.5)))
    nvec = am.make_space().nvec
    rng = np.random.default_rng(0)
    world, (agent,) = context.generate(types=(_LoggingRLAgent,), params=({"models": [lambda obs: rng.integers(0, nvec)]},))
    world.run()
    assert not agent.has_no_valid_model()
    assert agent._action_decoders[0].max_quantity == am.max_quantity
    assert agent.too_large == 0
    _assert_no_oversized_invalid_offers(world, agent)


@pytest.mark.parametrize("band", [0, 1])
def test_model_trained_for_full_quantities_never_exceeds_the_issue(band):
    """The codec sized for multiplier 1 (larger action space) deployed in a 0.5 world: offers are clipped to the issue."""
    train = _context(1.0, band)
    am, om = make_action_decoder(train), make_observation_encoder(train)
    world, agent = _deploy(_context(0.5, band), codec=(lambda: om, lambda: am))
    assert agent.n_offers > 0 and agent.too_large == 0
    _assert_no_oversized_invalid_offers(world, agent)
