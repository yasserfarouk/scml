"""RL in bilateral worlds (one supplier, one consumer): environments, codec sizes, fast simulator and deployment."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot import bilateral_world
from scml.oneshot.agents import GreedyOneShotAgent, Placeholder
from scml.oneshot.agents.rand import NiceAgent
from scml.oneshot.context import BilateralContext
from scml.oneshot.rl import OpenNegotiationReward, make_rl_env
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv, fast_simulator_unsupported
from scml.oneshot.rl.fastsim.env import FastOneShotEnv
from scml.oneshot.rl.fastsim.market import FastMarket
from scml.oneshot.rl.fastsim.multi_env import FastOneShotMAEnv
from scml.oneshot.rl.marl import evaluate_single_factory, make_marl_env, rl_agent_params
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.selfplay import make_selfplay_env

from .test_fastsim import _check_replay_parity, _record_many

N_PRICES = 2 * BilateralContext().world_type.world_rules["price_band"] + 1  # type: ignore[attr-defined]
"""Prices per negotiation in the year's worlds (every price of the band)."""


def _slots(space) -> int:
    """Partner slots of a (quantity, price) action space."""
    return len(space.nvec) // 2


def _run_episode(env, seed: int = 0) -> int:
    env.reset(seed=seed)
    n, done = 0, False
    while not done:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
        n += 1
    return n


@pytest.mark.parametrize("side,slots", [("supplier", 1), ("consumer", 1), ("either", 2)])
@pytest.mark.parametrize("fast", [False, "auto"])
def test_single_agent_env(side, slots, fast):
    context = BilateralContext(side=side, n_steps=5)
    env = make_rl_env(context, fast=fast)
    assert isinstance(env, FastOneShotEnv if fast else OneShotEnv)
    assert _slots(env.action_space) == slots
    assert list(env.action_space.nvec[1::2]) == [N_PRICES] * slots
    assert _run_episode(env) > 0


def test_fast_auto_needs_fast_partners():
    assert fast_simulator_unsupported(BilateralContext(side="supplier")) is None
    assert fast_simulator_unsupported(BilateralContext(side="both")) is None
    context = BilateralContext(side="supplier", non_competitors=(NiceAgent,), n_steps=3)
    assert fast_simulator_unsupported(context) is not None
    assert isinstance(make_rl_env(context, fast="auto"), OneShotEnv)


@pytest.mark.parametrize("fast", [False, "auto"])
def test_marl_env_both_sides(fast):
    env = make_marl_env(BilateralContext(side="both", n_steps=4), fast=fast)
    assert isinstance(env, FastOneShotMAEnv if fast else OneShotMAEnv)
    assert env.possible_agents == ["agent_0", "agent_1"]
    assert all(_slots(env.action_space(a)) == 2 for a in env.possible_agents)
    obs, _ = env.reset(seed=0)
    assert set(obs) == {"agent_0", "agent_1"}
    for _ in range(200):
        actions = {a: env.action_space(a).sample() for a in env.agents}
        obs, _, terminated, truncated, _ = env.step(actions)
        if not env.agents or all(terminated.values()) or all(truncated.values()):
            break


@pytest.mark.parametrize("fast", [False, "auto"])
def test_selfplay_codec_is_sized_from_the_context(fast):
    context = BilateralContext(side="both", n_steps=4)
    env = make_selfplay_env(context=context, fast=fast)
    assert env.possible_agents == ["agent_0", "agent_1"]
    assert all(_slots(env.action_space(a)) == 2 for a in env.possible_agents)
    obs, _ = env.reset(seed=0)
    assert all(o.shape == env.observation_space(a).shape for a, o in obs.items())
    single = make_rl_env(context, opponents="self", fast=fast)
    assert _slots(single.action_space) == 2
    assert _run_episode(single) > 0


def test_std_env():
    from scml.std.context import BilateralStdContext
    from scml.std.rl.env import StdEnv

    env = make_rl_env(BilateralStdContext(side="supplier", n_steps=4), fast="auto")
    assert isinstance(env, StdEnv)
    assert _slots(env.action_space) == 1
    assert _run_episode(env) > 0


class _RandomModel:
    def __init__(self, space):
        self.space = space

    def predict(self, obs, deterministic=True):
        return self.space.sample(), None


def test_deployment_uses_the_model_on_its_side_only():
    supplier = BilateralContext(side="supplier", non_competitors=(GreedyOneShotAgent,), n_steps=4)
    params = rl_agent_params(_RandomModel(make_rl_env(supplier).action_space), context=supplier)
    assert evaluate_single_factory({"rl": params}, n_worlds=2, context=supplier)["rl"]["fallbacks"] == 0
    consumer = BilateralContext(side="consumer", non_competitors=(GreedyOneShotAgent,), n_steps=4)
    assert evaluate_single_factory({"rl": params}, n_worlds=2, context=consumer)["rl"]["fallbacks"] == 2
    # in a world made by the helper, with the RL agent as the supplier
    world = bilateral_world((OneShotRLAgent, params), GreedyOneShotAgent, n_steps=4)
    world.run()
    agent = world.agents[world.non_system_agent_ids[0]]._obj  # type: ignore[attr-defined]
    assert not agent.has_no_valid_model()


# ---------------------------------------------------------------------------------------------- fast simulator


@pytest.mark.parametrize("side", ["supplier", "consumer", "either", "both"])
@pytest.mark.parametrize("seed", [0, 1])
def test_fast_simulator_replays_bilateral_worlds(side, seed, monkeypatch):
    context = BilateralContext(side=side, n_steps=10)
    world, agents, mechanisms = _record_many(len(context.placeholder_types), seed, monkeypatch, context=context)
    _check_replay_parity(world, agents, mechanisms)


@pytest.mark.parametrize("side", ["supplier", "consumer", "both"])
def test_market_from_context_matches_the_world(side):
    context = BilateralContext(side=side, n_steps=6)
    random.seed(4)
    np.random.seed(4)
    market = FastMarket.from_context(context)
    random.seed(4)
    np.random.seed(4)
    world = context.world_type(**(context.world_params | context.make_config()), one_offer_per_step=False)
    expected = FastMarket.from_world(
        world,
        rl_ids=tuple(a for a in world.non_system_agent_ids if isinstance(world.agents[a]._obj, Placeholder)),  # type: ignore[attr-defined]
    )
    assert market.rl_indices == expected.rl_indices
    assert market.profiles == expected.profiles
    assert market.controller_types == expected.controller_types
    assert np.array_equal(market.catalog_prices, expected.catalog_prices)
    assert np.allclose(market.ex_qin, expected.ex_qin) and np.allclose(market.ex_qout, expected.ex_qout)


@pytest.mark.parametrize("side", ["supplier", "consumer"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_partners_decide_as_the_real_agents_in_bilateral_worlds(side, seed):
    """Each fast partner port runs next to the real agent (the partner of a Greedy factory) and must decide the same."""
    from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent

    from .test_fastsim import _CHECKED, INF, _Checks

    for partner in (GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent):
        random.seed(seed)
        np.random.seed(seed)
        context = BilateralContext(side=side, non_competitors=(partner,), n_steps=15)
        config = context.make_config()
        for p in config["agent_params"]:
            t = p.get("controller_type", None)
            if t is None:
                continue
            p["controller_type"] = _CHECKED.get(GreedyOneShotAgent if issubclass(t, Placeholder) else t, t)
        params = context.world_params | config
        params |= {"time_limit": INF, "neg_time_limit": INF, "neg_step_time_limit": INF, "neg_hidden_time_limit": INF}
        world = context.world_type(**params, one_offer_per_step=False)
        _Checks.n, _Checks.failures = 0, []
        world.run()
        assert _Checks.n > 20, (partner.__name__, _Checks.n)
        assert not _Checks.failures, f"{partner.__name__}: {len(_Checks.failures)} of {_Checks.n} differ, e.g. {_Checks.failures[:3]}"
        assert not any(world.invalid_offers.values()), dict(world.invalid_offers)


@pytest.mark.parametrize("fast", [True, False])
def test_open_negotiation_reward_pays_open_rounds_and_decays_to_the_default_reward(fast):
    context = BilateralContext(side="supplier", non_competitors=(GreedyOneShotAgent,), n_steps=3, repeat_world=True, world_seed=0)
    bonus, decay = 0.0005, 30

    def rewards(reward_function):
        """Offers the best price of the band all the time: negotiations stay open for many rounds."""
        env = make_rl_env(context, fast=fast, reward_function=reward_function)
        env.reset(seed=0)
        result, done = [], False
        while not done:
            _, r, done, _, _ = env.step(np.asarray([5, N_PRICES - 1]))
            result.append(r)
        return np.asarray(result)

    base, shaped = rewards(None), rewards(OpenNegotiationReward(bonus, decay))
    assert len(base) == len(shaped) > decay
    closing = np.flatnonzero(base)  # the profit of a day is paid by the step ending its negotiations
    assert 0 < len(closing) <= 3
    expected = bonus * np.maximum(0, 1 - np.arange(len(base)) / decay)
    expected[closing] = 0
    assert np.allclose(shaped - base, expected, atol=1e-9)
    with pytest.raises(ValueError, match="decay_steps"):
        OpenNegotiationReward(decay_steps=0)
