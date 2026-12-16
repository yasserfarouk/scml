"""The default RL setup trains in bilateral worlds and its deployments make no invalid offers."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import BilateralContext
from scml.oneshot.rl import make_rl_env
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.common import model_wrapper
from scml.oneshot.rl.marl import _default_codec, deployment_context
from scml.oneshot.rl.onesided import make_onesided_codec

sb3 = pytest.importorskip("stable_baselines3")


def _codec(context, codec: str):
    return make_onesided_codec(context) if codec == "onesided" else _default_codec(context, {}, {})


def _deployed_score(policy, context, codec: str) -> tuple[float, int, bool]:
    """Score, invalid offers and whether the model was used, in one real world of `context`."""
    obs, act = _codec(deployment_context(context), codec)
    params = {"models": [policy], "observation_encoders": [obs], "action_decoders": [act]}
    random.seed(1)
    np.random.seed(1)
    world, (agent,) = context.generate(types=(OneShotRLAgent,), params=(params,))
    world.run()
    return float(world.scores()[agent.id]), len(world.invalid_offers.get(agent.id, [])), not agent.has_no_valid_model()


@pytest.mark.parametrize("side", ["supplier", "consumer"])
@pytest.mark.parametrize("codec", ["default", "onesided"])
def test_ppo_learns_a_repeated_bilateral_world(side, codec):
    context = BilateralContext(side=side, non_competitors=(GreedyOneShotAgent,), n_steps=10, repeat_world=True, world_seed=0)
    obs, act = _codec(context, codec)
    env = make_rl_env(context, fast="auto", observation_encoder=obs, action_decoder=act)
    untrained = sb3.PPO("MlpPolicy", env, seed=0)
    before, _, used = _deployed_score(model_wrapper(untrained, deterministic=False), context, codec)
    assert used
    model = sb3.PPO("MlpPolicy", env, seed=0).learn(6000)
    after, invalid, used = _deployed_score(model_wrapper(model, deterministic=True), context, codec)
    assert used, "the deployed agent fell back instead of using its model"
    assert invalid == 0, f"{invalid} invalid offers"
    assert after > before + 0.03, f"trained {after:.3f} vs untrained {before:.3f}"


def _rewards(env, price_index: int, seed: int) -> np.ndarray:
    """Rewards of one episode always offering the quantity both sides need at one price index of the band (0: the lowest)."""
    env.reset(seed=seed)
    rewards, done = [], False
    while not done:
        awi = env.unwrapped.sim.rl_awi
        quantity = min(awi.needed_sales, awi.exogenous_contract_summary[-1][0])  # not more than the buyer needs
        _, r, done, _, _ = env.step(np.asarray([quantity, price_index]))
        rewards.append(r)
    return np.asarray(rewards)


def test_benchmark_discount_does_not_reward_closing_at_the_worst_price():
    """A step is a negotiation round: discounting by 0.99 per round makes the policy with the lower score look better."""
    path = Path(__file__).parents[2] / "benchmarks" / "bilateral_rl.py"
    spec = importlib.util.spec_from_file_location("bilateral_rl_benchmark", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    context = benchmark._context("supplier", "repeat", 2027, 20)
    env = make_rl_env(context, fast=True)

    def value(rewards, gamma):
        return float((rewards * gamma ** np.arange(len(rewards))).sum())

    close, hold = _rewards(env, 0, seed=0), _rewards(env, 2, seed=0)
    assert len(close) < 40 < 300 < len(hold)  # one round a day against most rounds of every day
    assert hold.sum() > close.sum() + 0.05 > 0.05  # the score: the undiscounted sum
    assert value(hold, benchmark.PPO_GAMMA) > value(close, benchmark.PPO_GAMMA) + 0.05
    assert value(hold, 0.99) < value(close, 0.99)  # what stable-baselines3's default discount optimizes
