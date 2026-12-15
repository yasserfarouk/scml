"""WorldDriver and OneShotEnv's deployment timing: the policy is asked exactly as a deployed OneShotRLAgent asks it."""

from __future__ import annotations

import pickle
import random
import threading
import time

import numpy as np
import pytest

from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.driver import WorldDriver
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.observation import FlexibleObservationEncoder
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.single_price import make_single_price_context


def _deterministic_policy(space):
    nvec = np.asarray(space.nvec)

    def policy(obs):
        return (int(np.asarray(obs).sum() * 1000) + np.arange(len(nvec))) % nvec

    return policy


def _managers(context):
    return make_observation_encoder(context), make_action_decoder(context)


def _deployed_observations(context, seed, policy):
    """Observations a deployed OneShotRLAgent passes to its model, and its final score, in the seed's world."""
    seen = []

    def model(obs):
        seen.append(np.asarray(obs).tolist())
        return policy(obs)

    random.seed(seed)
    np.random.seed(seed)
    om, am = _managers(context)
    world, agents = context.generate(
        types=(OneShotRLAgent,), params=({"models": [model], "observation_encoders": [om], "action_decoders": [am]},)
    )
    world.mechanisms["negmas.sao.SAOMechanism"]["sync_calls"] = True
    world.run()
    return seen, agents[0].awi.current_score


@pytest.mark.parametrize(
    "context",
    [SupplierContext(n_steps=10), ConsumerContext(n_steps=10), make_single_price_context(SupplierContext, n_steps=10)],
    ids=["supplier", "consumer", "supplier-2027"],
)
def test_env_asks_the_policy_exactly_as_deployment(context):
    seed = 7
    om, am = _managers(context)
    env = OneShotEnv(am, om, context=context, extra_checks=False)
    policy = _deterministic_policy(env.action_space)
    random.seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset(seed=seed)
    start = env._agent.awi.current_score
    in_env, total, terminated = [np.asarray(obs).tolist()], 0.0, False
    while True:
        obs, reward, terminated, _, _ = env.step(policy(obs))
        total += reward
        if terminated:
            break
        in_env.append(np.asarray(obs).tolist())
    score = env._agent.awi.current_score
    deployed, deployed_score = _deployed_observations(context, seed, policy)
    assert len(in_env) == len(deployed)
    assert in_env == deployed
    assert score == pytest.approx(deployed_score)
    # the rewards add up to the change of the score over the episode (the last day included)
    assert total == pytest.approx(score - start)


@pytest.mark.parametrize("sync_calls", [True, False])
def test_slow_learner_does_not_change_the_episode(sync_calls):
    """Wall-clock limits are removed: a learner pausing between actions gets the same episode."""
    context = SupplierContext(n_steps=5, world_params={"time_limit": 0.5, "neg_step_time_limit": 0.01, "neg_time_limit": 0.05})

    def run(pause):
        om, am = _managers(context)
        env = OneShotEnv(am, om, context=context, extra_checks=False, sync_calls=sync_calls)
        policy = _deterministic_policy(env.action_space)
        obs, _ = env.reset(seed=3)
        trace, terminated = [], False
        while not terminated:
            if pause:
                time.sleep(pause)
            obs, r, terminated, _, _ = env.step(policy(obs))
            trace.append((np.asarray(obs).tolist(), r))
        return trace

    fast = run(0)
    assert run(0.02) == fast


def test_same_seed_same_episode():
    context = SupplierContext(n_steps=5)

    def run():
        om, am = _managers(context)
        env = OneShotEnv(am, om, context=context)
        rng = np.random.default_rng(0)
        obs, _ = env.reset(seed=11)
        trace, terminated = [np.asarray(obs).tolist()], False
        while not terminated:
            obs, r, terminated, _, _ = env.step(rng.integers(0, env.action_space.nvec))  # type: ignore[attr-defined]
            trace.append((np.asarray(obs).tolist(), r))
        return trace

    assert run() == run()


class _BrokenActionDecoder(FlexibleActionDecoder):
    def decode(self, awi, action):
        raise ZeroDivisionError("broken decode")


def test_agent_errors_reach_the_learner_even_when_the_world_isolates_them():
    context = make_single_price_context(SupplierContext, n_steps=5)  # 2027 worlds isolate agent exceptions
    om = make_observation_encoder(context)
    env = OneShotEnv(_BrokenActionDecoder(context), om, context=context, extra_checks=False)
    obs, _ = env.reset(seed=1)
    with pytest.raises(ZeroDivisionError, match="broken decode"):
        env.step(env.action_space.sample())
    env.close()


@pytest.mark.parametrize("sync_calls", [True, False])
def test_close_mid_episode_stops_the_world_thread(sync_calls):
    context = SupplierContext(n_steps=50)
    om, am = _managers(context)
    env = OneShotEnv(am, om, context=context, sync_calls=sync_calls)
    before = threading.active_count()
    env.reset(seed=2)
    env.step(env.action_space.sample())
    assert threading.active_count() == before + 1
    env.close()
    assert threading.active_count() == before
    # a new episode works after closing, and reset closes the previous one
    env.reset(seed=3)
    env.reset(seed=4)
    assert threading.active_count() == before + 1
    env.close()


def test_env_pickles_before_reset_and_runs_after_unpickling():
    context = SupplierContext(n_steps=5)
    om, am = _managers(context)
    env = pickle.loads(pickle.dumps(OneShotEnv(am, om, context=context)))
    obs, _ = env.reset(seed=0)
    with pytest.raises(TypeError):
        pickle.dumps(env)
    terminated = False
    while not terminated:
        obs, _, terminated, _, _ = env.step(env.action_space.sample())


def test_driver_serves_several_controlled_agents():
    context = ANACOneShotContext(n_steps=5, placeholder_types=(OneShotRLAgent, OneShotRLAgent))
    random.seed(0)
    np.random.seed(0)

    def params():
        om, am = FlexibleObservationEncoder(context), FlexibleActionDecoder(context)
        return {"models": [None], "observation_encoders": [om], "action_decoders": [am]}

    world, agents = context.generate(types=(OneShotRLAgent, OneShotRLAgent), params=(params(), params()))
    ids = [a.id for a in agents]
    driver = WorldDriver(world, ids)
    space = agents[0]._action_decoders[0].make_space()
    counts = dict.fromkeys(ids, 0)
    request = driver.next_request()
    while request is not None:
        aid, obs = request
        assert driver.pending == aid
        assert agents[ids.index(aid)]._obs_encoders[0].make_space().contains(obs)
        counts[aid] += 1
        driver.respond(aid, space.sample())
        request = driver.next_request()
    assert driver.finished and world.current_step == world.n_steps
    assert all(c > 0 for c in counts.values())
    driver.close()


def test_driver_rejects_agents_that_are_not_rl_agents():
    context = SupplierContext(n_steps=5)
    world, agents = context.generate(types=(GreedyOneShotAgent,))
    with pytest.raises(ValueError, match="not a OneShotRLAgent"):
        WorldDriver(world, [agents[0].id])


def test_env_rejects_non_rl_agent_types_with_deployment_timing():
    context = SupplierContext()
    om, am = _managers(context)
    with pytest.raises(ValueError, match="deployment_timing"):
        OneShotEnv(am, om, context=context, agent_type=GreedyOneShotAgent)
    OneShotEnv(am, om, context=context, agent_type=GreedyOneShotAgent, deployment_timing=False)
