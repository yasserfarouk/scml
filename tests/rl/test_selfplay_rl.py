"""Tests of self-play RL training (scml.oneshot.rl.selfplay): every factory controlled, frozen snapshots, evaluation."""

from __future__ import annotations

import pickle
import random

import numpy as np
import pytest

from scml.oneshot.rl.env import make_rl_env
from scml.oneshot.rl.marl import make_marl_env, rl_agent_params
from scml.oneshot.rl.selfplay import (
    FrozenPolicy,
    OpponentPool,
    SelfPlayMAEnv,
    SelfPlaySingleEnv,
    SelfPlayTrainingContext,
    make_selfplay_env,
    reward_weight,
    rl_competitor,
    sample_size,
    selfplay_codec,
    selfplay_sizes,
)
from scml.placement import agent_levels
from scml.selfplay import selfplay_config, selfplay_configs, selfplay_world, selfplay_world_size, selfplay_world_type

N_STEPS = 4

# 2027 OneShot factories per level (both levels) as the self-play generator uses them
N_PER_LEVEL = selfplay_world_size("oneshot", 2027)[0]
ONESHOT_SIZES = [(N_PER_LEVEL, N_PER_LEVEL), (N_PER_LEVEL - 1, N_PER_LEVEL), (N_PER_LEVEL, N_PER_LEVEL - 1)]
"""Two-level world structures with different numbers of partners per side."""


def _episode(env, seed: int = 0, policy=None):
    """Runs one episode with random (or policy) actions for every agent; returns (steps, summed rewards, infos)."""
    obs, infos = env.reset(seed=seed)
    totals = dict.fromkeys(env.possible_agents, 0.0)
    n = 0
    while env.agents:
        actions = {k: (env.action_space(k).sample() if policy is None else policy(obs[k])) for k in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        for k in env.possible_agents:
            assert env.observation_space(k).contains(obs[k])
            totals[k] += rewards[k]
        assert not any(truncs.values())
        n += 1
    assert all(terms.values())
    return n, totals, infos


# ---------------------------------------------------------------------------------------------- sizes and context


def test_sizes_cover_the_generator_range():
    assert selfplay_sizes("oneshot") == [(N_PER_LEVEL, N_PER_LEVEL)]
    lo = N_PER_LEVEL - 1
    explicit = selfplay_sizes("oneshot", lo, N_PER_LEVEL)
    assert set(explicit) == {(a, b) for a in range(lo, N_PER_LEVEL + 1) for b in range(lo, N_PER_LEVEL + 1)}
    std = selfplay_sizes("std")
    assert {len(s) for s in std} == {2, 3, 4}
    assert len(std) == 9 + 27 + 81
    assert sample_size(3) == sample_size(3)
    assert sample_size(3, "std") in std
    with pytest.raises(ValueError):
        selfplay_sizes("unknown")


def test_reward_weights():
    assert reward_weight("own") == 0.0
    assert reward_weight("mean") == 1.0
    assert reward_weight(0.25) == 0.25
    for bad in ("best", 1.5, -0.1):
        with pytest.raises(ValueError):
            reward_weight(bad)


@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_training_context_uses_the_selfplay_generator(track):
    size = (4, 5) if track == "oneshot" else (4, 5, 4)
    context = SelfPlayTrainingContext(agents_per_level=size, track=track, n_steps=N_STEPS)
    assert context.world_type is selfplay_world_type(track, 2027)
    assert context.non_competitors == ()
    np.random.seed(1)
    world, agents = context.generate()
    assert tuple(np.bincount(agent_levels(world))) == size
    assert len(agents) == sum(size) and world.n_steps == N_STEPS
    # the same seed gives the evaluation's config with the size pinned
    config = selfplay_config(7, track, n_steps=N_STEPS, agents_per_level=size)
    assert tuple(np.bincount(agent_levels(config))) == size
    again = selfplay_config(7, track, n_steps=N_STEPS, agents_per_level=size)
    assert pickle.dumps(config["profiles"]) == pickle.dumps(again["profiles"])
    # generation does not change negmas' global seed (unseeded environments stay unseeded)
    from negmas.helpers.rand import get_seed

    before = get_seed()
    context.make_config()
    assert get_seed() == before
    # generation does not reset the caller's random sequence
    np.random.seed(5)
    random.seed(5)
    context.make_config()
    a, b = np.random.rand(), random.random()
    np.random.seed(5)
    random.seed(5)
    np.random.randint(0, 2**31 - 1)  # what make_config draws
    assert (a, b) == (np.random.rand(), random.random())


def test_selfplay_configs_unchanged_by_pinning_option():
    """Existing evaluation configs do not depend on the new agents_per_level option."""
    first = selfplay_configs(2, "oneshot", n_steps=N_STEPS, seed=3)
    second = selfplay_configs(2, "oneshot", n_steps=N_STEPS, seed=3)
    assert [c["info"]["selfplay_hash"] for c in first] == [c["info"]["selfplay_hash"] for c in second]


# ---------------------------------------------------------------------------------------------- all-factory MARL


@pytest.mark.parametrize(
    "track,fast,size",
    [("oneshot", True, s) for s in ONESHOT_SIZES] + [("oneshot", False, s) for s in ONESHOT_SIZES] + [("std", False, (4, 4, 5))],
)
def test_all_factories_controlled(track, fast, size):
    env = make_marl_env(control="all", track=track, fast=fast, n_steps=N_STEPS, agents_per_level=size)
    assert isinstance(env, SelfPlayMAEnv)
    assert env.possible_agents == [f"agent_{i}" for i in range(sum(size))]
    n, totals, infos = _episode(env, seed=0)
    assert n > 0
    assert env.world_size == size
    if fast:
        assert type(env.inner).__name__ == "FastOneShotMAEnv"
        sim = env.inner.sim
        assert sim.market.n_agents == sum(size) and len(sim.market.rl_indices) == sum(size)
        assert all(p is None for p in sim.partners)  # no built-in partner
    else:
        world = env.world
        assert len(world.non_system_agent_ids) == sum(size)
        assert {a.id for a in env.controlled_agents.values()} == set(world.non_system_agent_ids)
        levels = [infos[k]["level"] for k in env.possible_agents]
        assert levels == sorted(levels)  # keys in level order
    # spaces are those of a deployed agent
    obs, act = selfplay_codec(track)
    assert repr(env.observation_space("agent_0")) == repr(obs.make_space())
    assert repr(env.action_space("agent_0")) == repr(act.make_space())


def test_fixed_size_is_drawn_from_the_range_by_default():
    env = make_selfplay_env(fast=True, n_steps=N_STEPS, size_seed=11)
    assert env.sizes == [sample_size(11)]
    assert env.sizes[0] in selfplay_sizes()


@pytest.mark.parametrize("fast", [True, False])
def test_padded_mode(fast):
    lo = N_PER_LEVEL - 1
    env = make_selfplay_env(fast=fast, pad=True, n_steps=N_STEPS, min_factories_per_level=lo, max_factories_per_level=N_PER_LEVEL)
    assert len(env.possible_agents) == 2 * N_PER_LEVEL
    seen = set()
    for seed in range(6):
        _, totals, infos = _episode(env, seed=seed)
        size = env.world_size
        seen.add(size)
        padding = env.padding_agents
        assert len(padding) == 2 * N_PER_LEVEL - sum(size)
        for k in padding:
            assert infos[k]["padding"] and not infos[k]["active"]
            assert totals[k] == 0.0
    assert len(seen) > 1


def test_padded_env_works_with_supersuit_vector_env():
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.marl import make_sb3_vec_env

    venv = make_sb3_vec_env(n_envs=1, control="all", fast=True, pad=True, n_steps=N_STEPS)
    assert venv.num_envs == 2 * N_PER_LEVEL
    venv.seed(0)
    venv.reset()
    episodes = 0
    for _ in range(2000):
        _, _, dones, _ = venv.step(np.stack([venv.action_space.sample() for _ in range(venv.num_envs)]))
        episodes += bool(dones.all())
        if episodes >= 3:
            break
    assert episodes >= 3
    venv.close()


@pytest.mark.parametrize("size", ONESHOT_SIZES)
@pytest.mark.parametrize("reward", ["own", "mean", 0.5])
def test_rewards(reward, size):
    own_env = make_selfplay_env(fast=True, n_steps=N_STEPS, agents_per_level=size)
    env = make_selfplay_env(fast=True, n_steps=N_STEPS, agents_per_level=size, reward=reward)
    w = reward_weight(reward)
    obs, infos = env.reset(seed=3)
    own_env.reset(seed=3)
    rng = np.random.default_rng(0)
    while env.agents:
        actions = {k: rng.integers(0, env.action_space(k).nvec) for k in env.agents}
        _, rewards, _, _, infos = env.step(actions)
        _, own, _, _, _ = own_env.step(actions)
        mean = np.mean([own[k] for k in env.possible_agents])
        for k in env.possible_agents:
            assert infos[k]["own_reward"] == pytest.approx(own[k])
            assert rewards[k] == pytest.approx((1 - w) * own[k] + w * mean)


def test_control_all_rejects_an_unknown_control():
    with pytest.raises(ValueError):
        make_marl_env(control="several")


# ---------------------------------------------------------------------------------------------- contextual self-play


def _all_factories_context(track: str, size: tuple[int, ...]):
    from scml.oneshot.world import SCML2027OneShotWorld
    from scml.placement import AllFactoriesContext
    from scml.std.world import SCML2027StdWorld

    world_type = SCML2027OneShotWorld if track == "oneshot" else SCML2027StdWorld
    return AllFactoriesContext(agents_per_level=size, world_type=world_type, generate_kwargs={"n_steps": N_STEPS})


@pytest.mark.parametrize(
    "track,fast,size",
    [("oneshot", True, s) for s in ONESHOT_SIZES] + [("oneshot", False, s) for s in ONESHOT_SIZES] + [("std", False, (4, 4, 4))],
)
def test_contextual_selfplay_controls_every_factory_of_the_context(track, fast, size):
    from scml.oneshot.rl.selfplay import context_size

    context = _all_factories_context(track, size)
    assert context_size(context) == size
    # the track comes from the context (track= is ignored), as in make_marl_env
    env = make_marl_env(context, control="all", fast=fast)
    assert isinstance(env, SelfPlayMAEnv)
    assert env.possible_agents == [f"agent_{i}" for i in range(sum(size))]
    n, _, _ = _episode(env, seed=0)
    assert n > 0
    assert env.world_size == size
    if fast:
        assert type(env.inner).__name__ == "FastOneShotMAEnv"
    else:
        world = env.world
        assert world.n_steps == N_STEPS  # the context's worlds, not the tournament generator's
        assert len(world.non_system_agent_ids) == sum(size)
        assert {a.id for a in env.controlled_agents.values()} == set(world.non_system_agent_ids)
    obs, act = selfplay_codec(track)
    assert repr(env.observation_space("agent_0")) == repr(obs.make_space())
    assert repr(env.action_space("agent_0")) == repr(act.make_space())


def test_contextual_selfplay_with_builtin_agents():
    from scml.oneshot.rl.marl import make_marl_context
    from scml.oneshot.rl.selfplay import context_size

    context = make_marl_context(3, 2027, n_steps=N_STEPS)
    assert context_size(context) == (3,)
    env = make_rl_env(context, opponents="self", pool_size=2)
    assert isinstance(env, SelfPlaySingleEnv)
    assert env.env.possible_agents == ["agent_0", "agent_1", "agent_2"]
    calls = []

    def frozen(obs):
        calls.append(obs)
        return np.zeros(env.action_space.shape, dtype=np.int64)

    env.set_opponents(frozen)
    seats = set()
    for seed in range(6):
        obs, _ = env.reset(seed=seed)
        seats.add(env.agent)
        world = env.env.world
        controlled = {a.id for a in env.env.controlled_agents.values()}
        assert len(controlled) == 3 and len(world.non_system_agent_ids) > 3  # built-in agents run the others
        done = False
        while not done:
            obs, reward, done, truncated, info = env.step(env.action_space.sample())
    assert calls, "the frozen opponents were never asked"
    assert len(seats) > 1


def test_contextual_selfplay_rejects_invalid_arguments():
    from scml.oneshot.rl.marl import make_marl_context
    from scml.oneshot.world import SCML2024OneShotWorld
    from scml.placement import AllFactoriesContext

    context = make_marl_context(2, 2027, n_steps=N_STEPS)
    for kwargs in ({"n_steps": 5}, {"agents_per_level": (4, 4)}, {"pad": True}, {"n_processes": 2}, {"tournament_kwargs": {"a": 1}}):
        with pytest.raises(ValueError, match="explicit context"):
            make_selfplay_env(context=context, **kwargs)
    with pytest.raises(ValueError, match="explicit context"):
        make_marl_env(context, control="all", n_steps=5)
    # the default codec of 2027 follows its price band: a multi-price context needs the matching year
    old = AllFactoriesContext(agents_per_level=(4, 4), world_type=SCML2024OneShotWorld, generate_kwargs={"n_steps": N_STEPS})
    with pytest.raises(ValueError, match="several prices per negotiation"):
        make_selfplay_env(context=old)
    env = make_selfplay_env(context=old, year=2024)
    assert _episode(env, seed=0)[0] > 0
    # more partners than the default codec has slots: accepted, partners share slots, with a warning
    from scml.oneshot.rl.common import _WARNED, GroupingWarning

    _WARNED.clear()
    big = _all_factories_context("oneshot", (4, 10))
    with pytest.warns(GroupingWarning, match=r"10 factories per level .* slots"):
        make_selfplay_env(context=big)


def test_train_selfplay_single_with_a_context():
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.selfplay import train_selfplay_single

    context = _all_factories_context("oneshot", (4, 4))
    model = train_selfplay_single(128, refresh_every=1, context=context, fast=True, algorithm_params={"n_steps": 64, "batch_size": 64})
    assert model.num_timesteps >= 128


# ---------------------------------------------------------------------------------------------- single learner


def test_frozen_policy_and_pool():
    calls = []

    def a(obs):
        calls.append("a")
        return obs

    pool = OpponentPool(max_size=2, latest_probability=1.0)
    rng = np.random.default_rng(0)
    assert pool.sample(rng) is None
    pool.add(a)
    pool.add(lambda obs: obs)
    pool.add(a)
    assert len(pool) == 2 and pool.n_added == 3
    assert pool.sample(rng) is a
    league = OpponentPool(max_size=3, latest_probability=0.0)
    for f in ("x", "y", "z"):
        league.add(FrozenPolicy(lambda obs, f=f: f))
    assert {league.sample(rng)(None) for _ in range(30)} == {"x", "y"}
    with pytest.raises(ValueError):
        OpponentPool(max_size=0)


@pytest.mark.parametrize("track,fast", [("oneshot", True), ("oneshot", False), ("std", False)])
def test_single_learner_env(track, fast):
    env = make_rl_env(opponents="self", fast=fast, track=track, n_steps=N_STEPS)
    assert isinstance(env, SelfPlaySingleEnv)
    calls = []

    def frozen(obs):
        calls.append(obs)
        return np.zeros(env.action_space.shape, dtype=np.int64)

    env.set_opponents(frozen)
    seats = set()
    for seed in range(4):
        obs, _ = env.reset(seed=seed)
        seats.add(env.agent)
        assert env.observation_space.contains(obs)
        done = False
        while not done:
            obs, reward, done, truncated, info = env.step(env.action_space.sample())
            assert not truncated
    assert calls, "the frozen opponents were never asked"
    assert len(seats) > 1
    with pytest.raises(ValueError):
        make_rl_env(opponents="others")


def test_single_learner_env_passes_gymnasium_checks():
    from gymnasium.utils.env_checker import check_env

    check_env(make_rl_env(opponents="self", fast=True, n_steps=N_STEPS), skip_render_check=True)


def test_snapshot_refresh_with_sb3():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import A2C
    from stable_baselines3.common.vec_env import DummyVecEnv

    from scml.oneshot.rl.selfplay import SelfPlayCallback, make_selfplay_single_env

    venv = DummyVecEnv([lambda: make_selfplay_single_env(fast=True, n_steps=N_STEPS, pool_size=3)] * 2)
    model = A2C("MlpPolicy", venv, n_steps=8, seed=0)
    callback = SelfPlayCallback(refresh_every=2)
    model.learn(64, callback=callback)
    n_rollouts = callback.n_rollouts
    assert n_rollouts >= 4
    assert callback.n_refreshes == 1 + n_rollouts // 2
    pools = venv.get_attr("opponents")
    assert all(p.n_added == callback.n_refreshes and len(p) == min(3, callback.n_refreshes) for p in pools)
    # snapshots are frozen copies: training on does not change them
    snapshot = pools[0].snapshots[-1]
    obs = venv.observation_space.sample()
    before = snapshot(obs).copy()
    params = [p.detach().clone() for p in snapshot.policy.parameters()]
    model.learn(64, callback=SelfPlayCallback(refresh_every=1000))
    assert all((a == b).all() for a, b in zip(params, snapshot.policy.parameters(), strict=True))
    assert (snapshot(obs) == before).all()


@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_train_selfplay_single(track):
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.selfplay import train_selfplay_single

    model = train_selfplay_single(256, refresh_every=1, track=track, n_steps=N_STEPS, algorithm_params={"n_steps": 64, "batch_size": 64})
    assert model.num_timesteps >= 256


@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_train_selfplay_policy(track):
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.selfplay import train_selfplay_policy

    model = train_selfplay_policy(
        512, track=track, n_steps=N_STEPS, fast="auto", reward=0.5, algorithm_params={"n_steps": 16, "batch_size": 64}
    )
    assert model.num_timesteps >= 512
    obs, act = selfplay_codec(track)
    assert repr(model.observation_space) == repr(obs.make_space())


# ---------------------------------------------------------------------------------------------- evaluation hooks


class _Seeded:
    """A picklable random policy (the evaluation may run it in worker processes)."""

    def __init__(self, nvec):
        self.nvec = np.asarray(nvec)
        self.rng = np.random.default_rng(0)

    def __call__(self, obs):
        return self.rng.integers(0, self.nvec)


@pytest.mark.parametrize("track", ["oneshot", "std"])
def test_rl_competitor_runs_in_every_factory_without_fallback(track):
    _, act = selfplay_codec(track)
    agent_type, params = rl_competitor(_Seeded(act.make_space().nvec), track=track)
    pickle.loads(pickle.dumps(params))
    for config in selfplay_configs(2, track, n_steps=N_STEPS, seed=5):
        world = selfplay_world(config, agent_type, params)
        world.run()
        agents = [world.agents[aid]._obj for aid in world.non_system_agent_ids]
        assert all(type(a) is agent_type for a in agents)
        assert not any(a.has_no_valid_model() for a in agents)
        assert world.negotiated_contract_records, "RL factories never agreed on anything"


def test_trained_model_as_selfplay_competitor():
    """A trained model in the self-play evaluation, in parallel worker processes, next to a built-in agent."""
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.marl import evaluate_single_factory
    from scml.oneshot.rl.selfplay import evaluate_selfplay, train_selfplay_policy
    from scml.selfplay import selfplay_evaluation

    model = train_selfplay_policy(256, n_steps=N_STEPS, fast=True, algorithm_params={"n_steps": 16, "batch_size": 64})
    results = evaluate_selfplay(
        {"policy": model, "greedy": "GreedyOneShotAgent"}, n_configs=2, n_steps=N_STEPS, seed=1, parallelism="parallel:2", isolation="check"
    )
    assert results.competitors == ["policy", "greedy"]
    w = results.worlds
    assert len(w) == 4 and not w["error"].astype(bool).any()
    assert (w["n_rl_fallbacks"] == 0).all()
    assert results.summary()["n_rl_fallbacks"].tolist() == [0.0, 0.0]
    # the same through the plain API, two RL competitors told apart by name
    t, p = rl_competitor(model)
    named = selfplay_evaluation(
        [t, t], competitor_params=[p, p], competitor_names=["a", "b"], n_configs=1, n_steps=N_STEPS, seed=1, parallelism="serial"
    )
    assert named.competitors == ["a", "b"]
    with pytest.raises(ValueError):
        selfplay_evaluation([t], competitor_params=[p], competitor_names=["a", "b"], n_configs=1)
    # and the normal tournament view keeps working
    scores = evaluate_single_factory({"policy": rl_agent_params(model)}, n_worlds=1, n_steps=N_STEPS)
    assert scores["policy"]["fallbacks"] == 0
