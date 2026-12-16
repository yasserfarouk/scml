"""Policies stored as plain arrays (`scml.oneshot.rl.pretrained`) and the built-in `PretrainedRLOneShotAgent`."""

from __future__ import annotations

import random

import numpy as np
import pytest
from gymnasium import spaces

from scml.oneshot import bilateral_world
from scml.oneshot.agents import GreedyOneShotAgent, PretrainedRLOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.rl.pretrained import PRETRAINED_DIR, MLPPolicy, export_policy, load_policy, train_default_policy
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld

RECORD: dict[str, list] = {}
"""agent id -> [policy calls, used its policy (did not fall back)]"""


class RecordingPretrainedAgent(PretrainedRLOneShotAgent):
    def init(self):
        super().init()
        record = RECORD.setdefault(self.id, [0, not self.has_no_valid_model()])

        def counted(model):
            def call(obs):
                record[0] += 1
                return model(obs)

            return call

        self._models = [counted(m) for m in self._models]


def _random_policy(obs_space, action_space, squash=False, hidden=(8, 8), seed=0):
    rng = np.random.default_rng(seed)
    n_in = int(np.sum(obs_space.nvec)) if isinstance(obs_space, spaces.MultiDiscrete) else int(np.prod(obs_space.shape))
    n_out = int(np.sum(action_space.nvec)) if isinstance(action_space, spaces.MultiDiscrete) else int(np.prod(action_space.shape))
    sizes = [n_in, *hidden, n_out]
    weights = [(rng.normal(size=(b, a)), rng.normal(size=b)) for a, b in zip(sizes[:-1], sizes[1:], strict=False)]
    return MLPPolicy(weights, "tanh", obs_space, action_space, squash=squash, meta={"note": "random"})


@pytest.mark.parametrize("squash", [False, True])
@pytest.mark.parametrize("discrete", [False, True])
def test_mlp_policy_round_trip_and_actions_in_space(tmp_path, discrete, squash):
    if discrete:
        obs_space, action_space = spaces.MultiDiscrete([3, 4, 5]), spaces.MultiDiscrete([4, 6])
    else:
        obs_space = spaces.Box(0.0, 1.0, (5,), dtype=np.float32)
        action_space = spaces.Box(0.0, 1.0, (3,), dtype=np.float32)
    p = _random_policy(obs_space, action_space, squash=squash)
    q = MLPPolicy.load(p.save(tmp_path / "p"))
    assert q.meta == {"note": "random"} and q.n_parameters == p.n_parameters
    for _ in range(20):
        obs = obs_space.sample()
        a = q(obs)
        assert action_space.contains(a), a
        assert np.array_equal(a, p(obs))


def test_multidiscrete_observations_are_one_hot():
    p = _random_policy(spaces.MultiDiscrete([2, 3]), spaces.MultiDiscrete([2]))
    assert p.preprocess(np.asarray([1, 2])).tolist() == [0, 1, 0, 0, 1]


def test_exported_policy_acts_as_the_stable_baselines3_model(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    from scml.oneshot.rl.env import make_rl_env

    for algo, continuous in ((sb3.PPO, False), (sb3.SAC, True)):
        codec = {"continuous": continuous}
        env = make_rl_env(fast=True, n_steps=10, observation_encoder_params=codec, action_decoder_params=codec)
        kw = {"n_steps": 64, "batch_size": 32} if algo is sb3.PPO else {"learning_starts": 10}
        model = algo("MlpPolicy", env, seed=0, policy_kwargs={"net_arch": [16, 16]}, **kw)
        model.learn(130)
        policy = MLPPolicy.load(export_policy(model, tmp_path / algo.__name__).save(tmp_path / algo.__name__))
        obs, _ = env.reset(seed=1)
        for _ in range(50):
            expected = model.predict(obs, deterministic=True)[0]
            assert np.allclose(policy(obs), expected, atol=1e-5)
            obs, _, terminated, truncated, _ = env.step(expected)
            if terminated or truncated:
                obs, _ = env.reset()


def test_train_default_policy_records_its_codec(tmp_path):
    pytest.importorskip("stable_baselines3")
    p = train_default_policy(
        tmp_path / "p.npz", timesteps=256, n_envs=1, n_days=(5, 5), net_arch=(8,), subprocess=False, n_steps=128, batch_size=64
    )
    assert (tmp_path / "p.npz").exists()
    assert p.meta["observation_encoder"]["max_group_size"] == 1
    assert p.meta["action_decoder"]["continuous"] is False
    assert p.meta["recipe"]["algo"] == "PPO"
    PretrainedRLOneShotAgent(policy=tmp_path / "p.npz")  # the recorded codec reproduces the policy's spaces


SHIPPED = sorted(PRETRAINED_DIR.glob("*.npz"))
needs_shipped = pytest.mark.skipif(not SHIPPED, reason="no policy is shipped with scml yet")


@needs_shipped
def test_shipped_policies_are_small_and_load():
    files = sorted(PRETRAINED_DIR.glob("*.npz"))
    assert files, "no policy shipped with scml"
    for f in files:
        assert f.stat().st_size < 1_000_000, f
        p = load_policy(f.stem)
        assert p.meta["observation_encoder"] and p.meta["action_decoder"] and p.meta["recipe"] and p.meta["context"]
        PretrainedRLOneShotAgent(policy=p)  # raises if the pinned codec does not give the policy's spaces


def test_unknown_policy_name_fails_loudly():
    with pytest.raises(FileNotFoundError, match="shipped"):
        load_policy("no_such_policy")


@pytest.fixture(scope="module")
def tiny_policy(tmp_path_factory):
    """A tiny default-codec policy trained here (the agent's plumbing does not need a good one; it plays at every level)."""
    pytest.importorskip("stable_baselines3")
    path = tmp_path_factory.mktemp("policy") / "tiny.npz"
    train_default_policy(path, timesteps=256, n_envs=1, n_days=(5, 5), net_arch=(8,), subprocess=False, n_steps=128, batch_size=64)
    return str(path)


@pytest.mark.parametrize("seed", range(3))
def test_pretrained_agent_runs_its_policy_in_2027_worlds(seed, tiny_policy):
    RECORD.clear()
    random.seed(seed)
    np.random.seed(seed)
    world = SCML2027OneShotWorld(
        **SCML2027OneShotWorld.generate(
            [GreedyOneShotAgent, RecordingPretrainedAgent], agent_params=[{}, {"controller_params": {"policy": tiny_policy}}], n_steps=10
        ),
        ignore_agent_exceptions=False,
    )
    world.run()
    assert RECORD
    for aid, (calls, valid) in RECORD.items():
        assert valid, f"{aid} fell back"
        assert calls > 0, f"{aid} never called its policy"


def test_pretrained_agent_falls_back_in_multi_price_worlds(tiny_policy):
    RECORD.clear()
    random.seed(0)
    np.random.seed(0)
    world = SCML2024OneShotWorld(
        **SCML2024OneShotWorld.generate(
            [GreedyOneShotAgent, RecordingPretrainedAgent], agent_params=[{}, {"controller_params": {"policy": tiny_policy}}], n_steps=5
        ),
        ignore_agent_exceptions=False,
    )
    world.run()
    assert world.current_step == 5
    assert RECORD and all(calls == 0 for calls, _ in RECORD.values())


def _run_default_agent(world_type, seed, n_steps=20, **kwargs):
    RECORD.clear()
    random.seed(seed)
    np.random.seed(seed)
    world = world_type(
        **world_type.generate([GreedyOneShotAgent, RecordingPretrainedAgent], n_steps=n_steps, **kwargs), ignore_agent_exceptions=False
    )
    world.run()
    assert world.current_step == n_steps
    levels = {aid: world.agents[aid].awi.level for aid in RECORD}
    return {aid: (levels[aid], calls, valid) for aid, (calls, valid) in RECORD.items()}


@needs_shipped
@pytest.mark.parametrize("seed", range(3))
def test_default_agent_buys_and_sells_with_its_policies(seed):
    """The shipped buyer runs every last-level factory and the shipped seller every first-level one."""
    from scml.oneshot.agents.rl import DEFAULT_POLICIES

    assert DEFAULT_POLICIES[:2] == ("oneshot_2027_buyer", "oneshot_2027_seller")
    record = _run_default_agent(SCML2027OneShotWorld, seed)
    levels = {level for level, _, _ in record.values()}
    assert levels == {0, 1}, f"seed {seed} did not put the agent at both levels"
    for aid, (level, calls, valid) in record.items():
        assert valid and calls > 0, f"{aid} (level {level}) did not use its policy"
    assert [p.meta["role"] for p in PretrainedRLOneShotAgent().policies] == ["buyer", "seller"] * 2
    assert [p.meta["codec"] for p in PretrainedRLOneShotAgent().policies] == ["onesided"] * 2 + ["bilateral"] * 2


@needs_shipped
def test_each_level_runs_its_own_policy():
    world = SCML2027OneShotWorld(
        **SCML2027OneShotWorld.generate([PretrainedRLOneShotAgent], n_steps=3, random_agent_types=False), ignore_agent_exceptions=False
    )
    world.run()
    roles = {"seller": 0, "buyer": 1}
    agents = [a for a in world.agents.values() if isinstance(getattr(a, "_obj", None), PretrainedRLOneShotAgent)]
    assert {a.awi.level for a in agents} == {0, 1}
    for a in agents:
        assert roles[a._obj.policies[a._obj._valid_index].meta["role"]] == a.awi.level


@needs_shipped
def test_default_agent_falls_back_in_multi_price_worlds():
    record = _run_default_agent(SCML2024OneShotWorld, 0, n_steps=5)
    assert record and all(calls == 0 and not valid for _, calls, valid in record.values())


@needs_shipped
def test_default_agent_falls_back_with_more_partners_than_its_slots():
    """The policies have 3 slots (3 factories per level): a factory with more partners falls back."""
    record = _run_default_agent(SCML2027OneShotWorld, 0, n_agents_per_process=5)
    assert record and all(calls == 0 for _, calls, _ in record.values())


@needs_shipped
@pytest.mark.parametrize("n_steps", [5, 12])
def test_default_policies_run_in_short_worlds(n_steps):
    """The one-sided codec sees only the relative day: worlds shorter than the training worlds are supported."""
    record = _run_default_agent(SCML2027OneShotWorld, 0, n_steps=n_steps)
    assert record and all(valid and calls > 0 for _, calls, valid in record.values())


@needs_shipped
@pytest.mark.parametrize("partner", [GreedyOneShotAgent, SyncRandomOneShotAgent])
@pytest.mark.parametrize("n_steps", [5, 120])
@pytest.mark.parametrize("side", ["supplier", "consumer"])
def test_default_agent_plays_bilateral_worlds_with_the_bilateral_policies(side, n_steps, partner):
    other = "consumer" if side == "supplier" else "supplier"
    RECORD.clear()
    world = bilateral_world(**{side: RecordingPretrainedAgent, other: partner}, year=2027, n_steps=n_steps, seed=0)
    world.run()
    ((aid, (calls, valid)),) = RECORD.items()
    agent = world.agents[aid]._obj
    meta = agent.policies[agent._valid_index].meta
    assert valid and calls > 0
    assert (meta["codec"], meta["role"]) == ("bilateral", "seller" if side == "supplier" else "buyer")
    assert world.invalid_offers.get(aid, 0) == 0


@needs_shipped
def test_bilateral_policies_do_not_play_other_worlds():
    """With 3 factories per level the one-sided policies play, and in bilateral worlds of other rules the fallback."""
    world = SCML2027OneShotWorld(**SCML2027OneShotWorld.generate([PretrainedRLOneShotAgent], n_steps=3, random_agent_types=False))
    world.run()
    for a in world.agents.values():
        if isinstance(getattr(a, "_obj", None), PretrainedRLOneShotAgent):
            assert a._obj.policies[a._obj._valid_index].meta["codec"] == "onesided"
    RECORD.clear()
    bilateral_world(supplier=RecordingPretrainedAgent, consumer=GreedyOneShotAgent, year=2024, n_steps=3, seed=0).run()
    assert [valid for _, valid in RECORD.values()] == [False]


def test_policy_files_of_earlier_versions_keep_their_observations(tmp_path):
    from scml.oneshot.rl.pretrained import policy_codec

    policy = _random_policy(spaces.MultiDiscrete([2]), spaces.MultiDiscrete([2]))
    for meta, expected in (
        ({"observation_encoder": {"continuous": False}}, True),  # saved before the option existed
        ({"observation_encoder": {"continuous": False, "zero_needs_and_time": False}}, False),
    ):
        policy.meta = meta
        loaded = MLPPolicy.load(policy.save(tmp_path / "p"))
        assert policy_codec(loaded.meta)[0].zero_needs_and_time is expected


@pytest.mark.parametrize("codec", ["default", "situation"])
def test_trained_policies_load_with_their_codec_and_see_the_needs(tmp_path, codec):
    pytest.importorskip("stable_baselines3")
    path = tmp_path / "p.npz"
    train_default_policy(
        path, timesteps=128, n_envs=1, n_days=(5, 5), net_arch=(8,), subprocess=False, n_steps=128, batch_size=64, codec=codec
    )
    agent = PretrainedRLOneShotAgent(policy=path)
    assert agent.policy.meta["observation_encoder"]["zero_needs_and_time"] is False
    assert agent._obs_encoders[0].zero_needs_and_time is False
    RECORD.clear()
    world = SCML2027OneShotWorld(
        **SCML2027OneShotWorld.generate(
            [GreedyOneShotAgent, RecordingPretrainedAgent], agent_params=[{}, {"controller_params": {"policy": str(path)}}], n_steps=5
        ),
        ignore_agent_exceptions=False,
    )
    world.run()
    assert RECORD and all(valid and calls > 0 for calls, valid in RECORD.values())
