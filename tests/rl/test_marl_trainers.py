"""Tests of the simple MARL API (scml.oneshot.rl.marl), the standard-trainer routes and the 2027 MARL template."""

from __future__ import annotations

import importlib
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from scml.oneshot.agents import GreedyOneShotAgent, Placeholder, RandomOneShotAgent
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotEnv, OneShotMAEnv, OneShotRLAgent
from scml.oneshot.rl.marl import (
    SingleAgentView,
    as_pettingzoo,
    average_return,
    deployment_context,
    evaluate_single_factory,
    make_marl_context,
    make_marl_env,
    make_sb3_vec_env,
    rl_agent_params,
    train_shared_policy,
)
from scml.oneshot.rl.price_free import (
    PriceFreeActionDecoder,
    PriceFreeObservationEncoder,
    default_price_band_codec,
    make_action_decoder,
    make_observation_encoder,
)
from scml.oneshot.rl.single_price import (
    context_price_band,
    is_price_band_context,
    is_single_price_context,
    make_single_price_context,
)

TEMPLATE = Path(__file__).parents[2] / "examples" / "templates" / "marl"


def _short_env(n_agents=3, **kwargs):
    return make_marl_env(n_agents=n_agents, n_steps=5, **kwargs)


class CountingPolicy:
    """A policy returning a fixed action and counting its calls (class-level: worlds may copy agent parameters)."""

    total_calls = 0

    def __init__(self, space):
        self.action = space.sample() * 0 + 1
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        CountingPolicy.total_calls += 1
        return self.action


def test_make_marl_env_defaults_to_2027_rules_with_deployment_spaces():
    env = _short_env()
    assert is_price_band_context(env._context) and not is_single_price_context(env._context)
    assert env.possible_agents == ["agent_0", "agent_1", "agent_2"]
    obs_default, act_default = default_price_band_codec(context_price_band(env._context))
    for a in env.possible_agents:
        assert isinstance(env.observation_encoder(a), FlexibleObservationEncoder)
        assert not isinstance(env.observation_encoder(a), PriceFreeObservationEncoder)
        assert not isinstance(env.action_decoder(a), PriceFreeActionDecoder)
        # the defaults of a deployed OneShotRLAgent: a model trained here needs no codec to be deployed
        assert env.observation_space(a) == obs_default().make_space()
        assert env.action_space(a) == act_default().make_space()


def test_make_marl_env_earlier_years_use_price_aware_managers():
    env = make_marl_env(n_agents=2, year=2024, n_steps=5)
    assert not is_single_price_context(env._context)
    assert isinstance(env.observation_encoder("agent_0"), FlexibleObservationEncoder)
    assert not isinstance(env.observation_encoder("agent_0"), PriceFreeObservationEncoder)


def test_make_marl_env_accepts_any_managers_and_context():
    context = make_marl_context(2, n_steps=5)
    env = make_marl_env(context, observation_encoder=make_observation_encoder, action_decoder=make_action_decoder(context))
    observations, _ = env.reset(seed=1)
    assert set(observations) == {"agent_0", "agent_1"}
    with pytest.raises(ValueError, match="cannot be used with an explicit context"):
        make_marl_env(context, n_steps=5)
    with pytest.raises(ValueError):
        make_marl_context(0)


def test_make_marl_env_episode_runs_and_rewards_are_finite():
    env = _short_env()
    observations, infos = env.reset(seed=3)
    total = dict.fromkeys(env.possible_agents, 0.0)
    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents if infos[a]["active"]}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        for a, r in rewards.items():
            assert np.isfinite(r)
            total[a] += r
        for a, o in observations.items():
            assert env.observation_space(a).contains(o), f"{a}: {o}"
    assert all(terminations.values())


def test_pettingzoo_parallel_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo import ParallelEnv
    from pettingzoo.test import parallel_api_test

    env = as_pettingzoo(_short_env())
    assert isinstance(env, ParallelEnv)
    parallel_api_test(env, num_cycles=200)


def test_pettingzoo_parallel_api_2024():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    parallel_api_test(as_pettingzoo(make_marl_env(n_agents=2, year=2024, n_steps=5)), num_cycles=200)


def test_supersuit_sb3_vec_env_has_one_subenv_per_agent():
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    venv = make_sb3_vec_env(partial(_short_env, 3), n_envs=2)
    assert venv.num_envs == 6
    venv.seed(5)
    obs = venv.reset()
    assert obs.shape[0] == 6
    obs, rewards, dones, infos = venv.step(np.stack([venv.action_space.sample() for _ in range(6)]))
    assert rewards.shape == (6,)
    venv.close()


def test_train_shared_policy_and_deploy_in_one_factory():
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    model = train_shared_policy(256, make_env=partial(_short_env, 2), algorithm_params={"n_steps": 64, "batch_size": 64})
    results = evaluate_single_factory({"rl": rl_agent_params(model), "greedy": GreedyOneShotAgent}, n_worlds=1, n_steps=5)
    assert results["rl"]["fallbacks"] == 0
    assert np.isfinite(results["rl"]["mean"]) and np.isfinite(results["greedy"]["mean"])


def test_single_agent_view_passes_gymnasium_checker():
    env = SingleAgentView(_short_env(2), others=None)
    check_env(env, skip_render_check=True)


def test_single_agent_view_drives_others_with_their_policy():
    env = _short_env(3)
    policy = CountingPolicy(env.action_space("agent_1"))
    view = SingleAgentView(env, others=policy, agent="agent_0")
    obs, _ = view.reset(seed=2)
    done = False
    while not done:
        obs, reward, done, _, info = view.step(view.action_space.sample())
        assert np.isfinite(reward)
    assert policy.calls > 0
    with pytest.raises(ValueError, match="No policy"):
        SingleAgentView(env, others={"agent_1": policy})
    with pytest.raises(ValueError, match="Unknown agent"):
        SingleAgentView(env, agent="agent_9")


def test_average_return_is_reproducible():
    make = partial(_short_env, 2)
    policy = CountingPolicy(make().action_space("agent_0"))
    assert average_return(policy, make, others=policy, n_episodes=2, seed=4) == average_return(
        policy, make, others=policy, n_episodes=2, seed=4
    )


@pytest.mark.parametrize("single_price", [True, False])
def test_deployment_context_keeps_world_type_and_spaces_and_accepts_any_length(single_price):
    context = make_single_price_context(ANACOneShotContext) if single_price else ANACOneShotContext()
    deploy = deployment_context(context)
    assert deploy.world_type is context.world_type
    assert make_observation_encoder(deploy).make_space() == make_observation_encoder(context).make_space()
    assert make_action_decoder(deploy).make_space() == make_action_decoder(context).make_space()
    # a short world with an agent type outside the built-ins is accepted (no fallback)
    world_context = make_single_price_context(ANACOneShotContext, n_steps=5) if single_price else ANACOneShotContext(n_steps=5)
    policy = CountingPolicy(make_action_decoder(deploy).make_space())
    params = {
        "models": [policy],
        "observation_encoders": [make_observation_encoder(deploy)],
        "action_decoders": [make_action_decoder(deploy)],
    }
    world, agents = world_context.generate(types=(OneShotRLAgent,), params=(params,))
    before = CountingPolicy.total_calls
    world.run()
    assert not agents[0].has_no_valid_model()
    assert CountingPolicy.total_calls > before


def test_evaluate_single_factory_reports_fallbacks_and_handles_builtins():
    # a codec of a training context with a fixed number of days reject longer worlds: the agent falls back
    training = make_single_price_context(ANACOneShotContext, n_steps=5)
    policy = CountingPolicy(make_action_decoder(training).make_space())
    params = {
        "models": [policy],
        "observation_encoders": [make_observation_encoder(training)],
        "action_decoders": [make_action_decoder(training)],
    }
    before = CountingPolicy.total_calls
    results = evaluate_single_factory({"rl": params, "random": RandomOneShotAgent}, n_worlds=1, n_steps=21)
    assert results["rl"]["fallbacks"] == 1
    assert CountingPolicy.total_calls == before
    assert len(results["random"]["scores"]) == 1
    with pytest.raises(ValueError, match="exactly one placeholder"):
        evaluate_single_factory({"r": RandomOneShotAgent}, context=ANACOneShotContext(placeholder_types=(Placeholder, Placeholder)))


def test_oneshot_env_passes_gymnasium_checker():
    context = make_single_price_context(ANACOneShotContext, n_steps=5)
    check_env(OneShotEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context), skip_render_check=True)


def test_oneshot_env_passes_sb3_checker():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env as sb3_check_env

    context = make_single_price_context(ANACOneShotContext, n_steps=5)
    sb3_check_env(OneShotEnv(make_action_decoder(context), make_observation_encoder(context), context=context))


@pytest.fixture
def template(tmp_path, monkeypatch):
    """Imports the MARL template with its model saved in a temporary folder."""
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    monkeypatch.syspath_prepend(str(TEMPLATE))
    for name in [m for m in sys.modules if m == "myagent" or m.startswith("myagent.")]:
        monkeypatch.delitem(sys.modules, name)
    common = importlib.import_module("myagent.common")
    monkeypatch.setattr(common, "MODEL_PATH", tmp_path / "policy.zip")
    common.load_policy.cache_clear()
    yield common
    common.load_policy.cache_clear()


def test_template_trains_and_deploys_without_fallback(template):
    train = importlib.import_module("myagent.train")
    train.train(256, n_agents=2, n_days=5, path=template.MODEL_PATH)
    assert template.MODEL_PATH.exists()
    myagent = importlib.import_module("myagent.myagent")
    context = ANACOneShotContext(year=2027, n_steps=5)
    world, agents = context.generate(types=(myagent.MyAgent,), params=({},))
    world.run()
    assert not agents[0].has_no_valid_model()


def test_template_selfplay_all_mode_trains_and_is_evaluated_both_ways(template, tmp_path):
    train = importlib.import_module("myagent.train")
    evaluate = importlib.import_module("myagent.evaluate")
    train.train(256, mode="selfplay-all", n_days=5, path=template.MODEL_PATH, simulator="fast")
    other = tmp_path / "selfplay_all_mean.zip"
    train.train(256, mode="selfplay-all", n_days=5, path=other, simulator="standard", reward="mean")
    myagent = importlib.import_module("myagent.myagent")
    context = ANACOneShotContext(year=2027, n_steps=5)
    world, agents = context.generate(types=(myagent.MyAgent,), params=({},))
    world.run()
    assert not agents[0].has_no_valid_model()
    results = evaluate.evaluate(1, 5, {"mean": other}, selfplay=1, parallelism="serial")
    assert results["MyAgent"]["fallbacks"] == 0 and results["mean"]["fallbacks"] == 0
    summary = results["selfplay"].summary().set_index("competitor")
    assert {"MyAgent", "mean", "Greedy"} <= set(summary.index)
    assert summary.loc[["MyAgent", "mean"], "n_rl_fallbacks"].tolist() == [0.0, 0.0]
    assert (summary["n_failed"] == 0).all()


def test_make_marl_env_controls_all_factories():
    from scml.oneshot.world import SCML2027OneShotWorld
    from scml.placement import AllFactoriesContext

    context = AllFactoriesContext(world_type=SCML2027OneShotWorld, agents_per_level=(2, 3), generate_kwargs={"n_steps": 5})
    env = make_marl_env(context)
    # the codec follows the world rules of SCML2027OneShotWorld (price band)
    assert isinstance(env.observation_encoder("agent_0"), FlexibleObservationEncoder)
    assert not isinstance(env.observation_encoder("agent_0"), PriceFreeObservationEncoder)
    observations, infos = env.reset(seed=1)
    assert len(env.possible_agents) == len(env.world.agents) - 2  # every factory (the two system agents excluded)
    assert [infos[a]["level"] for a in env.possible_agents] == [0, 0, 1, 1, 1]
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    parallel_api_test(as_pettingzoo(make_marl_env(context)), num_cycles=100)


def _competition_world(rl_params, n_steps=10, seed=0):
    import random

    from scml.oneshot.world import SCML2027OneShotWorld

    # seeded: for a few seeds the generator places no agent of the second type
    random.seed(seed)
    np.random.seed(seed)
    config = SCML2027OneShotWorld.generate(
        agent_types=[GreedyOneShotAgent, OneShotRLAgent],
        agent_params=[{}, {"controller_params": rl_params}],
        n_steps=n_steps,
        random_agent_types=False,
    )
    world = SCML2027OneShotWorld(**config)
    rl = [a._obj for a in world.agents.values() if isinstance(getattr(a, "_obj", None), OneShotRLAgent)]
    return world, rl


def test_rl_agent_params_used_in_2027_competition_worlds():
    """2027 competition worlds use economics outside ANACOneShotContext's ranges: the deployed policy must still run."""
    policy = CountingPolicy(make_action_decoder(make_marl_context(1)).make_space())
    world, agents = _competition_world(rl_agent_params(policy))
    before = CountingPolicy.total_calls
    world.run()
    assert agents and not any(a.has_no_valid_model() for a in agents)
    assert CountingPolicy.total_calls > before


def test_evaluate_single_factory_puts_candidates_in_the_same_world():
    from scml.oneshot.rl.marl import _evaluated_type, _seed_all

    context = make_single_price_context(ANACOneShotContext, n_steps=5)
    seen = []
    for atype in (_evaluated_type(RandomOneShotAgent), _evaluated_type(GreedyOneShotAgent)):
        _seed_all(11)
        world, agents = context.generate(types=(atype,), params=({},))
        profile = world.agent_profiles[agents[0].id]
        index = list(world.agent_profiles).index(agents[0].id)
        seen.append(
            (index, profile.cost, profile.input_product, len(world.agent_profiles), world.n_steps, str(world.info["exogenous_supplies"]))
        )
    assert seen[0] == seen[1]


def test_make_marl_env_with_situation_aware_managers():
    from scml.oneshot.rl.situation import make_situation_codec

    env = make_marl_env(
        n_agents=3,
        n_steps=5,
        observation_encoder=lambda context: make_situation_codec(year=2027, deployment=True)[0],
        action_decoder=lambda context: make_situation_codec(year=2027, deployment=True)[1],
        check_context=False,  # the deployment codec's context is broader than the environment's
    )
    assert len({repr(env.observation_space(a)) for a in env.possible_agents}) == 1  # parameter sharing works
    observations, infos = env.reset(seed=0)
    while env.agents:
        observations, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})
    for a, o in observations.items():
        assert env.observation_space(a).contains(o)


@pytest.mark.parametrize("year", [2024, 2027])
def test_make_marl_env_std(year):
    from scml.std.rl import StdMAEnv

    env = make_marl_env(n_agents=3, year=year, track="std", n_steps=5)
    assert isinstance(env, StdMAEnv)
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    parallel_api_test(as_pettingzoo(env), num_cycles=100)


def test_std_train_deploy_and_evaluate():
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    from scml.std.agents import GreedyStdAgent

    make = partial(make_marl_env, n_agents=2, track="std", n_steps=5)
    model = train_shared_policy(256, make_env=make, algorithm_params={"n_steps": 64, "batch_size": 64})
    params = rl_agent_params(model, context=make()._context)
    results = evaluate_single_factory({"rl": params, "greedy": GreedyStdAgent}, n_worlds=1, n_steps=5, track="std")
    assert results["rl"]["fallbacks"] == 0
    assert np.isfinite(results["greedy"]["mean"])


def _has_fast_marl() -> bool:
    try:
        importlib.import_module("scml.oneshot.rl.fastsim.multi_env")
    except ImportError:
        return False
    return True


def test_make_marl_env_fast_auto_falls_back_when_unsupported():
    from scml.std.rl import StdMAEnv

    # std contexts and OneShot worlds before 2024 are never simulated by the fast simulator
    assert isinstance(make_marl_env(n_agents=2, track="std", n_steps=5, fast="auto"), StdMAEnv)
    assert type(make_marl_env(n_agents=2, year=2023, n_steps=5, fast="auto")) is OneShotMAEnv
    with pytest.raises((ValueError, ImportError)):
        make_marl_env(n_agents=2, year=2023, n_steps=5, fast=True)
    if not _has_fast_marl():
        assert type(make_marl_env(n_agents=2, n_steps=5, fast="auto")) is OneShotMAEnv
        with pytest.raises(ImportError):
            make_marl_env(n_agents=2, n_steps=5, fast=True)


@pytest.mark.skipif(not _has_fast_marl(), reason="the fast multi-agent simulator (rl-speed) is not available")
def test_make_marl_env_fast_trains_and_deploys():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test

    env = make_marl_env(n_agents=3, n_steps=5, fast=True)
    slow = make_marl_env(n_agents=3, n_steps=5)
    assert type(env).__name__ == "FastOneShotMAEnv"
    assert env.possible_agents == slow.possible_agents
    assert all(env.observation_space(a) == slow.observation_space(a) for a in env.possible_agents)
    parallel_api_test(as_pettingzoo(env), num_cycles=100)
    check_env(SingleAgentView(make_marl_env(n_agents=2, n_steps=5, fast=True)), skip_render_check=True)
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    model = train_shared_policy(
        256, make_env=partial(make_marl_env, n_agents=2, n_steps=5, fast=True), algorithm_params={"n_steps": 64, "batch_size": 64}
    )
    assert evaluate_single_factory({"rl": rl_agent_params(model)}, n_worlds=1, n_steps=5)["rl"]["fallbacks"] == 0


def _has_driver() -> bool:
    try:
        importlib.import_module("scml.oneshot.rl.driver")
    except ImportError:
        return False
    return True


def test_deployment_timing_needs_the_driver():
    if _has_driver():
        pytest.skip("the world driver is available")
    with pytest.raises(ImportError, match="driver"):
        make_marl_env(n_agents=2, n_steps=5, deployment_timing=True)


@pytest.mark.skipif(not _has_driver(), reason="the world driver (rl-contexts-review) is not available")
@pytest.mark.parametrize("track,year", [("oneshot", 2027), ("oneshot", 2024), ("std", 2027)])
def test_deployment_timing_turn_based_episode(track, year):
    env = make_marl_env(n_agents=3, n_steps=5, year=year, track=track, deployment_timing=True)
    observations, infos = env.reset(seed=1)
    n_steps, asked = 0, set()
    totals = dict.fromkeys(env.possible_agents, 0.0)
    while env.agents:
        active = [a for a in env.agents if infos[a]["active"]]
        assert len(active) == 1  # one policy call at a time
        asked.add(active[0])
        for a, o in observations.items():
            assert env.observation_space(a).contains(o), a
        observations, rewards, terminations, truncations, infos = env.step({a: env.action_space(a).sample() for a in env.agents})
        for a, r in rewards.items():
            totals[a] += r
        n_steps += 1
    assert n_steps > 0 and asked
    assert all(np.isfinite(v) for v in totals.values())
    env.close()


@pytest.mark.skipif(not _has_driver(), reason="the world driver (rl-contexts-review) is not available")
def test_deployment_timing_matches_deployed_agents():
    """The same policy sees the same observations when trained (driver) and when deployed in the same world."""
    env = make_marl_env(n_agents=2, n_steps=5, deployment_timing=True)
    policy = CountingPolicy(env.action_space("agent_0"))
    observations, infos = env.reset(seed=3)
    trained_calls = 0
    while env.agents:
        active = next(a for a in env.agents if infos[a]["active"])
        trained_calls += 1
        observations, _, _, _, infos = env.step({active: policy(observations[active])})
    # rerun the same world with deployed agents using the same (deterministic) policy
    params = {
        "models": [policy],
        "observation_encoders": [env.observation_encoder("agent_0")],
        "action_decoders": [env.action_decoder("agent_0")],
    }
    env2 = make_marl_env(n_agents=2, n_steps=5)
    np.random.seed(3)
    import random as _random

    _random.seed(3)
    world, agents = env2._context.generate(types=(OneShotRLAgent, OneShotRLAgent), params=(params, params))
    before = CountingPolicy.total_calls
    world.run()
    assert not any(a.has_no_valid_model() for a in agents)
    assert CountingPolicy.total_calls - before == trained_calls


@pytest.mark.skipif(not _has_driver(), reason="the world driver (rl-contexts-review) is not available")
def test_deployment_timing_trains_with_sb3():
    pytest.importorskip("supersuit")
    pytest.importorskip("stable_baselines3")
    model = train_shared_policy(
        256,
        make_env=partial(make_marl_env, n_agents=2, n_steps=5, deployment_timing=True),
        algorithm_params={"n_steps": 64, "batch_size": 64},
    )
    assert evaluate_single_factory({"rl": rl_agent_params(model)}, n_worlds=1, n_steps=5)["rl"]["fallbacks"] == 0


@pytest.mark.parametrize("trained,deployed", [(2024, 2027), (2027, 2024)])
def test_deployment_context_rejects_worlds_with_other_rules(trained, deployed):
    """A policy trained under one year's rules falls back (instead of misreading observations) in another's worlds."""
    training = make_marl_context(1, year=trained)
    policy = CountingPolicy(make_action_decoder(training).make_space())
    params = rl_agent_params(policy, context=training)
    world_context = make_marl_context(1, year=deployed, n_steps=5, placeholder_types=(OneShotRLAgent,))
    world, agents = world_context.generate(types=(OneShotRLAgent,), params=(params,))
    world.step()
    assert agents[0].has_no_valid_model()


def test_deployment_context_checks_the_worlds_own_structure():
    """The structural check counts the world's factories per level (its info only keeps the generator's arguments)."""
    from scml.oneshot.rl.common import _WARNED, GroupingWarning
    from scml.oneshot.world import SCML2027OneShotWorld
    from scml.placement import AllFactoriesContext

    deploy = deployment_context(make_marl_context(1, year=2027))
    _WARNED.clear()
    params = deploy.extract_context_params(False)
    n = max(params.nsuppliers, params.nconsumers)
    for size in ((n, n), (n - 1, n), (n, n + 2)):
        context = AllFactoriesContext(agents_per_level=size, world_type=SCML2027OneShotWorld, generate_kwargs={"n_steps": 3})
        world, _ = context.generate()
        if max(size) <= n:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GroupingWarning)
                assert deploy.is_valid_world(world), size
            continue
        # more factories per level than the codec's slots: accepted, with a warning naming both counts
        with pytest.warns(GroupingWarning, match=rf"up to {n + 2} factories per level .* {n} slots"):
            assert deploy.is_valid_world(world), size
