"""Tests for multi-agent RL (several RL-controlled agents in the same world).

Covers the multi-agent environments (`OneShotMAEnv`, `StdMAEnv`) and the deployment of several
`OneShotRLAgent` instances in one world. Known limitations outside the RL layer are documented
as strict xfails so that fixing them is noticed.
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Callable
from typing import Any

import attrs
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import GreedyOneShotAgent, OneshotDoNothingAgent, Placeholder, RandDistOneShotAgent
from scml.oneshot.context import ANACOneShotContext, FixedPartnerNumbersOneShotContext, GeneralContext
from scml.oneshot.rl import (
    FlexibleActionManager,
    FlexibleObservationManager,
    OneShotEnv,
    OneShotMAEnv,
    OneShotRLAgent,
    agent_key,
)
from scml.std.agents.nothing import StdPlaceholder
from scml.std.context import ANACStdContext, FixedPartnerNumbersStdContext
from scml.std.rl import StdMAEnv, StdRLAgent

# strict worlds: a placeholder that is called by mistake must raise instead of silently breaking a negotiation
WORLD_PARAMS: dict[str, Any] = {
    "ignore_agent_exceptions": False,
    "ignore_negotiation_exceptions": False,
    "ignore_contract_execution_exceptions": False,
    "ignore_simulation_exceptions": False,
    "debug": True,
    "saved_details_level": 0,
}
N_STEPS = 4


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class PlaceholderA(Placeholder):
    """A distinct placeholder type (lets agents get different types/params)."""


class PlaceholderB(Placeholder):
    """A distinct placeholder type (lets agents get different types/params)."""


class RLAgentA(OneShotRLAgent):
    """A distinct RL agent type."""


class RLAgentB(OneShotRLAgent):
    """A distinct RL agent type."""


def _oneshot_same(n=2):
    return FixedPartnerNumbersOneShotContext(placeholder_types=(Placeholder,) * n, n_steps=N_STEPS, world_params=WORLD_PARAMS)


def _oneshot_anac(n=3):
    return ANACOneShotContext(placeholder_types=(Placeholder,) * n, n_steps=N_STEPS, world_params=WORLD_PARAMS)


def _oneshot_levels(levels=(0, 1)):
    return GeneralContext(
        placeholder_types=(Placeholder,) * len(levels),
        placeholder_levels=levels,
        n_processes=2,
        n_steps=N_STEPS,
        world_params=WORLD_PARAMS,
    )


def _std_same(n=2):
    return FixedPartnerNumbersStdContext(placeholder_types=(Placeholder,) * n, n_steps=N_STEPS, world_params=WORLD_PARAMS)


def _std_anac(n=2):
    return ANACStdContext(placeholder_types=(Placeholder,) * n, n_steps=N_STEPS, world_params=WORLD_PARAMS)


CONTEXTS: dict[str, tuple[Callable[[], Any], bool]] = {
    # name -> (context factory, is std)
    "oneshot-same-level": (_oneshot_same, False),
    "oneshot-anac-3": (_oneshot_anac, False),
    "oneshot-levels-0-1": (_oneshot_levels, False),
    "std-same-level": (_std_same, True),
    "std-anac": (_std_anac, True),
}


def make_env(name: str = "oneshot-same-level", **kwargs) -> OneShotMAEnv:
    factory, std = CONTEXTS[name]
    context = factory()
    env_type = StdMAEnv if std else OneShotMAEnv
    kwargs.setdefault("check_context", False)
    return env_type(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, **kwargs)


def run_episode(env: OneShotMAEnv, seed: int, policy: Callable[[str, np.ndarray], np.ndarray] | None = None, check=None):
    """Runs a full episode returning a trace of (observations, rewards, terminations, truncations, infos)."""
    obs, infos = env.reset(seed=seed)
    trace = [(obs, infos)]
    if check:
        check(env, obs, None, None, None, infos)
    while env.agents:
        actions = {a: (policy(a, obs[a]) if policy else env.action_space(a).sample()) for a in env.agents if infos[a]["active"]}
        obs, rewards, terms, truncs, infos = env.step(actions)
        if check:
            check(env, obs, rewards, terms, truncs, infos)
        trace.append((obs, rewards, terms, truncs, infos))
    return trace


def _as_comparable(trace):
    out = []
    for item in trace:
        out.append([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()} for d in item])
    return out


# ---------------------------------------------------------------------------------------------
# reset / step contracts
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CONTEXTS))
def test_reset_and_step_contract(name):
    env = make_env(name)
    n = len(env.possible_agents)
    std = CONTEXTS[name][1]
    assert env.possible_agents == [agent_key(i) for i in range(n)]
    assert env.agents == []

    def check(env, obs, rewards, terms, truncs, infos):
        if rewards is None:  # reset
            assert env.agents == env.possible_agents
        assert set(obs) == set(infos) == set(env.possible_agents)
        for a in env.possible_agents:
            assert isinstance(obs[a], np.ndarray)
            assert obs[a].shape == env.observation_space(a).shape
            if not std:  # std observations can leave the space (see test_std_observations_are_in_space)
                assert env.observation_space(a).contains(obs[a]), (a, obs[a])
            assert set(infos[a]) >= {"agent_id", "level", "step", "active"}
            assert infos[a]["agent_id"] == env.controlled_agents[a].id
        assert len({infos[a]["agent_id"] for a in env.possible_agents}) == n
        if rewards is not None:
            assert set(rewards) == set(terms) == set(truncs) == set(env.possible_agents)
            assert all(isinstance(r, float) for r in rewards.values())
            assert all(type(t) is bool for t in terms.values())
            assert all(t is False for t in truncs.values())
            assert len(set(terms.values())) == 1, "all agents terminate together"
            assert env.agents == ([] if all(terms.values()) else env.possible_agents)

    trace = run_episode(env, seed=7, check=check)
    assert len(trace) > 1
    assert all(trace[-1][2].values())
    # every day of the simulation was played
    assert env.world.current_step == env.world.n_steps
    with pytest.raises(RuntimeError):
        env.step({a: env.action_space(a).sample() for a in env.possible_agents})


@pytest.mark.parametrize("name", list(CONTEXTS))
def test_spaces_are_per_agent_and_match_managers(name):
    env = make_env(name)
    for a in env.possible_agents:
        assert env.action_space(a) == env.action_manager(a).make_space()
        assert env.observation_space(a) == env.observation_manager(a).make_space()
        assert env.action_space(a) is env.action_spaces[a]
        assert env.observation_space(a) is env.observation_spaces[a]


def test_agents_follow_placeholder_levels():
    for levels in ((0, 1), (1, 0)):
        env = make_env("oneshot-levels-0-1")
        env._context.placeholder_levels = levels
        _, infos = env.reset(seed=3)
        assert [infos[a]["level"] for a in env.possible_agents] == list(levels)


def test_controlled_agents_are_the_placeholders():
    env = make_env("oneshot-anac-3")
    env.reset(seed=0)
    agents = env.controlled_agents
    assert list(agents) == env.possible_agents
    assert all(isinstance(a, Placeholder) for a in agents.values())
    assert sorted(a.id for a in agents.values()) == sorted(aid for aid, a in env.world.agents.items() if isinstance(a._obj, Placeholder))


# ---------------------------------------------------------------------------------------------
# observations, rewards and actions per agent
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["oneshot-same-level", "oneshot-levels-0-1", "oneshot-anac-3", "std-same-level"])
def test_observations_are_encoded_from_each_agents_own_awi(name):
    """Re-encodes every observation from the agent's own AWI with an independent manager."""
    env = make_env(name)
    shadows: dict[str, FlexibleObservationManager] = {}

    def check(env, obs, rewards, terms, truncs, infos):
        for a in env.possible_agents:
            awi = env.controlled_agents[a].awi
            if rewards is None:
                shadows[a] = FlexibleObservationManager(env.observation_manager(a).context)
                expected = shadows[a].make_first_observation(awi)
            elif not infos[a]["active"]:
                continue
            else:
                expected = shadows[a].encode(awi)
            np.testing.assert_array_equal(obs[a], expected)

    run_episode(env, seed=11, check=check)


def test_inactive_agents_repeat_their_last_observation_and_need_no_action():
    env = make_env("oneshot-anac-3")
    seen_inactive = False
    for seed in range(4):
        obs, infos = env.reset(seed=seed)
        while env.agents:
            last = {a: o.copy() for a, o in obs.items()}
            obs, _, _, _, infos = env.step({a: env.action_space(a).sample() for a in env.agents if infos[a]["active"]})
            for a in env.possible_agents:
                if not infos[a]["active"] and env.agents:
                    seen_inactive = True
                    assert not env.controlled_agents[a].awi.current_states
                    np.testing.assert_array_equal(obs[a], last[a])
    assert seen_inactive


def test_actions_of_inactive_agents_are_ignored():
    def policy(agent, obs):  # deterministic so that extra actions do not change any random stream
        return np.random.default_rng(int(np.asarray(obs).sum())).integers(0, env.action_space(agent).nvec)  # type: ignore[attr-defined]

    def run(all_agents: bool):
        obs, infos = env.reset(seed=1)
        trace = [obs]
        while env.agents:
            actions = {a: policy(a, obs[a]) for a in env.agents if all_agents or infos[a]["active"]}
            obs, rewards, _, _, infos = env.step(actions)
            trace.append((obs, rewards))
        return trace

    env = make_env("oneshot-anac-3")
    only_active, everyone = run(False), run(True)
    assert len(only_active) == len(everyone)
    for x, y in zip(only_active[1:], everyone[1:], strict=True):
        assert x[1] == y[1]
        for a in env.possible_agents:
            np.testing.assert_array_equal(x[0][a], y[0][a])


@pytest.mark.parametrize("name", ["oneshot-same-level", "oneshot-levels-0-1", "std-same-level"])
def test_rewards_add_up_to_each_agents_score_change(name):
    env = make_env(name)
    env.reset(seed=5)
    start = {a: env.controlled_agents[a].awi.current_score for a in env.possible_agents}
    totals = dict.fromkeys(env.possible_agents, 0.0)
    infos = {a: {"active": True} for a in env.possible_agents}
    while env.agents:
        _, rewards, _, _, infos = env.step({a: env.action_space(a).sample() for a in env.agents if infos[a]["active"]})
        for a, r in rewards.items():
            totals[a] += r
    for a in env.possible_agents:
        end = env.controlled_agents[a].awi.current_score
        assert totals[a] == pytest.approx(end - start[a], abs=1e-9)
    # rewards are per agent: agents with different outcomes get different totals
    assert len({round(v, 9) for v in totals.values()}) > 1 or len(totals) == 1


def test_per_agent_reward_functions_are_used():
    class Constant:
        def __init__(self, value):
            self.value = value

        def before_action(self, awi):
            return None

        def __call__(self, awi, action, info):
            return self.value

    context = _oneshot_same()
    env = OneShotMAEnv(
        FlexibleActionManager(context),
        FlexibleObservationManager(context),
        reward_functions=[Constant(1.0), Constant(-2.0)],
        context=context,
        check_context=False,
    )
    obs, infos = env.reset(seed=0)
    _, rewards, _, _, _ = env.step({a: env.action_space(a).sample() for a in env.agents if infos[a]["active"]})
    assert rewards["agent_0"] > 0 > rewards["agent_1"]
    assert rewards["agent_1"] == pytest.approx(-2 * rewards["agent_0"])


def test_missing_and_unknown_actions_are_rejected():
    env = make_env()
    obs, infos = env.reset(seed=0)
    active = [a for a in env.agents if infos[a]["active"]]
    assert active
    with pytest.raises(ValueError, match="No action"):
        env.step({a: env.action_space(a).sample() for a in active[1:]})
    with pytest.raises(ValueError, match="unknown"):
        env.step({"agent_99": env.action_space(active[0]).sample()} | {a: env.action_space(a).sample() for a in active})


# ---------------------------------------------------------------------------------------------
# agents negotiating with each other
# ---------------------------------------------------------------------------------------------


def _shared_mechanisms(env: OneShotMAEnv) -> list[str]:
    a, b = (env.controlled_agents[k] for k in env.possible_agents[:2])
    da, db = a.awi.current_negotiation_details, b.awi.current_negotiation_details
    ids_a = {n.nmi.mechanism_id for n in (da["buy"] | da["sell"]).values()}
    ids_b = {n.nmi.mechanism_id for n in (db["buy"] | db["sell"]).values()}
    return sorted(ids_a & ids_b)


def test_actions_of_agents_negotiating_with_each_other_are_both_delivered():
    env = make_env("oneshot-levels-0-1")
    obs, infos = env.reset(seed=2)
    a0, a1 = (env.controlled_agents[k] for k in env.possible_agents)
    assert a1.id in a0.awi.my_partners
    shared = _shared_mechanisms(env)
    assert shared
    decoded = {k: env.action_manager(k).decode(env.controlled_agents[k].awi, env.action_space(k).sample()) for k in env.possible_agents}
    neg_actions = env._neg_actions(decoded)
    for mid in shared:
        assert len(neg_actions[mid]) == 2, "both controlled negotiators must get their action"


def test_agents_negotiating_with_each_other_run_full_episodes():
    # strict world params: if any controlled negotiator were asked to act by the world, Placeholder raises
    n_between = 0
    for seed in range(4):
        env = make_env("oneshot-levels-0-1")
        run_episode(env, seed=seed)
        w = env.world
        ids = {env.controlled_agents[k].id for k in env.possible_agents}
        n_between += sum(1 for c in w.saved_contracts if {c["seller"], c["buyer"]} == ids)
        assert w.current_step == w.n_steps
    assert n_between > 0, "the controlled agents should sometimes agree with each other"


@pytest.mark.xfail(strict=True, raises=RuntimeError, reason="SCMLBaseWorld.step_with keeps one action per mechanism (world.py)")
def test_world_step_with_handles_agents_negotiating_with_each_other():
    """Documents the bug OneShotMAEnv works around: step_with drops one side's action and calls the placeholder."""
    context = _oneshot_levels()
    random.seed(1)
    world, agents = context.generate()
    world.step_with({}, init=True)
    managers = [FlexibleActionManager(context) for _ in agents]
    for k in range(200):
        actions = {}
        for agent, m in zip(agents, managers, strict=True):
            space = m.make_space()
            space.seed(k)
            actions[agent.id] = m.decode(agent.awi, space.sample())
        if not world.step_with(actions):
            break


# ---------------------------------------------------------------------------------------------
# state isolation and determinism
# ---------------------------------------------------------------------------------------------


def test_observation_managers_are_not_shared():
    context = _oneshot_same()
    om = FlexibleObservationManager(context)
    before = list(om._previous_offers)
    env = OneShotMAEnv(FlexibleActionManager(context), om, context=context, check_context=False)
    env.reset(seed=0)
    first = [env.observation_manager(a) for a in env.possible_agents]
    assert len({id(m) for m in first}) == len(first)
    assert all(m is not om and m.context is context for m in first)
    run_episode(env, seed=0)
    assert list(om._previous_offers) == before, "the caller's manager must not be modified"
    env.reset(seed=1)
    assert all(env.observation_manager(a) is not m for a, m in zip(env.possible_agents, first, strict=True))
    assert all(not any(env.observation_manager(a)._previous_offers) for a in env.possible_agents), "history must not leak"


@pytest.mark.parametrize("name", ["oneshot-same-level", "oneshot-levels-0-1", "std-same-level"])
def test_same_seed_gives_same_episode(name):
    a = _as_comparable(run_episode(make_env(name), seed=13))
    b = _as_comparable(run_episode(make_env(name), seed=13))
    assert a == b
    env = make_env(name)
    run_episode(env, seed=1)
    c = _as_comparable(run_episode(env, seed=13))
    assert a == c, "reset(seed) must not depend on earlier episodes"


def test_different_seeds_give_different_episodes():
    a = _as_comparable(run_episode(make_env(), seed=1))
    b = _as_comparable(run_episode(make_env(), seed=2))
    assert a != b


@settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2**31 - 1), n=st.integers(1, 3))
def test_random_episodes_of_any_size(seed, n):
    context = FixedPartnerNumbersOneShotContext(placeholder_types=(Placeholder,) * n, n_steps=3, world_params=WORLD_PARAMS)
    env = OneShotMAEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, check_context=False)
    trace = run_episode(env, seed=seed)
    assert len(env.possible_agents) == n
    for item in trace[1:]:
        obs, rewards, terms, truncs, infos = item
        assert all(env.observation_space(a).contains(obs[a]) for a in env.possible_agents)
        assert all(np.isfinite(r) for r in rewards.values())
    assert env.world.current_step == env.world.n_steps


def test_single_agent_env_matches_oneshot_env():
    """With one placeholder, OneShotMAEnv reproduces OneShotEnv's per-round trajectory (both play every day)."""
    seed = 4
    context = FixedPartnerNumbersOneShotContext(n_steps=N_STEPS, world_params=WORLD_PARAMS)
    # OneShotMAEnv still advances one negotiation round per step (world.step_with)
    single = OneShotEnv(
        FlexibleActionManager(context), FlexibleObservationManager(context), context=context, extra_checks=False, deployment_timing=False
    )
    multi = OneShotMAEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, check_context=False)
    space = single.action_space
    rng = np.random.default_rng(0)
    actions = [rng.integers(0, space.nvec) for _ in range(500)]  # type: ignore[attr-defined]

    np.random.seed(seed)
    obs, _ = single.reset(seed=seed)
    s_trace, terminated = [obs.tolist()], False
    for act in actions:
        obs, r, terminated, _, _ = single.step(act)
        s_trace.append((obs.tolist(), r))
        if terminated:
            break
    assert terminated
    obs, infos = multi.reset(seed=seed)
    m_trace = [obs["agent_0"].tolist()]
    for act in actions[: len(s_trace) - 1]:
        obs, r, terms, _, _ = multi.step({"agent_0": act})
        m_trace.append((obs["agent_0"].tolist(), r["agent_0"]))
    assert m_trace == s_trace
    assert terms["agent_0"] and not multi.agents, "both environments end with the world"


# ---------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------


def test_validation_errors():
    context = _oneshot_same(2)
    am, om = FlexibleActionManager(context), FlexibleObservationManager(context)
    with pytest.raises(ValueError, match="action_managers"):
        OneShotMAEnv([am] * 3, om, context=context, check_context=False)
    with pytest.raises(ValueError, match="observation_managers"):
        OneShotMAEnv(am, [om], context=context, check_context=False)
    with pytest.raises(ValueError, match="agent types"):
        OneShotMAEnv(am, om, context=context, agent_types=(Placeholder,), check_context=False)
    # the context does not record which factory each placeholder is: keys cannot be matched to factories
    with pytest.raises(ValueError, match="same type"):
        OneShotMAEnv(am, om, context=context, agent_params=({"name": "x"}, {"name": "y"}), check_context=False).reset(seed=0)
    with pytest.raises(ValueError, match="same type"):
        OneShotMAEnv(am, om, context=context, agent_types=(PlaceholderA, PlaceholderB), check_context=False).reset(seed=0)


def test_same_type_placeholders_with_recorded_indices_map_exactly():
    from scml.oneshot.world import SCML2024OneShotWorld
    from scml.placement import AllFactoriesContext

    context = AllFactoriesContext(world_type=SCML2024OneShotWorld, agents_per_level=(2, 2), generate_kwargs={"n_steps": N_STEPS})
    types = (PlaceholderA, PlaceholderB, PlaceholderB, PlaceholderA)
    env = OneShotMAEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, agent_types=types)
    env.reset(seed=0)
    factories = list(env.world.agent_profiles.keys())
    for i, t in enumerate(types):
        agent = env.controlled_agents[agent_key(i)]
        assert type(agent) is t
        assert agent.id == factories[i]


def test_distinct_placeholder_types_allow_distinct_agents():
    context = FixedPartnerNumbersOneShotContext(placeholder_types=(PlaceholderA, PlaceholderB), n_steps=N_STEPS, world_params=WORLD_PARAMS)
    env = OneShotMAEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, check_context=False)
    env.reset(seed=0)
    assert [type(env.controlled_agents[a]) for a in env.possible_agents] == [PlaceholderA, PlaceholderB]
    run_episode(env, seed=0)


def test_default_contexts():
    env = OneShotMAEnv(
        FlexibleActionManager(FixedPartnerNumbersOneShotContext()),
        FlexibleObservationManager(FixedPartnerNumbersOneShotContext()),
        n_agents=3,
    )
    assert len(env.possible_agents) == 3
    assert isinstance(env._context, FixedPartnerNumbersOneShotContext)
    std = StdMAEnv(FlexibleActionManager(FixedPartnerNumbersStdContext()), FlexibleObservationManager(FixedPartnerNumbersStdContext()))
    assert len(std.possible_agents) == 2
    assert isinstance(std._context, FixedPartnerNumbersStdContext)


def test_incompatible_managers_are_rejected():
    context = _oneshot_anac(2)
    small = FixedPartnerNumbersOneShotContext()
    with pytest.raises(ValueError, match="not compatible"):
        OneShotMAEnv(FlexibleActionManager(small), FlexibleObservationManager(small), context=context)


def test_extra_checks_validate_generated_worlds():
    env = make_env("oneshot-anac-3", extra_checks=True)
    run_episode(env, seed=0)


# ---------------------------------------------------------------------------------------------
# PettingZoo compatibility (only if pettingzoo is installed: it is not a dependency)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["oneshot-same-level", "oneshot-levels-0-1"])
def test_pettingzoo_parallel_api(name):
    pz_test = pytest.importorskip("pettingzoo.test")
    pz_test.parallel_api_test(make_env(name), num_cycles=200)


# ---------------------------------------------------------------------------------------------
# deployment of several trained policies with OneShotRLAgent
# ---------------------------------------------------------------------------------------------


class CountingModel:
    """A picklable/deep-copyable "trained" policy that counts its calls (shared across copies)."""

    calls: dict[str, int] = {}

    def __init__(self, tag: str, space):
        self.tag, self.space = tag, space
        CountingModel.calls.setdefault(tag, 0)

    def __call__(self, obs):
        CountingModel.calls[self.tag] += 1
        return self.space.sample()


def _deploy_params(context, tag):
    am = FlexibleActionManager(context)
    return {
        "models": [CountingModel(tag, am.make_space())],
        "observation_managers": [FlexibleObservationManager(context)],
        "action_managers": [am],
    }


@pytest.mark.parametrize("levels", [None, (0, 1)])
def test_several_rl_agents_with_a_shared_policy_in_one_world(levels):
    CountingModel.calls = {}
    if levels is None:
        context = ANACOneShotContext(placeholder_types=(OneShotRLAgent,) * 3, n_steps=20, world_params=WORLD_PARAMS)
    else:
        context = GeneralContext(
            placeholder_types=(OneShotRLAgent,) * 2, placeholder_levels=levels, n_processes=2, n_steps=20, world_params=WORLD_PARAMS
        )
    params = _deploy_params(context, "shared")
    n = len(context.placeholder_types)
    random.seed(0)
    world, agents = context.generate(types=(OneShotRLAgent,) * n, params=(params,) * n)
    assert len(agents) == n
    world.step()
    assert all(a._valid_index == 0 for a in agents), "all agents must run the model (no fallback)"
    assert len({id(a._obs_managers[0]) for a in agents}) == n, "each agent must have its own observation manager"
    world.run()
    assert CountingModel.calls["shared"] > 0
    assert world.current_step == world.n_steps


def test_same_type_rl_agents_with_different_policies():
    CountingModel.calls = {}
    context = ANACOneShotContext(placeholder_types=(OneShotRLAgent,) * 2, n_steps=20)
    random.seed(0)
    world, agents = context.generate(types=(OneShotRLAgent,) * 2, params=(_deploy_params(context, "p0"), _deploy_params(context, "p1")))
    assert sorted(a._models[0].tag for a in agents) == ["p0", "p1"]


def test_distinct_rl_agent_types_both_run_their_models():
    context = ANACOneShotContext(placeholder_types=(RLAgentA, RLAgentB), n_steps=20)
    random.seed(0)
    world, agents = context.generate(types=(RLAgentA, RLAgentB), params=(_deploy_params(context, "a"), _deploy_params(context, "b")))
    world.step()
    assert all(a._valid_index == 0 for a in agents)


def test_rl_agent_runs_its_model_next_to_unknown_agent_types():
    class OtherTeam(OneshotDoNothingAgent):
        pass

    context = ANACOneShotContext()
    params = _deploy_params(context, "x")

    class MyRL(OneShotRLAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **(kwargs | params))

    random.seed(0)
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate([MyRL, OtherTeam], n_steps=20), one_offer_per_step=True)
    world.step()
    rl = [a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)]
    assert rl and all(a._valid_index == 0 for a in rl)


def test_rl_agent_runs_its_model_next_to_builtin_agents():
    context = ANACOneShotContext()
    params = _deploy_params(context, "y")

    class MyRL(OneShotRLAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **(kwargs | params))

    random.seed(0)
    world = SCML2024OneShotWorld(
        **SCML2024OneShotWorld.generate([MyRL, GreedyOneShotAgent, RandDistOneShotAgent], n_steps=20), one_offer_per_step=True
    )
    world.step()
    rl = [a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)]
    assert rl and all(a._valid_index == 0 for a in rl)


# ---------------------------------------------------------------------------------------------
# training environment vs deployment
# ---------------------------------------------------------------------------------------------


def run_env_and_deployment(make_single_env: Callable[[], OneShotEnv], policy: Callable[[np.ndarray], np.ndarray], seed: int):
    """Runs `policy` in the env built by `make_single_env` and, deployed as a `OneShotRLAgent`, in the same world.

    Returns the contracts signed in the two worlds (agent names reduced to their index).
    Reusable for any env with the `OneShotEnv` interface (e.g. a faster training simulator).
    """

    def contracts(world):
        return sorted(
            (c["seller_name"][:2], c["buyer_name"][:2], c["quantity"], c["unit_price"], c["signed_at"]) for c in world.saved_contracts
        )

    env = make_single_env()
    random.seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, _ = env.step(policy(obs))
    in_env = contracts(env._world)

    context = env._context
    random.seed(seed)
    np.random.seed(seed)
    params = {
        "models": [policy],
        "observation_managers": [FlexibleObservationManager(env._obs_manager.context)],
        "action_managers": [env._action_manager],
    }
    world, _ = context.generate(types=(OneShotRLAgent,), params=(params,))
    world.run()
    return in_env, contracts(world)


def test_policy_behaves_the_same_in_env_and_deployment():
    context = FixedPartnerNumbersOneShotContext(n_steps=N_STEPS, world_params=WORLD_PARAMS)
    n = FlexibleActionManager(context).make_space().shape[0]  # type: ignore[index]

    def policy(obs):
        return np.random.default_rng(int(np.asarray(obs).sum())).integers(0, [11, 2] * (n // 2))

    def make_single_env():
        return OneShotEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context, extra_checks=False)

    in_env, deployed = run_env_and_deployment(make_single_env, policy, seed=0)
    assert in_env == deployed


# ---------------------------------------------------------------------------------------------
# std specifics
# ---------------------------------------------------------------------------------------------


def test_std_observations_are_in_space():
    env = make_env("std-same-level")

    def check(env, obs, rewards, terms, truncs, infos):
        for a in env.possible_agents:
            assert env.observation_space(a).contains(obs[a])

    for seed in range(3):
        run_episode(env, seed=seed, check=check)


def deployment_context(context):
    """The recipe from docs/marl.rst: a context for the *deployment* managers that accepts any agent type."""
    return attrs.evolve(context, non_competitors=tuple(context.non_competitors) + (OneShotAgent,))


def test_widened_deployment_context_keeps_spaces():
    context = ANACOneShotContext()
    wide = deployment_context(context)
    assert FlexibleObservationManager(wide).make_space() == FlexibleObservationManager(context).make_space()
    assert FlexibleActionManager(wide).make_space() == FlexibleActionManager(context).make_space()


def test_distinct_rl_agent_types_run_their_models_with_a_deployment_context():
    CountingModel.calls = {}
    context = ANACOneShotContext(placeholder_types=(RLAgentA, RLAgentB), n_steps=20)
    wide = deployment_context(ANACOneShotContext())
    random.seed(0)
    world, agents = context.generate(types=(RLAgentA, RLAgentB), params=(_deploy_params(wide, "a"), _deploy_params(wide, "b")))
    world.step()
    assert [a._valid_index for a in agents] == [0, 0]
    world.run()
    assert CountingModel.calls["a"] > 0 and CountingModel.calls["b"] > 0


def test_rl_agent_runs_its_model_next_to_unknown_agent_types_with_a_deployment_context():
    class OtherTeam(OneshotDoNothingAgent):
        pass

    params = _deploy_params(deployment_context(ANACOneShotContext()), "z")

    class MyRL(OneShotRLAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **(kwargs | params))

    random.seed(0)
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate([MyRL, OtherTeam], n_steps=20), one_offer_per_step=True)
    world.step()
    rl = [a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)]
    assert len(rl) > 1 and all(a._valid_index == 0 for a in rl)


@pytest.mark.parametrize("context_type", [ANACStdContext, FixedPartnerNumbersStdContext])
def test_several_std_rl_agents_with_a_shared_policy_in_one_world(context_type):
    CountingModel.calls = {}
    context = context_type(placeholder_types=(StdRLAgent,) * 2, n_steps=20, world_params=WORLD_PARAMS)
    params = _deploy_params(context, "std")
    random.seed(0)
    world, agents = context.generate(types=(StdRLAgent,) * 2, params=(params, params))
    world.step()
    assert [a._valid_index for a in agents] == [0, 0]
    world.run()
    assert CountingModel.calls["std"] > 0
    assert world.current_step == world.n_steps


def test_std_env_with_std_placeholders():
    context = FixedPartnerNumbersStdContext(placeholder_types=(StdPlaceholder,) * 2, n_steps=N_STEPS, world_params=WORLD_PARAMS)
    env = StdMAEnv(
        FlexibleActionManager(context), FlexibleObservationManager(context), context=context, check_context=False, extra_checks=True
    )
    env.reset(seed=0)
    assert all(isinstance(a, StdPlaceholder) for a in env.controlled_agents.values())
    run_episode(env, seed=0)
    assert env.world.current_step == env.world.n_steps
