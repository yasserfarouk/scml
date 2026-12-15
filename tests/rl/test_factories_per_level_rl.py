"""RL codecs, environments and self-play follow the 2027 OneShot factories per level (the real value and an
overridden one), for several world structures."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import scml.oneshot.rl.selfplay as rl_selfplay
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.marl import make_marl_context, make_marl_env
from scml.oneshot.rl.selfplay import SelfPlayTrainingContext, make_selfplay_env, selfplay_codec, selfplay_sizes
from scml.oneshot.world import SCML2027_ONESHOT_FACTORIES_PER_LEVEL

from ..world_sizes import FACTORIES_PER_LEVEL_VALUES, factories_per_level_of, set_oneshot_2027_factories_per_level

N_STEPS = 4


@pytest.fixture(params=FACTORIES_PER_LEVEL_VALUES)
def n_per_level(request, monkeypatch) -> int:
    return set_oneshot_2027_factories_per_level(monkeypatch, request.param)


def _run(env, seed: int = 0, max_steps: int = 50) -> int:
    obs, _ = env.reset(seed=seed)
    for k, o in obs.items():
        assert env.observation_space(k).contains(o)
    n = 0
    while env.agents and n < max_steps:
        obs, _, _, _, _ = env.step({k: env.action_space(k).sample() for k in env.agents})
        for k, o in obs.items():
            assert env.observation_space(k).contains(o)
        n += 1
    return n


def test_module_limits_are_the_constant():
    assert rl_selfplay.MIN_FACTORIES_PER_LEVEL == rl_selfplay.MAX_FACTORIES_PER_LEVEL == SCML2027_ONESHOT_FACTORIES_PER_LEVEL


@pytest.mark.parametrize("n_processes", [2, 3])
@pytest.mark.parametrize("placeholders", ["one", "level", "all"])
def test_marl_context_and_codec_follow_the_size(n_per_level, n_processes, placeholders):
    k = {"one": 1, "level": n_per_level, "all": n_per_level * n_processes}[placeholders]
    context = make_marl_context(k, 2027, n_steps=N_STEPS, n_processes=n_processes)
    assert context.n_agents_per_process == (n_per_level, n_per_level)
    params = context.extract_context_params(False)
    assert max(params.nsuppliers, params.nconsumers) == n_per_level
    world, agents = context.generate()
    assert len(agents) == k
    assert factories_per_level_of(world) == [n_per_level] * n_processes
    env = make_marl_env(context)
    assert _run(env) > 0


@pytest.mark.parametrize("placeholders", ["one", "level"])
def test_fast_simulator_follows_the_size(n_per_level, placeholders):
    k = 1 if placeholders == "one" else n_per_level
    env = make_marl_env(make_marl_context(k, 2027, n_steps=N_STEPS), fast=True)
    assert type(env).__name__ == "FastOneShotMAEnv"
    assert _run(env) > 0


def test_codec_size_grows_with_the_factories_per_level(monkeypatch):
    shapes = {}
    for n in FACTORIES_PER_LEVEL_VALUES:
        set_oneshot_2027_factories_per_level(monkeypatch, n)
        obs, act = selfplay_codec("oneshot", 2027)
        params = obs.context.extract_context_params(False)
        assert max(params.nsuppliers, params.nconsumers) == n
        shapes[n] = (obs.make_space().shape, act.make_space().shape)
    assert len(set(shapes.values())) == len(shapes)


def test_selfplay_follows_the_size(n_per_level):
    assert selfplay_sizes() == [(n_per_level, n_per_level)]
    assert SelfPlayTrainingContext(n_steps=N_STEPS).agents_per_level == (n_per_level, n_per_level)
    env = make_selfplay_env(fast=True, n_steps=N_STEPS)
    assert env.possible_agents == [f"agent_{i}" for i in range(2 * n_per_level)]
    assert _run(env) > 0
    assert env.world_size == (n_per_level, n_per_level)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("delta", [(0, 0), (-1, 0), (0, -1), (-1, -1)])
def test_selfplay_world_structures(n_per_level, fast, delta):
    size = tuple(n_per_level + d for d in delta)
    env = make_selfplay_env(fast=fast, n_steps=N_STEPS, agents_per_level=size)
    assert len(env.possible_agents) == sum(size)
    assert _run(env) > 0
    assert env.world_size == size


def test_selfplay_padding_over_an_explicit_range(n_per_level):
    lo = n_per_level - 1
    env = make_selfplay_env(fast=True, pad=True, n_steps=N_STEPS, min_factories_per_level=lo, max_factories_per_level=n_per_level)
    assert len(env.possible_agents) == 2 * n_per_level
    seen = set()
    for seed in range(8):
        _run(env, seed=seed)
        seen.add(env.world_size)
    assert seen <= {(a, b) for a in (lo, n_per_level) for b in (lo, n_per_level)}
    assert len(seen) > 1
    assert np.all([max(s) <= n_per_level for s in seen])


@pytest.mark.parametrize("fast", [True, False])
def test_2027_worlds_need_no_grouping(n_per_level, fast):
    """The default 2027 codec has one slot per partner: 2027 worlds never group partners."""
    from scml.oneshot.rl.common import _WARNED, GroupingWarning
    from scml.oneshot.rl.marl import deployment_context
    from scml.oneshot.rl.situation import AnyOneShotWorldContext

    _WARNED.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", GroupingWarning)
        assert _run(make_marl_env(make_marl_context(n_per_level, 2027, n_steps=N_STEPS), fast=fast)) > 0
        assert _run(make_selfplay_env(fast=fast, n_steps=N_STEPS)) > 0
        deploy = deployment_context(make_marl_context(1, 2027))
        any_world = AnyOneShotWorldContext(year=2027)
        assert any_world.n_agents_per_process == (n_per_level, n_per_level)
        for _ in range(3):
            world, _ = ANACOneShotContext(year=2027, n_steps=N_STEPS).generate()
            assert deploy.is_valid_world(world, raise_on_failure=True)
            assert any_world.is_valid_world(world, raise_on_failure=True)
