"""Episode mechanics of `OneShotEnv`: seeding, termination, the last day and the observation history."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from scml.oneshot.context import FixedPartnerNumbersOneShotContext, SupplierContext
from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager, OneShotEnv


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _env(context=None):
    context = context if context is not None else FixedPartnerNumbersOneShotContext(n_steps=5)
    return OneShotEnv(FlexibleActionManager(context), FlexibleObservationManager(context), context=context)


def _run(env, seed, action_seed=0):
    rng = np.random.default_rng(action_seed)
    obs, _ = env.reset(seed=seed)
    trace, terminated, total = [obs], False, 0.0
    while not terminated:
        obs, reward, terminated, truncated, _ = env.step(rng.integers(0, env.action_space.nvec))
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        trace.append(obs)
        total += reward
    return trace, total


def test_same_seed_same_episode():
    env = _env(SupplierContext(n_steps=(20, 30)))
    a, ra = _run(env, seed=3)
    b, rb = _run(env, seed=3)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert ra == rb


def test_passes_the_gymnasium_env_checker():
    check_env(_env(), skip_render_check=True)


def test_the_last_day_is_played():
    env = _env()
    _run(env, seed=0)
    assert env._world.current_step == env._world.n_steps, "the episode ended before the world did"


def test_the_last_day_is_negotiated_by_the_learner():
    """Count the days on which the env asked the learner for an action."""
    env = _env()
    obs, _ = env.reset(seed=1)
    days, terminated = set(), False
    while not terminated:
        days.add(env._world.current_step)
        obs, _, terminated, _, _ = env.step(env.action_space.sample())
    assert days == set(range(env._world.n_steps))


def test_reset_clears_the_offer_history():
    env = _env()
    _run(env, seed=0)
    om = env._obs_manager
    assert any(om._previous_offers), "the episode should have left some history"
    n = len(om._previous_offers)
    first = env.reset(seed=1)[0]
    history = np.asarray(first)[om.n_partners * 2 : om.n_partners * 2 + n]
    assert not history.any()
