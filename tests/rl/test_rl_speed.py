from functools import partial

import numpy as np
import pytest

from scml.oneshot.context import FixedPartnerNumbersOneShotContext
from scml.oneshot.rl.action import FlexibleActionManager
from scml.oneshot.rl.env import OneShotEnv, make_vector_env
from scml.oneshot.rl.observation import FlexibleObservationManager


def _make_env(world_params: dict | None = None) -> OneShotEnv:
    context = FixedPartnerNumbersOneShotContext(world_params=world_params or {})
    return OneShotEnv(
        action_manager=FlexibleActionManager(context=context),
        observation_manager=FlexibleObservationManager(context=context),
        context=context,
    )


def test_env_does_not_save_world_details_every_step():
    env = _make_env()
    env.reset(seed=1)
    assert env._world._saved_details_level == 0


def test_env_keeps_explicit_saved_details_level():
    env = _make_env({"saved_details_level": 1})
    env.reset(seed=1)
    assert env._world._saved_details_level == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_vector_env_runs(asynchronous):
    n = 2
    venv = make_vector_env(partial(_make_env), n_envs=n, asynchronous=asynchronous)
    try:
        obs, _ = venv.reset(seed=3)
        assert obs.shape[0] == n
        assert venv.single_observation_space.contains(obs[0].astype(venv.single_observation_space.dtype))
        for _ in range(5):
            obs, rewards, terminated, truncated, _ = venv.step(venv.action_space.sample())
            assert obs.shape[0] == n
            assert rewards.shape == (n,)
            assert np.all(np.isfinite(rewards))
    finally:
        venv.close()


def test_vector_env_needs_n_envs():
    with pytest.raises(ValueError):
        make_vector_env(_make_env)
