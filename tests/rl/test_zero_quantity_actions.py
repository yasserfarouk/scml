"""An action with no quantity for a partner ends that negotiation without an invalid offer."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from scml.oneshot.rl.env import make_rl_env


def _zero_quantity_action(env) -> np.ndarray:
    """Quantity 0 and a non-zero price (index) for every partner slot."""
    space = env.action_space
    action = np.zeros(space.shape, dtype=space.dtype)
    action[1::2] = 1
    return action


@pytest.mark.parametrize("track", ["oneshot", "std"])
@pytest.mark.parametrize("fast", [False, True], ids=["standard", "fast"])
def test_zero_quantity_ends_the_negotiation_without_invalid_offers(track, fast):
    if fast and track == "std":
        pytest.skip("the fast simulator is OneShot only")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = make_rl_env(track=track, year=2027, fast=fast, n_steps=5)
        env.reset(seed=1)
        action = _zero_quantity_action(env)
        for _ in range(200):
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    if fast:
        invalid = sum(len(_) for _ in env.unwrapped._sim.invalid_offers) if hasattr(env.unwrapped, "_sim") else 0
    else:
        invalid = sum(len(_) for _ in env.unwrapped._world.invalid_offers.values())
    assert invalid == 0
