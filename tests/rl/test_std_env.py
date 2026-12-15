"""Regression tests for `StdEnv` (the single-agent std RL environment)."""

from __future__ import annotations

import warnings

from scml.std.agents.nothing import StdPlaceholder
from scml.std.context import FixedPartnerNumbersStdContext
from scml.std.rl import FlexibleActionDecoder, FlexibleObservationEncoder, StdEnv


def _make(**kwargs) -> StdEnv:
    context = FixedPartnerNumbersStdContext(n_steps=5)
    return StdEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, **kwargs)


def test_std_env_constructor_passes_arguments_by_name():
    # StdEnv used to pass its arguments positionally to OneShotEnv whose order differs,
    # so `context` received `render_mode` (None) and construction failed.
    context = FixedPartnerNumbersStdContext(n_steps=5)
    env = StdEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, render_mode="human")
    assert env._context is context
    assert env._agent_type is StdPlaceholder
    assert env.render_mode == "human"
    assert env._extra_checks is True
    assert env._skip_after_negotiations is True


def test_std_env_runs_an_episode_with_extra_checks():
    # with extra_checks (the default), reset() used to fail because the world was checked
    # against the context's placeholder type (oneshot `Placeholder`) instead of `StdPlaceholder`.
    env = _make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _ = env.reset(seed=1)
        assert isinstance(env._agent, StdPlaceholder)
        terminated, n = False, 0
        while not terminated:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert not truncated
            assert isinstance(reward, float)
            n += 1
    assert n > 0
    assert env._extra_checks is True
