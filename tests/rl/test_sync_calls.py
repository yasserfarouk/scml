"""RL training environments run their negotiations with negmas ``sync_calls`` (no per-call timeout thread).

Deployed RL agents, normal worlds and tournaments keep the world's own setting.
"""

from __future__ import annotations

import random
import warnings
from typing import Any

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld
from scml.oneshot.agents import GreedyOneShotAgent, Placeholder
from scml.oneshot.context import FixedPartnerNumbersOneShotContext
from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotEnv, OneShotMAEnv, OneShotRLAgent
from scml.std import SCML2024StdWorld
from scml.std.agents import GreedyStdAgent
from scml.std.context import FixedPartnerNumbersStdContext
from scml.std.rl import StdEnv, StdMAEnv, StdRLAgent

SAO = "negmas.sao.SAOMechanism"
N_STEPS = 4


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _make_env(kind: str, world_params: dict[str, Any] | None = None, **kwargs):
    world_params = world_params if world_params is not None else {}
    if kind == "oneshot":
        context = FixedPartnerNumbersOneShotContext(n_steps=N_STEPS, world_params=world_params)
        env = OneShotEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, **kwargs)
    elif kind == "std":
        context = FixedPartnerNumbersStdContext(n_steps=N_STEPS, world_params=world_params)
        env = StdEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, extra_checks=False, **kwargs)
    elif kind == "oneshot-ma":
        context = FixedPartnerNumbersOneShotContext(placeholder_types=(Placeholder,) * 2, n_steps=N_STEPS, world_params=world_params)
        env = OneShotMAEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, **kwargs)
    elif kind == "std-ma":
        context = FixedPartnerNumbersStdContext(placeholder_types=(Placeholder,) * 2, n_steps=N_STEPS, world_params=world_params)
        env = StdMAEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context, **kwargs)
    else:
        raise ValueError(kind)
    return env, context


def _live_sync_calls(world) -> set[bool]:
    """The ``sync_calls`` setting of every mechanism the world created so far."""
    return {bool(n.mechanism.params["sync_calls"]) for n in world._negotiations.values()}


KINDS = ["oneshot", "std", "oneshot-ma", "std-ma"]


@pytest.mark.parametrize("kind", KINDS)
def test_env_uses_sync_calls_by_default(kind):
    env, _ = _make_env(kind)
    env.reset(seed=1)
    assert env._world.mechanisms[SAO]["sync_calls"] is True
    assert _live_sync_calls(env._world) == {True}


@pytest.mark.parametrize("kind", KINDS)
def test_env_sync_calls_can_be_turned_off(kind):
    env, _ = _make_env(kind, sync_calls=False)
    env.reset(seed=1)
    assert env._world.mechanisms[SAO]["sync_calls"] is False
    assert _live_sync_calls(env._world) == {False}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "world_params,env_sync,expected",
    [
        ({"sync_calls": False}, True, False),
        ({"sync_calls": True}, False, True),
        ({"mechanisms": {SAO: {"sync_calls": False}}}, True, False),
    ],
)
def test_env_respects_context_world_params(kind, world_params, env_sync, expected):
    env, context = _make_env(kind, world_params, sync_calls=env_sync)
    before = repr(context.world_params)
    env.reset(seed=1)
    assert _live_sync_calls(env._world) == {expected}
    assert repr(context.world_params) == before


@pytest.mark.parametrize("kind", KINDS)
def test_env_does_not_change_its_context(kind):
    env, context = _make_env(kind)
    env.reset(seed=1)
    assert env._world.mechanisms[SAO]["sync_calls"] is True
    assert context.world_params == {}
    # worlds generated directly from the same context (outside the env) keep the world default
    world, _ = context.generate()
    assert world.mechanisms[SAO]["sync_calls"] is False


@pytest.mark.parametrize(
    "world_type,rl_type,other",
    [(SCML2024OneShotWorld, OneShotRLAgent, GreedyOneShotAgent), (SCML2024StdWorld, StdRLAgent, GreedyStdAgent)],
)
def test_deployed_rl_agents_keep_world_default(world_type, rl_type, other):
    # importing and using the RL environments above must not change normal (tournament) worlds
    random.seed(0)
    world = world_type(**world_type.generate([rl_type, other], n_steps=10))
    assert world.mechanisms[SAO]["sync_calls"] is False
    world.step(n_neg_steps=1)  # stop after the first negotiation round so that the mechanisms are still live
    assert _live_sync_calls(world) == {False}


def _episode(kind: str, sync_calls: bool, seed: int = 7):
    """Runs a full episode with seeded random actions and returns everything observable."""
    env, _ = _make_env(kind, sync_calls=sync_calls)
    random.seed(seed)
    np.random.seed(seed)
    multi = kind.endswith("-ma")
    obs, _ = env.reset(seed=seed)
    if not multi:
        env.action_space.seed(seed)
    trace: list[Any] = []

    def _rec(x):
        if isinstance(x, dict):
            return {k: _rec(v) for k, v in x.items()}
        return np.asarray(x).tolist()

    trace.append(_rec(obs))
    if multi:
        while env.agents:
            actions = {a: env.action_space(a).sample() for a in env.agents}
            obs, rewards, terms, truncs, _ = env.step(actions)
            trace.append((_rec(obs), rewards, terms, truncs))
    else:
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
            trace.append((_rec(obs), reward, terminated, truncated))
    world = env._world
    assert world.mechanisms[SAO]["sync_calls"] is sync_calls
    scores = sorted((k, repr(v)) for k, v in world.scores().items())
    keys = ("seller_name", "buyer_name", "quantity", "unit_price", "delivery_time", "product", "signed_at", "concluded_at")
    contracts = sorted(repr(tuple(str(c.get(k)) for k in keys)) for c in world.saved_contracts)
    return trace, scores, contracts, world.current_step


@pytest.mark.parametrize("kind", KINDS)
def test_sync_calls_does_not_change_episodes(kind):
    assert _episode(kind, sync_calls=True) == _episode(kind, sync_calls=False)
