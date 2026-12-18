"""The fast/standard simulator switch: `make_rl_env`, `make_vector_env`, `make_marl_env` and the MARL template."""

from __future__ import annotations

import importlib
from functools import partial

import numpy as np
import pytest

from scml.oneshot.agents import GreedyOneShotAgent, Placeholder, RandomOneShotAgent
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl import OneShotEnv, OneShotMAEnv, make_rl_env, make_vector_env, use_fast_simulator
from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv
from scml.oneshot.rl.marl import SingleAgentView, make_marl_context, make_marl_env, train_best_response
from scml.oneshot.rl.single_price import make_single_price_context

from .test_marl_trainers import template  # noqa: F401 (fixture)

STANDARD = (False, "standard")
FAST = (True, "fast")


def _play(env, n=3):
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(n):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.isfinite(reward)
        if terminated or truncated:
            break


@pytest.mark.parametrize("fast", STANDARD + FAST + ("auto",))
def test_make_rl_env_both_simulators_run(fast):
    env = make_rl_env(fast=fast, n_steps=5)
    assert type(env) is (OneShotEnv if fast in STANDARD else FastOneShotEnv)
    _play(env)


def test_make_rl_env_same_spaces_either_way():
    fast, standard = make_rl_env(fast=True, n_steps=5), make_rl_env(fast=False, n_steps=5)
    assert fast.observation_space == standard.observation_space
    assert fast.action_space == standard.action_space


def test_auto_picks_fast_for_2024_2027_oneshot_and_standard_otherwise():
    from scml.std.rl import StdEnv, StdMAEnv

    assert type(make_rl_env(fast="auto", n_steps=5)) is FastOneShotEnv
    for year in (2024, 2025, 2026):  # two prices per negotiation
        assert type(make_rl_env(fast="auto", year=year, n_steps=5)) is FastOneShotEnv
        assert type(make_marl_env(n_agents=2, year=year, n_steps=5, fast="auto")) is FastOneShotMAEnv
    assert type(make_rl_env(fast="auto", year=2023, n_steps=5)) is OneShotEnv
    assert type(make_rl_env(fast="auto", track="std", n_steps=5)) is StdEnv
    assert type(make_marl_env(n_agents=2, n_steps=5, fast="auto")) is FastOneShotMAEnv
    assert type(make_marl_env(n_agents=2, year=2023, n_steps=5, fast="auto")) is OneShotMAEnv
    assert type(make_marl_env(n_agents=2, track="std", n_steps=5, fast="auto")) is StdMAEnv
    # partners without a fast port
    other = make_single_price_context(ANACOneShotContext, n_steps=5, non_competitors=(RandomOneShotAgent,))
    assert not use_fast_simulator(other, "auto")
    assert type(make_rl_env(other, fast="auto")) is OneShotEnv


@pytest.mark.parametrize(
    "kwargs",
    [{"year": 2023}, {"track": "std"}],
)
def test_fast_true_raises_when_unsupported(kwargs):
    with pytest.raises(ValueError, match="fast simulator"):
        make_rl_env(fast=True, n_steps=5, **kwargs)
    with pytest.raises(ValueError, match="fast simulator"):
        make_marl_env(n_agents=2, fast=True, n_steps=5, **kwargs)


def test_fast_true_raises_for_partners_without_a_port():
    context = make_single_price_context(ANACOneShotContext, n_steps=5, non_competitors=(GreedyOneShotAgent, RandomOneShotAgent))
    with pytest.raises(ValueError, match="RandomOneShotAgent"):
        make_rl_env(context, fast=True)
    assert use_fast_simulator(make_marl_context(1, n_steps=5), True)


def test_unknown_simulator_raises():
    with pytest.raises(ValueError, match="Unknown simulator"):
        make_rl_env(fast="quick", n_steps=5)


@pytest.mark.parametrize("fast", [False, True])
def test_make_vector_env_forwards_fast(fast):
    venv = make_vector_env(n_envs=2, asynchronous=False, fast=fast, env_params={"n_steps": 5})
    assert all(type(e) is (FastOneShotEnv if fast else OneShotEnv) for e in venv.envs)
    venv.reset(seed=0)
    venv.step(venv.action_space.sample())
    venv.close()
    # a custom maker receives fast too
    venv = make_vector_env(partial(make_rl_env, n_steps=5), n_envs=1, asynchronous=False, fast=fast)
    assert type(venv.envs[0]) is (FastOneShotEnv if fast else OneShotEnv)
    venv.close()


@pytest.mark.parametrize("fast", [False, True])
def test_train_best_response_forwards_fast(fast):
    pytest.importorskip("stable_baselines3")
    env = make_marl_env(n_agents=1, n_steps=5, fast=fast)
    assert type(env) is (FastOneShotMAEnv if fast else OneShotMAEnv)
    _play(SingleAgentView(env))
    model = train_best_response(None, 64, n_agents=1, n_steps=5, fast=fast, algorithm_params={"n_steps": 64, "batch_size": 64})
    assert model.num_timesteps >= 64


def test_make_rl_env_rejects_context_params_with_context():
    with pytest.raises(ValueError):
        make_rl_env(make_marl_context(1, placeholder_types=(Placeholder,)), n_steps=5)


@pytest.mark.parametrize("mode", ["selfplay", "single"])
@pytest.mark.parametrize("simulator", ["fast", "standard"])
def test_template_trains_with_either_simulator(template, mode, simulator):  # noqa: F811
    common = template
    env = common.make_env(1 if mode == "single" else 2, 5, simulator)
    assert type(env) is (FastOneShotMAEnv if simulator == "fast" else OneShotMAEnv)
    train = importlib.import_module("myagent.train")
    train.main(
        ["--mode", mode, "--simulator", simulator, "--timesteps", "64", "--agents", "2", "--days", "5", "--out", str(common.MODEL_PATH)]
    )
    assert common.MODEL_PATH.exists()


def test_template_auto_is_the_default_and_picks_fast(template):  # noqa: F811
    assert template.SIMULATOR == "auto"
    assert type(template.make_env(2, 5)) is FastOneShotMAEnv


def test_rl_training_speed_switch_snippet_runs():
    """Runs the snippet of docs/rl_training_speed.rst that shows the simulator switch."""
    import re
    import textwrap
    from pathlib import Path

    text = (Path(__file__).parents[2] / "docs" / "rl_training_speed.rst").read_text(encoding="utf-8")
    blocks = [textwrap.dedent(b) for b in re.findall(r"\.\. code:: python\n\n((?:    .*\n|\n)+)", text)]
    snippets = [b for b in blocks if "make_rl_env" in b]
    assert len(snippets) == 1
    namespace: dict = {}
    exec(snippets[0], namespace)
    assert type(namespace["env"]) is FastOneShotEnv
    assert type(namespace["old"]) is OneShotEnv
    assert type(namespace["multi"]) is FastOneShotMAEnv
