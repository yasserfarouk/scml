"""Tests for `scml.experiment` helpers used for placement grids."""

from __future__ import annotations

from multiprocessing import cpu_count

import pytest

from scml.experiment import generate_configs_factorial, generate_configs_single, jobs, run_config
from scml.oneshot import GreedyOneShotAgent, RandomOneShotAgent, SCML2024OneShotWorld
from scml.std import GreedyStdAgent, SCML2024StdWorld

BUG = pytest.mark.xfail(strict=True, reason="experiment.py bug (fixed in the next commit)")


@BUG
def test_jobs():
    assert jobs(1) == 1
    assert jobs(4) == 4
    assert jobs(0) == cpu_count()
    assert 1 <= jobs(0.5) <= cpu_count()


@BUG
def test_single_independent_variable_overrides_fixed():
    configs = generate_configs_single("n_steps", [3, 4], {"n_steps": 10, "x": 1}, n_worlds_per_condition=1)
    assert [c["n_steps"] for c in configs] == [3, 4]
    assert all(c["x"] == 1 for c in configs)


def test_factorial_combined_variables():
    configs = generate_configs_factorial({"a;b": [(1, 2), (3, 4)], "c": [5, 6]}, {"d": 0}, n_worlds_per_condition=2)
    assert len(configs) == 8
    assert {(c["a"], c["b"], c["c"]) for c in configs} == {(1, 2, 5), (1, 2, 6), (3, 4, 5), (3, 4, 6)}


@BUG
def test_run_config_with_oneshot_and_std_worlds_and_labels():
    for world_type, types in (
        (SCML2024OneShotWorld, [GreedyOneShotAgent, RandomOneShotAgent]),
        (SCML2024StdWorld, [GreedyStdAgent, GreedyStdAgent]),
    ):
        r = run_config(
            {"world_type": world_type, "agent_types": types, "agent_processes": [0, 1], "n_steps": 2, "_label": "mine"},
            funcs=[],
        )
        assert not r["failed_run"], r["exception"]
        assert r["_label"] == "mine"
        assert r["world_type"] == world_type.__name__
        assert "total_profit" in r and "n_negotiated_contracts" in r


@BUG
def test_run_config_world_type_by_name():
    r = run_config(
        {"world_type": "scml.oneshot.world.SCML2024OneShotWorld", "agent_types": GreedyOneShotAgent, "n_steps": 2},
        funcs=[],
    )
    assert not r["failed_run"], r["exception"]
    assert r["world_type"] == "SCML2024OneShotWorld"
