"""Runs the placement examples in `examples/placement` with tiny settings."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent.parent / "examples" / "placement"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"placement_example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_are_all_tested():
    found = {p.stem for p in EXAMPLES.glob("*.py")}
    assert found == {
        "one_type_per_level",
        "agent_in_specific_factory",
        "mirrored_comparison",
        "placement_grid",
        "single_strategy_worlds",
        "custom_controller",
    }


def test_one_type_per_level():
    results = _load("one_type_per_level").main(n_steps=3)
    assert {lvl for _, lvl in results["oneshot"]} == {0, 1}
    assert {t for t, lvl in results["oneshot"] if lvl == 0} == {"GreedyOneShotAgent"}
    assert {t for t, lvl in results["oneshot"] if lvl == 1} == {"RandomOneShotAgent"}
    assert {lvl for _, lvl in results["std"]} == {0, 1, 2}


def test_agent_in_specific_factory():
    results = _load("agent_in_specific_factory").main(n_steps=3)
    assert set(results) == {"oneshot", "std"}


def test_mirrored_comparison():
    results = _load("mirrored_comparison").main(n_configs=1, n_steps=3)
    assert set(results["oneshot"]) == {"GreedyOneShotAgent", "SyncRandomOneShotAgent"}
    assert set(results["std"]) == {"GreedyStdAgent", "SyncRandomStdAgent"}


def test_placement_grid():
    df = _load("placement_grid").main(n_worlds=1, n_steps=3, n_jobs=1)
    assert len(df) == 6
    assert not df["failed_run"].any(), df["exception"].tolist()
    assert set(df["_placement"]) == {"A-up/B-down", "B-up/A-down", "mixed"}
    assert set(df["world_type"]) == {"SCML2024OneShotWorld", "SCML2024StdWorld"}


@pytest.mark.parametrize("name", ["single_strategy_worlds", "custom_controller"])
def test_single_strategy_examples(name):
    results = _load(name).main(n_steps=3)
    assert results
    assert all("total_profit" in m for m in results.values())
