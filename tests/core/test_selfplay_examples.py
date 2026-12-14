"""Runs the self-play examples in `examples/selfplay` with tiny settings."""

from __future__ import annotations

import importlib.util
from pathlib import Path

EXAMPLES = Path(__file__).parent.parent.parent / "examples" / "selfplay"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"selfplay_example_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_are_all_tested():
    assert {p.stem for p in EXAMPLES.glob("*.py")} == {"oneshot_selfplay", "std_selfplay"}


def test_oneshot_selfplay(tmp_path):
    results = _load("oneshot_selfplay").main(n_configs=1, n_steps=3, parallelism="serial", path=tmp_path, verbose=False)
    assert len(results.worlds) == 4
    assert (tmp_path / "summary.csv").exists()


def test_std_selfplay():
    results = _load("std_selfplay").main(n_configs=1, n_steps=3, parallelism="serial", verbose=False)
    assert len(results.worlds) == 3
    assert set(results.worlds["isolation"]) == {"process"}
