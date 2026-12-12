"""Runs the python snippets of docs/marl.rst (with tiny training budgets)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOC = Path(__file__).parents[2] / "docs" / "marl.rst"


def _snippets() -> list[str]:
    text = DOC.read_text()
    blocks = []
    for m in re.finditer(r"\.\. code-block:: python\n\n((?:    .*\n|\n)+)", text):
        lines = [line[4:] if line.startswith("    ") else line for line in m.group(1).splitlines()]
        blocks.append("\n".join(lines))
    return blocks


def test_docs_have_snippets():
    assert len(_snippets()) >= 3


def test_marl_docs_snippets_run():
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("supersuit")
    namespace = {"TIMESTEPS": 256, "N_WORLDS": 1}
    for snippet in _snippets():
        exec(compile(snippet, str(DOC), "exec"), namespace)  # noqa: S102
    assert namespace["results"]["marl"]["fallbacks"] == 0
    assert set(namespace["gap"]) == {"policy", "best_response", "gap"}
