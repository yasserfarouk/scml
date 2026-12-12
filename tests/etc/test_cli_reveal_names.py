"""CLI --reveal-names/--hide-names: hidden by default from 2027, shown by default for earlier years."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

import scml.cli as cli


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "year,flag,expected",
    [
        (2024, None, True),
        (2026, None, True),
        (2027, None, False),
        (2027, "--reveal-names", True),
        (2024, "--hide-names", False),
    ],
)
@pytest.mark.parametrize("ttype", ["oneshot", "std"])
def test_tournament_names(monkeypatch, year, flag, expected, ttype):
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(cli, f"anac{year}_{ttype}", capture)
    args = [f"tournament{year}", "--ttype", ttype, "--configs", "1", "--runs", "1", "--steps", "10", "--serial"]
    if flag:
        args.append(flag)
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, _Stop), result.output
    assert seen["agent_names_reveal_type"] is expected


@pytest.mark.parametrize(
    "year,flag,expected",
    [(2024, None, True), (2027, None, False), (2027, "--reveal-names", True), (2025, "--hide-names", False)],
)
@pytest.mark.parametrize("oneshot", [True, False])
def test_run_names(monkeypatch, tmp_path, year, flag, expected, oneshot):
    name = f"SCML{year}{'OneShot' if oneshot else 'Std'}World"
    base = getattr(cli, name)
    seen = {}

    class Recording(base):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            raise _Stop()

    monkeypatch.setattr(cli, name, Recording)
    args = [f"run{year}", "--steps", "5", "--log", str(tmp_path), "--oneshot" if oneshot else "--std"]
    if flag:
        args.append(flag)
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, _Stop), result.output
    assert seen["agent_name_reveals_type"] is expected
