"""CLI tournaments use the year runner's default number of configurations unless --configs is given."""

from __future__ import annotations

import inspect

import pytest
from click.testing import CliRunner

import scml.cli as cli
import scml.utils as utils


class _Stop(Exception):
    pass


@pytest.mark.parametrize("year,ttype,expected", [(2024, "std", 5), (2026, "oneshot", 5), (2027, "oneshot", 20), (2027, "std", 20)])
def test_year_runner_defaults(year, ttype, expected):
    assert inspect.signature(getattr(utils, f"anac{year}_{ttype}")).parameters["n_configs"].default == expected


@pytest.mark.parametrize("given", [None, 3])
def test_tournament_uses_the_runner_default_configs(monkeypatch, given):
    seen = {}

    def capture(*, n_configs=7, **kwargs):
        seen["n_configs"] = n_configs
        raise _Stop()

    monkeypatch.setattr(cli, "anac2027_std", capture)
    args = ["tournament2027", "--ttype", "std", "--runs", "1", "--steps", "10", "--serial"]
    if given is not None:
        args += ["--configs", str(given)]
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, _Stop), result.output
    assert seen["n_configs"] == (7 if given is None else given)
