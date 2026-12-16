"""Background (non-competitor) agents of the ANAC runners, config generators and CLI tournament commands.

Pins every year's effective default (2021-2027, OneShot and Std) to the agents those tournaments really used
before the generators honoured the caller's list, except std 2027, whose tournament setup uses only the greedy
agent (`DefaultAgentsStd2027`), and checks that a caller's list is now used.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

import scml.utils as U
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, OneshotDoNothingAgent, RandDistOneShotAgent
from scml.std.agents import GreedyStdAgent, RandomStdAgent, StdDoNothingAgent, SyncRandomStdAgent

ONESHOT_DEFAULT = ("GreedyOneShotAgent", "RandDistOneShotAgent", "EqualDistOneShotAgent")
STD_DEFAULT = ("GreedyStdAgent", "RandomStdAgent", "SyncRandomStdAgent")
STD_DEFAULT_2027 = ("GreedyStdAgent",)
STD_OLD_DEFAULT = ("DecentralizingAgent", "MarketAwareIndDecentralizingAgent", "SatisficerAgent")

# what each runner's worlds contained before the fix (captured with configs_only on master 3c52f42)
EFFECTIVE_BEFORE_FIX = {
    **{f"anac{y}_oneshot": set(ONESHOT_DEFAULT) for y in range(2021, 2028) if y not in (2025, 2026)},
    "anac2025_oneshot": set(ONESHOT_DEFAULT),
    "anac2026_oneshot": set(ONESHOT_DEFAULT),
    **{f"anac{y}_std": set(STD_OLD_DEFAULT) for y in (2021, 2022, 2023)},
    **{f"anac{y}_std": set(STD_DEFAULT) for y in (2024, 2025, 2026)},
    # 2027 std tournament setup: greedy background only (a deliberate change, not a pin of earlier behaviour)
    "anac2027_std": set(STD_DEFAULT_2027),
}


class PinCompetitorA(OneshotDoNothingAgent):
    pass


class PinCompetitorB(OneshotDoNothingAgent):
    pass


class PinStdCompetitorA(StdDoNothingAgent):
    pass


class PinStdCompetitorB(StdDoNothingAgent):
    pass


def _background(runner_name, **kwargs) -> set[str]:
    track = runner_name.split("_")[1]
    comps = [PinCompetitorA, PinCompetitorB] if track == "oneshot" else [PinStdCompetitorA, PinStdCompetitorB]
    with tempfile.TemporaryDirectory() as d:
        path = getattr(U, runner_name)(
            competitors=comps, n_configs=3, n_runs_per_world=1, tournament_path=d, configs_only=True, compact=True, n_steps=10, **kwargs
        )
        types = set()
        for f in Path(path).glob("*.json"):
            cfg = json.loads(f.read_text(encoding="utf-8"))
            for t in cfg.get("world_params", {}).get("agent_types", []) + cfg.get("agent_types", []):
                if isinstance(t, str) and "Pin" not in t:
                    types.add(t.split(".")[-1])
        return types


@pytest.mark.parametrize("year", range(2021, 2028))
def test_oneshot_year_defaults_are_pinned(year):
    expected = (GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent)
    assert tuple(getattr(U, f"DefaultAgentsOneShot{year}")) == expected
    assert tuple(U.default_non_competitors(year, oneshot=True)) == expected


@pytest.mark.parametrize("year", range(2024, 2028))
def test_std_year_defaults_are_pinned(year):
    expected = (GreedyStdAgent,) if year == 2027 else (GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent)
    assert tuple(getattr(U, f"DefaultAgentsStd{year}")) == expected
    assert tuple(U.default_non_competitors(year, oneshot=False)) == expected


@pytest.mark.parametrize("runner", sorted(EFFECTIVE_BEFORE_FIX))
def test_runner_default_background_is_unchanged(runner):
    assert _background(runner) == EFFECTIVE_BEFORE_FIX[runner]


@pytest.mark.parametrize(
    "runner,agent",
    [
        ("anac2024_oneshot", RandDistOneShotAgent),
        ("anac2027_oneshot", EqualDistOneShotAgent),
        ("anac2024_std", RandomStdAgent),
        ("anac2027_std", SyncRandomStdAgent),
    ],
)
def test_runner_uses_the_callers_background_agents(runner, agent):
    assert _background(runner, non_competitors=[agent], non_competitor_params=[{}]) == {agent.__name__}


@pytest.mark.parametrize("year,ttype", [(2024, "oneshot"), (2027, "oneshot"), (2024, "std"), (2027, "std")])
@pytest.mark.parametrize("given", [None, "RandDistOneShotAgent"])
def test_cli_tournament_passes_background_agents(monkeypatch, year, ttype, given):
    from click.testing import CliRunner

    import scml.cli as cli

    seen = {}

    class _Stop(Exception):
        pass

    def capture(**kwargs):
        seen["non_competitors"] = kwargs["non_competitors"]
        raise _Stop()

    monkeypatch.setattr(cli, f"anac{year}_{ttype}", capture)
    args = [f"tournament{year}", "--ttype", ttype, "--configs", "1", "--runs", "1", "--steps", "10", "--serial"]
    if given:
        args += ["--non-competitors", given if ttype == "oneshot" else "RandomStdAgent"]
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, _Stop), result.output
    names = [n if isinstance(n, str) else f"{n.__module__}.{n.__name__}" for n in seen["non_competitors"]]
    short = [n.split(".")[-1] for n in names]
    if given:
        assert short == [given if ttype == "oneshot" else "RandomStdAgent"]
    else:
        expected = ONESHOT_DEFAULT if ttype == "oneshot" else (STD_DEFAULT_2027 if year == 2027 else STD_DEFAULT)
        assert tuple(short) == expected
