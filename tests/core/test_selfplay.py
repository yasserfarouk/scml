"""Tests of the self-play evaluation (`scml.selfplay`)."""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import scml.oneshot.agents as oneshot_agents
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent, RandomOneShotAgent
from scml.oneshot.world import SCML2027OneShotWorld
from scml.selfplay import (
    SelfPlayResults,
    _holm,
    _wilcoxon,
    fresh_class,
    isolation_roots,
    selfplay_configs,
    selfplay_evaluation,
    selfplay_metrics,
    selfplay_world,
    selfplay_world_size,
    selfplay_world_type,
    state_changes,
    state_snapshot,
)
from scml.std.agents import GreedyStdAgent, RandomStdAgent
from scml.std.world import SCML2027StdWorld
from scml.utils import anac2027_oneshot_selfplay, anac2027_std_selfplay

from .selfplay_agents import Board, ClassColluder, GreedyStdColluder, HelperColluder, HonestCounter, ModuleColluder

FAST: dict = {"n_steps": 3, "parallelism": "serial"}


def _agents(world):
    return [world.agents[aid]._obj for aid in world.non_system_agent_ids]


@pytest.fixture(autouse=True)
def _reset_colluders():
    import tests.core.selfplay_agents as m

    ClassColluder.members.clear()
    Board.notes.clear()
    GreedyStdColluder.members.clear()
    m._REGISTRY.clear()
    yield


@pytest.mark.parametrize(
    "track,agent,world_type",
    [("oneshot", GreedyOneShotAgent, SCML2027OneShotWorld), ("std", GreedyStdAgent, SCML2027StdWorld)],
)
@pytest.mark.parametrize("isolation", ["off", "check", "process"])
def test_every_factory_runs_its_own_instance(track, agent, world_type, isolation):
    config = selfplay_configs(1, track, n_steps=3, seed=1)[0]
    assert selfplay_world_type(track, 2027) is world_type
    world = selfplay_world(config, agent, isolation=isolation)
    assert isinstance(world, world_type)
    agents = _agents(world)
    mn, _, levels = selfplay_world_size(track, 2027)
    assert len(agents) == len(config["agent_params"]) >= mn * (levels if isinstance(levels, int) else min(levels))
    assert all(type(a).__qualname__ == agent.__qualname__ for a in agents)
    assert len({id(a) for a in agents}) == len(agents)
    if isolation == "process":
        assert len({id(type(a)) for a in agents}) == len(agents)
        assert all(type(a) is not agent for a in agents)
    else:
        assert all(type(a) is agent for a in agents)
    world.run()
    m = selfplay_metrics(world)
    assert m["n_factories"] == len(agents)
    assert math.isfinite(m["mean_factory_score"])


def test_configs_follow_the_year_tournament_settings():
    config = selfplay_configs(1, "oneshot", seed=4)[0]
    levels = [p.level for p in config["profiles"]]
    assert sorted(set(levels)) == [0, 1]
    mn, mx, _ = selfplay_world_size("oneshot", 2027)
    assert all(mn <= levels.count(lvl) <= mx for lvl in (0, 1))
    assert 50 <= config["n_steps"] <= 200
    assert config["neg_n_steps"] == 20
    assert config["info"]["expected_welfare"] > 0
    std = selfplay_configs(1, "std", n_steps=3, seed=4)[0]
    assert 2 <= len({p.level for p in std["profiles"]}) <= 4


def test_competitors_play_identical_configs(tmp_path):
    res = selfplay_evaluation([GreedyOneShotAgent, RandomOneShotAgent, EqualDistOneShotAgent], n_configs=2, seed=5, path=tmp_path, **FAST)
    w = res.worlds
    assert len(w) == 6
    for _, group in w.groupby("config"):
        assert group["config_hash"].nunique() == 1
        assert group["seed"].nunique() == 1
        assert group["expected_welfare"].nunique() == 1
        assert group["n_exogenous_contracts"].nunique() == 1
        assert group["exogenous_quantity"].nunique() == 1
    assert w.groupby("config")["config_hash"].first().nunique() == 2
    # the same config gives the same profiles and exogenous contracts to every competitor
    config = selfplay_configs(1, n_steps=3, seed=5, path=tmp_path / "configs")[0]
    worlds = [selfplay_world(config, t) for t in (GreedyOneShotAgent, RandomOneShotAgent)]
    profiles = [[w.agent_profiles[a] for a in w.non_system_agent_ids] for w in worlds]
    assert [p.cost for p in profiles[0]] == [p.cost for p in profiles[1]]
    assert [p.level for p in profiles[0]] == [p.level for p in profiles[1]]
    ex = [sorted(str((sorted(c.partners), c.agreement)) for cs in w.exogenous_contracts.values() for c in cs) for w in worlds]
    assert ex[0] == ex[1] and len(ex[0]) > 0


def test_reproducible_from_seed():
    kw = dict(n_configs=2, seed=11, **FAST)
    a = selfplay_evaluation([RandDistOneShotAgent, RandomOneShotAgent], **kw).worlds
    b = selfplay_evaluation([RandDistOneShotAgent, RandomOneShotAgent], **kw).worlds
    cols = ["competitor", "config", "config_hash", "mean_factory_score", "total_profit", "n_negotiated_contracts"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    c = selfplay_evaluation([RandDistOneShotAgent, RandomOneShotAgent], n_configs=2, seed=12, **FAST).worlds
    assert set(c["config_hash"]) != set(a["config_hash"])


def test_resume_skips_finished_worlds(tmp_path):
    comps = [GreedyOneShotAgent, RandomOneShotAgent]
    ran = []
    first = selfplay_evaluation(comps, n_configs=2, seed=3, path=tmp_path, progress_callback=lambda r, k, n: ran.append(r), **FAST)
    assert len(ran) == 4
    files = sorted((tmp_path / "worlds").glob("*.json"))
    assert len(files) == 4
    files[0].unlink()  # as if interrupted before this world finished
    ran.clear()
    second = selfplay_evaluation(comps, n_configs=2, path=tmp_path, progress_callback=lambda r, k, n: ran.append(r), **FAST)
    assert len(ran) == 1
    cols = ["competitor", "config", "mean_factory_score"]
    pd.testing.assert_frame_equal(first.worlds[cols], second.worlds[cols])
    # more configs: only the new ones run, the old configs are reused
    ran.clear()
    third = selfplay_evaluation(comps, n_configs=3, path=tmp_path, progress_callback=lambda r, k, n: ran.append(r), **FAST)
    assert len(ran) == 2 and {r["config"] for r in ran} == {2}
    assert len(third.worlds) == 6
    assert second.settings["seed"] == third.settings["seed"] == 3
    with pytest.raises(ValueError):
        selfplay_evaluation(comps, track="std", n_configs=1, path=tmp_path, **FAST)
    loaded = SelfPlayResults.load(tmp_path)
    assert len(loaded.worlds) == 6
    assert list(loaded.ranking()["competitor"]) == list(third.ranking()["competitor"])


def test_isolation_check_flags_colluders():
    res = selfplay_evaluation([ClassColluder, ModuleColluder, HonestCounter, GreedyOneShotAgent], n_configs=1, seed=2, **FAST)
    s = res.summary().set_index("competitor")
    assert s.loc["ClassColluder", "flagged"]
    assert "ClassColluder.members" in s.loc["ClassColluder", "isolation_flags"]
    assert s.loc["ModuleColluder", "flagged"]
    assert "selfplay_agents:_REGISTRY" in s.loc["ModuleColluder", "isolation_flags"]
    assert not s.loc["HonestCounter", "flagged"]
    assert not s.loc["GreedyOneShotAgent", "flagged"]
    # flagged competitors are marked, not dropped
    assert set(res.ranking()["competitor"]) == {"ClassColluder", "ModuleColluder", "HonestCounter", "GreedyOneShotAgent"}


def test_isolation_check_flags_helper_class_state():
    res = selfplay_evaluation([HelperColluder, HonestCounter], n_configs=1, seed=2, **FAST)
    s = res.summary().set_index("competitor")
    assert s.loc["HelperColluder", "flagged"]
    assert "selfplay_agents.Board.notes" in s.loc["HelperColluder", "isolation_flags"]
    assert not s.loc["HonestCounter", "flagged"]


def test_failing_competitor_stays_in_the_summary():
    res = selfplay_evaluation([GreedyOneShotAgent, GreedyOneShotAgent], [None, {"no_such_param": 1}], n_configs=2, seed=2, **FAST)
    s = res.ranking().set_index("competitor")
    assert set(s.index) == {"GreedyOneShotAgent#1", "GreedyOneShotAgent#2"}
    assert s.loc["GreedyOneShotAgent#2", "n_failed"] == 2
    assert math.isnan(s.loc["GreedyOneShotAgent#2", "mean_factory_score"])
    assert s.loc["GreedyOneShotAgent#1", "n_configs"] == 2 and s.loc["GreedyOneShotAgent#1", "rank"] == 1
    assert res.worlds["error"].str.contains("no_such_param").sum() == 2


def test_builtin_agents_are_never_flagged():
    res = selfplay_evaluation(
        [GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent, RandomOneShotAgent], n_configs=1, seed=8, **FAST
    )
    assert not res.worlds["flagged"].any(), res.worlds["isolation_flags"].tolist()


@pytest.mark.parametrize("agent", [ClassColluder, ModuleColluder, HelperColluder])
def test_process_isolation_prevents_collusion(agent):
    config = selfplay_configs(1, n_steps=3, seed=6)[0]
    shared = selfplay_world(config, agent, isolation="off")
    shared.step()
    n = len(_agents(shared))
    assert all(len(a.peers) == n for a in _agents(shared))
    separate = selfplay_world(config, agent, isolation="process")
    separate.step()
    assert all(a.peers == [a.id] for a in _agents(separate))


def test_process_isolation_in_an_evaluation_leaves_the_original_untouched():
    res = selfplay_evaluation([ClassColluder, GreedyOneShotAgent], n_configs=1, seed=2, isolation="process", **FAST)
    assert ClassColluder.members == []
    assert not res.worlds["flagged"].any()
    assert set(res.worlds["isolation"]) == {"process"}


def test_fresh_class_restores_modules():
    import scml.oneshot.agents.greedy as greedy

    before = dict(sys.modules)
    fresh = fresh_class(GreedyOneShotAgent)
    assert fresh is not GreedyOneShotAgent and fresh.__qualname__ == GreedyOneShotAgent.__qualname__
    assert issubclass(fresh, oneshot_agents.OneShotAgent) if hasattr(oneshot_agents, "OneShotAgent") else True
    assert sys.modules["scml.oneshot.agents.greedy"] is greedy
    assert oneshot_agents.greedy is greedy
    assert set(sys.modules) == set(before)
    assert isolation_roots(GreedyOneShotAgent) == ("scml.oneshot.agents.greedy",)
    assert isolation_roots(ClassColluder) == ("tests",)
    a, b = fresh_class(ClassColluder), fresh_class(ClassColluder)
    assert a is not b and a.members is not b.members is not ClassColluder.members


def test_fresh_class_falls_back_to_a_copy_for_local_classes():
    class Local(EqualDistOneShotAgent):
        members: list = []

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        copy = fresh_class(Local)
    assert any("cannot be imported again" in str(_.message) for _ in w)
    assert issubclass(copy, Local) and copy.members is not Local.members


def test_state_snapshot_detects_in_place_changes():
    before = state_snapshot(ClassColluder)
    ClassColluder.members.append("x")
    changes = state_changes(before, state_snapshot(ClassColluder))
    assert any("ClassColluder.members (changed)" in c for c in changes)
    ClassColluder.new_attr = 1  # type: ignore
    try:
        assert any("new_attr (added)" in c for c in state_changes(before, state_snapshot(ClassColluder)))
    finally:
        del ClassColluder.new_attr  # type: ignore


def test_std_selfplay():
    res = selfplay_evaluation([GreedyStdAgent, RandomStdAgent, GreedyStdColluder], track="std", n_configs=1, seed=3, **FAST)
    s = res.summary().set_index("competitor")
    assert len(s) == 3
    assert s.loc["GreedyStdColluder", "flagged"] and not s.loc["GreedyStdAgent", "flagged"]
    assert (res.worlds["idle_line_cost"] >= 0).all()
    assert res.settings["world_type"].endswith("SCML2027StdWorld")
    config = selfplay_configs(1, "std", n_steps=3, seed=3)[0]
    world = selfplay_world(config, GreedyStdColluder, isolation="process")
    world.step()
    assert all(type(a).members == [a.id] for a in _agents(world))


def test_year_wrappers_and_bare_names():
    res = anac2027_oneshot_selfplay(["GreedyOneShotAgent", "RandomOneShotAgent"], n_configs=1, seed=1, **FAST)
    assert res.competitors == ["GreedyOneShotAgent", "RandomOneShotAgent"]
    assert res.settings["year"] == 2027 and res.settings["track"] == "oneshot"
    std = anac2027_std_selfplay(["GreedyStdAgent"], n_configs=1, seed=1, isolation="off", **FAST)
    assert std.settings["track"] == "std" and len(std.worlds) == 1


def test_other_years():
    res = selfplay_evaluation([GreedyOneShotAgent], year=2024, n_configs=1, seed=1, **FAST)
    assert res.settings["world_type"].endswith("SCML2024OneShotWorld")
    with pytest.raises(ValueError):
        selfplay_world_type("std", 2022)


def test_same_class_twice_with_different_params():
    res = selfplay_evaluation([GreedyOneShotAgent, GreedyOneShotAgent], [None, {"concession_exponent": 1.0}], n_configs=1, seed=1, **FAST)
    assert res.competitors == ["GreedyOneShotAgent#1", "GreedyOneShotAgent#2"]


def test_parallel_matches_serial():
    kw = {"n_configs": 2, "seed": 9, "n_steps": 3}
    serial = selfplay_evaluation([GreedyOneShotAgent, RandDistOneShotAgent], parallelism="serial", **kw).worlds
    parallel = selfplay_evaluation([GreedyOneShotAgent, RandDistOneShotAgent], parallelism="parallel:2", **kw).worlds
    cols = ["competitor", "config", "config_hash", "mean_factory_score"]
    pd.testing.assert_frame_equal(serial[cols], parallel[cols])


def test_statistics():
    assert _wilcoxon(np.zeros(5)) == (0.0, 1.0)
    assert math.isnan(_wilcoxon(np.array([]))[1])
    stat, p = _wilcoxon(np.arange(1.0, 11.0))
    assert p < 0.01
    assert _holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rows = [
        {
            "competitor": c,
            "config": i,
            "mean_factory_score": base + 0.01 * i,
            "error": "",
            "isolation_flags": "",
            "flagged": False,
            "time": 1.0,
        }
        for i in range(12)
        for c, base in (("A", 1.0), ("B", 0.5), ("C", 0.5))
    ]
    res = SelfPlayResults(pd.DataFrame(rows), {"competitors": ["A", "B", "C"]})
    rank = res.ranking()
    assert list(rank["competitor"])[0] == "A" and rank.loc[0, "rank"] == 1
    assert rank.loc[0, "mean_factory_score_low"] <= rank.loc[0, "mean_factory_score"] <= rank.loc[0, "mean_factory_score_high"]
    pw = res.pairwise().set_index(["a", "b"])
    assert pw.loc[("A", "B"), "significant"] and pw.loc[("A", "B"), "a_wins"] == 12
    assert pw.loc[("B", "C"), "p_value"] == 1.0 and not pw.loc[("B", "C"), "significant"]


def test_invalid_arguments():
    with pytest.raises(ValueError):
        selfplay_evaluation([GreedyOneShotAgent], isolation="bad", n_configs=1)
    with pytest.raises(ValueError):
        selfplay_evaluation([GreedyOneShotAgent], track="bad", n_configs=1)
    with pytest.raises(ValueError):
        selfplay_evaluation([], n_configs=1)
    with pytest.raises(ValueError):
        selfplay_evaluation([GreedyOneShotAgent], parallelism="threads", n_configs=1)
    with pytest.raises(ValueError, match="Cannot import competitor"):
        selfplay_evaluation(["no_such_package.NoAgent"], n_configs=1, **FAST)


def test_cli_smoke(tmp_path):
    from scml.cli import main

    result = CliRunner().invoke(
        main,
        [
            "selfplay2027",
            "--oneshot",
            "--competitors",
            "GreedyOneShotAgent",
            "RandomOneShotAgent",
            "--configs",
            "1",
            "--steps",
            "3",
            "--serial",
            "--seed",
            "1",
            "--path",
            str(tmp_path),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "pairwise.csv").exists()
    loaded = SelfPlayResults.load(tmp_path)
    assert set(loaded.worlds["competitor"]) == {"GreedyOneShotAgent", "RandomOneShotAgent"}


EXT_AGENT = """
from scml.oneshot.agents import EqualDistOneShotAgent

from .helpers import SHARED


class ExtAgent(EqualDistOneShotAgent):
    def init(self):
        super().init()
        SHARED.append(self.id)
"""

MAIN_SCRIPT = """
import json
from scml.oneshot.agents import EqualDistOneShotAgent
from scml.selfplay import selfplay_evaluation


class MainAgent(EqualDistOneShotAgent):
    members: list = []

    def init(self):
        super().init()
        type(self).members.append(self.id)


if __name__ == "__main__":
    out = {}
    for iso in ("check", "process"):
        r = selfplay_evaluation([MainAgent], n_configs=2, n_steps=3, seed=1, parallelism="parallel:2", isolation=iso)
        out[iso] = r.worlds[["error", "flagged"]].to_dict("records")
    print("RESULT" + json.dumps(out))
"""


@pytest.mark.parametrize("isolation", ["check", "process"])
def test_cli_external_package_in_parallel(tmp_path, isolation, monkeypatch):
    from scml.cli import main

    pkg = tmp_path / "src" / "selfplay_ext_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .agent import ExtAgent\n", encoding="utf-8")
    (pkg / "helpers.py").write_text("SHARED: list = []\n", encoding="utf-8")
    (pkg / "agent.py").write_text(EXT_AGENT, encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for k in [k for k in sys.modules if k.startswith("selfplay_ext_pkg")]:
        monkeypatch.delitem(sys.modules, k)
    out = tmp_path / "results"
    args = ["selfplay2027", "--competitors", "selfplay_ext_pkg.ExtAgent", "GreedyOneShotAgent", "--configs", "2", "--steps", "3"]
    args += [
        "--parallel",
        "--jobs",
        "2",
        "--isolation",
        isolation,
        "--seed",
        "1",
        "--pythonpath",
        str(tmp_path / "src"),
        "--path",
        str(out),
    ]
    result = CliRunner().invoke(main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    for k in [k for k in sys.modules if k.startswith("selfplay_ext_pkg")]:
        del sys.modules[k]
    w = SelfPlayResults.load(out).worlds
    assert len(w) == 4 and (w["error"].fillna("") == "").all()
    ext = w[w["competitor"] == "ExtAgent"]
    if isolation == "check":
        assert ext["flagged"].all() and ext["isolation_flags"].str.contains("selfplay_ext_pkg.helpers:SHARED").all()
    else:
        assert not ext["flagged"].any()


def test_main_module_classes_in_parallel(tmp_path):
    import json
    import subprocess

    script = tmp_path / "main_agent.py"
    script.write_text(MAIN_SCRIPT, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-W", "ignore", str(script)], capture_output=True, text=True, timeout=600, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = next(_ for _ in proc.stdout.splitlines() if _.startswith("RESULT"))
    out = json.loads(line[len("RESULT") :])
    assert all(r["error"] == "" and r["flagged"] for r in out["check"])
    assert all(r["error"] == "" and not r["flagged"] for r in out["process"])
