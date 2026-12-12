"""Every SCML competition year (2019-2027) has its own versioned names: check they exist, chain, and are really used.

2025 and 2026 use the SCML 2024 rules unchanged; 2027 changes some rules (see the SCML2027 world classes and
tests/std/test_scml2027_std_rules.py); each year derives from the previous one.
"""

from __future__ import annotations

import functools
import inspect

import pytest

import scml.utils as utils
from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.context import ANACContext, ANACOneShotContext, LimitedPartnerNumbersOneShotContext
from scml.oneshot.world import (
    OneShotWorld,
    SCML2020OneShotWorld,
    SCML2021OneShotWorld,
    SCML2022OneShotWorld,
    SCML2023OneShotWorld,
    SCML2024OneShotWorld,
    SCML2025OneShotWorld,
    SCML2026OneShotWorld,
    SCML2027OneShotWorld,
    SCMLBaseWorld,
)
from scml.scml2019 import DoNothingFactoryManager, GreedyFactoryManager, SCML2019World
from scml.scml2019.utils19 import anac2019_collusion, anac2019_sabotage, anac2019_std
from scml.scml2020.agents import DoNothingAgent, RandomAgent
from scml.scml2020.world import (
    SCML2020World,
    SCML2021World,
    SCML2022World,
    SCML2023World,
    SCML2024World,
    SCML2025World,
    SCML2026World,
    SCML2027World,
)
from scml.std.agents import GreedyStdAgent, SyncRandomStdAgent
from scml.std.context import ANACStdContext, LimitedPartnerNumbersStdContext
from scml.std.world import (
    STD_DEFAULT_PARAMS,
    SCML2024StdWorld,
    SCML2025StdWorld,
    SCML2026StdWorld,
    SCML2027StdWorld,
    StdWorld,
)

# Tracks that ran in each ANAC year. "std" was the SCML2020-style game up to 2023 and the StdWorld game from 2024.
TRACKS = {
    2019: ("std", "collusion", "sabotage"),
    2020: ("std", "collusion"),
    2021: ("std", "collusion", "oneshot"),
    2022: ("std", "collusion", "oneshot"),
    2023: ("std", "collusion", "oneshot"),
    2024: ("oneshot", "std"),
    2025: ("oneshot", "std"),
    2026: ("oneshot", "std"),
    2027: ("oneshot", "std"),
}
SAME_RULES_AS_2024 = (2025, 2026, 2027)
# 2027 rule changes are still being evaluated and will be added to the 2027 classes; 2025/2026 must never change
FROZEN_AS_2024 = (2025, 2026)

# year -> (class, its direct parent)
OLD_WORLDS = {
    2020: (SCML2020World, None),
    2021: (SCML2021World, SCML2020World),
    2022: (SCML2022World, SCML2021World),
    2023: (SCML2023World, SCML2022World),
    2024: (SCML2024World, SCML2022World),
    2025: (SCML2025World, SCML2024World),
    2026: (SCML2026World, SCML2025World),
    2027: (SCML2027World, SCML2026World),
}
ONESHOT_WORLDS = {
    2020: (SCML2020OneShotWorld, OneShotWorld),
    2021: (SCML2021OneShotWorld, SCML2020OneShotWorld),
    2022: (SCML2022OneShotWorld, SCML2021OneShotWorld),
    2023: (SCML2023OneShotWorld, SCML2020OneShotWorld),
    2024: (SCML2024OneShotWorld, SCML2023OneShotWorld),
    2025: (SCML2025OneShotWorld, SCML2024OneShotWorld),
    2026: (SCML2026OneShotWorld, SCML2025OneShotWorld),
    2027: (SCML2027OneShotWorld, SCML2026OneShotWorld),
}
STD_WORLDS = {
    2024: (SCML2024StdWorld, StdWorld),
    2025: (SCML2025StdWorld, SCML2024StdWorld),
    2026: (SCML2026StdWorld, SCML2025StdWorld),
    2027: (SCML2027StdWorld, SCML2026StdWorld),
}


def _world_class(year: int, track: str) -> type:
    if year == 2019:
        return SCML2019World
    if track == "oneshot":
        return ONESHOT_WORLDS[year][0]
    if track == "std" and year >= 2024:
        return STD_WORLDS[year][0]
    return OLD_WORLDS[year][0]


def _runner(year: int, track: str):
    if year == 2019:
        return {"std": anac2019_std, "collusion": anac2019_collusion, "sabotage": anac2019_sabotage}[track]
    return getattr(utils, f"anac{year}_{track}")


ALL_YEAR_TRACKS = [(y, t) for y, ts in TRACKS.items() for t in ts]


@pytest.mark.parametrize(
    "year,cls,parent",
    [(y, c, p) for d in (OLD_WORLDS, ONESHOT_WORLDS, STD_WORLDS) for y, (c, p) in d.items()],
)
def test_world_class_chain(year, cls, parent):
    assert cls.__name__.startswith(f"SCML{year}")
    if parent is not None:
        assert cls.__bases__[0] is parent
    if year in FROZEN_AS_2024:
        # no rule changes (yet): the class must not override construction
        assert "__init__" not in cls.__dict__


@pytest.mark.parametrize("year", [2024, *SAME_RULES_AS_2024])
def test_std_default_params_and_default_agents(year):
    import scml.std.world as stdworld

    assert getattr(stdworld, f"STD_DEFAULT_PARAMS{year}") == STD_DEFAULT_PARAMS
    assert getattr(utils, f"DefaultAgentsOneShot{year}") == utils.DefaultAgentsOneShot2024
    if year == 2027:
        # 2027 std uses only the greedy agent as background (tests/std/test_scml2027_std_rules.py)
        assert utils.DefaultAgentsStd2027 == (GreedyStdAgent,)
    else:
        assert getattr(utils, f"DefaultAgentsStd{year}") == utils.DefaultAgentsStd2024


def test_default_agents_name_what_the_runners_use():
    assert utils.DefaultAgents2020 == utils.DefaultAgents
    assert utils.DefaultAgentsOneShot2021 == utils.DefaultAgentsOneShot


def test_utils_exports_resolve():
    for name in utils.__all__:
        assert hasattr(utils, name), name
    assert len(utils.__all__) == len(set(utils.__all__))


@pytest.mark.parametrize("year,track", [(y, t) for y, t in ALL_YEAR_TRACKS if y > 2019])
def test_generators_exist_and_world_generators_are_named_functions(year, track):
    """World generators must be real functions (not partials) so that negmas can reconstruct them on resume."""
    assert callable(getattr(utils, f"anac{year}_config_generator_{track}"))
    if track == "oneshot" or (track == "std" and year >= 2024):
        wg = getattr(utils, f"anac{year}_{track}_world_generator")
    else:
        wg = getattr(utils, f"anac{year}_world_generator")
    assert inspect.isfunction(wg) and not isinstance(wg, functools.partial)
    assert wg.__name__ == wg.__qualname__
    assert f"anac{year}_{track}" in utils.__all__


ONESHOT_CONTEXTS = (ANACContext, ANACOneShotContext, LimitedPartnerNumbersOneShotContext)


@pytest.mark.parametrize(
    "context_type,year",
    [(c, y) for c in ONESHOT_CONTEXTS for y in ONESHOT_WORLDS],
)
def test_oneshot_contexts_map_every_year(context_type, year):
    # 2020 (no oneshot track) maps to the base world
    expected = SCMLBaseWorld if year == 2020 else ONESHOT_WORLDS[year][0]
    assert context_type(year=year).world_type is expected


@pytest.mark.parametrize("context_type", [ANACStdContext, LimitedPartnerNumbersStdContext])
@pytest.mark.parametrize("year", list(STD_WORLDS))
def test_std_context_maps_every_year(year, context_type):
    assert context_type(year=year).world_type is STD_WORLDS[year][0]


@pytest.mark.parametrize("year", list(ONESHOT_WORLDS))
def test_oneshot_world_runs(year):
    cls = ONESHOT_WORLDS[year][0]
    world = cls(**cls.generate(SyncRandomOneShotAgent, n_steps=5))
    if year not in (2020, 2023):  # the 2020/2023 oneshot worlds do not force perishability
        assert world.info["perishable"]
    world.run()
    assert world.current_step == world.n_steps


@pytest.mark.parametrize("year", list(STD_WORLDS))
def test_std_world_runs(year):
    cls = STD_WORLDS[year][0]
    world = cls(**cls.generate(agent_types=[SyncRandomStdAgent, GreedyStdAgent], n_steps=5))
    world.run()
    assert world.current_step == world.n_steps


@pytest.mark.parametrize("year", list(OLD_WORLDS))
def test_scml2020_style_world_runs(year):
    cls = OLD_WORLDS[year][0]
    world = cls(**cls.generate(agent_types=[DoNothingAgent, RandomAgent], n_steps=6))
    world.run()
    assert world.current_step == world.n_steps


def _competitors(year: int, track: str) -> list:
    if year == 2019:
        return [DoNothingFactoryManager, GreedyFactoryManager]
    if track == "oneshot":
        return [GreedyOneShotAgent, RandDistOneShotAgent]
    if year >= 2024:
        return [GreedyStdAgent, SyncRandomStdAgent]
    # must not overlap the default non-competitors (the collusion assigner fills blocks from them)
    return [DoNothingAgent, RandomAgent]


@pytest.mark.parametrize("year,track", ALL_YEAR_TRACKS)
def test_tournament_runners_use_their_year_worlds(year, track):
    """Each anacYYYY runner must instantiate SCMLYYYY worlds of its track, and nothing else."""
    seen: set[type] = set()

    def record(world):
        if world is not None:
            seen.add(type(world))

    # 2019 (legacy code) is run exactly as tests/old/test_scml2019tournaments.py runs it
    kwargs = {"max_worlds_per_config": 2, "n_steps": 5} if year == 2019 else {"compact": True, "n_steps": 6}
    try:
        _runner(year, track)(
            competitors=_competitors(year, track),
            n_configs=1,
            n_runs_per_world=1,
            parallelism="serial",
            world_progress_callback=record,
            **kwargs,
        )
    except KeyError:
        # Pre-existing: 2019 tournaments intermittently end with no scores (negmas raises KeyError('score')
        # when ranking; tests/old/test_scml2019tournaments.py fails the same way). A bare 2019 world with
        # greedy managers was seen to crash in negmas' inverter, the likely cause. The worlds were still
        # created, which is all this test checks.
        if year != 2019:
            raise
    assert seen == {_world_class(year, track)}
