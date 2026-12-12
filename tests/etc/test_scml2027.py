"""SCML 2027 reuses the SCML 2024 rules: check the 2027 names exist, run, and are really used."""

import pytest

from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.context import ANACContext, ANACOneShotContext, LimitedPartnerNumbersOneShotContext
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.scml2020.world import SCML2024World, SCML2027World
from scml.std.agents import GreedyStdAgent, SyncRandomStdAgent
from scml.std.context import ANACStdContext, LimitedPartnerNumbersStdContext
from scml.std.world import STD_DEFAULT_PARAMS, STD_DEFAULT_PARAMS2027, SCML2024StdWorld, SCML2027StdWorld
from scml.utils import (
    DefaultAgentsOneShot2024,
    DefaultAgentsOneShot2027,
    DefaultAgentsStd2024,
    DefaultAgentsStd2027,
    anac2027_oneshot,
    anac2027_std,
)


def test_2027_worlds_extend_2024():
    assert issubclass(SCML2027World, SCML2024World)
    assert issubclass(SCML2027OneShotWorld, SCML2024OneShotWorld)
    assert issubclass(SCML2027StdWorld, SCML2024StdWorld)
    assert STD_DEFAULT_PARAMS2027 == STD_DEFAULT_PARAMS
    assert DefaultAgentsOneShot2027 == DefaultAgentsOneShot2024
    assert DefaultAgentsStd2027 == DefaultAgentsStd2024


@pytest.mark.parametrize(
    "context_type,expected",
    [
        (ANACContext, SCML2027OneShotWorld),
        (ANACOneShotContext, SCML2027OneShotWorld),
        (LimitedPartnerNumbersOneShotContext, SCML2027OneShotWorld),
        (LimitedPartnerNumbersStdContext, SCML2027OneShotWorld),
        (ANACStdContext, SCML2027StdWorld),
    ],
)
def test_2027_contexts(context_type, expected):
    assert context_type(year=2027).world_type is expected


def test_2027_oneshot_world_is_perishable_and_runs():
    world = SCML2027OneShotWorld(**SCML2027OneShotWorld.generate(SyncRandomOneShotAgent, n_steps=10))
    assert world.info["perishable"]
    world.run()
    assert world.current_step == world.n_steps


def test_2027_std_world_runs():
    world = SCML2027StdWorld(**SCML2027StdWorld.generate(agent_types=[SyncRandomStdAgent, GreedyStdAgent], n_steps=10))
    world.run()
    assert world.current_step == world.n_steps


@pytest.mark.parametrize(
    "runner,competitors,expected",
    [
        (anac2027_oneshot, [GreedyOneShotAgent, RandDistOneShotAgent], SCML2027OneShotWorld),
        (anac2027_std, [GreedyStdAgent, SyncRandomStdAgent], SCML2027StdWorld),
    ],
)
def test_2027_tournaments_use_2027_worlds(runner, competitors, expected):
    seen: set[type] = set()

    def record(world):
        if world is not None:
            seen.add(type(world))

    runner(
        competitors=competitors,
        n_steps=5,
        n_configs=1,
        n_runs_per_world=1,
        parallelism="serial",
        compact=True,
        world_progress_callback=record,
    )
    assert seen == {expected}
