"""World sizes of the 2027 runners, contexts and self-play: OneShot 2027 has exactly
``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories at each level, Std 2027 uses `SCML2027_STD_TOURNAMENT_SIZE`, and
earlier years keep their sizes."""

from __future__ import annotations

import inspect
import json
from collections import Counter
from pathlib import Path

import pytest

from scml.oneshot.agents import Placeholder, RandDistOneShotAgent
from scml.oneshot.context import (
    ANACOneShotContext,
    BalancedConsumerContext,
    BalancedSupplierContext,
    ConsumerContext,
    LimitedPartnerNumbersOneShotContext,
    StrongConsumerContext,
    StrongSupplierContext,
    SupplierContext,
    WeakConsumerContext,
    WeakSupplierContext,
    year_world_size,
)
from scml.oneshot.world import (
    SCML2027_ONESHOT_FACTORIES_PER_LEVEL,
    SCML2027_ONESHOT_GENERATE_RULES,
    SCML2024OneShotWorld,
    SCML2026OneShotWorld,
    SCML2027OneShotWorld,
)
from scml.selfplay import selfplay_configs, selfplay_world, selfplay_world_size
from scml.std.context import ANACStdContext, MiddleManStdContext
from scml.std.world import SCML2027_STD_TOURNAMENT_SIZE, SCML2026StdWorld, SCML2027StdWorld
from scml.utils import (
    anac2024_oneshot,
    anac2027_config_generator_oneshot,
    anac2027_config_generator_std,
    anac2027_oneshot,
    anac2027_std,
    anac_config_generator,
)

from ..world_sizes import FACTORIES_PER_LEVEL_VALUES, factories_per_level_of, set_oneshot_2027_factories_per_level

COMPETITORS = (
    "scml.oneshot.agents.RandDistOneShotAgent",
    "scml.oneshot.agents.GreedyOneShotAgent",
    "scml.oneshot.agents.SyncRandomOneShotAgent",
    "scml.oneshot.agents.EqualDistOneShotAgent",
    "scml.oneshot.agents.RandomOneShotAgent",
    "scml.oneshot.agents.GreedySyncAgent",
    "scml.oneshot.agents.SingleAgreementAspirationAgent",
    "scml.oneshot.agents.GreedySingleAgreementAgent",
    "scml.oneshot.agents.OneshotDoNothingAgent",
)
STD_LEVELS = SCML2027_STD_TOURNAMENT_SIZE["n_processes"]
STD_PER_LEVEL = SCML2027_STD_TOURNAMENT_SIZE["n_agents_per_process"]


@pytest.fixture(params=FACTORIES_PER_LEVEL_VALUES)
def n_per_level(request, monkeypatch) -> int:
    return set_oneshot_2027_factories_per_level(monkeypatch, request.param)


def _per_level(agent_processes) -> list[int]:
    counts = Counter(int(_) for _ in agent_processes)
    return [counts[i] for i in range(max(counts) + 1)]


def _runner_configs(path: Path) -> list[dict]:
    files = sorted(path.glob("*.json")) or sorted(path.rglob("configs/*.json"))
    assert files, f"no configs saved under {path}"
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


# ---------------------------------------------------------------------------------------------------------------------
# The constant
# ---------------------------------------------------------------------------------------------------------------------


def test_the_constant_feeds_the_generate_rules():
    n = SCML2027_ONESHOT_FACTORIES_PER_LEVEL
    assert SCML2027_ONESHOT_GENERATE_RULES["n_agents_per_process"] == (n, n)
    assert SCML2027OneShotWorld.generate_rules is SCML2027_ONESHOT_GENERATE_RULES
    assert year_world_size(SCML2027OneShotWorld) == {"n_processes": (2, 2), "n_agents_per_process": (n, n)}


def test_year_world_size_follows_an_override(n_per_level):
    assert year_world_size(SCML2027OneShotWorld) == {"n_processes": (2, 2), "n_agents_per_process": (n_per_level, n_per_level)}


@pytest.mark.parametrize("n_processes", [2, 3])
def test_generate_default_has_n_factories_per_level(n_per_level, n_processes):
    for _ in range(3):
        world = SCML2027OneShotWorld(
            **SCML2027OneShotWorld.generate(RandDistOneShotAgent, n_steps=5, n_processes=n_processes, random_agent_types=True)
        )
        assert factories_per_level_of(world) == [n_per_level] * n_processes


# ---------------------------------------------------------------------------------------------------------------------
# The runner and its config generator
# ---------------------------------------------------------------------------------------------------------------------


def test_runner_defaults_are_derived():
    params = inspect.signature(anac2027_oneshot).parameters
    assert params["min_factories_per_level"].default is None
    assert params["max_factories_per_level"].default is None


def test_config_generator_gives_exactly_n_per_level_for_any_number_of_competitors(n_per_level):
    for k in range(2 * n_per_level + 1):
        for _ in range(20):
            config = anac2027_config_generator_oneshot(
                n_competitors=k,
                n_agents_per_competitor=1,
                min_factories_per_level=n_per_level,
                max_factories_per_level=n_per_level,
                n_processes=2,
                n_steps=5,
            )[0]
            assert _per_level(config["world_params"]["agent_processes"]) == [n_per_level, n_per_level]
            # competitor slots have no type yet; the rest are built-in agents
            assert sum(t is None for t in config["agent_types"]) == k


def test_config_generator_rejects_more_competitors_than_factories(n_per_level):
    with pytest.raises(ValueError, match="Cannot place"):
        anac2027_config_generator_oneshot(
            n_competitors=2 * n_per_level + 1,
            n_agents_per_competitor=1,
            min_factories_per_level=n_per_level,
            max_factories_per_level=n_per_level,
            n_processes=2,
        )


@pytest.mark.parametrize("n_competitors_per_world", [2, 3, 4, "all"])
def test_runner_worlds_have_n_factories_per_level(n_per_level, n_competitors_per_world, tmp_path):
    k = 2 * n_per_level if n_competitors_per_world == "all" else n_competitors_per_world
    path = anac2027_oneshot(
        COMPETITORS[:k],
        n_configs=1,
        n_competitors_per_world=k,
        configs_only=True,
        tournament_path=tmp_path,
        parallelism="serial",
        n_steps=5,
    )
    configs = _runner_configs(Path(path))
    for config in configs:
        assert _per_level(config["world_params"]["agent_processes"]) == [n_per_level, n_per_level]


def test_runner_rejects_more_competitors_per_world_than_factories(n_per_level, tmp_path):
    k = 2 * n_per_level + 1
    competitors = (COMPETITORS * 2)[:k]
    with pytest.raises(ValueError, match="do not fit"):
        anac2027_oneshot(competitors, n_competitors_per_world=k, configs_only=True, tournament_path=tmp_path, n_configs=1)


def test_runner_worlds_are_valid_for_the_2027_context(n_per_level):
    context = ANACOneShotContext(year=2027)
    for k in (0, 2, 2 * n_per_level):
        config = anac2027_config_generator_oneshot(
            n_competitors=k,
            n_agents_per_competitor=1,
            min_factories_per_level=n_per_level,
            max_factories_per_level=n_per_level,
            n_processes=2,
            n_steps=context.n_steps[0],
        )[0]
        wp = config["world_params"]
        types = [t or "scml.oneshot.agents.RandDistOneShotAgent" for t in wp["agent_types"]]
        world = SCML2027OneShotWorld(
            **SCML2027OneShotWorld.generate(
                types, agent_processes=wp["agent_processes"], n_processes=2, n_steps=wp["n_steps"], random_agent_types=False
            )
        )
        assert factories_per_level_of(world) == [n_per_level, n_per_level]
        assert context.is_valid_world(world, raise_on_failure=True)


# ---------------------------------------------------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: ANACOneShotContext(year=2027),
        lambda: SupplierContext(year=2027),
        lambda: ConsumerContext(year=2027),
        lambda: StrongSupplierContext(year=2027),
        lambda: BalancedSupplierContext(year=2027),
        lambda: StrongConsumerContext(year=2027),
        lambda: BalancedConsumerContext(year=2027),
        lambda: LimitedPartnerNumbersOneShotContext(year=2027),
    ],
)
def test_2027_contexts_generate_the_runner_worlds(n_per_level, make):
    context = make()
    assert context.n_agents_per_process == (n_per_level, n_per_level)
    params = context.extract_context_params(False)
    assert max(params.nsuppliers, params.nconsumers) == n_per_level
    for _ in range(3):
        world, _ = context.generate()
        assert factories_per_level_of(world) == [n_per_level, n_per_level]
        assert context.is_valid_world(world, raise_on_failure=True)


@pytest.mark.parametrize("context_type", [WeakSupplierContext, WeakConsumerContext])
def test_impossible_strength_contexts_raise(n_per_level, context_type):
    with pytest.raises(ValueError, match="cannot generate worlds with strength"):
        context_type(year=2027)


@pytest.mark.parametrize("n_placeholders", ["one", "level", "all"])
def test_placeholders_never_overflow_a_level(n_per_level, n_placeholders):
    k = {"one": 1, "level": n_per_level + 1, "all": 2 * n_per_level}[n_placeholders]
    context = ANACOneShotContext(year=2027, placeholder_types=(Placeholder,) * k, n_steps=5)
    for _ in range(20):
        world, agents = context.generate()
        assert len(agents) == k
        assert factories_per_level_of(world) == [n_per_level, n_per_level]


# ---------------------------------------------------------------------------------------------------------------------
# Self-play
# ---------------------------------------------------------------------------------------------------------------------


def test_selfplay_sizes_follow_the_year(n_per_level):
    assert selfplay_world_size("oneshot", 2027) == (n_per_level, n_per_level, 2)
    lo, hi = STD_PER_LEVEL
    assert selfplay_world_size("std", 2027) == (lo, hi, STD_LEVELS)
    for config in selfplay_configs(3, n_steps=5, seed=0):
        world = selfplay_world(config, RandDistOneShotAgent)
        assert factories_per_level_of(world) == [n_per_level, n_per_level]


def test_selfplay_explicit_sizes_win():
    assert selfplay_world_size("oneshot", 2027, 2, 5, 3) == (2, 5, 3)


# ---------------------------------------------------------------------------------------------------------------------
# Std 2027: runner and contexts use the same ranges
# ---------------------------------------------------------------------------------------------------------------------


def test_std_2027_context_matches_the_runner_ranges():
    assert year_world_size(SCML2027StdWorld) == {"n_processes": STD_LEVELS, "n_agents_per_process": STD_PER_LEVEL}
    context = ANACStdContext(year=2027)
    assert tuple(context.n_processes) == STD_LEVELS
    assert tuple(context.n_agents_per_process) == STD_PER_LEVEL
    middle = MiddleManStdContext(year=2027)
    assert tuple(middle.n_agents_per_process) == STD_PER_LEVEL
    assert tuple(middle.n_consumers) == STD_PER_LEVEL
    assert tuple(middle.n_suppliers) == STD_PER_LEVEL
    for _ in range(3):
        world, _ = context.generate()
        assert STD_LEVELS[0] <= len(factories_per_level_of(world)) <= STD_LEVELS[1]
        assert all(STD_PER_LEVEL[0] <= n <= STD_PER_LEVEL[1] for n in factories_per_level_of(world))
        assert context.is_valid_world(world, raise_on_failure=True)


def test_std_2027_runner_uses_the_ranges(tmp_path):
    params = inspect.signature(anac2027_std).parameters
    assert params["min_factories_per_level"].default is None
    assert params["max_factories_per_level"].default is None
    for k in range(5):
        for _ in range(10):
            config = anac2027_config_generator_std(
                n_competitors=k,
                n_agents_per_competitor=1,
                min_factories_per_level=STD_PER_LEVEL[0],
                max_factories_per_level=STD_PER_LEVEL[1],
                n_processes=STD_LEVELS,
                n_steps=5,
            )[0]
            per_level = _per_level(config["world_params"]["agent_processes"])
            assert STD_LEVELS[0] <= len(per_level) <= STD_LEVELS[1]
            assert all(STD_PER_LEVEL[0] <= n <= STD_PER_LEVEL[1] for n in per_level)
    path = anac2027_std(
        ["scml.std.agents.RandomStdAgent", "scml.std.agents.GreedyStdAgent"],
        n_configs=1,
        configs_only=True,
        tournament_path=tmp_path,
        n_steps=5,
        parallelism="serial",
    )
    for config in _runner_configs(Path(path)):
        per_level = _per_level(config["world_params"]["agent_processes"])
        assert STD_LEVELS[0] <= len(per_level) <= STD_LEVELS[1]
        assert all(STD_PER_LEVEL[0] <= n <= STD_PER_LEVEL[1] for n in per_level)


# ---------------------------------------------------------------------------------------------------------------------
# Earlier years did not change
# ---------------------------------------------------------------------------------------------------------------------


def test_earlier_years_keep_their_sizes(n_per_level):
    # whatever the 2027 OneShot value, earlier years are unchanged
    assert year_world_size(SCML2026OneShotWorld) is None
    assert year_world_size(SCML2026StdWorld) is None
    assert ANACOneShotContext(year=2024).n_agents_per_process == (4, 8)
    assert ANACOneShotContext(year=2026).n_agents_per_process == (4, 8)
    std = ANACStdContext(year=2024)
    assert (tuple(std.n_processes), tuple(std.n_agents_per_process)) == ((2, 3), (4, 8))
    assert SupplierContext(year=2024).n_consumers == (4, 8)
    assert inspect.signature(SCML2024OneShotWorld.generate).parameters["n_agents_per_process"].default == (4, 8)
    assert inspect.signature(anac2024_oneshot).parameters["min_factories_per_level"].default == 4
    assert selfplay_world_size("oneshot", 2024) == (4, 6, 2)
    assert selfplay_world_size("std", 2024) == (4, 6, (2, 4))
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate(RandDistOneShotAgent, n_steps=5, n_processes=2))
    assert all(4 <= n <= 8 for n in factories_per_level_of(world))


def test_unequal_min_max_keeps_the_old_generator():
    # min != max keeps the previous placement (at least one built-in agent per level, possibly more than the minimum)
    for _ in range(10):
        config = anac_config_generator(
            2024,
            n_competitors=2,
            n_agents_per_competitor=1,
            oneshot_world=True,
            n_processes=2,
            min_factories_per_level=4,
            max_factories_per_level=6,
            n_steps=5,
        )[0]
        per_level = _per_level(config["world_params"]["agent_processes"])
        assert all(4 <= n <= 6 for n in per_level)
