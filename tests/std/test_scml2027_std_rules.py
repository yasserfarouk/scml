"""SCML 2027 std rules: the year class applies them, contexts generate and accept only 2027 worlds."""

from __future__ import annotations

import random

import numpy as np
import pytest

from scml.oneshot.common import is_system_agent
from scml.oneshot.context import rule_group, world_type_matches
from scml.std.agents import GreedyStdAgent, StdDoNothingAgent
from scml.std.context import ANACStdContext
from scml.std.world import (
    SCML2027_STD_GENERATE_RULES,
    SCML2027_STD_TOURNAMENT_SIZE,
    SCML2027_STD_WORLD_RULES,
    STD_DEFAULT_PARAMS,
    SCML2024StdWorld,
    SCML2025StdWorld,
    SCML2026StdWorld,
    SCML2027StdWorld,
)

EXPECTED_WORLD_RULES = dict(SCML2027_STD_WORLD_RULES)
PROFILE_RULES = ("production_costs", "profit_means", "profit_stddevs")


def _generate_default(name):
    """The default of a generation parameter before 2027 (the parameter's default in `generate`)."""
    import inspect

    from scml.oneshot.world import SCML2024OneShotWorld

    return inspect.signature(SCML2024OneShotWorld.generate).parameters[name].default


def _seed(s=0):
    random.seed(s)
    np.random.seed(s)


def test_2027_rule_keys():
    assert set(SCML2027_STD_WORLD_RULES) == {
        "price_range_anchor",
        "price_range_fraction",
        "idle_line_cost_fraction",
        "private_scoring_ufun",
        "isolate_agent_exceptions",
    }
    assert SCML2027_STD_WORLD_RULES["price_range_anchor"] == "catalog"
    assert 0 < SCML2027_STD_WORLD_RULES["price_range_fraction"] < 1
    assert set(SCML2027_STD_GENERATE_RULES) == {"cap_exogenous_quantities", *PROFILE_RULES, *SCML2027_STD_TOURNAMENT_SIZE}
    for k, v in SCML2027_STD_TOURNAMENT_SIZE.items():
        assert SCML2027_STD_GENERATE_RULES[k] == v, k
    assert SCML2027_STD_GENERATE_RULES["cap_exogenous_quantities"] is True
    for k in PROFILE_RULES:
        assert SCML2027_STD_GENERATE_RULES[k] != _generate_default(k), k


def _in_range(x, rng, scale=1.0):
    if isinstance(rng, tuple):
        return rng[0] * scale - 1e-9 <= x <= rng[1] * scale + 1e-9
    return x == pytest.approx(rng * scale)


@pytest.mark.parametrize("n_processes", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_2027_generated_profiles_follow_the_generate_rules(n_processes, seed):
    _seed(seed)
    cfg = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5, n_processes=n_processes)
    rules = SCML2027_STD_GENERATE_RULES
    for k in PROFILE_RULES:
        assert cfg["info"][k] == rules[k], k
    world = SCML2027StdWorld(**cfg)
    for profile in world.agent_profiles.values():
        level = profile.input_product
        # production costs grow with the level (`cost_increases_with_level`, as before 2027)
        assert _in_range(profile.cost, rules["production_costs"], level + 1)


def test_2027_profit_means_are_drawn_from_the_rule_range(monkeypatch):
    """Every level's markup mean is drawn from the `profit_means` range; the per-level std. devs. are
    ``make_array(profit_stddevs, n_processes, dtype=float)`` as in every year (a scalar is converted with ``int``)."""
    import scml.oneshot.world as oneshot_world

    rules = SCML2027_STD_GENERATE_RULES
    drawn = []
    original = oneshot_world.make_array

    def spy(x, n, dtype=int, min_total=0):
        result = original(x, n, dtype=dtype, min_total=min_total)
        if dtype is float and x is rules["profit_means"]:
            drawn.append(("means", result))
        elif dtype is float and x is rules["profit_stddevs"]:
            drawn.append(("stddevs", result))
        return result

    monkeypatch.setattr(oneshot_world, "make_array", spy)
    _seed()
    SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5, n_processes=3)
    kinds = dict(drawn)
    assert set(kinds) == {"means", "stddevs"}
    assert len(kinds["means"]) == 3
    assert all(_in_range(float(m), rules["profit_means"]) for m in kinds["means"])
    expected = np.ones(3) * int(rules["profit_stddevs"]) if np.isscalar(rules["profit_stddevs"]) else None
    if expected is not None:
        assert np.array_equal(kinds["stddevs"], expected)
    else:
        assert all(_in_range(float(s), rules["profit_stddevs"]) for s in kinds["stddevs"])


def test_2027_unit_price_range_is_the_rule_fraction_around_the_catalog_price():
    _seed()
    world = SCML2027StdWorld(**SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5, n_processes=3))
    f = SCML2027_STD_WORLD_RULES["price_range_fraction"]
    for product in range(world.n_products - 1):
        unit_price = world._make_issues(product)[0]
        p = float(world.catalog_prices[product])
        assert unit_price == (max(1, int(round(p * (1 - f)))), max(1, int(round(p * (1 + f)))))


def test_2027_world_applies_its_rules_even_when_passed_others():
    _seed()
    cfg = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5)
    assert cfg["info"]["cap_exogenous_quantities"] is True
    cfg |= {"price_range_fraction": 0.1, "idle_line_cost_fraction": 0.0, "private_scoring_ufun": False}
    world = SCML2027StdWorld(**cfg)
    for k, v in EXPECTED_WORLD_RULES.items():
        assert getattr(world, k) == v, k
    world.run()


def test_2027_generate_default_can_be_overridden():
    _seed()
    cfg = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5, cap_exogenous_quantities=False)
    assert cfg["info"]["cap_exogenous_quantities"] is False


@pytest.mark.parametrize("cls", [SCML2024StdWorld, SCML2025StdWorld, SCML2026StdWorld])
def test_earlier_years_keep_the_2024_rules(cls):
    _seed()
    world = cls(**cls.generate(agent_types=[GreedyStdAgent], n_steps=5))
    assert world.conserve_inventory  # a bug fix, not a 2027 rule: on in every year
    assert world.price_range_anchor == "trading"
    assert world.idle_line_cost_fraction == 0.0
    assert world.price_range_fraction == pytest.approx(STD_DEFAULT_PARAMS["price_range_fraction"])
    for k in PROFILE_RULES:
        assert world.info[k] == _generate_default(k), k


def test_2027_std_is_its_own_rule_group():
    assert rule_group(SCML2027StdWorld) == (SCML2027StdWorld,)
    assert rule_group(SCML2024StdWorld) == (SCML2024StdWorld, SCML2025StdWorld, SCML2026StdWorld)
    assert not world_type_matches(SCML2024StdWorld, SCML2027StdWorld, same_year_rules=True)
    assert not world_type_matches(SCML2027StdWorld, SCML2026StdWorld, same_year_rules=True)


def test_2024_and_2027_std_contexts_reject_each_others_worlds():
    c24, c27 = ANACStdContext(year=2024), ANACStdContext(year=2027)
    assert c27.world_type is SCML2027StdWorld
    assert c27.cap_exogenous_quantities and not c24.cap_exogenous_quantities
    assert not c24.contains_context(c27) and not c27.contains_context(c24)
    assert c27.contains_context(c27)
    _seed()
    w27, a27 = c27.generate()
    assert isinstance(w27, SCML2027StdWorld) and w27.info["cap_exogenous_quantities"]
    assert c27.is_valid_world(w27, agent_ids=(a27[0].id,))
    assert not c24.is_valid_world(w27, agent_ids=(a27[0].id,))
    _seed()
    w24, a24 = c24.generate()
    assert c24.is_valid_world(w24, agent_ids=(a24[0].id,))
    assert not c27.is_valid_world(w24, agent_ids=(a24[0].id,))


def test_2027_tournament_defaults_use_greedy_background_and_20_configs():
    import inspect

    from negmas.helpers import get_full_type_name

    import scml.utils as utils

    assert utils.DefaultAgentsStd2027 == (GreedyStdAgent,)
    assert utils.default_non_competitors(2027, oneshot=False) == (GreedyStdAgent,)
    assert inspect.signature(utils.anac2027_std).parameters["n_configs"].default == 20
    _seed()
    configs = utils.anac2027_config_generator_std(n_competitors=2, n_agents_per_competitor=1, n_steps=5)
    background = {t for c in configs for t in c["world_params"]["agent_types"] if t is not None}
    assert background == {get_full_type_name(GreedyStdAgent)}


@pytest.mark.parametrize("context_name", ["ANACStdContext", "SupplierStdContext", "ConsumerStdContext", "MiddleManStdContext"])
def test_2027_std_contexts_use_the_2027_background_agents(context_name):
    import scml.std.context as ctx
    import scml.utils as utils
    from scml.std.agents import RandomStdAgent

    cls = getattr(ctx, context_name)
    assert tuple(cls(year=2027).non_competitors) == utils.DefaultAgentsStd2027 == (GreedyStdAgent,)
    assert tuple(cls(year=2024).non_competitors) == utils.DefaultAgentsStd2024
    assert tuple(cls(year=2027, non_competitors=(RandomStdAgent,)).non_competitors) == (RandomStdAgent,)


def test_2027_std_context_worlds_have_only_greedy_background():
    from scml.oneshot.world import is_system_agent

    _seed(1)
    context = ANACStdContext(year=2027)
    world, agents = context.generate()
    mine = {a.id for a in agents}
    background = {
        type(a._obj if hasattr(a, "_obj") else a).__name__
        for aid, a in world.agents.items()
        if aid not in mine and not is_system_agent(aid)
    }
    assert background == {"GreedyStdAgent"}
    assert context.is_valid_world(world, agent_ids=tuple(mine))


def _factories(world):
    return [a for a in world.agents.values() if a.id in world.agent_profiles and not is_system_agent(a.id)]


@pytest.mark.parametrize("cls,fraction", [(SCML2024StdWorld, 0.0), (SCML2027StdWorld, 0.2)])
def test_profile_holds_the_factory_idle_line_cost(cls, fraction):
    _seed()
    world = cls(**cls.generate(agent_types=[GreedyStdAgent], n_steps=5, n_processes=3))
    seen_middle = False
    for agent in _factories(world):
        awi = agent.awi
        if awi.is_middle_level:
            seen_middle = True
            expected = fraction * float(awi.catalog_prices[awi.my_output_product])
        else:
            expected = 0.0
        assert awi.profile.idle_line_cost == pytest.approx(expected)
        assert world.info["agent_profiles"][agent.id]["idle_line_cost"] == pytest.approx(expected)
    assert seen_middle


def test_do_nothing_middle_factory_pays_its_profile_idle_line_cost_per_line():
    _seed(1)
    world = SCML2027StdWorld(**SCML2027StdWorld.generate(agent_types=[StdDoNothingAgent], n_steps=4, n_processes=3))
    middle = [a for a in _factories(world) if a.awi.is_middle_level]
    assert middle
    for _ in range(2):
        before = {a.id: a.awi.current_balance for a in middle}
        world.step()
        for a in middle:
            expected = a.awi.profile.idle_line_cost * a.awi.n_lines
            assert expected > 0
            assert before[a.id] - a.awi.current_balance == pytest.approx(expected)


def test_oneshot_profiles_have_no_idle_line_cost():
    from scml.oneshot.agents import GreedyOneShotAgent
    from scml.oneshot.world import SCML2024OneShotWorld

    _seed()
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate(agent_types=[GreedyOneShotAgent], n_steps=3, n_processes=3))
    for agent in _factories(world):
        assert agent.awi.profile.idle_line_cost == 0.0


def _std_size():
    from scml.std.world import SCML2027_STD_TOURNAMENT_SIZE

    return SCML2027_STD_TOURNAMENT_SIZE["n_processes"], SCML2027_STD_TOURNAMENT_SIZE["n_agents_per_process"]


def _size_paths():
    """The runner's ranged path (factory range of the year) and its exact paths (min == max, one per value)."""
    lo, hi = _std_size()[1]
    return [None] + list(range(lo, hi + 1))


@pytest.mark.parametrize("exact", _size_paths())
@pytest.mark.parametrize("n_competitors_per_world", [2, 3, 4])
def test_2027_runner_places_competitors_and_fills_with_greedy(exact, n_competitors_per_world, tmp_path):
    import json
    from collections import Counter

    import scml.utils as utils

    (min_levels, max_levels), (lo, hi) = _std_size()
    competitors = [
        "scml.std.agents.RandomStdAgent",
        "scml.std.agents.SyncRandomStdAgent",
        "scml.std.agents.StdDoNothingAgent",
        "scml.std.agents.GreedyStdAgent",
    ]
    sizes = {} if exact is None else {"min_factories_per_level": exact, "max_factories_per_level": exact}
    _seed(n_competitors_per_world)
    path = utils.anac2027_std(
        competitors,
        n_configs=2,
        configs_only=True,
        tournament_path=tmp_path,
        n_steps=5,
        parallelism="serial",
        n_competitors_per_world=n_competitors_per_world,
        **sizes,
    )
    files = sorted(tmp_path.rglob("configs/*.json"))
    assert files, path
    for f in files:
        config = json.loads(f.read_text())
        counts = Counter(int(_) for _ in config["world_params"]["agent_processes"])
        per_level = [counts[i] for i in range(max(counts) + 1)]
        assert min_levels <= len(per_level) <= max_levels
        if exact is None:
            assert all(lo <= n <= hi for n in per_level), per_level
        else:
            assert all(n == exact for n in per_level), per_level
        is_default = config["is_default"]
        assert sum(not _ for _ in is_default) == n_competitors_per_world
        background = {t for t, d in zip(config["agent_types"], is_default, strict=True) if d}
        assert {t.split(".")[-1] for t in background} == {"GreedyStdAgent"}


@pytest.mark.parametrize("seed", [0, 1])
def test_2026_std_generates_the_2024_worlds(seed):
    """The 2027 rules leave earlier years unchanged: a seeded 2026 Std config equals the 2024 one."""
    configs = []
    for cls in (SCML2024StdWorld, SCML2026StdWorld):
        _seed(seed)
        configs.append(cls.generate(agent_types=[GreedyStdAgent], n_steps=5))
    a, b = configs
    assert set(a) == set(b)
    for k in ("catalog_prices", "profiles", "exogenous_contracts", "info"):
        assert repr(a[k]) == repr(b[k]), k
    w = SCML2026StdWorld(**b)
    assert w.price_range_fraction == pytest.approx(STD_DEFAULT_PARAMS["price_range_fraction"])


@pytest.mark.parametrize("seed", range(10))
def test_2027_generate_without_size_arguments_gives_tournament_size_worlds(seed):
    from collections import Counter

    (min_levels, max_levels), (lo, hi) = _std_size()
    _seed(seed)
    world = SCML2027StdWorld(**SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5))
    per_level = Counter(p.input_product for p in world.agent_profiles.values())
    assert min_levels <= world.n_processes <= max_levels
    assert len(per_level) == world.n_processes
    assert all(lo <= n <= hi for n in per_level.values()), per_level


def test_2027_generate_explicit_size_arguments_win():
    from collections import Counter

    (_, max_levels), (_, hi) = _std_size()
    n_levels, n_per_level = max_levels + 1, hi + 1
    _seed()
    cfg = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent], n_steps=5, n_processes=n_levels, n_agents_per_process=n_per_level)
    world = SCML2027StdWorld(**cfg)
    per_level = Counter(p.input_product for p in world.agent_profiles.values())
    assert world.n_processes == n_levels
    assert set(per_level.values()) == {n_per_level}
    _seed()
    cfg = SCML2027StdWorld.generate(agent_types=[GreedyStdAgent] * 4, agent_processes=[0, 0, 1, 1], n_steps=5)
    assert SCML2027StdWorld(**cfg).n_processes == 2
