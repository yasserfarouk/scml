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
    SCML2027_STD_WORLD_RULES,
    SCML2024StdWorld,
    SCML2025StdWorld,
    SCML2026StdWorld,
    SCML2027StdWorld,
)

EXPECTED_WORLD_RULES = {
    "price_range_anchor": "catalog",
    "price_range_fraction": 0.25,
    "idle_line_cost_fraction": 0.2,
    "private_scoring_ufun": True,
    "isolate_agent_exceptions": True,
}


def _seed(s=0):
    random.seed(s)
    np.random.seed(s)


def test_2027_rule_values():
    assert SCML2027_STD_WORLD_RULES == EXPECTED_WORLD_RULES
    assert SCML2027_STD_GENERATE_RULES == {"cap_exogenous_quantities": True}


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
    assert world.price_range_fraction == pytest.approx(0.1)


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
