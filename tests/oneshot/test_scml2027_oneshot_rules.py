"""The SCML 2027 OneShot rule set (v0.4) as set in SCML2027OneShotWorld."""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

from scml.oneshot import SCML2026OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent
from scml.oneshot.world import (
    SCML2027_ONESHOT_FACTORIES_PER_LEVEL,
    SCML2027_ONESHOT_GENERATE_RULES,
    SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS,
    SCML2027_ONESHOT_WORLD_RULES,
    WorldRuleOverrideWarning,
)


def _cfg(cls, seed=11, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    return cls.generate([EqualDistOneShotAgent, RandDistOneShotAgent], n_steps=10, n_processes=2, **kwargs)


def test_rule_values():
    assert SCML2027_ONESHOT_WORLD_RULES == {
        "single_price": True,
        "price_band": 1,
        "private_scoring_ufun": True,
        "isolate_agent_exceptions": True,
    }
    n = SCML2027_ONESHOT_FACTORIES_PER_LEVEL
    assert {
        "n_agents_per_process": (n, n),
        "production_costs": (2, 3),
        "shortfall_penalty": (0.4, 0.8),
        "shortfall_penalty_dev": (0.0, 0.05),
        "disposal_cost": (0.05, 0.15),
        "disposal_cost_dev": (0.0, 0.01),
    } == SCML2027_ONESHOT_GENERATE_RULES
    assert SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS == [0.25, 0.25]


def test_world_rules_apply_unless_passed():
    w = SCML2027OneShotWorld(**_cfg(SCML2027OneShotWorld))
    band = SCML2027_ONESHOT_WORLD_RULES["price_band"]
    assert w.price_band == band and w.private_scoring_ufun and w.isolate_agent_exceptions
    # a positive band replaces the single price
    assert w.single_price == (band == 0)
    w.step()
    a = next(a for aid, a in w.agents.items() if not aid.startswith(("SELLER", "BUYER")))
    assert 1 <= a.awi.price_range <= 2 * band + 1
    w26 = SCML2026OneShotWorld(**_cfg(SCML2026OneShotWorld))
    assert not w26.single_price and not w26.private_scoring_ufun and not w26.isolate_agent_exceptions


def test_passed_parameters_replace_world_rules_with_a_warning():
    rules = SCML2027_ONESHOT_WORLD_RULES
    with pytest.warns(WorldRuleOverrideWarning) as record:
        w = SCML2027OneShotWorld(**_cfg(SCML2027OneShotWorld), price_band=0, private_scoring_ufun=not rules["private_scoring_ufun"])
    messages = [str(r.message) for r in record if r.category is WorldRuleOverrideWarning]
    assert any("price_band=0" in m and f"price_band={rules['price_band']!r}" in m for m in messages)
    assert any("private_scoring_ufun" in m for m in messages)
    assert w.price_band == 0 and w.single_price == rules["single_price"]
    assert w.private_scoring_ufun == (not rules["private_scoring_ufun"])
    # values equal to the rules: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", WorldRuleOverrideWarning)
        SCML2027OneShotWorld(**_cfg(SCML2027OneShotWorld), **rules)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_generated_profiles_follow_2027_ranges(seed):
    cfg = _cfg(SCML2027OneShotWorld, seed)
    for p in cfg["profiles"]:
        level = p.input_product
        assert p.cost in ({2, 3} if level == 0 else {4, 6})
        assert 0.4 <= p.shortfall_penalty_mean <= 0.8
        assert 0.0 <= p.shortfall_penalty_dev <= 0.05
        assert 0.05 <= p.disposal_cost_mean <= 0.15
        assert 0.0 <= p.disposal_cost_dev <= 0.01


def test_level_markups_raise_the_final_price():
    # same seed, same profiles; only profit_means differs between the two calls
    fixed = _cfg(SCML2027OneShotWorld, 5)
    explicit = _cfg(SCML2027OneShotWorld, 5, profit_means=list(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS))
    assert list(fixed["catalog_prices"]) == list(explicit["catalog_prices"])
    means = list(SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS)
    low = _cfg(SCML2027OneShotWorld, 5, profit_means=[means[0], means[1] - 0.1])
    assert fixed["catalog_prices"][2] > low["catalog_prices"][2]
    assert fixed["catalog_prices"][1] == low["catalog_prices"][1]


def test_explicit_generate_arguments_win():
    cfg = _cfg(SCML2027OneShotWorld, 7, production_costs=1)
    assert {p.cost for p in cfg["profiles"] if p.input_product == 0} == {1}


def test_rules_reach_anac2027_oneshot_worlds(monkeypatch, tmp_path):
    """The official runner path (config generator -> world generator) builds worlds under the 2027 rules,
    and scores are attributed to the right competitor types although names hide them."""
    from scml.oneshot import world as world_module
    from scml.oneshot.agents import EqualDistOneShotAgent, RandDistOneShotAgent
    from scml.utils import anac2027_oneshot

    worlds = []
    init = world_module.SCML2027OneShotWorld.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        worlds.append(self)

    monkeypatch.setattr(world_module.SCML2027OneShotWorld, "__init__", recording_init)
    results = anac2027_oneshot(
        competitors=[EqualDistOneShotAgent, RandDistOneShotAgent],
        n_configs=1,
        n_runs_per_world=1,
        n_steps=10,
        tournament_path=str(tmp_path),
        parallelism="serial",
        compact=True,
    )
    assert worlds
    for w in worlds:
        assert w.price_band == SCML2027_ONESHOT_WORLD_RULES["price_band"]
        assert w.private_scoring_ufun and w.isolate_agent_exceptions
        for aid, profile in w.agent_profiles.items():
            if "@" not in aid:
                continue
            assert "Eq" not in aid and "Ra" not in aid
            assert profile.cost in ((2, 3) if profile.level == 0 else (4, 6))
            assert 0.4 <= profile.shortfall_penalty_mean <= 0.8
            assert 0.05 <= profile.disposal_cost_mean <= 0.15
            assert 1 <= w.agents[aid].awi.price_range <= 2 * SCML2027_ONESHOT_WORLD_RULES["price_band"] + 1
    types = {t.split(":")[-1].split(".")[-1] for t in results.total_scores.agent_type}
    assert types == {"EqualDistOneShotAgent", "RandDistOneShotAgent"}
