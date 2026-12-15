"""Rule variants: the opt-in `price_band` world parameter and world types made by `make_candidate_world`."""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

from scml.oneshot.agents import RandDistOneShotAgent
from scml.oneshot.context import GeneralContext
from scml.oneshot.rl.single_price import is_single_price_context, is_single_price_world
from scml.oneshot.world import SCML2026OneShotWorld, SCML2027OneShotWorld, WorldRuleOverrideWarning, make_candidate_world
from scml.std.agents import GreedyStdAgent
from scml.std.context import GeneralStdContext
from scml.std.world import SCML2027_STD_GENERATE_RULES, SCML2027StdWorld


def _seed(s=0):
    random.seed(s)
    np.random.seed(s)


def _price_issues(world):
    return [world._make_issues(p)[0] for p in range(1, world.n_products - 1)]


BAND = int(SCML2027OneShotWorld.world_rules["price_band"])
"""The price band of 2027 OneShot worlds (from their rules)."""

SinglePriceWorld = make_candidate_world(SCML2027OneShotWorld, "SinglePriceOneShotWorld", world_rules={"price_band": 0})
"""2027 OneShot worlds without the band (single price)."""


class _OpenBandWorld(SinglePriceWorld):  # type: ignore[misc, valid-type]
    """Single-price 2027 worlds that take ``price_band`` as a world parameter (it is not forced)."""

    world_rules = {k: v for k, v in SinglePriceWorld.world_rules.items() if k != "price_band"}  # type: ignore[attr-defined]


def _oneshot_config(world_type=SCML2027OneShotWorld):
    _seed()
    return world_type.generate(agent_types=[RandDistOneShotAgent], n_steps=5, n_processes=2)


# --- price band -------------------------------------------------------------------------------------------------


def test_2027_default_is_the_rule_band():
    world = SCML2027OneShotWorld(**_oneshot_config())
    assert world.price_band == BAND > 0 and not world.single_price
    assert all(hi - lo <= 2 * BAND for lo, hi in _price_issues(world))
    assert not is_single_price_world(world)
    assert world.bulletin_board.read("settings", "price_band") == BAND


def test_single_price_variant():
    world = SinglePriceWorld(**_oneshot_config(SinglePriceWorld))
    assert world.single_price and world.price_band == 0
    assert all(lo == hi for lo, hi in _price_issues(world))
    assert is_single_price_world(world)
    assert world.bulletin_board.read("settings", "price_band") == 0
    assert world.bulletin_board.read("settings", "single_price") is True


def test_zero_band_is_identical_to_single_price():
    a = _OpenBandWorld(**_oneshot_config(_OpenBandWorld))
    b = _OpenBandWorld(**(_oneshot_config(_OpenBandWorld) | {"price_band": 0}))
    assert _price_issues(a) == _price_issues(b)
    assert b.single_price


@pytest.mark.parametrize("band", [1, 2])
def test_band_widens_the_single_price(band):
    single = _OpenBandWorld(**_oneshot_config(_OpenBandWorld))
    world = _OpenBandWorld(**(_oneshot_config(_OpenBandWorld) | {"price_band": band}))
    assert not world.single_price and world.price_band == band
    for (v, v2), (lo, hi) in zip(_price_issues(single), _price_issues(world), strict=True):
        assert v == v2
        assert (lo, hi) == (max(1, v - band), v + band)
    assert not is_single_price_world(world)
    awi = next(iter(world.agents.values())).awi
    assert awi.price_range == 2 * band + 1
    assert world.bulletin_board.read("settings", "price_band") == band
    world.step()


def test_the_2027_band_is_that_of_the_single_price():
    single = SinglePriceWorld(**_oneshot_config(SinglePriceWorld))
    world = SCML2027OneShotWorld(**_oneshot_config())
    for (v, _), (lo, hi) in zip(_price_issues(single), _price_issues(world), strict=True):
        assert (lo, hi) == (max(1, v - BAND), v + BAND)


def test_band_works_without_single_price():
    _seed()
    cfg = SCML2026OneShotWorld.generate(agent_types=[RandDistOneShotAgent], n_steps=5, n_processes=2)
    world = SCML2026OneShotWorld(**cfg, price_band=1)
    for lo, hi in _price_issues(world):
        assert hi - lo == 2 or lo == 1


def test_negative_band_is_rejected():
    with pytest.raises(ValueError):
        _OpenBandWorld(**(_oneshot_config(_OpenBandWorld) | {"price_band": -1}))


# --- make_candidate_world ---------------------------------------------------------------------------------------


def test_world_rules_apply_and_base_is_unchanged():
    base_rules = dict(SCML2027OneShotWorld.world_rules)
    cls = make_candidate_world(SCML2027OneShotWorld, "OneShotVariant", world_rules={"price_band": BAND + 1})
    assert issubclass(cls, SCML2027OneShotWorld) and cls.is_candidate
    _seed()
    cfg = cls.generate(agent_types=[RandDistOneShotAgent], n_steps=5, n_processes=2)
    world = cls(**cfg)
    assert world.price_band == BAND + 1 and not world.single_price
    assert SCML2027OneShotWorld.world_rules == base_rules
    assert SCML2027OneShotWorld(**_oneshot_config()).price_band == BAND


def test_price_band_in_rules_changes_single_price_context():
    cls = make_candidate_world(SCML2027OneShotWorld, "OneShotVariant", world_rules={"price_band": 1})
    assert not is_single_price_context(GeneralContext(world_type=cls))
    assert not is_single_price_context(GeneralContext(world_type=SCML2027OneShotWorld))
    assert is_single_price_context(GeneralContext(world_type=SinglePriceWorld))
    # world_params replace the band of the world type's rules (as in the world)
    assert not is_single_price_context(GeneralContext(world_type=SinglePriceWorld, world_params={"price_band": 1}))
    assert not is_single_price_context(GeneralContext(world_type=_OpenBandWorld, world_params={"price_band": 1}))


def test_generate_rules_apply_and_passed_values_replace_world_rules():
    cls = make_candidate_world(
        SCML2027StdWorld,
        "StdVariant",
        world_rules={"horizon": 7, "price_range_fraction": 0.1},
        generate_rules={"production_costs": (5, 6)},
    )
    _seed()
    cfg = cls.generate(agent_types=[GreedyStdAgent], n_steps=5)
    with pytest.warns(WorldRuleOverrideWarning, match="horizon=10"):
        passed = cls(**(cfg | {"horizon": 10, "price_range_fraction": 0.1}))
    assert passed.horizon == 10 and passed.price_range_fraction == 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error", WorldRuleOverrideWarning)
        world = cls(**cfg)
    assert world.horizon == 7 and world.price_range_fraction == 0.1
    for profile in world.agent_profiles.values():
        level = profile.input_product
        assert 5 * (level + 1) <= profile.cost <= 6 * (level + 1)
    world.step()
    assert SCML2027StdWorld.world_rules.get("price_range_fraction") != 0.1
    assert SCML2027StdWorld.generate_rules is SCML2027_STD_GENERATE_RULES
    assert SCML2027_STD_GENERATE_RULES.get("production_costs") != (5, 6)


def test_general_context_generates_worlds_with_the_type_rules():
    cls = make_candidate_world(SCML2027StdWorld, "StdVariant", world_rules={"horizon": 7}, generate_rules={"production_costs": (2, 3)})
    _seed()
    world, _ = GeneralStdContext(world_type=cls, n_steps=5).generate()
    assert type(world) is cls and world.horizon == 7
    for profile in world.agent_profiles.values():
        level = profile.input_product
        assert 2 * (level + 1) <= profile.cost <= 3 * (level + 1)


def test_make_candidate_world_requires_rules_attributes():
    with pytest.raises(ValueError):
        make_candidate_world(SCML2026OneShotWorld, "Bad")
