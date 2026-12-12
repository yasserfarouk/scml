"""`contains_context` (and the range helpers it relies on) and the compatibility check of `OneShotEnv`.

`a.contains_context(b)` must mean: every world `b` generates is valid for `a` (from the point of view of
the agents `b` generates). `OneShotEnv` uses it to refuse managers that cannot handle the worlds it trains on.
"""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scml.common import isin, isinfloat
from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.context import (
    ANACOneShotContext,
    BalancedConsumerContext,
    ConsumerContext,
    EutopiaSupplierContext,
    FixedPartnerNumbersOneShotContext,
    GeneralContext,
    StrongSupplierContext,
    SupplierContext,
    WeakSupplierContext,
)
from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager, OneShotEnv
from scml.oneshot.world import SCML2024OneShotWorld, SCML2025OneShotWorld, SCML2027OneShotWorld


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize(
    "x,y,expected",
    [
        ([4, 8], (4, 8), True),  # the upper bound of a range is included
        ([4, 9], (4, 8), False),
        ((4, 10), (4, 8), False),  # a wider range is not inside
        ((5, 6), (4, 8), True),
        ((4, 8), [4, 5, 6, 7, 8], True),
        ((4, 8), [4, 8], False),
        (8, (4, 8), True),
    ],
)
def test_isin(x, y, expected):
    assert isin(x, y) is expected


def test_isinfloat_compares_both_ends_of_ranges():
    assert isinfloat((0.1, 0.2), (0.0, 0.5))
    assert not isinfloat((0.1, 0.9), (0.0, 0.5))


@pytest.mark.parametrize(
    "outer,inner,expected",
    [
        (SupplierContext, ConsumerContext, False),
        (ConsumerContext, SupplierContext, False),
        (SupplierContext, ANACOneShotContext, False),
        (ANACOneShotContext, SupplierContext, True),
        (ANACOneShotContext, ConsumerContext, True),
        (SupplierContext, StrongSupplierContext, True),
        (StrongSupplierContext, SupplierContext, False),
        (StrongSupplierContext, WeakSupplierContext, False),
        (SupplierContext, SupplierContext, True),
        (ConsumerContext, BalancedConsumerContext, True),
    ],
)
def test_contains_context(outer, inner, expected):
    random.seed(0)
    np.random.seed(0)
    assert outer().contains_context(inner()) is expected


def test_contains_context_checks_world_types():
    assert not ANACOneShotContext(year=2027).contains_context(ANACOneShotContext(year=2024))


@pytest.mark.parametrize(
    "outer,inner,expected",
    [
        (2024, 2027, False),  # 2027 worlds have one price per product: a 2024 model must not run there
        (2027, 2024, False),
        (2024, 2025, True),  # 2024, 2025 and 2026 share their rules
        (2026, 2024, True),
        (2023, 2024, False),
        (2027, 2027, True),
    ],
)
def test_year_contexts_contain_only_contexts_with_the_same_rules(outer, inner, expected):
    assert ANACOneShotContext(year=outer).contains_context(ANACOneShotContext(year=inner)) is expected
    assert SupplierContext(year=outer).contains_context(SupplierContext(year=inner)) is expected


class My2027World(SCML2027OneShotWorld):
    pass


@pytest.mark.parametrize(
    "year,world_type,expected",
    [
        (2024, SCML2027OneShotWorld, False),
        (2024, SCML2025OneShotWorld, True),
        (2027, SCML2024OneShotWorld, False),
        (2027, My2027World, True),
    ],
)
def test_year_contexts_accept_only_worlds_with_the_same_rules(year, world_type, expected):
    random.seed(0)
    np.random.seed(0)
    world = world_type(**world_type.generate([GreedyOneShotAgent, RandDistOneShotAgent], n_steps=30))
    ids = (world.agents[next(iter(world.agents))].id,)
    assert ANACOneShotContext(year=year).is_valid_world(world, agent_ids=ids) is expected


def test_year_agnostic_contexts_accept_subclass_worlds():
    """A context given a world type (no year) keeps accepting any subclass of it."""
    outer, inner = GeneralContext(world_type=SCML2024OneShotWorld), GeneralContext(world_type=SCML2027OneShotWorld)
    assert outer.contains_context(inner)
    random.seed(0)
    np.random.seed(0)
    world, agents = inner.generate()
    assert type(world) is SCML2027OneShotWorld
    assert outer.is_valid_world(world, agent_ids=(agents[0].id,))


def test_std_year_contexts_share_rules_only_within_a_rule_group():
    """Std 2024-2026 have the same rules; 2027 changed them (see tests/std/test_scml2027_std_rules.py)."""
    from scml.std.context import ANACStdContext

    assert ANACStdContext(year=2024).contains_context(ANACStdContext(year=2026))
    assert not ANACStdContext(year=2024).contains_context(ANACStdContext(year=2027))
    assert not ANACStdContext(year=2027).contains_context(ANACStdContext(year=2024))
    assert not ANACOneShotContext(year=2024).contains_context(ANACStdContext(year=2024))


CONTEXTS = [
    GeneralContext,
    ANACOneShotContext,
    FixedPartnerNumbersOneShotContext,
    SupplierContext,
    ConsumerContext,
    StrongSupplierContext,
    WeakSupplierContext,
    BalancedConsumerContext,
    EutopiaSupplierContext,
]


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(outer=st.sampled_from(CONTEXTS), inner=st.sampled_from(CONTEXTS), seed=st.integers(0, 2**20))
def test_contains_context_is_sound(outer, inner, seed):
    """If `outer` contains `inner`, the worlds `inner` generates are valid for `outer` (for the generated agent)."""
    random.seed(seed)
    np.random.seed(seed)
    o, i = outer(), inner()
    if not o.contains_context(i):
        return
    for _ in range(3):
        world, agents = i.generate()
        assert all(o.is_valid_world(world, agent_ids=[a.id], raise_on_failure=True) for a in agents)


def _env(env_context, manager_context):
    return OneShotEnv(FlexibleActionManager(manager_context), FlexibleObservationManager(manager_context), context=env_context)


def test_env_accepts_managers_of_a_more_general_context():
    _env(SupplierContext(), ANACOneShotContext())


def test_env_rejects_managers_that_cannot_handle_its_worlds():
    """Supplier managers have no slots for suppliers: they cannot handle the consumers generated by an ANAC context."""
    with pytest.raises(AssertionError):
        _env(ANACOneShotContext(), SupplierContext())
    with pytest.raises(AssertionError):
        _env(ConsumerContext(), SupplierContext())


def test_year_check_does_not_depend_on_world_profiles():
    """A 2024 context with the 2027 world profile still rejects 2027 worlds (the price rules differ)."""
    profile = ANACOneShotContext(year=2027)
    fields = {
        k: getattr(profile, k)
        for k in ("production_costs", "shortfall_penalty", "shortfall_penalty_dev", "disposal_cost", "disposal_cost_dev", "profit_means")
    }
    old = ANACOneShotContext(year=2024, **fields)
    assert not old.contains_context(profile)
    random.seed(0)
    np.random.seed(0)
    world, agents = profile.generate()
    assert not old.is_valid_world(world, agent_ids=(agents[0].id,))
    assert profile.is_valid_world(world, agent_ids=(agents[0].id,))
