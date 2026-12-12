"""Std contexts must generate standard (non-perishable) worlds.

These document bugs whose fix needs the contexts' year maps / class hierarchy (owned by the
complete-year-versions work), so they are strict xfails.
"""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

import scml.std.context as sc
from scml.std.world import StdWorld


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _generate(name):
    random.seed(0)
    np.random.seed(0)
    return getattr(sc, name)().generate()[0]


@pytest.mark.parametrize("name", ["GeneralStdContext", "ANACStdContext", "StdContext"])
def test_general_std_contexts_generate_std_worlds(name):
    world = _generate(name)
    assert isinstance(world, StdWorld) and not world.perishable


STD_SUBCLASSES_OF_ONESHOT = [
    "LimitedPartnerNumbersStdContext",
    "SupplierStdContext",
    "StrongSupplierStdContext",
    "BalancedSupplierStdContext",
    "WeakSupplierStdContext",
    "ConsumerStdContext",
    "StrongConsumerStdContext",
    "BalancedConsumerStdContext",
    "WeakConsumerStdContext",
]


@pytest.mark.xfail(
    strict=True,
    reason="these derive from LimitedPartnerNumbersOneShotContext whose year map sets a OneShot world_type (and perishable=True)",
)
@pytest.mark.parametrize("name", STD_SUBCLASSES_OF_ONESHOT)
def test_limited_partner_std_contexts_generate_std_worlds(name):
    world = _generate(name)
    assert isinstance(world, StdWorld) and not world.perishable


@pytest.mark.xfail(strict=True, reason="FixedPartnerNumbersStdContext/RepeatingStdContext keep perishable=True (StdEnv's default context)")
@pytest.mark.parametrize("name", ["FixedPartnerNumbersStdContext", "RepeatingStdContext"])
def test_fixed_and_repeating_std_contexts_generate_non_perishable_worlds(name):
    world = _generate(name)
    assert isinstance(world, StdWorld) and not world.perishable


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="MiddleMan contexts use level 0 (no suppliers) with N_SUPPLIERS suppliers")
@pytest.mark.parametrize(
    "name", ["MiddleManStdContext", "StrongMiddleManStdContext", "BalancedMiddleManStdContext", "WeakMiddleManStdContext"]
)
def test_middle_man_std_contexts_can_be_constructed(name):
    getattr(sc, name)()
