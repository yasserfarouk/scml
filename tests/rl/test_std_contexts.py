"""Std contexts must generate standard (non-perishable) worlds with the structure they promise."""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

import scml.std.context as sc
from scml.std.agents import GreedyStdAgent
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld, StdWorld


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _generate(name, seed=0, **kwargs):
    random.seed(seed)
    np.random.seed(seed)
    context = getattr(sc, name)(**kwargs)
    world, agents = context.generate(types=(GreedyStdAgent,))
    assert context.is_valid_world(world, agent_ids=(agents[0].id,), raise_on_failure=True)
    world.step()
    return world, agents[0]


@pytest.mark.parametrize("name", ["GeneralStdContext", "ANACStdContext", "StdContext"])
def test_general_std_contexts_generate_std_worlds(name):
    world, _ = _generate(name)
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


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", STD_SUBCLASSES_OF_ONESHOT)
def test_limited_partner_std_contexts_generate_std_worlds(name, seed):
    world, agent = _generate(name, seed)
    assert type(world) is SCML2024StdWorld and not world.perishable
    if "Supplier" in name:
        assert agent.awi.level == 0 and agent.awi.is_first_level
    elif "Consumer" in name:
        assert agent.awi.level == world.n_processes - 1 and agent.awi.is_last_level


@pytest.mark.parametrize("name", ["SupplierStdContext", "ConsumerStdContext", "LimitedPartnerNumbersStdContext", "ANACStdContext"])
def test_std_contexts_of_a_year_generate_that_year_std_world(name):
    world, _ = _generate(name, year=2027)
    assert type(world) is SCML2027StdWorld and not world.perishable


@pytest.mark.parametrize("name", ["FixedPartnerNumbersStdContext", "RepeatingStdContext"])
def test_fixed_and_repeating_std_contexts_generate_non_perishable_worlds(name):
    world, _ = _generate(name)
    assert isinstance(world, StdWorld) and not world.perishable


@pytest.mark.parametrize(
    "name", ["MiddleManStdContext", "StrongMiddleManStdContext", "BalancedMiddleManStdContext", "WeakMiddleManStdContext"]
)
def test_middle_man_std_contexts_place_the_agent_in_the_middle(name):
    world, agent = _generate(name)
    assert isinstance(world, StdWorld) and not world.perishable
    assert 0 < agent.awi.level < world.n_processes - 1
    assert agent.awi.my_suppliers and agent.awi.my_consumers


def test_std_env_default_context_generates_std_worlds():
    from scml.std.rl.action import FlexibleActionDecoder
    from scml.std.rl.env import StdEnv
    from scml.std.rl.observation import FlexibleObservationEncoder

    context = sc.FixedPartnerNumbersStdContext()
    env = StdEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context)
    env.reset(seed=0)
    assert isinstance(env._world, StdWorld) and not env._world.perishable
    env.step(env.action_space.sample())
