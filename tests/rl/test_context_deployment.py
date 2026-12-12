"""Contexts at deployment and in training: which worlds a context accepts, what it generates and how
`OneShotRLAgent` chooses its model.

Each test here was written against a bug found while reviewing contextual RL training (see the commit
that added it).
"""

from __future__ import annotations

import random
import warnings

import numpy as np
import pytest

from scml.oneshot.agents import GreedyOneShotAgent, Placeholder
from scml.oneshot.context import ConsumerContext, GeneralContext, SupplierContext
from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager, OneShotRLAgent
from scml.oneshot.world import SCML2024OneShotWorld


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class _CountingModel:
    """A model returning the zero action and counting its calls (per tag)."""

    calls: dict[str, int] = {}

    def __init__(self, tag: str, context):
        self.tag = tag
        self.n = FlexibleActionManager(context).make_space().nvec  # type: ignore[attr-defined]

    def __call__(self, obs):
        _CountingModel.calls[self.tag] = _CountingModel.calls.get(self.tag, 0) + 1
        return np.zeros_like(self.n)


def _supplier_consumer_params() -> dict:
    """Parameters of an RL agent with a supplier model and a consumer model (the tutorial's design)."""
    sup, con = SupplierContext(), ConsumerContext()
    return {
        "models": [_CountingModel("supplier", sup), _CountingModel("consumer", con)],
        "observation_managers": [FlexibleObservationManager(sup), FlexibleObservationManager(con)],
        "action_managers": [FlexibleActionManager(sup), FlexibleActionManager(con)],
    }


class _SupplierConsumerRL(OneShotRLAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **(kwargs | _supplier_consumer_params()))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_type_rl_agents_on_both_levels_each_run_their_model(seed):
    """Two instances of one RL agent type, one per level: each must pick the model of its own level.

    The context check used to test *every* agent of the given type, so the supplier model was rejected
    because of the other instance (on the consumer level) and the agent silently fell back.
    """
    _CountingModel.calls = {}
    random.seed(seed)
    np.random.seed(seed)
    types = [_SupplierConsumerRL] + [GreedyOneShotAgent] * 3 + [_SupplierConsumerRL] + [GreedyOneShotAgent] * 3
    config = SCML2024OneShotWorld.generate(types, agent_processes=[0] * 4 + [1] * 4, n_steps=50, random_agent_types=False)
    world = SCML2024OneShotWorld(**config, one_offer_per_step=True)
    world.step()
    rl = {a._obj.awi.level: a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)}
    assert set(rl) == {0, 1}, "an RL agent fell back to its fallback agent"
    assert rl[0]._valid_index == 0 and rl[1]._valid_index == 1
    assert _CountingModel.calls.get("supplier", 0) > 0 and _CountingModel.calls.get("consumer", 0) > 0


# ---------------------------------------------------------------------------------------------
# generate()
# ---------------------------------------------------------------------------------------------


class _PlaceholderA(Placeholder):
    pass


class _PlaceholderB(Placeholder):
    pass


@pytest.mark.parametrize("same_placeholder_type", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_generate_returns_agents_in_types_order(seed, same_placeholder_type):
    random.seed(seed)
    np.random.seed(seed)
    placeholders = (Placeholder, Placeholder) if same_placeholder_type else (_PlaceholderA, _PlaceholderB)
    context = GeneralContext(placeholder_types=placeholders, placeholder_levels=(1, 0), n_processes=2)
    world, agents = context.generate(types=(_PlaceholderA, _PlaceholderB))
    assert [type(a) for a in agents] == [_PlaceholderA, _PlaceholderB]
    assert [world.agent_profiles[a.id].input_product for a in agents] == [1, 0]
    assert world.info["placeholder_indices"] and len(world.info["placeholder_indices"]) == 2


@pytest.mark.parametrize("seed", range(5))
def test_generate_returns_only_the_controlled_agent_when_its_type_is_a_non_competitor(seed):
    """Asking for a built-in type used to also return the non-competitor agents of that type."""
    random.seed(seed)
    np.random.seed(seed)
    world, agents = GeneralContext().generate(types=(GreedyOneShotAgent,))
    assert len(agents) == 1 and isinstance(agents[0], GreedyOneShotAgent)


def test_generate_with_more_types_than_placeholders_raises_a_clear_error():
    with pytest.raises(ValueError, match="placeholder"):
        GeneralContext().generate(types=(Placeholder, Placeholder))


def test_too_many_placeholders_on_one_level_raise_a_clear_error():
    context = GeneralContext(placeholder_types=(Placeholder,) * 3, placeholder_levels=(0, 0, 0), n_agents_per_process=2, n_processes=2)
    with pytest.raises(ValueError, match="Cannot put 3 placeholder"):
        context.generate()


def test_extract_context_params_with_a_fixed_number_of_agents_per_process():
    p = GeneralContext(n_agents_per_process=4).extract_context_params(True)
    assert (p.nsuppliers, p.nconsumers) == (4, 4)


# ---------------------------------------------------------------------------------------------
# default managers of OneShotRLAgent
# ---------------------------------------------------------------------------------------------


def test_default_action_managers_follow_the_observation_managers_context():
    """A model trained in a supplier context, deployed with only its observation manager, must get the action
    manager (and action space) of that context, not the ANAC one (different number of partners)."""
    _CountingModel.calls = {}
    random.seed(0)
    np.random.seed(0)
    context = SupplierContext(placeholder_types=(_SupplierObsOnlyRL,), n_steps=20, world_params={"ignore_agent_exceptions": False})
    world, (agent,) = context.generate()
    world.run()
    assert agent._valid_index == 0
    assert isinstance(agent._action_managers[0].context, SupplierContext)
    assert _CountingModel.calls["supplier"] > 0


class _SupplierObsOnlyRL(OneShotRLAgent):
    """Deployed with a supplier model and its observation manager only."""

    def __init__(self, *args, **kwargs):
        sup = SupplierContext()
        params = {"models": [_CountingModel("supplier", sup)], "observation_managers": [FlexibleObservationManager(sup)]}
        super().__init__(*args, **(kwargs | params))
