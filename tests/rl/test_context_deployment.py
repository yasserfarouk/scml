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

from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import ConsumerContext, SupplierContext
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
