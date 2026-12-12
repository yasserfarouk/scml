"""A deployed `OneShotRLAgent` with the default single-price managers runs its model in real SCML 2027 worlds."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pytest

from scml.common import isinfloat
from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.context import ANACOneShotContext, ConsumerContext, SupplierContext
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.price_free import default_single_price_managers
from scml.oneshot.world import (
    SCML2027_ONESHOT_GENERATE_RULES,
    SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS,
    SCML2027OneShotWorld,
)
from scml.utils import anac2027_oneshot

# (world name, agent id) -> [model calls, ran its model (not the fallback)]; module level because worlds deep-copy
# agent params
RECORD: dict[tuple[str, str], list] = defaultdict(lambda: [0, False])


def _key(agent) -> tuple[str, str]:
    return (agent.awi._world.name, agent.id)


class BareRecordingRLAgent(OneShotRLAgent):
    """A bare `OneShotRLAgent` (no managers given: the single-price defaults are used) with a recording zero policy."""

    def __init__(self, *args, **kwargs):
        kwargs["models"] = [self._policy]
        super().__init__(*args, **kwargs)

    def _policy(self, obs):
        RECORD[_key(self)][0] += 1
        return np.zeros(self._action_managers[self._valid_index].make_space().shape, dtype=int)

    def init(self):
        super().init()
        RECORD[_key(self)][1] = not self.has_no_valid_model()


class Recording2027RLAgent(OneShotRLAgent):
    """`OneShotRLAgent` with the default single-price managers and a recording zero policy."""

    def __init__(self, *args, **kwargs):
        obs_factory, action_factory = default_single_price_managers()
        self._am = action_factory()
        kwargs["models"] = [self._policy]
        kwargs["observation_managers"] = [obs_factory()]
        kwargs["action_managers"] = [self._am]
        super().__init__(*args, **kwargs)

    def _policy(self, obs):
        RECORD[_key(self)][0] += 1
        return np.zeros(self._am.make_space().shape, dtype=int)

    def init(self):
        super().init()
        RECORD[_key(self)][1] = not self.has_no_valid_model()


def test_isinfloat_list_inside_a_range():
    assert isinfloat([0.15, 0.4], (0.1, 0.5))
    assert not isinfloat([0.15, 0.6], (0.1, 0.5))
    assert isinfloat([0.15, 0.4], [0.4, 0.15, 0.2])
    assert not isinfloat([0.15, 0.4], [0.15, 0.2])


def test_2027_contexts_use_the_2027_generation_rules():
    for ctx in (ANACOneShotContext(year=2027), SupplierContext(year=2027), ConsumerContext(year=2027)):
        for k, v in SCML2027_ONESHOT_GENERATE_RULES.items():
            assert getattr(ctx, k) == v, (type(ctx).__name__, k)
        assert list(ctx.profit_means) == SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS  # type: ignore
    # explicit values are kept and other years are unchanged
    assert ANACOneShotContext(year=2027, production_costs=(1, 5)).production_costs == (1, 5)
    assert ANACOneShotContext(year=2024).production_costs != SCML2027_ONESHOT_GENERATE_RULES["production_costs"]


@pytest.mark.parametrize("seed", range(4))
def test_2027_context_accepts_the_worlds_of_the_2027_world_generator(seed):
    random.seed(seed)
    np.random.seed(seed)
    world = SCML2027OneShotWorld(**SCML2027OneShotWorld.generate([GreedyOneShotAgent, RandDistOneShotAgent]))
    assert ANACOneShotContext(year=2027).is_valid_world(world, raise_on_failure=True)


@pytest.mark.parametrize("atype", [Recording2027RLAgent, BareRecordingRLAgent])
@pytest.mark.parametrize("n_steps", [10, 30])
def test_default_single_price_managers_run_the_model_in_generated_2027_worlds(n_steps, atype):
    RECORD.clear()
    names = set()
    for seed in range(3):
        random.seed(seed)
        np.random.seed(seed)
        world = SCML2027OneShotWorld(
            **SCML2027OneShotWorld.generate([GreedyOneShotAgent, atype], n_steps=n_steps),
            ignore_agent_exceptions=False,
        )
        world.run()
        names.add(world.name)
    assert {w for w, _ in RECORD} == names, "some world had no RL agent"
    for aid, (calls, valid) in RECORD.items():
        assert valid, f"{aid} fell back"
        assert calls > 0, f"{aid} never called its model"


@pytest.mark.parametrize("atype", [Recording2027RLAgent, BareRecordingRLAgent])
def test_default_single_price_managers_run_the_model_in_an_anac2027_tournament(tmp_path, atype):
    RECORD.clear()
    results = anac2027_oneshot(
        competitors=[atype, GreedyOneShotAgent],
        n_configs=2,
        max_worlds_per_config=2,
        n_steps=10,
        parallelism="serial",
        tournament_path=tmp_path,
        compact=True,
        verbose=False,
    )
    n_worlds = len(results.scores["world"].unique())
    assert n_worlds > 0
    assert len({w for w, _ in RECORD}) == n_worlds, "the RL agent is missing from some world"
    for aid, (calls, valid) in RECORD.items():
        assert valid, f"{aid} fell back"
        assert calls > 0, f"{aid} never called its model"
