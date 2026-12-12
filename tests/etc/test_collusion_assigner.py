"""anac_assigner_collusion measures every competitor (fair assignment rotates within each round)."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from scml.utils import anac_assigner_collusion


def _config(n_competitors, n_agents_per_competitor, n_defaults=3):
    types = [None] * (n_competitors * n_agents_per_competitor) + [f"pkg.Default{i}" for i in range(n_defaults)]
    return [{"agent_types": types, "agent_params": [{} for _ in types], "world_params": {}}]


def _measured(configs, competitors):
    # the first world of each group is the colluding one: all of the measured competitor's factories are its own
    return [next(t for t in group[0]["agent_types"] if t in competitors) for group in configs]


@pytest.mark.parametrize("n_competitors,max_n_worlds", [(2, 4), (3, 6), (3, 9), (4, 8)])
@pytest.mark.parametrize("seed", range(10))
def test_fair_assignment_measures_every_competitor_equally(n_competitors, max_n_worlds, seed):
    random.seed(seed)
    competitors = [f"pkg.Competitor{i}" for i in range(n_competitors)]
    configs = anac_assigner_collusion(
        _config(n_competitors, 2), max_n_worlds=max_n_worlds, n_agents_per_competitor=2, fair=True, competitors=competitors, params=None
    )
    counts = Counter(_measured(configs, competitors))
    assert set(counts) == set(competitors)
    assert len(set(counts.values())) == 1


def test_competitors_that_are_also_the_default_agents():
    random.seed(0)
    competitors = ["pkg.Default0", "pkg.Default1"]
    configs = anac_assigner_collusion(
        _config(2, 2, n_defaults=2), max_n_worlds=4, n_agents_per_competitor=2, fair=True, competitors=competitors, params=None
    )
    for group in configs:
        for world in group:
            assert None not in world["agent_types"]
            measured = [t for t, d in zip(world["agent_types"], world["is_default"], strict=True) if not d]
            assert 1 <= len(measured) <= 2
