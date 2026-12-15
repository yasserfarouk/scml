"""The tournament config generators use the year's tournament world size when no size is passed."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from negmas.serialization import deserialize

from scml.oneshot.context import year_world_size
from scml.oneshot.world import SCML2027OneShotWorld
from scml.std.world import SCML2027StdWorld
from scml.utils import (
    anac2026_config_generator_oneshot,
    anac2026_config_generator_std,
    anac2027_config_generator_oneshot,
    anac2027_config_generator_std,
)


def _sizes(config):
    """(number of levels, factories per level) of a generated world config."""
    params = deserialize(config["world_params"]["__exact_params"])
    counts = Counter(p.input_product for p in params["profiles"])
    return len(counts), [counts[i] for i in sorted(counts)]


@pytest.mark.parametrize(
    "generator,world_type",
    [(anac2027_config_generator_oneshot, SCML2027OneShotWorld), (anac2027_config_generator_std, SCML2027StdWorld)],
    ids=["oneshot", "std"],
)
@pytest.mark.parametrize("n_competitors", [1, 2, 4])
def test_2027_generator_uses_the_year_size_by_default(generator, world_type, n_competitors):
    size = year_world_size(world_type)
    (lmin, lmax), (fmin, fmax) = size["n_processes"], size["n_agents_per_process"]
    for _ in range(5):
        for config in generator(n_competitors=n_competitors, n_agents_per_competitor=1, n_steps=5):
            n_levels, per_level = _sizes(config)
            assert lmin <= n_levels <= lmax, (n_levels, per_level)
            assert all(fmin <= n <= fmax for n in per_level), per_level


@pytest.mark.parametrize("generator", [anac2027_config_generator_oneshot, anac2027_config_generator_std], ids=["oneshot", "std"])
def test_2027_generator_explicit_size_wins(generator):
    for config in generator(
        n_competitors=2, n_agents_per_competitor=1, n_steps=5, n_processes=2, min_factories_per_level=5, max_factories_per_level=5
    ):
        assert _sizes(config) == (2, [5, 5])


@pytest.mark.parametrize("generator", [anac2026_config_generator_oneshot, anac2026_config_generator_std], ids=["oneshot", "std"])
def test_earlier_years_keep_the_generic_defaults(generator):
    def run(**kwargs):
        random.seed(7)
        np.random.seed(7)
        return [_sizes(c) for _ in range(4) for c in generator(n_competitors=2, n_agents_per_competitor=1, n_steps=5, **kwargs)]

    assert run() == run(n_processes=(2, 4), min_factories_per_level=2, max_factories_per_level=6)
