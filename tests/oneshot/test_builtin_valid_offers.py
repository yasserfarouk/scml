"""Built-in OneShot agents never offer outside the negotiation's outcome space (e.g. with a single partner)."""

from __future__ import annotations

import pytest

from scml.oneshot import bilateral_world
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent, SyncRandomOneShotAgent

BUILTINS = (GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent, SyncRandomOneShotAgent)


@pytest.mark.parametrize("supplier", BUILTINS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("consumer", BUILTINS, ids=lambda t: t.__name__)
def test_no_invalid_offers_in_bilateral_worlds(supplier, consumer):
    for seed in range(4):
        world = bilateral_world(supplier, consumer, n_steps=15, seed=seed)
        world.run()
        invalid = {a: v[:3] for a, v in world.invalid_offers.items() if v}
        assert not invalid, f"seed {seed}: {invalid}"
