"""Checks that the speed optimisations of the simulation do not change what worlds record."""

from __future__ import annotations

import random

import attrs
import numpy as np
import pytest
from negmas.situated import World

from scml.oneshot.context import DefaultAgentsOneShot
from scml.oneshot.world import SCML2024OneShotWorld
from scml.std.context import DefaultAgentsStd
from scml.std.world import SCML2024StdWorld


def _checked(base: type) -> type:
    """A world type that checks every negotiation record against the negmas implementation."""

    class Checked(base):
        n_checked = 0

        def _make_negotiation_record(self, negotiation):
            fast = super()._make_negotiation_record(negotiation)
            slow = World._make_negotiation_record(self, negotiation)
            # repr compares keys, their order, values and value types (e.g. 1 vs 1.0 vs True)
            assert repr(fast) == repr(slow)
            type(self).n_checked += 1
            return fast

    return Checked


@pytest.mark.parametrize(
    "wtype,agents",
    [(SCML2024OneShotWorld, DefaultAgentsOneShot), (SCML2024StdWorld, DefaultAgentsStd)],
)
@pytest.mark.parametrize("compact", [True, False])
def test_negotiation_records_match_negmas(wtype, agents, compact, tmp_path):
    random.seed(3)
    np.random.seed(3)
    wcls = _checked(wtype)
    world = wcls(
        **wtype.generate(list(agents), n_steps=6, random_agent_types=True),
        fast=compact,
        compact=compact,
        no_logs=compact,
        log_folder=None if compact else tmp_path,
    )
    world.run()
    assert world.compact == compact
    assert wcls.n_checked > 0
    assert wcls.n_checked == len(world.saved_negotiations)


@pytest.mark.parametrize("wtype,agents", [(SCML2024OneShotWorld, DefaultAgentsOneShot), (SCML2024StdWorld, DefaultAgentsStd)])
def test_negotiation_record_with_non_flat_annotation_uses_negmas(wtype, agents):
    """Annotations with non-scalar values must still be flattened by negmas."""
    checked = []

    class Checked(wtype):
        def _make_negotiation_record(self, negotiation):
            if not checked and negotiation is not None and negotiation.mechanism is not None:
                info = attrs.evolve(negotiation, annotation=dict(negotiation.annotation) | {"extra": {"a": 1, "b": [1, 2]}})
                fast = super()._make_negotiation_record(info)
                assert repr(fast) == repr(World._make_negotiation_record(self, info))
                assert "extra_a" in fast and "extra_b" in fast
                checked.append(True)
            return super()._make_negotiation_record(negotiation)

    random.seed(5)
    np.random.seed(5)
    Checked(**wtype.generate(list(agents), n_steps=3, random_agent_types=True)).run()
    assert checked
