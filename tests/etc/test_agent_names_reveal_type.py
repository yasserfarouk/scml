"""`agent_names_reveal_type` of the ANAC runners/config generators: False hides agent types in names, True
shows them, None keeps the world default; and hiding changes nothing but the names."""

from __future__ import annotations

import hashlib
import random
import re

import numpy as np
import pytest

from scml.oneshot import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent
from scml.std import SCML2024StdWorld, SCML2027StdWorld
from scml.std.agents import GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent
from scml.utils import anac2024_config_generator_oneshot, anac2027_config_generator_oneshot

_MASK = re.compile(r"^(\d+)[A-Za-z]*(@\d+)$")


def _mask(name: str) -> str:
    return _MASK.sub(r"\1\2", name)


def _gen_flag(gen, **kw):
    cfg = gen(n_competitors=2, n_agents_per_competitor=1, non_competitors=None, non_competitor_params=None, compact=True, n_steps=5, **kw)[
        0
    ]
    return cfg["world_params"].get("agent_name_reveals_type", "absent")


@pytest.mark.parametrize("gen", [anac2024_config_generator_oneshot, anac2027_config_generator_oneshot])
def test_config_generator_passes_the_switch(gen):
    assert _gen_flag(gen) == "absent"  # None: world default, as before
    assert _gen_flag(gen, agent_names_reveal_type=True) is True
    assert _gen_flag(gen, agent_names_reveal_type=False) is False


def test_runner_defaults():
    import inspect

    import scml.utils as U

    for year in (2021, 2022, 2023, 2024, 2025, 2026):
        for track in ("oneshot", "std"):
            f = getattr(U, f"anac{year}_{track}")
            assert inspect.signature(f).parameters["agent_names_reveal_type"].default is None, f.__name__
    for track in ("oneshot", "std"):
        f = getattr(U, f"anac2027_{track}")
        assert inspect.signature(f).parameters["agent_names_reveal_type"].default is False


def _run(W, types, seed, reveal):
    random.seed(seed)
    np.random.seed(seed)
    kw = {"n_processes": 2} if W in (SCML2024StdWorld, SCML2027StdWorld) else {}
    cfg = W.generate(types, n_steps=10, random_agent_types=False, n_agents_per_process=(4, 4), **kw)
    w = W(**cfg, agent_name_reveals_type=reveal)
    w.run()
    return w


def _fingerprint(w):
    contracts = sorted(
        (_mask(c["seller"]), _mask(c["buyer"]), c["quantity"], c["unit_price"], c["delivery_time"], c["signed_at"])
        for c in w.saved_contracts
        if c.get("signed_at", -1) >= 0
    )
    scores = sorted((_mask(k), round(v, 10)) for k, v in w.scores().items())
    return hashlib.sha256(repr((contracts, scores)).encode()).hexdigest(), len(contracts)


@pytest.mark.parametrize(
    "W,types",
    [
        (SCML2024OneShotWorld, [GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent]),
        (SCML2027OneShotWorld, [GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent]),
        (SCML2024StdWorld, [GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent]),
        (SCML2027StdWorld, [GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent]),
    ],
)
@pytest.mark.parametrize("seed", [21, 22])
def test_hiding_types_changes_only_names(W, types, seed):
    shown = _run(W, types, seed, True)
    hidden = _run(W, types, seed, False)
    assert any(re.search(r"\d[A-Za-z]+@", a) for a in shown.agents)
    assert not any(re.search(r"\d[A-Za-z]+@", a) for a in hidden.agents if not a.startswith(("SELLER", "BUYER")))
    fs, n = _fingerprint(shown)
    fh, _ = _fingerprint(hidden)
    assert n > 0
    assert fs == fh
