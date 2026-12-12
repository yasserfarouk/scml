"""Worlds in which ONE strategy controls ALL factories (OneShot and Std, current and 2027 classes).

Two modes:

1. Per-factory copies (self-play): every factory runs its own instance of the same agent class
   (`World.single_strategy`).
2. Centralized: one controller object decides for every factory jointly
   (`World.centralized` with a `CentralizedController`; here the baseline `ChainPlannerController`).

For each world it prints market-level metrics (`scml.placement.all_factories_metrics`): total profit
(welfare in money), contracts, shortfall and disposal/storage totals.

Run:
    python examples/placement/single_strategy_worlds.py
"""

from __future__ import annotations

import random

import numpy as np

from scml.oneshot import GreedyOneShotAgent, SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.oneshot.centralized import ChainPlannerController
from scml.placement import all_factories_metrics
from scml.std import GreedyStdAgent, SCML2024StdWorld, SCML2027StdWorld

KEYS = (
    "total_profit",
    "n_negotiated_contracts",
    "negotiated_quantity",
    "shortfall_quantity",
    "disposal_cost",
    "storage_cost",
)


def main(n_steps: int = 10, seed: int = 0) -> dict[tuple[str, str], dict]:
    results = {}
    for world_type, agent in (
        (SCML2024OneShotWorld, GreedyOneShotAgent),
        (SCML2027OneShotWorld, GreedyOneShotAgent),
        (SCML2024StdWorld, GreedyStdAgent),
        (SCML2027StdWorld, GreedyStdAgent),
    ):
        for mode in ("self-play", "centralized"):
            # same seed -> same market for both modes of a world class
            random.seed(seed)
            np.random.seed(seed)
            kwargs = {"n_steps": n_steps, "n_processes": 2, "n_agents_per_process": [3, 3]}
            if mode == "self-play":
                world = world_type.single_strategy(agent, **kwargs)
            else:
                world = world_type.centralized(ChainPlannerController(), **kwargs)
            world.run()
            m = all_factories_metrics(world)
            results[(world_type.__name__, mode)] = m
            print(f"{world_type.__name__:<22} {mode:<12} " + " ".join(f"{k}={m[k]:.1f}" for k in KEYS))
    return results


if __name__ == "__main__":
    main()
