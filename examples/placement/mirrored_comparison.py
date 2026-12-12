"""Compare two strategies in mirrored placements.

For each generated configuration, strategy A runs the first half of the factories at every
level and strategy B the second half; then the placement is mirrored (B where A was and
vice versa) on the *same* configuration (same exogenous contracts, costs, ...). Averaging
over both placements removes the advantage of a lucky position.

Run:
    python examples/placement/mirrored_comparison.py
"""

from __future__ import annotations

import random

import numpy as np

from scml.oneshot import GreedyOneShotAgent, SCML2024OneShotWorld
from scml.oneshot.agents import SyncRandomOneShotAgent
from scml.placement import agent_levels
from scml.std import GreedyStdAgent, SCML2024StdWorld, SyncRandomStdAgent


def mirrored(world_type, a: type, b: type, n_configs: int = 2, n_steps: int = 10, seed: int = 0) -> dict[str, float]:
    """Mean score of `a` and `b` over `n_configs` configurations, each run in both placements."""
    random.seed(seed)
    np.random.seed(seed)
    scores: dict[str, list[float]] = {a.__name__: [], b.__name__: []}
    for _ in range(n_configs):
        base = world_type.generate(a, n_steps=n_steps, n_agents_per_process=(2, 4))
        levels = agent_levels(base)
        # first half of every level -> X, second half -> Y
        first_half = []
        for lvl in sorted(set(levels)):
            idx = [i for i, x in enumerate(levels) if x == lvl]
            first_half += idx[: len(idx) // 2 or 1]
        for x, y in ((a, b), (b, a)):
            config = world_type.replace_agents_at(base, {i: (x if i in first_half else y) for i in range(len(levels))})
            world = world_type(**config)
            world.run()
            s = world.scores()
            for aid in world.non_system_agent_ids:
                scores[type(world.agents[aid]._obj).__name__].append(s[aid])
    return {k: float(np.mean(v)) for k, v in scores.items()}


def main(n_configs: int = 2, n_steps: int = 10):
    results = {
        "oneshot": mirrored(SCML2024OneShotWorld, GreedyOneShotAgent, SyncRandomOneShotAgent, n_configs, n_steps),
        "std": mirrored(SCML2024StdWorld, GreedyStdAgent, SyncRandomStdAgent, n_configs, n_steps),
    }
    for name, r in results.items():
        print(name, {k: round(v, 3) for k, v in r.items()})
    return results


if __name__ == "__main__":
    main()
