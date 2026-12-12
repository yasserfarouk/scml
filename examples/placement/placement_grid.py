"""A small placement experiment grid with `scml.experiment`.

Independent variables:
    - the world class (OneShot / Std),
    - the placement of two strategies on a fixed 2+2 chain (who is upstream, who is downstream, mixed).

Every condition is repeated `n_worlds` times with a different (reproducible) seed. The result
is a dataframe with one row per simulation and the metrics of
`scml.placement.all_factories_metrics` (total profit, contracts, shortfall, ...).

Run:
    python examples/placement/placement_grid.py
"""

from __future__ import annotations

import pandas as pd

from scml.experiment import run
from scml.oneshot import GreedyOneShotAgent, RandomOneShotAgent, SCML2024OneShotWorld
from scml.std import GreedyStdAgent, RandomStdAgent, SCML2024StdWorld

PROCESSES = [0, 0, 1, 1]


def placements(a: type, b: type) -> dict[str, list[type]]:
    """Named placements of two strategies on a 2+2 chain (types in `PROCESSES` order)."""
    return {
        "A-up/B-down": [a, a, b, b],
        "B-up/A-down": [b, b, a, a],
        "mixed": [a, b, a, b],
    }


def main(n_worlds: int = 1, n_steps: int = 5, n_jobs: int = 1) -> pd.DataFrame:
    conditions = []
    for world_type, (a, b) in (
        (SCML2024OneShotWorld, (GreedyOneShotAgent, RandomOneShotAgent)),
        (SCML2024StdWorld, (GreedyStdAgent, RandomStdAgent)),
    ):
        for name, types in placements(a, b).items():
            # one value of the combined variable world_type;agent_types;_placement
            conditions.append((world_type, types, name))
    df = run(
        ind_vars={"world_type;agent_types;_placement": conditions},
        fixed_vars={"agent_processes": PROCESSES, "n_steps": n_steps},
        n_worlds_per_condition=n_worlds,
        factorial=True,
        n_jobs=n_jobs,
    )
    summary = df.groupby(["world_type", "_placement"])[["total_profit", "n_negotiated_contracts", "shortfall_quantity"]].mean()
    print(summary)
    return df


if __name__ == "__main__":
    main()
