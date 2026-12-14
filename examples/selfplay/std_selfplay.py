"""A small self-play evaluation on SCML 2027 Std worlds, with process-style isolation.

``isolation="process"`` gives every factory a class loaded from a fresh import of the competitor's module, so the
copies cannot share class attributes or module globals of the competitor's code. Run it with::

    python examples/selfplay/std_selfplay.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scml.std.agents import GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent
from scml.utils import anac2027_std_selfplay

COMPETITORS = (GreedyStdAgent, SyncRandomStdAgent, RandomStdAgent)


def main(
    n_configs: int = 5,
    n_steps: int | None = 30,
    parallelism: str = "parallel",
    path: str | Path | None = None,
    seed: int = 2027,
    verbose: bool = True,
):
    results = anac2027_std_selfplay(
        COMPETITORS,
        n_configs=n_configs,
        n_steps=n_steps,
        isolation="process",
        parallelism=parallelism,
        tournament_path=path,
        seed=seed,
    )
    if verbose:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(
                results.ranking()[
                    ["rank", "competitor", "mean_factory_score", "normalized_welfare", "idle_line_cost", "n_bankrupt", "profit_std"]
                ]
            )
    return results


if __name__ == "__main__":
    main()
