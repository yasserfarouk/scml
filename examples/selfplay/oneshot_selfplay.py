"""Self-play evaluation of four built-in OneShot agents (SCML 2027 rules).

Every factory of every world runs its own, independent copy of one competitor. All competitors play the same
world configurations, so their results are paired. Run it with::

    python examples/selfplay/oneshot_selfplay.py

The same evaluation from the command line::

    scml selfplay2027 --oneshot --competitors GreedyOneShotAgent RandDistOneShotAgent EqualDistOneShotAgent \\
        RandomOneShotAgent --configs 20
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent, RandDistOneShotAgent, RandomOneShotAgent
from scml.utils import anac2027_oneshot_selfplay

COMPETITORS = (GreedyOneShotAgent, RandDistOneShotAgent, EqualDistOneShotAgent, RandomOneShotAgent)


def main(
    n_configs: int = 20,
    n_steps: int | None = None,
    parallelism: str = "parallel",
    path: str | Path | None = None,
    seed: int = 2027,
    verbose: bool = True,
):
    results = anac2027_oneshot_selfplay(
        COMPETITORS,
        n_configs=n_configs,
        n_steps=n_steps,
        parallelism=parallelism,
        tournament_path=path,
        seed=seed,
    )
    if verbose:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(
                results.ranking()[
                    [
                        "rank",
                        "competitor",
                        "mean_factory_score",
                        "mean_factory_score_low",
                        "mean_factory_score_high",
                        "normalized_welfare",
                        "min_profit",
                        "n_bankrupt",
                        "flagged",
                    ]
                ]
            )
            print(results.pairwise()[["a", "b", "mean_diff", "a_wins", "b_wins", "p_holm", "significant"]])
    return results


if __name__ == "__main__":
    main()
