"""**Not needed for submission.** Runs a small ANAC 2027 OneShot tournament with your agent."""

from __future__ import annotations

import time

from negmas.helpers import humanize_time
from rich import print
from tabulate import tabulate

from scml.oneshot.agents import GreedyOneShotAgent, RandomOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.rl.single_price import world_supports_single_price
from scml.utils import anac2027_oneshot


def run(competitors=(), n_steps: int = 20, n_configs: int = 2):
    """
    Runs a tournament of `competitors` against simple strategies (takes a few minutes).

    Remarks:
        Until the 2027 single-price rules are part of `SCML2027OneShotWorld`, these tournament worlds still
        have a price range, and an RL agent trained for single-price worlds falls back to its fallback agent
        in them. Use ``python -m myagent.evaluate`` to evaluate the policy in single-price worlds.
    """
    if not world_supports_single_price():
        print("[yellow]This scml version has no native 2027 single-price worlds: MyAgent will use its fallback agent here[/yellow]")
    competitors = list(competitors) + [RandomOneShotAgent, SyncRandomOneShotAgent, GreedyOneShotAgent]
    start = time.perf_counter()
    results = anac2027_oneshot(competitors=competitors, verbose=True, n_steps=n_steps, n_configs=n_configs, parallelism="serial")
    results.total_scores.agent_type = results.total_scores.agent_type.str.split(".").str[-1]  # type: ignore
    print(tabulate(results.total_scores, headers="keys", tablefmt="psql"))  # type: ignore
    print(f"Finished in {humanize_time(time.perf_counter() - start)}")
