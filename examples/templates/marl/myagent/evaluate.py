"""
Evaluates the trained policy the way the competition does: MyAgent controls ONE factory of normal 2027 worlds.

Usage (from the folder containing ``myagent``)::

    python -m myagent.evaluate                       # vs built-in agents, compared with built-in strategies
    python -m myagent.evaluate --baseline models/single.zip   # also compare with another policy (e.g. single-agent RL)
    python -m myagent.evaluate --winners 2025        # partners are past winners (needs scml-agents)
    python -m myagent.evaluate --exploitability 50000  # train a best response against the policy
    python -m myagent.evaluate --selfplay 20         # also the self-play evaluation (every factory runs a copy)

All candidates are placed in the same factory of the same worlds (same seeds), so their scores are comparable.

The self-play evaluation (``--selfplay N``) is the other view: every factory of N shared 2027 worlds runs its own
copy of one candidate (no built-in agents), and candidates are ranked by the mean factory score
(``scml.selfplay``). A policy can do well in one view and badly in the other.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import attrs

from scml.oneshot.agents import GreedyOneShotAgent, RandomOneShotAgent, SyncRandomOneShotAgent
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.marl import evaluate_single_factory, exploitability
from scml.oneshot.rl.selfplay import evaluate_selfplay
from scml.oneshot.rl.single_price import make_single_price_context

from .common import MODEL_PATH, YEAR, deployment_managers, load_model, load_policy, make_env
from .myagent import MyAgent

BUILTINS = {"Random": RandomOneShotAgent, "SyncRandom": SyncRandomOneShotAgent, "Greedy": GreedyOneShotAgent}


def past_winners(year: int) -> tuple[type, ...]:
    """OneShot winners of the given year from the scml-agents package."""
    try:
        from scml_agents import get_agents
    except ImportError as e:
        raise ImportError("Evaluating against past winners needs scml-agents: pip install scml-agents") from e
    return tuple(get_agents(year, track="oneshot", winners_only=True, as_class=True))


def evaluate(
    n_worlds: int = 8,
    n_days: int | None = 50,
    baselines: dict[str, Path] | None = None,
    winners: int | None = None,
    exploit_steps: int = 0,
    seed: int = 0,
    selfplay: int = 0,
    selfplay_days: int | None = None,
    parallelism: str = "parallel",
) -> dict:
    context = make_single_price_context(ANACOneShotContext, year=YEAR, **({} if n_days is None else {"n_steps": n_days}))
    if winners is not None:
        context = attrs.evolve(context, non_competitors=past_winners(winners))
    candidates: dict = {"MyAgent": (MyAgent, {})}
    obs, act = deployment_managers()
    for name, path in (baselines or {}).items():
        candidates[name] = {"models": [load_policy(str(path))], "observation_managers": [obs], "action_managers": [act]}
    candidates.update(BUILTINS)
    results = evaluate_single_factory(candidates, n_worlds=n_worlds, context=context, seed=seed)
    print(f"Score of one factory in {n_worlds} worlds ({n_days} days, partners: {'winners ' + str(winners) if winners else 'built-ins'})")
    for name, r in sorted(results.items(), key=lambda x: -x[1]["mean"]):
        note = f"  ({r['fallbacks']} worlds used the FALLBACK agent, not the policy)" if r["fallbacks"] else ""
        print(f"  {name:>12}: {r['mean']:.3f} +- {r['std']:.3f}{note}")
    if exploit_steps:
        e = exploitability(load_policy(), partial(make_env), total_timesteps=exploit_steps, seed=seed)
        print(f"Exploitability (self-play worlds): policy {e['policy']:.3f}, best response {e['best_response']:.3f}, gap {e['gap']:.3f}")
        results["exploitability"] = e
    if selfplay:
        results["selfplay"] = evaluate_selfplay_view(selfplay, selfplay_days or n_days, baselines, seed, parallelism)
    return results


def evaluate_selfplay_view(
    n_configs: int, n_days: int | None = 50, baselines: dict[str, Path] | None = None, seed: int = 0, parallelism: str = "parallel"
):
    """Self-play evaluation: every factory of `n_configs` shared 2027 worlds runs its own copy of one candidate."""
    candidates: dict = {"MyAgent": load_model(MODEL_PATH)}
    candidates.update({name: load_model(path) for name, path in (baselines or {}).items()})
    candidates.update(BUILTINS)
    results = evaluate_selfplay(
        candidates, year=YEAR, n_configs=n_configs, n_steps=n_days, seed=seed, parallelism=parallelism, isolation="off"
    )
    summary = results.summary()
    print(f"Self-play evaluation: every factory runs a copy of the candidate ({n_configs} worlds, {n_days} days)")
    for _, r in summary.sort_values("mean_factory_score", ascending=False).iterrows():
        note = f"  ({r['n_rl_fallbacks']:.1f} factories per world used the FALLBACK agent)" if r.get("n_rl_fallbacks", 0) else ""
        failed = f"  ({int(r['n_failed'])} worlds FAILED)" if r["n_failed"] else ""
        print(
            f"  {r['competitor']:>12}: {r['mean_factory_score']:.3f} "
            f"[{r['mean_factory_score_low']:.3f}, {r['mean_factory_score_high']:.3f}]{note}{failed}"
        )
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--days", type=int, default=50)
    parser.add_argument("--baseline", type=Path, action="append", default=[], help="another saved policy to compare with")
    parser.add_argument("--winners", type=int, default=None, help="use the OneShot winners of this year as partners")
    parser.add_argument("--exploitability", type=int, default=0, help="timesteps for training a best response (0: skip)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selfplay", type=int, default=0, help="worlds of the self-play evaluation (0: skip)")
    parser.add_argument("--parallelism", default="parallel", help="self-play evaluation: parallel, parallel:<n> or serial")
    a = parser.parse_args(argv)
    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained policy at {MODEL_PATH}: run python -m myagent.train first")
    evaluate(a.worlds, a.days, {p.stem: p for p in a.baseline}, a.winners, a.exploitability, a.seed, a.selfplay, None, a.parallelism)


if __name__ == "__main__":
    main()
