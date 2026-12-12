"""Benchmark of the fast single-price simulator (`FastOneShotEnv`) against `OneShotEnv` on the same 2027 context.

Both environments use the same context (``make_single_price_context(ANACOneShotContext, n_steps=...)``), the same
price-free managers and a random policy. Runs alternate between the two environments (interleaved, so both see the
same machine load) and the script reports the median and the range [min, max] of:

- steps/s: environment steps per second. A `FastOneShotEnv` step is one decision of the agent (one per negotiation
  round in which it has running negotiations); a `OneShotEnv` step is one negotiation step of the world.
- days/s: simulated days per second (the unit that is comparable between the two environments).

With ``--agents N`` (N > 1) the multi-agent environments are compared instead: `FastOneShotMAEnv` against
`OneShotMAEnv`, both controlling N agents of the same context (random actions for every agent).

Usage:
    OMP_NUM_THREADS=1 uv run python benchmarks/bench_fastsim.py --reps 5 --seconds 10
    OMP_NUM_THREADS=1 uv run python benchmarks/bench_fastsim.py --reps 5 --seconds 10 --agents 3
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import warnings

import numpy as np

from scml.oneshot.agents import Placeholder
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.price_free import make_action_manager, make_observation_manager
from scml.oneshot.rl.single_price import make_single_price_context


def make_env(kind: str, n_steps: int, n_agents: int = 1):
    if n_agents > 1:
        context = make_single_price_context(ANACOneShotContext, n_steps=n_steps, placeholder_types=(Placeholder,) * n_agents)
        am, om = make_action_manager(context), make_observation_manager(context)
        if kind == "fast":
            return FastOneShotMAEnv(action_managers=am, observation_managers=om, context=context)
        return OneShotMAEnv(action_managers=am, observation_managers=om, context=context)
    context = make_single_price_context(ANACOneShotContext, n_steps=n_steps)
    am, om = make_action_manager(context), make_observation_manager(context)
    if kind == "fast":
        return FastOneShotEnv(action_manager=am, observation_manager=om, context=context)
    return OneShotEnv(action_manager=am, observation_manager=om, context=context, extra_checks=False)


def current_day(env) -> int:
    if isinstance(env, (FastOneShotEnv, FastOneShotMAEnv)):
        return env.sim.day
    return env._world.current_step


def _step(env):
    if isinstance(env, (FastOneShotMAEnv, OneShotMAEnv)):
        actions = {k: env.action_space(k).sample() for k in env.possible_agents}
        _, _, terms, truncs, _ = env.step(actions)
        return all(terms.values()), any(truncs.values())
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    return terminated, truncated


def run(kind: str, seconds: float, n_steps: int, seed: int, n_agents: int = 1) -> dict[str, float]:
    random.seed(seed)
    np.random.seed(seed)
    env = make_env(kind, n_steps, n_agents)
    if n_agents == 1:
        env.action_space.seed(seed)
    env.reset(seed=seed)
    steps = days = 0
    day = current_day(env)
    start = time.perf_counter()
    while True:
        terminated, truncated = _step(env)
        steps += 1
        if terminated or truncated:
            days += n_steps - day
            env.reset()
            day = current_day(env)
        else:
            d = current_day(env)
            days += d - day
            day = d
        if time.perf_counter() - start >= seconds:
            break
    elapsed = time.perf_counter() - start
    return {"steps/s": steps / elapsed, "days/s": days / elapsed, "s/day": elapsed / max(days, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=10.0, help="duration of each run")
    parser.add_argument("--n-steps", type=int, default=50, help="days per world")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--agents", type=int, default=1, help="controlled agents (> 1: multi-agent environments)")
    parser.add_argument("--json", type=str, default="")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    results: dict[str, list[dict[str, float]]] = {"oneshot": [], "fast": []}
    for rep in range(args.reps):
        order = ("oneshot", "fast") if rep % 2 == 0 else ("fast", "oneshot")
        for kind in order:
            results[kind].append(run(kind, args.seconds, args.n_steps, args.seed + rep, args.agents))
    summary = {}
    for kind, runs in results.items():
        summary[kind] = {}
        for metric in runs[0]:
            values = [r[metric] for r in runs]
            summary[kind][metric] = (statistics.median(values), min(values), max(values))
    for kind, metrics in summary.items():
        print(kind)
        for metric, (med, mn, mx) in metrics.items():
            print(f"  {metric:12} {med:12.4g}  [{mn:.4g}, {mx:.4g}]")
    speedup = [f["days/s"] / o["days/s"] for f, o in zip(results["fast"], results["oneshot"], strict=True)]
    print(f"days/s speed-up (paired by rep): median {statistics.median(speedup):.1f}x [{min(speedup):.1f}, {max(speedup):.1f}]")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"runs": results, "summary": summary, "speedup_days": speedup}, f, indent=2)


if __name__ == "__main__":
    main()
