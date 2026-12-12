"""Interleaved A/B benchmark of the RL environments: baseline vs current code.

Alternates runs of `bench_rl.py` with the baseline sources (a directory containing the `scml`
package, e.g. exported with ``git archive <rev> src | tar -x -C /tmp/base``) and with the current
code, several times, and reports the median and the range of every measurement. Interleaving keeps
the comparison fair on a machine whose load changes over time.

Usage:
    git archive master src | tar -x -C /tmp/base
    uv run python benchmarks/ab_rl.py --base /tmp/base/src --reps 5 --envs oneshot std
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent


def run_once(src: str | None, envs: list[str], episodes: int, max_steps: int, seed: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = f.name
    env = dict(os.environ)
    if src:
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(HERE / "bench_rl.py"), "--envs", *envs, "--episodes", str(episodes), "--max-steps", str(max_steps)]
    cmd += ["--seed", str(seed), "--sb3-steps", "0", "--json", out]
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(out) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="directory containing the baseline scml package")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--envs", nargs="*", default=["oneshot", "std"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json", help="save all raw results here")
    args = parser.parse_args()

    variants = {"base": args.base, "new": None}
    results: dict[str, list[dict]] = {k: [] for k in variants}
    for rep in range(args.reps):
        order = list(variants) if rep % 2 == 0 else list(reversed(variants))
        for name in order:
            r = run_once(variants[name], args.envs, args.episodes, args.max_steps, args.seed)
            results[name].append(r)
            print(f"rep {rep} {name}: " + ", ".join(f"{e}={r[e]['steps_per_s']:.1f} steps/s" for e in args.envs), flush=True)

    print()
    print(f"{'env':18s} {'metric':10s} {'base median [min, max]':>28s} {'new median [min, max]':>28s} {'speedup':>8s}")
    for e in args.envs:
        for metric in ("steps_per_s", "reset_ms", "episode_s"):
            vals = {k: [r[e][metric] for r in v] for k, v in results.items()}
            med = {k: statistics.median(v) for k, v in vals.items()}
            speedup = med["new"] / med["base"] if metric == "steps_per_s" else med["base"] / med["new"]
            cells = [f"{med[k]:9.2f} [{min(vals[k]):8.2f},{max(vals[k]):8.2f}]" for k in ("base", "new")]
            print(f"{e:18s} {metric:10s} {cells[0]:>28s} {cells[1]:>28s} {speedup:7.2f}x")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
