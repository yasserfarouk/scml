"""Interleaved A/B timing of SCML worlds: a baseline source tree against the working tree.

Each repetition runs every configuration once with the baseline and once with the current code,
alternating which goes first, in fresh processes, so machine load affects both sides alike.

Usage::

    git archive <base-commit> src | tar -x -C /tmp/base
    uv run python benchmarks/ab_compare.py --baseline-src /tmp/base/src --reps 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent

WORKER = """
import json, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {bench!r})
from bench_worlds import run_world, generate
generate({kind!r}, 5, 0)  # warm-up (imports, caches)
w, tg, tr = run_world({kind!r}, {steps}, {seed})
print("RESULT", json.dumps(dict(gen=tg, run=tr, n=len(w.saved_contracts))))
"""


def run_once(kind: str, steps: int, seed: int, src: str | None) -> dict:
    env = dict(os.environ, PYTHONHASHSEED="0")
    if src:
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    code = WORKER.format(bench=str(HERE), kind=kind, steps=steps, seed=seed)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    line = [_ for _ in out.splitlines() if _.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT ") :])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-src", required=True, help="path to the baseline `src` folder")
    p.add_argument("--kinds", nargs="+", default=["oneshot", "std"])
    p.add_argument("--steps", type=int, nargs="+", default=[50, 100])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None, help="optional json file for raw timings")
    args = p.parse_args()

    raw: dict[str, dict[str, list[dict]]] = {}
    for r in range(args.reps):
        for kind in args.kinds:
            for steps in args.steps:
                key = f"{kind}-{steps}"
                d = raw.setdefault(key, {"base": [], "new": []})
                order = [("base", args.baseline_src), ("new", None)]
                if r % 2:
                    order.reverse()
                for label, src in order:
                    d[label].append(run_once(kind, steps, args.seed, src))
                print(f"rep {r + 1}/{args.reps} {key}: base {d['base'][-1]['run']:.2f}s new {d['new'][-1]['run']:.2f}s", flush=True)

    print()
    print(f"{'config':12s} {'phase':5s} {'base median [min-max] (s)':>28s} {'new median [min-max] (s)':>28s} {'speedup':>8s}")
    for key, d in raw.items():
        assert {_["n"] for _ in d["base"]} == {_["n"] for _ in d["new"]}, f"{key}: contract counts differ"
        for phase in ("gen", "run"):
            b = np.array([_[phase] for _ in d["base"]])
            n = np.array([_[phase] for _ in d["new"]])
            print(
                f"{key:12s} {phase:5s} {np.median(b):10.3f} [{b.min():6.3f}-{b.max():6.3f}]"
                f" {np.median(n):10.3f} [{n.min():6.3f}-{n.max():6.3f}] {np.median(b) / np.median(n):7.2f}x"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(raw, indent=1))


if __name__ == "__main__":
    main()
