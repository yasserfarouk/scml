"""Benchmark SCML world generation, simulation and a small tournament.

Usage::

    uv run python benchmarks/bench_worlds.py                 # default: worlds + tournament
    uv run python benchmarks/bench_worlds.py --no-tournament --reps 3
    uv run python benchmarks/bench_worlds.py --profile oneshot --steps 50   # cProfile one world
    uv run python benchmarks/bench_worlds.py --fingerprint out.json         # seeded result fingerprint

All worlds are seeded (``random``, ``numpy``) so runs are comparable across code versions.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
import pstats
import random
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from scml.oneshot.context import DefaultAgentsOneShot  # noqa: E402
from scml.oneshot.world import SCML2024OneShotWorld  # noqa: E402
from scml.std.context import DefaultAgentsStd  # noqa: E402
from scml.std.world import SCML2024StdWorld  # noqa: E402

KINDS = {
    "oneshot": (SCML2024OneShotWorld, DefaultAgentsOneShot),
    "std": (SCML2024StdWorld, DefaultAgentsStd),
}


def add_scml_agents_kinds(years=(2024, 2025)) -> list[str]:
    """Adds `oneshot-agents` / `std-agents` kinds: finalists of the given years from `scml-agents` plus the defaults.

    Remarks:
        - Needs `scml_agents` importable (e.g. ``PYTHONPATH=path/to/scml-agents``).
    """
    from scml_agents import get_agents

    added = []
    for track, (wcls, defaults) in (("oneshot", KINDS["oneshot"]), ("std", KINDS["std"])):
        agents = [a for y in years for a in get_agents(y, track=track, finalists_only=True, as_class=True)]
        KINDS[f"{track}-agents"] = (wcls, tuple(agents) + tuple(defaults))
        added.append(f"{track}-agents")
    return added


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def generate(kind: str, n_steps: int, seed: int, full_logs: bool = False, **kwargs):
    """Generates a seeded world. With `full_logs` the world is not compact and logs to a temporary folder."""
    wcls, agents = KINDS[kind]
    seed_all(seed)
    t0 = time.perf_counter()
    config = wcls.generate(list(agents), n_steps=n_steps, random_agent_types=True, **kwargs)
    if full_logs:
        logs = {"fast": False, "no_logs": False, "compact": False, "log_folder": tempfile.mkdtemp(prefix="scmlbench")}
    else:
        logs = {"no_logs": True, "compact": True}
    world = wcls(**config, name=f"{kind}-{seed}", debug=False, **logs)
    return world, time.perf_counter() - t0


def run_world(kind: str, n_steps: int, seed: int, full_logs: bool = False):
    world, tgen = generate(kind, n_steps, seed, full_logs)
    t0 = time.perf_counter()
    world.run()
    return world, tgen, time.perf_counter() - t0


# fields that hold wall-clock times or random (uuid) identifiers and so differ between identical runs
VOLATILE = {"id", "negotiation_id", "mechanism_id", "step_time", "total_time", "time", "_neg_id"}
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _canon(v) -> str:
    """String form with uuids masked and floats rounded (summation order follows uuid order, so the last bits vary)."""
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    return UUID.sub("<uuid>", str(v))


def _strip(v):
    """Recursively drops volatile keys from (lists of) dicts."""
    if isinstance(v, dict):
        return {k: _strip(x) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, (list, tuple)):
        return [_strip(x) for x in v]
    return v


def _records(recs) -> list[str]:
    """Order-insensitive canonical form of a list of dict records."""
    return sorted(json.dumps({k: _canon(_strip(v)) for k, v in sorted(r.items()) if k not in VOLATILE}, sort_keys=True) for r in recs)


def fingerprint(world) -> dict:
    """A deterministic summary of a world run: contracts, negotiation records, scores and stats.

    Remarks:
        - uuid-based ids and wall-clock fields are dropped; records are compared as multisets.
        - Requires a fixed ``PYTHONHASHSEED`` (``main`` re-executes itself with ``PYTHONHASHSEED=0``)
          because negmas/SCML iterate over sets of string ids in a few places.
    """
    stats = {k: [_canon(x) for x in v] for k, v in sorted(world.stats.items()) if k not in VOLATILE}
    scores = {k: _canon(float(v)) for k, v in sorted(world.scores().items())}
    h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()  # noqa: E731
    return {
        "n_contracts": len(world.saved_contracts),
        "n_negotiations": len(world.saved_negotiations),
        "contracts": h(_records(world.saved_contracts)),
        "negotiations": h(_records(world.saved_negotiations)),
        "breaches": h(_records(world.saved_breaches)),
        "stats": h(stats),
        "scores": scores,
        "compact": bool(world.compact),
        "agent_types": sorted({a.type_name.split(":")[-1] for a in world.agents.values()}),
        "n_exceptions": sum(len(v) for d in (world.simulation_exceptions, world.mechanism_exceptions) for v in d.values())
        + sum(len(v) for v in world.agent_exceptions.values()),
    }


def bench_worlds(steps: list[int], reps: int, seed: int) -> None:
    print(f"{'kind':8s} {'steps':>5s} {'gen(s)':>8s} {'run(s)':>8s} {'ms/step':>8s} {'#contracts':>10s}")
    for kind in KINDS:
        for n in steps:
            gens, runs, ncs = [], [], []
            for r in range(reps):
                w, tg, tr = run_world(kind, n, seed + r)
                gens.append(tg)
                runs.append(tr)
                ncs.append(len(w.saved_contracts))
            g, rr = float(np.median(gens)), float(np.median(runs))
            print(f"{kind:8s} {n:5d} {g:8.3f} {rr:8.3f} {1000 * rr / n:8.2f} {int(np.mean(ncs)):10d}", flush=True)


def tournament_fingerprint(n_configs: int = 2, n_steps: int = 10) -> dict:
    """Final scores of small seeded serial tournaments of both tracks (rounded, see `_canon`)."""
    from scml.utils import anac2024_oneshot, anac2024_std

    out = {}
    for kind, fn, agents in (("oneshot", anac2024_oneshot, DefaultAgentsOneShot), ("std", anac2024_std, DefaultAgentsStd)):
        seed_all(0)
        with tempfile.TemporaryDirectory() as d:
            res = fn(
                competitors=list(agents)[:2],
                n_configs=n_configs,
                n_runs_per_world=1,
                n_steps=n_steps,
                parallelism="serial",
                tournament_path=d,
                compact=True,
                verbose=False,
                forced_logs_fraction=0.0,
            )
        out[f"tournament-{kind}"] = {
            str(r["agent_type"]): _canon(float(r["score"]))
            for _, r in res.total_scores.iterrows()  # type: ignore
        }
    return out


def bench_tournament(n_configs: int) -> None:
    from scml.utils import anac2024_oneshot, anac2024_std

    for kind, fn, agents in (
        ("oneshot", anac2024_oneshot, DefaultAgentsOneShot),
        ("std", anac2024_std, DefaultAgentsStd),
    ):
        seed_all(0)
        with tempfile.TemporaryDirectory() as d:
            t0 = time.perf_counter()
            fn(
                competitors=list(agents)[:2],
                n_configs=n_configs,
                n_runs_per_world=1,
                n_steps=20,
                parallelism="serial",
                tournament_path=d,
                compact=True,
                verbose=False,
                forced_logs_fraction=0.0,
            )
            print(f"tournament {kind:8s} configs={n_configs} steps=20: {time.perf_counter() - t0:8.2f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, nargs="+", default=[50, 100])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-tournament", action="store_true")
    p.add_argument("--tournament-configs", type=int, default=2)
    p.add_argument("--profile", choices=list(KINDS))
    p.add_argument("--sort", default="tottime")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--prof-out", default=None)
    p.add_argument("--fingerprint", default=None, help="write seeded-result fingerprints to this json file")
    p.add_argument("--scml-agents", action="store_true", help="fingerprint worlds of scml-agents finalists (2024, 2025) only")
    args = p.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])

    if args.fingerprint:
        out = {}
        kinds = add_scml_agents_kinds() if args.scml_agents else list(KINDS)
        for kind in kinds:
            for n in (20, 50):
                for s in range(3):
                    w, _, _ = run_world(kind, n, 100 + s)
                    out[f"{kind}-{n}-{s}"] = fingerprint(w)
            w, _, _ = run_world(kind, 20, 200, full_logs=True)
            out[f"{kind}-20-full"] = fingerprint(w)
        if not args.scml_agents:
            out |= tournament_fingerprint()
        Path(args.fingerprint).write_text(json.dumps(out, indent=1, sort_keys=True))
        print(f"wrote {len(out)} fingerprints to {args.fingerprint}")
        return

    if args.profile:
        world, _ = generate(args.profile, args.steps[0], args.seed)
        prof = cProfile.Profile()
        prof.enable()
        world.run()
        prof.disable()
        if args.prof_out:
            prof.dump_stats(args.prof_out)
        pstats.Stats(prof, stream=sys.stdout).sort_stats(args.sort).print_stats(args.top)
        return

    bench_worlds(args.steps, args.reps, args.seed)
    if not args.no_tournament:
        bench_tournament(args.tournament_configs)


if __name__ == "__main__":
    main()
