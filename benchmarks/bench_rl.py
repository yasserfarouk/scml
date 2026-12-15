"""Benchmark the SCML RL environments.

Runs each environment with random actions for a fixed number of episodes and
reports environment steps per second, reset time and episode time. If
stable-baselines3 is installed, also times a short training run.

It can also record a trace (every observation, reward and termination flag,
plus the scores and signed contracts at the end of each episode, for fixed
seeds and action sequences) and compare it with a previously recorded one, to
check that an optimisation does not change what the agent observes, the
rewards it gets or what happens in the world.

Remarks:
    - Each environment is traced in its own process with ``PYTHONHASHSEED=0``:
      worlds are only reproducible across processes with a fixed hash seed.
    - The world's relative time (and the negotiations' relative time) is
      ``max(step-based time, elapsed wall-clock time / time_limit)`` in negmas,
      so in *continuous* observations these two slots depend on how fast the
      code runs. The check reports differences limited to these slots
      separately ("OK except wall-clock slots"); everything else must be identical.

Usage:
    uv run python benchmarks/bench_rl.py                      # benchmark
    uv run python benchmarks/bench_rl.py --profile oneshot    # cProfile one env
    uv run python benchmarks/bench_rl.py --trace-out t.json   # record a trace
    uv run python benchmarks/bench_rl.py --trace-check t.json # compare with a trace

    To compare with another version, record with one and check with the other, e.g.:
    git archive <rev> src | tar -x -C /tmp/base
    PYTHONPATH=/tmp/base/src uv run python benchmarks/bench_rl.py --trace-out base.json --episodes 2
    uv run python benchmarks/bench_rl.py --trace-check base.json --episodes 2
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
import pstats
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scml.oneshot.context import ANACOneShotContext, FixedPartnerNumbersOneShotContext, SupplierContext
from scml.oneshot.rl.action import FlexibleActionDecoder
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.observation import FlexibleObservationEncoder
from scml.std.agents.nothing import StdPlaceholder
from scml.std.context import FixedPartnerNumbersStdContext
from scml.std.rl.env import StdEnv


@dataclass
class EnvSpec:
    name: str
    make: Callable[[], OneShotEnv]


def _oneshot(context_type, continuous=False, extra_checks=True):
    def make():
        context = context_type()
        return OneShotEnv(
            action_decoder=FlexibleActionDecoder(context=context, continuous=continuous),
            observation_encoder=FlexibleObservationEncoder(context=context, continuous=continuous),
            context=context,
            extra_checks=extra_checks,
        )

    return make


def _std(context_type=FixedPartnerNumbersStdContext, continuous=False):
    def make():
        context = context_type()
        kwargs = {
            "action_decoder": FlexibleActionDecoder(context=context, continuous=continuous),
            "observation_encoder": FlexibleObservationEncoder(context=context, continuous=continuous),
            "context": context,
            # extra_checks would fail: the context checks for the OneShot Placeholder type
            "extra_checks": False,
        }
        try:
            return StdEnv(**kwargs)
        except AttributeError:
            # StdEnv in scml <= 0.8.4 passes its arguments to OneShotEnv in the wrong order
            return OneShotEnv(**kwargs, agent_type=StdPlaceholder)

    return make


ENVS = {
    "oneshot": EnvSpec("OneShotEnv/FixedPartnerNumbersOneShot", _oneshot(FixedPartnerNumbersOneShotContext)),
    "oneshot-cont": EnvSpec("OneShotEnv/FixedPartnerNumbersOneShot (continuous)", _oneshot(FixedPartnerNumbersOneShotContext, True)),
    "oneshot-anac": EnvSpec("OneShotEnv/ANACOneShot", _oneshot(ANACOneShotContext)),
    "oneshot-supplier": EnvSpec("OneShotEnv/Supplier", _oneshot(SupplierContext)),
    "std": EnvSpec("StdEnv/FixedPartnerNumbersStd", _std()),
}


def run_episodes(env: OneShotEnv, n_episodes: int, seed: int, max_steps: int | None = None, record=None):
    """Runs episodes with random actions. Returns (n_steps, reset_times, episode_times)."""
    rng = np.random.default_rng(seed)
    n_steps, reset_times, episode_times = 0, [], []
    for ep in range(n_episodes):
        t0 = time.perf_counter()
        obs, _ = env.reset(seed=seed + ep)
        t1 = time.perf_counter()
        reset_times.append(t1 - t0)
        if record is not None:
            record.append({"kind": "reset", "obs": _obs(obs)})
        terminated = truncated = False
        k = 0
        while not (terminated or truncated):
            action = _sample(env.action_space, rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            n_steps += 1
            k += 1
            if record is not None:
                record.append({"kind": "step", "obs": _obs(obs), "reward": repr(float(reward)), "terminated": bool(terminated)})
            if max_steps is not None and k >= max_steps:
                break
        if record is not None:
            record.append({"kind": "end", "world": _world_fingerprint(env)})
        episode_times.append(time.perf_counter() - t0)
    return n_steps, reset_times, episode_times


def _sample(space, rng: np.random.Generator):
    # independent of the env's own space RNG so that actions are identical across versions
    if hasattr(space, "nvec"):
        return (rng.random(space.nvec.shape) * space.nvec).astype(np.int64)
    return rng.random(space.shape).astype(np.float32)


def _obs(obs) -> list:
    a = np.asarray(obs)
    return [a.dtype.str] + [float(x) for x in a.ravel()]  # float() is exact for float32/int32 values


def _world_fingerprint(env: OneShotEnv) -> str:
    """Hash of the scores and all signed contracts of the env's current world."""
    w = env._world
    keys = ("seller_name", "buyer_name", "quantity", "unit_price", "delivery_time", "product", "signed_at", "concluded_at")
    contracts = sorted(repr(tuple(str(c.get(k)) for k in keys)) for c in w.saved_contracts)
    scores = sorted((k, repr(v)) for k, v in w.scores().items())
    return hashlib.sha1(repr((scores, contracts, w.current_step)).encode()).hexdigest()


def bench(keys, n_episodes, seed, max_steps):
    print(f"{'env':55s} {'steps/s':>9s} {'reset ms':>9s} {'episode s':>10s} {'steps/ep':>9s}")
    results = {}
    for key in keys:
        spec = ENVS[key]
        env = spec.make()
        # warm-up (imports, caches)
        run_episodes(env, 1, seed + 1000, max_steps=5)
        t0 = time.perf_counter()
        n, resets, eps = run_episodes(env, n_episodes, seed, max_steps=max_steps)
        total = time.perf_counter() - t0
        stepping = total - sum(resets)
        res = {
            "steps_per_s": n / stepping,
            "reset_ms": 1000 * float(np.mean(resets)),
            "episode_s": float(np.mean(eps)),
            "steps_per_episode": n / n_episodes,
        }
        results[key] = res
        print(f"{spec.name:55s} {res['steps_per_s']:9.1f} {res['reset_ms']:9.1f} {res['episode_s']:10.3f} {res['steps_per_episode']:9.1f}")
        sys.stdout.flush()
    return results


def bench_sb3(timesteps: int, seed: int):
    try:
        from stable_baselines3 import A2C
    except ImportError:
        print("stable-baselines3 not installed: skipping training benchmark")
        return None
    env = ENVS["oneshot"].make()
    model = A2C("MlpPolicy", env, verbose=0, seed=seed)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    dt = time.perf_counter() - t0
    print(f"SB3 A2C training: {timesteps} timesteps in {dt:.2f}s ({timesteps / dt:.1f} steps/s)")
    return dt


def wall_clock_slots(env: OneShotEnv) -> set[int]:
    """Observation slots that depend on wall-clock time (relative times), see the module remarks."""
    m = env._obs_encoder
    if not isinstance(m, FlexibleObservationEncoder):
        return set()
    offset = 2 * m.n_partners * (1 + m.n_past_received_offers)
    # extra_obs order: needed sales, needed supplies, level, relative time, negotiation relative time, ...
    return {offset + 3, offset + 4}


def trace_one(key, n_episodes, seed, max_steps):
    env = ENVS[key].make()
    rec: list = []
    random.seed(seed)
    np.random.seed(seed)
    run_episodes(env, n_episodes, seed, max_steps=max_steps, record=rec)
    return {"records": rec, "wall_clock_slots": sorted(wall_clock_slots(env))}


def trace(keys, n_episodes, seed, max_steps):
    """Traces every env in a fresh process with PYTHONHASHSEED=0."""
    out = {}
    for key in keys:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        cmd = [sys.executable, __file__, "--envs", key, "--episodes", str(n_episodes), "--seed", str(seed)]
        cmd += ["--max-steps", str(max_steps or 0), "--trace-one", path]
        subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0"), check=True, stderr=subprocess.DEVNULL)
        with open(path) as f:
            out[key] = json.load(f)
        os.unlink(path)
    return out


def compare_traces(ref: dict, now: dict) -> bool:
    ok = True
    for k, v in now.items():
        if k not in ref:
            print(f"SKIP {k}: not in the reference trace")
            continue
        r, n = ref[k]["records"], v["records"]
        if len(r) != len(n):
            print(f"MISMATCH {k}: {len(r)} records in the reference, {len(n)} now")
            ok = False
            continue
        slots, other = set(), None
        for i, (a, b) in enumerate(zip(r, n, strict=True)):
            if {x: y for x, y in a.items() if x != "obs"} != {x: y for x, y in b.items() if x != "obs"}:
                other = i if other is None else other
            if a.get("obs") != b.get("obs"):
                oa, ob = a["obs"], b["obs"]
                if len(oa) != len(ob) or oa[0] != ob[0]:
                    other = i if other is None else other
                else:
                    slots |= {j - 1 for j in range(1, len(oa)) if oa[j] != ob[j]}
        allowed = set(v["wall_clock_slots"])
        n_end = sum(x["kind"] == "end" for x in n)
        if other is not None or not slots <= allowed:
            ok = False
            print(f"MISMATCH {k}: first non-observation difference at record {other}; differing observation slots {sorted(slots)}")
        elif slots:
            print(
                f"OK {k} except wall-clock slots {sorted(slots)}: {len(n)} records, rewards/termination/{n_end} end-of-episode worlds identical"
            )
        else:
            print(f"OK {k}: {len(n)} records ({n_end} end-of-episode worlds) identical")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--envs", nargs="*", default=list(ENVS), choices=list(ENVS))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-steps", type=int, default=300, help="cap on env steps per episode (0: run episodes to the end)")
    parser.add_argument("--sb3-steps", type=int, default=2000, help="0 to skip the SB3 training benchmark")
    parser.add_argument("--profile", choices=list(ENVS), help="cProfile this env instead of benchmarking")
    parser.add_argument("--profile-out", default=None, help="save the cProfile stats to this file")
    parser.add_argument("--trace-out", help="record a trace of observations/rewards to this json file")
    parser.add_argument("--trace-check", help="compare against a trace recorded with --trace-out")
    parser.add_argument("--json", help="write the benchmark results to this json file")
    parser.add_argument("--trace-one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    max_steps = args.max_steps or None

    if args.trace_one:
        assert len(args.envs) == 1
        with open(args.trace_one, "w") as f:
            json.dump(trace_one(args.envs[0], args.episodes, args.seed, max_steps), f)
        return

    if args.trace_out or args.trace_check:
        t = trace(args.envs, args.episodes, args.seed, max_steps)
        if args.trace_out:
            with open(args.trace_out, "w") as f:
                json.dump(t, f)
            print(f"Trace written to {args.trace_out}: " + ", ".join(f"{k}={len(v['records'])} records" for k, v in t.items()))
        if args.trace_check:
            with open(args.trace_check) as f:
                ref = json.load(f)
            sys.exit(0 if compare_traces(ref, t) else 1)
        return

    if args.profile:
        env = ENVS[args.profile].make()
        run_episodes(env, 1, args.seed + 1000, max_steps=5)
        prof = cProfile.Profile()
        prof.enable()
        run_episodes(env, args.episodes, args.seed, max_steps=max_steps)
        prof.disable()
        if args.profile_out:
            prof.dump_stats(args.profile_out)
        pstats.Stats(prof).sort_stats("cumulative").print_stats(45)
        return

    results = bench(args.envs, args.episodes, args.seed, max_steps)
    if args.sb3_steps:
        results["sb3_a2c_s"] = bench_sb3(args.sb3_steps, args.seed)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
