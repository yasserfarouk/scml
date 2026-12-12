"""
Situation-aware observations vs contexts: training, evaluation and report (see benchmarks/SITUATION_EXPERIMENTS.md).

Arms (all trained with stable-baselines3 PPO on the same budget of environment steps per seed):

=====================  ==========================================================================================
arm                    what is trained / deployed
=====================  ==========================================================================================
context                one model per context (Supplier, Consumer; budget split equally), selected at deployment
                       by the context that accepts the world, Greedy fallback otherwise (the existing approach)
context6               as ``context`` with six contexts (Weak/Balanced/Strong x Supplier/Consumer)
baseline               ONE model, default price-free observation (no situation features), broad ANAC worlds
situation              ONE model, situation-aware observation, broad ANAC worlds
situation_ctxid        as ``situation`` plus the coarse context id computed from the world
situation_mixture      as ``situation`` but trained on a mixture of the six contexts plus broad ANAC worlds
marl                   ONE situation-aware model trained by parameter-sharing self-play (several controlled
                       factories per world, real worlds via OneShotMAEnv), deployed in one factory
situation2024 etc.     ``*2024`` arms: the same for 2024 (multi-price) worlds, trained in real worlds (OneShotEnv)
=====================  ==========================================================================================

2027 single-agent arms use the fast simulator (`FastOneShotEnv`). Every arm is evaluated in the same held-out
worlds (paired): a normal ANAC world of the year, the evaluated agent controlling one factory, next to the
built-in agents. Greedy and a random policy are evaluated in the same factory as references.

Commands::

    python benchmarks/situation_experiments.py train --arms situation baseline context --seeds 0 1 2 --timesteps 2000000
    python benchmarks/situation_experiments.py evaluate --n-worlds 60 --jobs 8
    python benchmarks/situation_experiments.py report
    python benchmarks/situation_experiments.py smoke          # a few minutes, everything tiny
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scml.oneshot.agents import (
    EqualDistOneShotAgent,
    GreedyOneShotAgent,
    Placeholder,
    RandomOneShotAgent,
)
from scml.oneshot.common import is_system_agent
from scml.oneshot.context import (
    ANACOneShotContext,
    BalancedConsumerContext,
    BalancedSupplierContext,
    ConsumerContext,
    StrongConsumerContext,
    StrongSupplierContext,
    SupplierContext,
    WeakConsumerContext,
    WeakSupplierContext,
)
from scml.oneshot.rl.action import FlexibleActionManager
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.observation import FlexibleObservationManager
from scml.oneshot.rl.price_free import make_action_manager, make_observation_manager
from scml.oneshot.rl.single_price import make_single_price_context
from scml.oneshot.rl.situation import (
    AnyOneShotWorldContext,
    MixtureEnv,
    accept_any_agent_type,
    make_situation_managers,
)

CONTEXTS2 = (SupplierContext, ConsumerContext)
CONTEXTS6 = (
    WeakSupplierContext,
    BalancedSupplierContext,
    StrongSupplierContext,
    WeakConsumerContext,
    BalancedConsumerContext,
    StrongConsumerContext,
)
ARMS = (
    "context",
    "context6",
    "baseline",
    "situation",
    "situation_ctxid",
    "situation_mixture",
    "marl",
    "context2024",
    "baseline2024",
    "situation2024",
)
EVAL_SEED_BASE = 1_000_003  # held out: training never uses these seeds


def year_of(arm: str) -> int:
    return 2024 if arm.endswith("2024") else 2027


# ----------------------------------------------------------------------------------------------- contexts / managers


def train_context(year: int, context_type=ANACOneShotContext, **kwargs):
    """The training context: single price in 2027."""
    if year >= 2027:
        return make_single_price_context(context_type, **kwargs)
    return context_type(year=year, **kwargs)


def context_managers(year: int, context_type, deployment: bool, **kw):
    """Managers of one contextual model (spaces from the context itself, as the contexts approach does)."""
    ctx = train_context(year, context_type, **kw)
    if deployment:
        ctx = accept_any_agent_type(ctx)  # still rejects worlds outside the context's ranges: that is the selection
    if year >= 2027:
        return make_observation_manager(ctx), make_action_manager(ctx)
    return FlexibleObservationManager(ctx), FlexibleActionManager(ctx)


def broad_managers(year: int, deployment: bool, **kw):
    """Default (no situation) managers built on the broad context."""
    ctx = train_context(year, ANACOneShotContext, **kw)
    if deployment:
        ctx = make_single_price_context(AnyOneShotWorldContext, year=year) if year >= 2027 else AnyOneShotWorldContext(year=year)
    if year >= 2027:
        return make_observation_manager(ctx), make_action_manager(ctx)
    return FlexibleObservationManager(ctx), FlexibleActionManager(ctx)


def arm_managers(arm: str, deployment: bool, context_type=None, **kw):
    """(observation manager, action manager) of an arm (of the given sub-context for contextual arms).

    ``kw`` (e.g. ``n_steps``) go to the training context of the managers (only when not ``deployment``)."""
    year = year_of(arm)
    if deployment:
        kw = {}
    if arm.startswith("context"):
        return context_managers(year, context_type, deployment, **kw)
    if arm.startswith("baseline"):
        return broad_managers(year, deployment, **kw)
    ctx = None if deployment else train_context(year, ANACOneShotContext, **kw)
    return make_situation_managers(year, include_context_id=arm == "situation_ctxid", deployment=deployment, context=ctx)


def arm_models(arm: str) -> list[tuple[str, Any]]:
    """(model name, training context type) of every model of an arm."""
    if arm == "context6":
        return [(c.__name__, c) for c in CONTEXTS6]
    if arm.startswith("context"):
        return [(c.__name__, c) for c in CONTEXTS2]
    return [("model", None)]


# ----------------------------------------------------------------------------------------------- environments


def _make_env(arm: str, context_type=None, n_steps=None):
    """Creates one single-agent training environment (module level: picklable for subprocesses)."""
    from scml.oneshot.rl.fastsim import FastOneShotEnv

    year = year_of(arm)
    kw = {"n_steps": n_steps} if n_steps else {}
    if arm == "situation_mixture":
        envs = []
        for c in (*CONTEXTS6, ANACOneShotContext):
            o, a = arm_managers(arm, deployment=False, **kw)
            envs.append(FastOneShotEnv(action_manager=a, observation_manager=o, context=train_context(year, c, **kw)))
        return MixtureEnv(envs)
    o, a = arm_managers(arm, deployment=False, context_type=context_type, **kw)
    ctx = train_context(year, context_type or ANACOneShotContext, **kw)
    if year >= 2027:
        return FastOneShotEnv(action_manager=a, observation_manager=o, context=ctx)
    return OneShotEnv(action_manager=a, observation_manager=o, context=ctx, extra_checks=False)


class MAVecEnv:
    """
    Parameter-sharing self-play as a stable-baselines3 VecEnv: every controlled factory of every world is one slot.

    Remarks:
        - Inactive agents (no running negotiation) repeat their last observation; their transitions are kept
          (their action is ignored by the world), a small amount of noise in the PPO batch.
        - When a world ends, all its slots report ``done`` and the world is reset.
    """

    def __init__(self, n_worlds: int, n_agents: int, n_steps=None, seed: int = 0):
        from gymnasium import spaces
        from stable_baselines3.common.vec_env import VecEnv

        from scml.oneshot.rl.multi_env import OneShotMAEnv

        kw = {"n_steps": n_steps} if n_steps else {}
        self.envs = []
        for _ in range(n_worlds):
            ctx = make_single_price_context(ANACOneShotContext, placeholder_types=(Placeholder,) * n_agents, **kw)
            o, a = make_situation_managers(2027, deployment=False)
            self.envs.append(OneShotMAEnv(action_managers=a, observation_managers=o, context=ctx, check_context=False))
        self.n_agents = n_agents
        o, a = make_situation_managers(2027)
        self._seed = seed
        self._actions = None
        self._returns = np.zeros(n_worlds * n_agents)
        self._lengths = np.zeros(n_worlds * n_agents, dtype=int)
        # build an actual VecEnv instance by composition (VecEnv is abstract)
        outer = self

        class _V(VecEnv):
            def reset(self):
                return outer.reset()

            def step_async(self, actions):
                outer._actions = actions

            def step_wait(self):
                return outer.step_wait()

            def close(self):
                pass

            def get_attr(self, attr_name, indices=None):
                return [None] * self.num_envs

            def set_attr(self, attr_name, value, indices=None):
                pass

            def env_method(self, method_name, *args, indices=None, **kwargs):
                return [None] * self.num_envs

            def env_is_wrapped(self, wrapper_class, indices=None):
                return [False] * self.num_envs

        self.vec = _V(n_worlds * n_agents, o.make_space(), a.make_space())
        assert isinstance(self.vec.observation_space, spaces.Box)

    def _keys(self, env):
        return env.possible_agents

    def reset(self):
        obs = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=self._seed + 7919 * i)
            self._seed += 1
            obs += [o[k] for k in self._keys(env)]
        return np.asarray(obs, dtype=np.float32)

    def step_wait(self):
        obs, rewards, dones, infos = [], [], [], []
        acts = np.asarray(self._actions)
        for i, env in enumerate(self.envs):
            keys = self._keys(env)
            a = {k: acts[i * self.n_agents + j] for j, k in enumerate(keys) if k in env.agents}
            o, r, term, _, info = env.step(a)
            done = any(term.values())
            for j, k in enumerate(keys):
                s = i * self.n_agents + j
                self._returns[s] += r[k]
                self._lengths[s] += 1
                inf = dict(info.get(k, {}))
                if done:
                    inf["terminal_observation"] = o[k]
                    inf["episode"] = {"r": float(self._returns[s]), "l": int(self._lengths[s]), "t": 0.0}
                    self._returns[s], self._lengths[s] = 0.0, 0
                infos.append(inf)
                rewards.append(r[k])
                dones.append(done)
            if done:
                o, _ = env.reset(seed=self._seed)
                self._seed += 1
            obs += [o[k] for k in keys]
        return np.asarray(obs, dtype=np.float32), np.asarray(rewards, dtype=np.float32), np.asarray(dones), infos


# ----------------------------------------------------------------------------------------------- training


def _ppo(env, seed: int, out: Path, n_envs: int):
    from stable_baselines3 import PPO

    n_steps = max(64, 2048 // max(1, n_envs))
    return PPO(
        "MlpPolicy",
        env,
        n_steps=n_steps,
        batch_size=256,
        learning_rate=3e-4,
        ent_coef=0.01,
        gamma=0.995,
        seed=seed,
        verbose=0,
        device="cpu",
        tensorboard_log=None,
    )


class _Curve:
    """Records (timesteps, episode return) of every finished episode and saves checkpoints."""

    def __init__(self, path: Path, checkpoints: list[int], model_path: Path):
        from stable_baselines3.common.callbacks import BaseCallback

        outer = self
        self.rows: list[tuple[int, float, int]] = []

        class _CB(BaseCallback):
            def _on_step(self):
                for info in self.locals.get("infos", []):
                    ep = info.get("episode")
                    if ep is not None:
                        outer.rows.append((int(self.num_timesteps), float(ep["r"]), int(info.get("mixture_index", -1))))
                while outer.pending and self.num_timesteps >= outer.pending[0]:
                    t = outer.pending.pop(0)
                    self.model.save(model_path.parent / f"{model_path.stem}_ckpt{t}")
                return True

        self.pending = sorted(checkpoints)
        self.callback = _CB()
        self.path = path

    def save(self):
        with open(self.path, "w") as f:
            f.write("timesteps,episode_return,mixture_index\n")
            for r in self.rows:
                f.write(",".join(map(str, r)) + "\n")


def train_arm(arm: str, seed: int, timesteps: int, out: Path, n_envs: int, n_steps=None, marl_agents: int = 3):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    run = out / arm / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    models = arm_models(arm)
    budget = timesteps // len(models)  # equal TOTAL budget per arm
    meta = {"arm": arm, "seed": seed, "timesteps": timesteps, "per_model": budget, "models": [], "n_envs": n_envs}
    for name, ctype in models:
        t0 = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        if arm == "marl":
            venv = MAVecEnv(max(1, n_envs // marl_agents) or 1, marl_agents, n_steps=n_steps, seed=seed * 100_000).vec
            n = venv.num_envs
        else:
            fns = [functools.partial(_monitored, arm, ctype, n_steps) for _ in range(n_envs)]
            venv = SubprocVecEnv(fns, start_method="spawn") if n_envs > 1 else DummyVecEnv(fns)
            venv.seed(seed * 100_000)
            n = n_envs
        model = _ppo(venv, seed, run, n)
        ckpts = [int(budget * f) for f in (0.25, 0.5, 0.75)]
        curve = _Curve(run / f"{name}_curve.csv", ckpts, run / name)
        model.learn(total_timesteps=budget, callback=curve.callback)
        model.save(run / name)
        curve.save()
        venv.close()
        meta["models"].append({"name": name, "context": ctype.__name__ if ctype else None, "seconds": time.perf_counter() - t0})
        print(f"trained {arm} seed {seed} {name}: {budget} steps in {time.perf_counter() - t0:.0f}s", flush=True)
    (run / "meta.json").write_text(json.dumps(meta, indent=2))


def _monitored(arm, ctype, n_steps):
    from stable_baselines3.common.monitor import Monitor

    return Monitor(_make_env(arm, ctype, n_steps), info_keywords=("mixture_index",) if arm == "situation_mixture" else ())


# ----------------------------------------------------------------------------------------------- evaluation


def _policy(model, deterministic=True):
    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


def agent_spec(arm: str, run: Path, ckpt: str | None = None):
    """(agent type, params) deploying an arm's trained models in a normal world."""
    from stable_baselines3 import PPO

    models, oms, ams = [], [], []
    for name, ctype in arm_models(arm):
        path = run / (f"{name}_ckpt{ckpt}" if ckpt else name)
        model = PPO.load(path, device="cpu")
        models.append(_policy(model))
        o, a = arm_managers(arm, deployment=True, context_type=ctype)
        if o.make_space() != model.observation_space or a.make_space() != model.action_space:
            raise RuntimeError(
                f"{arm}/{name}: deployment spaces differ from the trained model's: {o.make_space()} vs {model.observation_space}"
            )
        oms.append(o)
        ams.append(a)
    return OneShotRLAgent, {"models": models, "observation_managers": oms, "action_managers": ams, "fallback_type": GreedyOneShotAgent}


def random_spec(year: int):
    o, a = make_situation_managers(year)
    sp = a.make_space()
    return OneShotRLAgent, {"models": [lambda obs: sp.sample()], "observation_managers": [o], "action_managers": [a], "fallback_type": None}


def eval_config(year: int, i: int, n_steps=None):
    """The i-th held-out evaluation world (config with one placeholder factory)."""
    random.seed(EVAL_SEED_BASE + i)
    np.random.seed(EVAL_SEED_BASE + i)
    kw = {"n_steps": n_steps} if n_steps else {}
    ctx = train_context(year, ANACOneShotContext, **kw)
    return ctx, ctx.make_config()


def run_in_world(year: int, i: int, label: str, atype, params, n_steps=None) -> dict[str, Any]:
    ctx, config = eval_config(year, i, n_steps)
    # the controlled factory: the placeholder (possibly wrapped in an adapter, see `controller_type`)
    (slot,) = [
        k
        for k, (t, p) in enumerate(zip(config["agent_types"], config["agent_params"], strict=True))
        if issubclass((p or {}).get("controller_type", t), ctx.placeholder_types)
    ]
    config = ctx.world_type.replace_agents(copy.deepcopy(config), ctx.placeholder_types, (atype,), (params,))
    random.seed(EVAL_SEED_BASE + 31 * i + 1)
    np.random.seed(EVAL_SEED_BASE + 31 * i + 1)
    world = ctx.world_type(**(ctx.world_params | config), one_offer_per_step=False)
    aid = [a for a in world.agents if not is_system_agent(a)][slot]
    assert aid.startswith(f"{slot:02}"), (aid, slot)
    agent = world.agents[aid]._obj  # type: ignore[attr-defined]
    world.run()
    awi = agent.awi
    n_sup = len([p for p in awi.my_suppliers if not is_system_agent(p)])
    n_con = len([p for p in awi.my_consumers if not is_system_agent(p)])
    fell_back = isinstance(agent, OneShotRLAgent) and agent.has_no_valid_model()
    return {
        "label": label,
        "world": i,
        "score": float(world.scores()[agent.id]),
        "level": int(awi.level),
        "n_partners": n_sup + n_con,
        "n_competitors": int(awi.n_competitors),
        "n_steps": int(world.n_steps),
        "fallback": bool(fell_back),
    }


def _eval_job(year, i, label, arm, run, ckpt, n_steps):
    if arm == "greedy":
        atype, params = GreedyOneShotAgent, {}
    elif arm == "equaldist":
        atype, params = EqualDistOneShotAgent, {}
    elif arm == "random":
        atype, params = random_spec(year)
    elif arm == "randomagent":
        atype, params = RandomOneShotAgent, {}
    else:
        atype, params = agent_spec(arm, Path(run), ckpt)
    return run_in_world(year, i, label, atype, params, n_steps)


def evaluate(out: Path, n_worlds: int, jobs: int, n_steps=None, checkpoints: bool = False):
    from joblib import Parallel, delayed

    tasks = []
    for year in (2027, 2024):
        runs = []
        for arm in ARMS:
            if year_of(arm) != year:
                continue
            for run in sorted((out / arm).glob("seed*")):
                if (run / "meta.json").exists():
                    runs.append((arm, run))
        if not runs:
            continue
        refs = ["greedy", "equaldist", "random"]
        for i in range(n_worlds):
            for r in refs:
                tasks.append((year, i, f"{year}/{r}", r, None, None, n_steps))
            for arm, run in runs:
                tasks.append((year, i, f"{year}/{arm}/{run.name}", arm, str(run), None, n_steps))
                if checkpoints:
                    meta = json.loads((run / "meta.json").read_text())
                    for f in (0.25, 0.5, 0.75):
                        t = int(meta["per_model"] * f)
                        tasks.append((year, i, f"{year}/{arm}/{run.name}@{f}", arm, str(run), str(t), n_steps))
    print(f"{len(tasks)} evaluation worlds", flush=True)
    rows = Parallel(n_jobs=jobs, verbose=5)(delayed(_eval_job)(*t) for t in tasks)
    path = out / "evaluation.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path}")


# ----------------------------------------------------------------------------------------------- report


def _mean_sd(xs):
    xs = list(xs)
    if not xs:
        return float("nan"), float("nan")
    m = float(np.mean(xs))
    return m, (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)


def report(out: Path) -> str:
    rows = [json.loads(line) for line in (out / "evaluation.jsonl").read_text().splitlines()]
    lines = []
    for year in (2027, 2024):
        yr = [r for r in rows if r["label"].startswith(f"{year}/") and "@" not in r["label"]]
        if not yr:
            continue
        greedy = {r["world"]: r["score"] for r in yr if r["label"] == f"{year}/greedy"}
        # group runs by arm: per-seed mean over worlds, then mean/sd over seeds
        by_arm: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in yr:
            parts = r["label"].split("/")
            arm = parts[1]
            seed = parts[2] if len(parts) > 2 else "-"
            by_arm[arm][seed].append(r)
        lines.append(f"\n### {year} worlds ({len(greedy)} held-out worlds)\n")
        lines.append(
            "| arm | seeds | score mean ± sd(seeds) | vs Greedy (paired, ±95% CI) | level 0 | level 1 | few partners (≤5) | many (>5) | fallback |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for arm, seeds in sorted(by_arm.items(), key=lambda kv: -np.mean([r["score"] for s in kv[1].values() for r in s])):
            per_seed = [np.mean([r["score"] for r in s]) for s in seeds.values()]
            m, sd = _mean_sd(per_seed)
            allr = [r for s in seeds.values() for r in s]
            diffs = [r["score"] - greedy[r["world"]] for r in allr if r["world"] in greedy]
            dm = float(np.mean(diffs)) if diffs else float("nan")
            ci = 1.96 * float(np.std(diffs, ddof=1)) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")

            def sub(pred, allr=allr):
                xs = [r["score"] for r in allr if pred(r)]
                return f"{np.mean(xs):.3f} (n={len(xs)})" if xs else "-"

            fb = np.mean([r["fallback"] for r in allr])
            lines.append(
                f"| {arm} | {len(seeds)} | {m:.3f} ± {sd:.3f} | {dm:+.3f} ± {ci:.3f} | {sub(lambda r: r['level'] == 0)} | "
                f"{sub(lambda r: r['level'] == 1)} | {sub(lambda r: r['n_partners'] <= 5)} | {sub(lambda r: r['n_partners'] > 5)} | {fb:.0%} |"
            )
        ck = [r for r in rows if r["label"].startswith(f"{year}/") and "@" in r["label"]]
        if ck:
            lines.append("\nLearning curve (held-out score at fractions of the budget; final = 1.0):\n")
            lines.append("| arm | 0.25 | 0.5 | 0.75 | 1.0 |")
            lines.append("|---|---|---|---|---|")
            for arm in sorted(by_arm):
                if arm in ("greedy", "equaldist", "random"):
                    continue
                vals = []
                for f in ("0.25", "0.5", "0.75"):
                    xs = [r["score"] for r in ck if r["label"].split("/")[1] == arm and r["label"].endswith(f"@{f}")]
                    vals.append(f"{np.mean(xs):.3f}" if xs else "-")
                final = np.mean([r["score"] for s in by_arm[arm].values() for r in s])
                lines.append(f"| {arm} | {' | '.join(vals)} | {final:.3f} |")
    # training curves (episode returns while training)
    lines.append("\nTraining curves (mean episode return in each quarter of training, over seeds and models):\n")
    lines.append("| arm | Q1 | Q2 | Q3 | Q4 |")
    lines.append("|---|---|---|---|---|")
    for arm in ARMS:
        qs = [[] for _ in range(4)]
        for run in sorted((out / arm).glob("seed*")):
            meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else None
            if not meta:
                continue
            for c in run.glob("*_curve.csv"):
                data = np.genfromtxt(c, delimiter=",", skip_header=1, ndmin=2)
                if data.size == 0:
                    continue
                for t, ret in data[:, :2]:
                    qs[min(3, int(4 * t / max(1, meta["per_model"])))].append(ret)
        if any(qs):
            lines.append(f"| {arm} | " + " | ".join(f"{np.mean(q):.3f}" if q else "-" for q in qs) + " |")
    text = "\n".join(lines)
    (out / "REPORT.md").write_text(text + "\n")
    return text


# ----------------------------------------------------------------------------------------------- CLI


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="situation_runs", help="output folder")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arms", nargs="+", default=["context", "baseline", "situation", "situation_ctxid", "situation_mixture", "marl"])
    t.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    t.add_argument("--timesteps", type=int, default=2_000_000)
    t.add_argument("--n-envs", type=int, default=8)
    t.add_argument("--n-steps", type=int, default=None, help="days per training world (default: ANAC range)")
    t.add_argument("--marl-agents", type=int, default=3)
    e = sub.add_parser("evaluate")
    e.add_argument("--n-worlds", type=int, default=60)
    e.add_argument("--jobs", type=int, default=8)
    e.add_argument("--n-steps", type=int, default=None, help="days per evaluation world (default: ANAC range)")
    e.add_argument("--checkpoints", action="store_true", help="also evaluate the 25/50/75%% checkpoints (learning curves)")
    sub.add_parser("report")
    s = sub.add_parser("smoke")
    s.add_argument("--timesteps", type=int, default=6000)
    s.add_argument("--n-envs", type=int, default=2)
    s.add_argument("--n-worlds", type=int, default=3)
    s.add_argument("--eval-only", action="store_true", help="skip training (reuse the runs in --out)")
    args = p.parse_args(argv)
    out = Path(args.out)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.cmd == "train":
        for arm in args.arms:
            if arm not in ARMS:
                sys.exit(f"unknown arm {arm}; choose from {ARMS}")
            for seed in args.seeds:
                train_arm(arm, seed, args.timesteps, out, args.n_envs, args.n_steps, args.marl_agents)
    elif args.cmd == "evaluate":
        evaluate(out, args.n_worlds, args.jobs, args.n_steps, args.checkpoints)
    elif args.cmd == "report":
        print(report(out))
    elif args.cmd == "smoke":
        arms = ARMS
        for arm in () if args.eval_only else arms:
            train_arm(arm, 0, args.timesteps, out, args.n_envs, n_steps=10, marl_agents=2)
        evaluate(out, n_worlds=args.n_worlds, jobs=args.n_envs, n_steps=20, checkpoints=True)
        print(report(out))


if __name__ == "__main__":
    main()
