"""Seeded behaviour fingerprint for the RL layer (used by the marl-tests work).

Runs, with fixed seeds, (1) a plain SCML2024 OneShot world, (2) a single-agent
``OneShotEnv`` trajectory with random actions and (3) a world with several
``OneShotRLAgent`` instances that fall back to the greedy agent, and prints a
hash of the resulting contracts, scores and statistics. Run it before and after
a change: the hashes must not change.

Usage:
    uv run python benchmarks/marl_fingerprint.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _world_summary(world) -> dict:
    contracts = sorted(
        (str(c.get("seller_name")), str(c.get("buyer_name")), str(c.get("quantity")), str(c.get("unit_price")), str(c.get("signed_at")))
        for c in world.saved_contracts
    )
    scores = {k: round(float(v), 8) for k, v in world.scores().items()}
    stats = {k: [round(float(x), 6) for x in v] for k, v in world.stats.items() if v and isinstance(v[0], (int, float)) and "time" not in k}
    return {"contracts": contracts, "scores": scores, "stats": stats}


def plain_world(seed: int) -> str:
    from scml.oneshot import SCML2024OneShotWorld
    from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent

    _seed(seed)
    world = SCML2024OneShotWorld(**SCML2024OneShotWorld.generate([GreedyOneShotAgent, RandDistOneShotAgent], n_steps=10), name="w")
    world.run()
    return _digest(_world_summary(world))


def single_env(seed: int) -> str:
    from scml.oneshot.context import ANACOneShotContext
    from scml.oneshot.rl import FlexibleActionManager, FlexibleObservationManager, OneShotEnv

    _seed(seed)
    ctx = ANACOneShotContext(n_steps=10)
    env = OneShotEnv(FlexibleActionManager(ctx), FlexibleObservationManager(ctx), context=ctx)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    trace = [obs.tolist()]
    for _ in range(200):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        trace.append((obs.tolist(), round(float(r), 8), bool(term), bool(trunc)))
        if term or trunc:
            break
    return _digest({"trace": trace, "world": _world_summary(env._world)})


def rl_agents_world(seed: int) -> str:
    from scml.oneshot.context import ANACOneShotContext
    from scml.oneshot.rl import OneShotRLAgent

    _seed(seed)
    ctx = ANACOneShotContext(n_steps=10, placeholder_types=(OneShotRLAgent, OneShotRLAgent))
    world, _ = ctx.generate(types=(OneShotRLAgent, OneShotRLAgent))
    world.run()
    return _digest(_world_summary(world))


def main() -> None:
    # set iteration order (and so negotiation order) depends on the hash seed
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    for name, fn in (("plain_world", plain_world), ("single_env", single_env), ("rl_agents_world", rl_agents_world)):
        print(name, [fn(s) for s in (0, 1, 2)])


if __name__ == "__main__":
    main()
