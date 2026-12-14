"""
Trains the policy used by MyAgent.

Usage (from the folder containing ``myagent``)::

    python -m myagent.train                       # self-play: one policy controls N_AGENTS factories per world
    python -m myagent.train --timesteps 2000      # a quick smoke run
    python -m myagent.train --mode selfplay-all   # self-play: one policy controls EVERY factory (no built-ins)
    python -m myagent.train --mode single         # baseline: single-agent RL (one controlled factory per world)
    python -m myagent.train --simulator standard  # train in real worlds instead of the fast simulator

The saved policy is loaded by MyAgent (myagent.py).
"""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

from scml.oneshot.rl.marl import train_best_response, train_shared_policy

from .common import ALGORITHM, MODEL_PATH, N_AGENTS, SELFPLAY_REWARD, SIMULATOR, TRAINING_DAYS, make_all_env, make_env


def train(
    timesteps: int = 200_000,
    mode: str = "selfplay",
    n_agents: int = N_AGENTS,
    n_days: int = TRAINING_DAYS,
    n_envs: int = 1,
    n_cpus: int = 0,
    seed: int = 0,
    path: Path | str = MODEL_PATH,
    verbose: int = 0,
    simulator: str = SIMULATOR,
    reward: str | float = SELFPLAY_REWARD,
):
    """
    Trains and saves a policy.

    Args:
        timesteps: Budget in agent decisions (summed over controlled factories).
        mode: ``selfplay`` (one shared policy controls `n_agents` factories of every world, built-in agents the
              others), ``selfplay-all`` (one shared policy controls EVERY factory of worlds drawn as in the self-play
              evaluation; see `common.make_all_env`) or ``single`` (single-agent RL: one controlled factory, all
              others built-in agents).
        n_agents: Controlled factories per world in self-play.
        n_days: Days per training world.
        n_envs: Worlds simulated side by side (self-play only).
        n_cpus: Processes for these worlds (0: this process).
        seed: Random seed.
        path: Where to save the policy.
        verbose: Verbosity of the training algorithm.
        simulator: ``fast``, ``standard`` or ``auto`` (see `common.SIMULATOR`), for all modes.
        reward: ``selfplay-all`` only: ``own``, ``mean`` or a weight in [0, 1] (see `common.SELFPLAY_REWARD`).
    """
    start = time.perf_counter()
    if mode == "selfplay":
        model = train_shared_policy(
            timesteps,
            algorithm=ALGORITHM,
            make_env=partial(make_env, n_agents, n_days, simulator),
            n_envs=n_envs,
            n_cpus=n_cpus,
            seed=seed,
            verbose=verbose,
        )
    elif mode == "selfplay-all":
        model = train_shared_policy(
            timesteps,
            algorithm=ALGORITHM,
            make_env=partial(make_all_env, n_days, simulator, reward),
            n_envs=n_envs,
            n_cpus=n_cpus,
            seed=seed,
            verbose=verbose,
        )
    elif mode == "single":
        model = train_best_response(
            None,
            timesteps,
            algorithm=ALGORITHM,
            make_env=partial(make_env, 1, n_days, simulator),
            seed=seed,
            algorithm_params={"n_steps": 256, "batch_size": 256},
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown mode {mode}: use selfplay, selfplay-all or single")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    print(f"Trained ({mode}, {simulator} simulator, {timesteps} steps) in {time.perf_counter() - start:.0f}s and saved to {path}")
    return model


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--mode", choices=("selfplay", "selfplay-all", "single"), default="selfplay")
    parser.add_argument("--agents", type=int, default=N_AGENTS, help="controlled factories per world (selfplay)")
    parser.add_argument("--days", type=int, default=TRAINING_DAYS)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--cpus", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--simulator", choices=("auto", "fast", "standard"), default=SIMULATOR, help="training simulator (all modes)")
    parser.add_argument("--reward", default=SELFPLAY_REWARD, help="selfplay-all reward: own, mean or a weight in [0, 1]")
    a = parser.parse_args(argv)
    reward = a.reward if a.reward in ("own", "mean") else float(a.reward)
    train(a.timesteps, a.mode, a.agents, a.days, a.envs, a.cpus, a.seed, a.out, a.verbose, a.simulator, reward)


if __name__ == "__main__":
    main()
