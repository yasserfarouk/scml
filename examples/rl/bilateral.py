"""
Bilateral worlds (one supplier, one consumer): one-line creation, a self-play run and an RL run.

Usage::

    python examples/rl/bilateral.py                 # all three parts (needs stable-baselines3 for parts 2 and 3)
    python examples/rl/bilateral.py --timesteps 50000
"""

from __future__ import annotations

import argparse

from scml.oneshot import bilateral_world
from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent
from scml.oneshot.context import BilateralContext


def one_line_worlds() -> None:
    """Part 1: worlds with exactly one supplier and one consumer under the 2027 rules."""
    world = bilateral_world(GreedyOneShotAgent, RandDistOneShotAgent, n_steps=20)  # both sides chosen
    world.run()
    print("both chosen:", {a: round(float(s), 3) for a, s in world.scores().items()})
    world = bilateral_world(consumer=GreedyOneShotAgent, n_steps=20, seed=1)  # the supplier drawn from the year's agents
    world.run()
    print("supplier drawn:", {a: round(float(s), 3) for a, s in world.scores().items()})


def selfplay(timesteps: int) -> None:
    """Part 2: one shared policy controls both factories (self-play in the simplest setting)."""
    from scml.oneshot.rl.selfplay import train_selfplay_policy

    context = BilateralContext(side="both", n_steps=20)
    model = train_selfplay_policy(total_timesteps=timesteps, context=context, fast="auto")
    print("self-play model trained:", type(model).__name__)


def rl(timesteps: int) -> None:
    """Part 3: a PPO supplier against a fixed Greedy consumer, evaluated in real worlds against the built-in agents."""
    from stable_baselines3 import PPO

    from scml.oneshot.rl import OpenNegotiationReward, make_rl_env
    from scml.oneshot.rl.marl import evaluate_single_factory, rl_agent_params

    context = BilateralContext(side="supplier", non_competitors=(GreedyOneShotAgent,), n_steps=20)
    # no discounting: a step is a negotiation round, so gamma < 1 rewards closing early at a bad price (see the docs)
    # a small bonus for keeping negotiations open, gone after half of the training, helps to find the better prices
    reward = OpenNegotiationReward(bonus=0.0005, decay_steps=max(1, timesteps // 2))
    env = make_rl_env(context, fast="auto", reward_function=reward)
    model = PPO("MlpPolicy", env, seed=0, gamma=1.0).learn(total_timesteps=timesteps)
    results = evaluate_single_factory(
        {"PPO": rl_agent_params(model, context), "Greedy": GreedyOneShotAgent, "RandDist": RandDistOneShotAgent},
        n_worlds=10,
        context=context,
    )
    for name, r in results.items():
        print(f"{name:10s} {r['mean']:.3f} +- {r['std']:.3f} (fallbacks: {r['fallbacks']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=30_000)
    args = parser.parse_args()
    one_line_worlds()
    selfplay(args.timesteps)
    rl(args.timesteps)
