"""
Self-play training of SCML 2027 OneShot agents with RLlib (multi-agent PPO), then single-factory deployment.

Install: ``pip install "scml[rllib]"`` (ray[rllib], pettingzoo). Run: ``python examples/marl/rllib_selfplay.py --iterations 2``.

- ``--policies shared`` (default): one policy for all controlled factories (parameter sharing).
- ``--policies per-agent``: one policy per controlled factory (a population); each can be deployed.
"""

from __future__ import annotations

import argparse

import numpy as np
from gymnasium.spaces import flatten

from scml.oneshot.rl.marl import as_pettingzoo, evaluate_single_factory, make_marl_env


def make_env(config=None):
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

    config = config or {}
    return ParallelPettingZooEnv(as_pettingzoo(make_marl_env(n_agents=config.get("n_agents", 4), n_steps=config.get("n_days", 20))))


def rllib_policy(module, observation_space, action_space):
    """Turns an RLlib RLModule into a policy (observation -> action) usable by `OneShotRLAgent`."""
    import torch

    sizes = np.asarray(action_space.nvec)

    def policy(obs):
        x = torch.as_tensor(flatten(observation_space, obs), dtype=torch.float32)[None]
        with torch.no_grad():
            logits = module.forward_inference({"obs": x})["action_dist_inputs"][0].numpy()
        return np.asarray([int(np.argmax(part)) for part in np.split(logits, np.cumsum(sizes)[:-1])])

    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--policies", choices=("shared", "per-agent"), default="shared")
    parser.add_argument("--worlds", type=int, default=2, help="evaluation worlds")
    a = parser.parse_args()

    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.connectors.env_to_module import FlattenObservations
    from ray.tune.registry import register_env

    register_env("scml_marl", make_env)
    agents = [f"agent_{i}" for i in range(a.agents)]
    if a.policies == "shared":
        policies, mapping = {"shared"}, (lambda agent_id, episode, **kw: "shared")
    else:
        policies, mapping = set(agents), (lambda agent_id, episode, **kw: agent_id)
    config = (
        PPOConfig()
        .environment("scml_marl", env_config={"n_agents": a.agents, "n_days": a.days})
        .env_runners(num_env_runners=0, env_to_module_connector=lambda env, spaces=None, device=None: FlattenObservations(multi_agent=True))
        .multi_agent(policies=policies, policy_mapping_fn=mapping)
        .training(train_batch_size_per_learner=1024, minibatch_size=256, num_epochs=4)
    )
    algo = config.build_algo()
    for i in range(a.iterations):
        result = algo.train()
        print(f"iteration {i}: mean episode return (all agents) {result['env_runners'].get('episode_return_mean')}")

    # deploy the first policy in ONE factory of normal 2027 worlds (the default managers of OneShotRLAgent)
    env = make_marl_env(n_agents=a.agents, n_steps=a.days)
    policy_id = "shared" if a.policies == "shared" else agents[0]
    policy = rllib_policy(algo.get_module(policy_id), env.observation_space("agent_0"), env.action_space("agent_0"))
    algo.stop()
    results = evaluate_single_factory({"rllib": {"models": [policy]}}, n_worlds=a.worlds, n_steps=a.days)
    print({k: (round(v["mean"], 3), f"fallbacks={v['fallbacks']}") for k, v in results.items()})


if __name__ == "__main__":
    main()
