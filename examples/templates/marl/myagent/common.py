"""
Settings shared by training (train.py), evaluation (evaluate.py) and the agent (myagent.py).

Most of your work happens here: change the number of factories trained together, the observation and
action managers (what the policy sees and decides), the reward or the training algorithm.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl import model_wrapper
from scml.oneshot.rl.marl import deployment_context, make_marl_context, make_marl_env
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.price_free import make_action_manager, make_observation_manager
from scml.oneshot.rl.single_price import make_single_price_context

YEAR = 2027
"""The competition year (2027: one price per negotiation, so the policy only decides quantities)."""

N_AGENTS = 4
"""How many factories of each training world the policy controls at once (self-play)."""

TRAINING_DAYS = 20
"""Days per training world (short episodes train faster; the deployed agent plays worlds of any length)."""

ALGORITHM = "PPO"
"""Any stable-baselines3 algorithm that supports MultiDiscrete actions (PPO, A2C)."""

SIMULATOR = "auto"  # "fast", "standard" or "auto"
"""Training simulator for both modes (self-play and single): "fast" (2027 OneShot only, many times faster),
"standard" (real worlds of any year or track) or "auto" (fast whenever it supports the training worlds)."""

MODEL_PATH = Path(__file__).parent / "models" / "policy.zip"
"""Where train.py saves the policy and from where MyAgent loads it."""


def observation_manager(context: BaseContext):
    """What the policy observes. Must be identical in training and deployment."""
    return make_observation_manager(context)


def action_manager(context: BaseContext):
    """How the policy's actions become offers. Must be identical in training and deployment."""
    return make_action_manager(context)


def training_context(n_agents: int = N_AGENTS, n_steps: int = TRAINING_DAYS) -> BaseContext:
    """Competition-like worlds in which `n_agents` factories are controlled by the learner."""
    return make_marl_context(n_agents=n_agents, year=YEAR, n_steps=n_steps)


def make_env(n_agents: int = N_AGENTS, n_steps: int = TRAINING_DAYS, simulator: str = SIMULATOR) -> OneShotMAEnv:
    """One multi-agent training environment (module-level so it can be pickled for multiprocessing)."""
    context = training_context(n_agents, n_steps)
    # deployment_timing: the standard simulator asks the policy when a deployed agent would (as the fast one does)
    return make_marl_env(
        context,
        observation_manager=observation_manager(context),
        action_manager=action_manager(context),
        fast=simulator,
        deployment_timing=True,
    )


def deployment_managers():
    """Managers for the deployed agent: same spaces as in training, but accepting any competition world."""
    context = deployment_context(make_single_price_context(ANACOneShotContext, year=YEAR))
    return observation_manager(context), action_manager(context)


@cache
def load_policy(path: str | None = None):
    """Loads the trained policy once per process (all MyAgent instances share it)."""
    import stable_baselines3

    model = getattr(stable_baselines3, ALGORITHM).load(path or MODEL_PATH, device="cpu")
    return model_wrapper(model, deterministic=True)
