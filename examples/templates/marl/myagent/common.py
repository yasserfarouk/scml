"""
Settings shared by training (train.py), evaluation (evaluate.py) and the agent (myagent.py).

Most of your work happens here: change the number of factories trained together, the codec
(observation encoder and action decoder: what the policy sees and decides), the reward or the training algorithm.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from scml.oneshot.context import ANACOneShotContext, BaseContext
from scml.oneshot.rl import model_wrapper
from scml.oneshot.rl.marl import deployment_context, make_marl_context, make_marl_env
from scml.oneshot.rl.multi_env import OneShotMAEnv
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.selfplay import SelfPlayMAEnv, make_selfplay_env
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

SELFPLAY_REWARD = "own"
"""Reward in ``selfplay-all`` mode (every factory controlled): "own" (own score change), "mean" (mean score change
of all factories: what the self-play evaluation ranks, but it trains cooperation that other agents can exploit in a
normal tournament) or a weight in [0, 1] mixing them."""

SELFPLAY_SIZE: tuple[int, ...] | None = None
"""Factories per level of the ``selfplay-all`` training worlds (None: the 2027 OneShot size, SCML2027_ONESHOT_FACTORIES_PER_LEVEL per level)."""

SELFPLAY_PAD = False
"""``selfplay-all``: train on every world size of the 2027 range, padded to the largest one (instead of one size)."""

MODEL_PATH = Path(__file__).parent / "models" / "policy.zip"
"""Where train.py saves the policy and from where MyAgent loads it."""


def observation_encoder(context: BaseContext):
    """What the policy observes. Must be identical in training and deployment."""
    return make_observation_encoder(context)


def action_decoder(context: BaseContext):
    """How the policy's actions become offers. Must be identical in training and deployment."""
    return make_action_decoder(context)


def training_context(n_agents: int = N_AGENTS, n_steps: int = TRAINING_DAYS) -> BaseContext:
    """Competition-like worlds in which `n_agents` factories are controlled by the learner."""
    return make_marl_context(n_agents=n_agents, year=YEAR, n_steps=n_steps)


def make_env(n_agents: int = N_AGENTS, n_steps: int = TRAINING_DAYS, simulator: str = SIMULATOR) -> OneShotMAEnv:
    """One multi-agent training environment (module-level so it can be pickled for multiprocessing)."""
    context = training_context(n_agents, n_steps)
    # deployment_timing: the standard simulator asks the policy when a deployed agent would (as the fast one does)
    return make_marl_env(
        context,
        observation_encoder=observation_encoder(context),
        action_decoder=action_decoder(context),
        fast=simulator,
        deployment_timing=True,
    )


def make_all_env(
    n_steps: int = TRAINING_DAYS,
    simulator: str = SIMULATOR,
    reward: str | float = SELFPLAY_REWARD,
    agents_per_level: tuple[int, ...] | None = SELFPLAY_SIZE,
    pad: bool = SELFPLAY_PAD,
) -> SelfPlayMAEnv:
    """A training environment in which the policy controls EVERY factory (no built-in agents), for ``selfplay-all``.

    Its worlds come from the generator of the self-play evaluation (``scml.selfplay``).
    """
    return make_selfplay_env(
        year=YEAR,
        n_steps=n_steps,
        fast=simulator,
        reward=reward,
        agents_per_level=agents_per_level,
        pad=pad,
        observation_encoder=observation_encoder,
        action_decoder=action_decoder,
    )


def deployment_codec():
    """Codec for the deployed agent: same spaces as in training, but accepting any competition world."""
    context = deployment_context(make_single_price_context(ANACOneShotContext, year=YEAR))
    return observation_encoder(context), action_decoder(context)


def load_model(path: str | Path | None = None):
    """Loads a trained stable-baselines3 model."""
    import stable_baselines3

    return getattr(stable_baselines3, ALGORITHM).load(path or MODEL_PATH, device="cpu")


@cache
def load_policy(path: str | None = None):
    """Loads the trained policy once per process (all MyAgent instances share it)."""
    return model_wrapper(load_model(path), deterministic=True)
