"""An agent driven by a small RL policy stored as plain arrays (trained with scml's codecs)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scml.oneshot.agents.rand import SyncRandomOneShotAgent
from scml.oneshot.rl.agent import OneShotRLAgent

if TYPE_CHECKING:
    from scml.oneshot.agent import OneShotAgent
    from scml.oneshot.rl.pretrained import MLPPolicy

__all__ = ["PretrainedRLOneShotAgent", "DEFAULT_POLICIES"]


DEFAULT_POLICIES = (
    "oneshot_2027_buyer",
    "oneshot_2027_seller",
    "oneshot_2027_bilateral_buyer",
    "oneshot_2027_bilateral_seller",
)
"""The policies `PretrainedRLOneShotAgent` runs by default (files of `scml.oneshot.rl.pretrained.PRETRAINED_DIR`). The
bilateral ones play only in worlds of one supplier and one consumer, where the other two do not."""


class PretrainedRLOneShotAgent(OneShotRLAgent):
    """
    A OneShot agent run by small RL policies shipped with scml (or your own), falling back to a built-in agent elsewhere.

    Args:
        policy: A policy or several: each a `scml.oneshot.rl.pretrained.MLPPolicy`, the path of a saved one or the
                name of a policy shipped with scml in `scml.oneshot.rl.pretrained.PRETRAINED_DIR`. Default:
                `DEFAULT_POLICIES` (the 2027 last-level buyer and first-level seller, and the two for bilateral worlds).
        fallback_type: The agent used where no policy's codec accepts the agent's position (with the
                       default policies, e.g. worlds before 2027 or with more than 3 factories per level). Default: `SyncRandomOneShotAgent`, the
                       strongest built-in at the first level of 2027 worlds (against the built-ins and past finalists).
        fallback_params: Parameters of the fallback agent.
        *args, **kwargs: As `OneShotRLAgent` (its models and codec are set from the policies).

    Remarks:
        - The policies run with numpy only: no stable-baselines3 or torch is needed.
        - Each policy uses the codec recorded in its file (see `scml.oneshot.rl.pretrained.policy_codec`), so it keeps
          working when the defaults of the codec change. The first policy whose codec accepts the agent's position
          (checked when the world starts) runs the agent.
        - The shipped buyer (``oneshot_2027_buyer``, one-sided codec, SAC, 10,441 parameters) was trained in the fast
          simulator against the built-ins and fine-tuned against past finalists. The shipped seller (``oneshot_2027_seller``, 12,297 parameters) was trained
          in the fast simulator against the built-ins and buyers that accept any price. The documentation page "The
          built-in RL agent and how it was trained" gives the full recipe.
        - In worlds of one supplier and one consumer (`scml.oneshot.bilateral_world`), the agent runs
          ``oneshot_2027_bilateral_buyer`` or ``oneshot_2027_bilateral_seller`` (default codec, PPO without discounting and
          with `scml.oneshot.rl.OpenNegotiationReward`, trained against the year's background agents).
    """

    def __init__(
        self,
        *args,
        policy: str | Path | MLPPolicy | Sequence[str | Path | MLPPolicy] = DEFAULT_POLICIES,
        fallback_type: type[OneShotAgent] | None = SyncRandomOneShotAgent,
        fallback_params: dict[str, Any] | None = None,
        **kwargs,
    ):
        from scml.oneshot.rl.pretrained import load_policy, policy_codec

        policies = [load_policy(p) for p in (policy if isinstance(policy, list | tuple) else [policy])]
        if not policies:
            raise ValueError("No policy given")
        encoders, decoders = [], []
        for p in policies:
            encoder, decoder = policy_codec(p.meta)
            check_policy_codec(p, encoder, decoder)
            encoders.append(encoder)
            decoders.append(decoder)
        params = {"models": policies, "observation_encoders": encoders, "action_decoders": decoders, "fallback_type": fallback_type}
        self.policies = policies
        self.policy = policies[0]
        super().__init__(*args, fallback_params=fallback_params, **(params | kwargs))


def check_policy_codec(policy: MLPPolicy, observation_encoder: Any, action_decoder: Any) -> None:
    """Raises `ValueError` if the codec's spaces are not those the policy was trained on."""
    from scml.oneshot.rl.pretrained import _space_to_dict

    for what, space, expected in (
        ("observation", observation_encoder.make_space(), policy.observation_space),
        ("action", action_decoder.make_space(), policy.action_space),
    ):
        if _space_to_dict(space) != _space_to_dict(expected):
            raise ValueError(f"The codec's {what} space {space} differs from the policy's {expected}")
