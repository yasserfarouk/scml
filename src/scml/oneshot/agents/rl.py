"""An agent driven by a small RL policy stored as plain arrays (trained with scml's codecs)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from scml.oneshot.agents.rand import EqualDistOneShotAgent
from scml.oneshot.rl.agent import OneShotRLAgent

if TYPE_CHECKING:
    from scml.oneshot.agent import OneShotAgent
    from scml.oneshot.rl.pretrained import MLPPolicy

__all__ = ["PretrainedRLOneShotAgent"]


class PretrainedRLOneShotAgent(OneShotRLAgent):
    """
    A OneShot agent run by a small RL policy trained with scml's default codec.

    Args:
        policy: A `scml.oneshot.rl.pretrained.MLPPolicy`, the path of a saved one, or the name of a policy shipped
                with scml in `scml.oneshot.rl.pretrained.PRETRAINED_DIR` (default ``"oneshot_2027"``; no policy is
                shipped yet, so pass your own).
        fallback_type: The agent used in worlds the policy's codec cannot encode (e.g. worlds with several prices
                       per negotiation, before 2027).
        fallback_params: Parameters of the fallback agent.
        *args, **kwargs: As `OneShotRLAgent` (its models and codec are set from the policy).

    Remarks:
        - The policy runs with numpy only: no stable-baselines3 or torch is needed.
        - It was trained by `scml.oneshot.rl.pretrained.train_default_policy`, which also reproduces it, and it uses
          the codec recorded in its file, so it keeps working when the defaults of the codec change.
        - Worlds with more partners per side than the codec's slots are handled with a ``GroupingWarning``
          (partners share slots).
    """

    def __init__(
        self,
        *args,
        policy: str | Path | MLPPolicy = "oneshot_2027",
        fallback_type: type[OneShotAgent] | None = EqualDistOneShotAgent,
        fallback_params: dict[str, Any] | None = None,
        **kwargs,
    ):
        from scml.oneshot.rl.pretrained import load_policy, policy_codec

        p = load_policy(policy)
        encoder, decoder = policy_codec(p.meta)
        check_policy_codec(p, encoder, decoder)
        params = {"models": [p], "observation_encoders": [encoder], "action_decoders": [decoder], "fallback_type": fallback_type}
        self.policy = p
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
