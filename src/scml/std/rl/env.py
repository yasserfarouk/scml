from typing import Any

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.context import GeneralContext
from scml.oneshot.rl.action import ActionDecoder
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.observation import ObservationEncoder
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.oneshot.rl.reward import DefaultRewardFunction, RewardFunction
from scml.std.agent import StdAgent
from scml.std.agents.nothing import StdPlaceholder
from scml.std.context import FixedPartnerNumbersStdContext

__all__ = ["StdEnv"]


class StdEnv(OneShotEnv):
    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        action_decoder: ActionDecoder,
        observation_encoder: ObservationEncoder,
        reward_function: RewardFunction = DefaultRewardFunction(),
        render_mode=None,
        context: GeneralContext = FixedPartnerNumbersStdContext(),
        agent_type: type[StdAgent] = StdPlaceholder,
        agent_params: dict[str, Any] | None = None,
        extra_checks: bool = True,
        skip_after_negotiations: bool = True,
        debug: bool = False,
        sync_calls: bool = True,
    ):
        """An RL environment controlling one agent of a std world.

        Remarks:
            - Unlike `OneShotEnv`, it advances the world one negotiation round per `step()` (there is no std
              counterpart of `OneShotRLAgent` to drive with deployment timing).
        """
        # OneShotEnv has a different parameter order (render_mode comes last) so pass everything by name
        super().__init__(
            action_decoder=action_decoder,
            observation_encoder=observation_encoder,
            reward_function=reward_function,
            context=context,
            agent_type=agent_type,  # type: ignore[arg-type]
            agent_params=agent_params,
            extra_checks=extra_checks,
            skip_after_negotiations=skip_after_negotiations,
            render_mode=render_mode,
            debug=debug,
            sync_calls=sync_calls,
            deployment_timing=False,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        # OneShotEnv checks the world against the context's placeholder types (the oneshot `Placeholder`
        # for std contexts) while the world contains `agent_type`. Check against `agent_type` instead.
        extra_checks = self._extra_checks
        self._extra_checks = False
        try:
            result = super().reset(seed=seed, options=options)
        finally:
            self._extra_checks = extra_checks
        if extra_checks:
            assert self._context.is_valid_world(self._world, types=(self._agent_type,))  # type: ignore[call-arg]
        return result


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
