"""A multi-agent (MARL) environment for the standard game. See `scml.oneshot.rl.multi_env`."""

from __future__ import annotations

from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.agents import Placeholder
from scml.oneshot.context import BaseContext
from scml.oneshot.rl.multi_env import OneShotMAEnv, agent_key
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from scml.std.context import FixedPartnerNumbersStdContext

__all__ = ["StdMAEnv", "agent_key"]


class StdMAEnv(OneShotMAEnv):
    """
    A PettingZoo-style parallel environment controlling several agents of one SCML standard world.

    Identical to `OneShotMAEnv` except that, when no `context` is given, a
    `FixedPartnerNumbersStdContext` with `n_agents` placeholders is used.

    Example:
        Run two agents at different levels of a standard world with random actions::

            from scml.oneshot.agents import Placeholder
            from scml.std.context import ANACStdContext
            from scml.std.rl import FlexibleActionDecoder, FlexibleObservationEncoder, StdMAEnv

            context = ANACStdContext(placeholder_types=(Placeholder, Placeholder))
            env = StdMAEnv(FlexibleActionDecoder(context), FlexibleObservationEncoder(context), context=context)
            observations, infos = env.reset(seed=1)
            while env.agents:
                actions = {a: env.action_space(a).sample() for a in env.agents}
                observations, rewards, terminations, truncations, infos = env.step(actions)
    """

    metadata = {"name": "scml_std_marl_v0", "render_modes": []}

    @staticmethod
    def _rl_agent_type() -> type:
        from scml.std.rl.agent import StdRLAgent

        return StdRLAgent

    @staticmethod
    def _default_context(n_agents: int) -> BaseContext:
        return FixedPartnerNumbersStdContext(placeholder_types=(Placeholder,) * n_agents)  # type: ignore[call-arg]


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
