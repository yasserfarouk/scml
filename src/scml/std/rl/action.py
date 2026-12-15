import scml.oneshot.rl.action as action
from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.rl.action import (
    ActionDecoder,
    DefaultActionDecoder,
    FlexibleActionDecoder,
)
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES

__all__ = action.__all__

_ = ActionDecoder, DefaultActionDecoder, FlexibleActionDecoder

__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
