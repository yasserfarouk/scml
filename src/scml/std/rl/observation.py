from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.rl.observation import (
    DefaultObservationEncoder,
    FlexibleObservationEncoder,
    ObservationEncoder,
)
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES

__all__ = [
    "ObservationEncoder",
    "FlexibleObservationEncoder",
    "DefaultObservationEncoder",
]

__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
