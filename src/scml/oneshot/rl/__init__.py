from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from .action import *
from .agent import *
from .common import *
from .driver import *
from .env import *
from .multi_env import *
from .observation import *
from .policies import *
from .reward import *

__all__ = (
    action.__all__
    + observation.__all__
    + common.__all__
    + agent.__all__
    + env.__all__
    + multi_env.__all__
    + policies.__all__
    + reward.__all__
)

__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
