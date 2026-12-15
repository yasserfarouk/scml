__author__ = """Yasser Mohammad"""
__email__ = "yasserfarouk@gmail.com"
__version__ = "0.10.0"

from scml.common import deprecated_names as _deprecated_names
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES
from .scml2019 import *
from .scml2020 import *
from .oneshot import *

__all__ = scml2020.__all__ + oneshot.__all__ + ["utils", "runner"]

__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
