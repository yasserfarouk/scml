from .aspiration import *
from .greedy import *
from .joint import *
from .nothing import *
from .rand import *

# importable by name, loaded on first use (imports scml.oneshot.rl, which imports this package); not a built-in agent
# (not in __all__) until scml ships a trained policy for it
_LAZY = {"PretrainedRLOneShotAgent": ".rl"}

__all__ = rand.__all__ + aspiration.__all__ + greedy.__all__ + joint.__all__ + nothing.__all__


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
