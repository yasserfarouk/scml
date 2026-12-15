"""
A fast simulator of single-price and price-band (e.g. SCML 2027) OneShot worlds for RL training.

See `engine` for the rules it implements and `tests/rl/test_fastsim.py` for its validation against real worlds.
"""

from .awi import FastAWI
from .engine import FastSim
from .env import FastOneShotEnv
from .multi_env import FastOneShotMAEnv
from .market import SUPPORTED_INITIATORS, FastMarket, day_utility
from .partners import FAST_PARTNERS, FastGreedy, FastPartner, FastSyncRandom, make_fast_partner

__all__ = [
    "FastAWI",
    "FastSim",
    "FastOneShotEnv",
    "FastOneShotMAEnv",
    "FastMarket",
    "SUPPORTED_INITIATORS",
    "day_utility",
    "FAST_PARTNERS",
    "FastGreedy",
    "FastPartner",
    "FastSyncRandom",
    "make_fast_partner",
]
