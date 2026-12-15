import warnings
from collections.abc import Callable

import numpy as np

from scml.oneshot.common import is_system_agent

__all__ = [
    "RLState",
    "RLAction",
    "RLModel",
    "model_wrapper",
    "group_partners",
    "GroupingWarning",
]


RLState = np.ndarray
"""We assume that RL states are numpy arrays"""
RLAction = np.ndarray
"""We assume that RL actions are numpy arrays"""
RLModel = Callable[[RLState], RLAction]
"""A policy is a callable that receives a state and returns an action"""


def model_wrapper(model, deterministic: bool = False) -> RLModel:
    """Wraps a stable_baselines3 model as an RL model"""

    return lambda obs: model.predict(obs, deterministic=deterministic)[0]


class GroupingWarning(UserWarning):
    """A world has more partners on a side than the codec has slots: partners share slots (lossy)."""


_WARNED: set[tuple[int, int, int]] = set()


def group_partners(my_partners: list[str], n_partners: int, max_group_size: int, extend: bool = False) -> list[list[str]]:
    """
    Distributes partners over `n_partners` slots (groups).

    Args:
        my_partners: The partners (system agents are ignored).
        n_partners: The number of slots.
        max_group_size: The number of partners per slot the codec's spaces were built for. A world with more partners
                        per slot is still handled (partners are grouped as needed: offers summed, quantities split
                        randomly, values beyond the space saturate) with a `GroupingWarning`, since the policy
                        then sees and controls partners less precisely than in training.
        extend: If `True` and there are fewer partners than slots, the extra slots repeat partners (the old
                behaviour). The default leaves them empty: an empty slot is ignored by the action managers and
                masked in situation features, so each partner is controlled by exactly one slot.
    """
    if n_partners == 0:
        return []
    partners = [_ for _ in my_partners if not is_system_agent(_)]
    partner_sets = [[] for _ in range(n_partners)]
    for i, partner in enumerate(partners):
        partner_sets[i % n_partners].append(partner)
    n = len(partners)
    if extend and n:
        for i in range(n, n_partners):
            partner_sets[i].append(partners[(i - n) % n])

    largest = max((len(_) for _ in partner_sets), default=0)
    if largest > max_group_size and (n, n_partners, max_group_size) not in _WARNED:
        _WARNED.add((n, n_partners, max_group_size))
        warnings.warn(
            f"{n} partners on one side but the codec has {n_partners} slots of {max_group_size} partner(s): grouping "
            f"up to {largest} partners per slot (summed offers, randomly split quantities). Expect lower performance; "
            f"build the codec from a context covering this world (its largest number of factories per level).",
            GroupingWarning,
            stacklevel=2,
        )

    return partner_sets
