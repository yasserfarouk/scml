from collections.abc import Callable

import numpy as np

from scml.oneshot.common import is_system_agent

__all__ = [
    "RLState",
    "RLAction",
    "RLModel",
    "model_wrapper",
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


def group_partners(my_partners: list[str], n_partners: int, max_group_size: int, extend: bool = False) -> list[list[str]]:
    """
    Distributes partners over `n_partners` slots (groups).

    Args:
        my_partners: The partners (system agents are ignored).
        n_partners: The number of slots.
        max_group_size: The maximum number of partners in one slot.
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

    if partner_sets and max(len(_) for _ in partner_sets) > max_group_size:
        raise ValueError(
            f"{len(partners)} partners on one side do not fit in {n_partners} slots of at most {max_group_size} "
            f"partner(s) each. The codec was built for a context with fewer partners per side than this world: "
            f"build it from a context covering this world (its largest number of factories per level), or pass a "
            f"larger max_group_size to group partners (lossy)."
        )

    return partner_sets
