"""One agent type per production level (OneShot and Std).

Places `GreedyOneShotAgent` in every factory of level 0 and `RandomOneShotAgent` in every
factory of level 1 (and the Std equivalents), runs the world and prints the mean score of
each type per level.

Run:
    python examples/placement/one_type_per_level.py
"""

from __future__ import annotations

from collections import defaultdict

from scml.oneshot import GreedyOneShotAgent, RandomOneShotAgent, SCML2024OneShotWorld
from scml.placement import placement
from scml.std import GreedyStdAgent, RandomStdAgent, SCML2024StdWorld


def run(world_type, level_types: list[type], factories_per_level: list[int], n_steps: int = 10) -> dict[tuple[str, int], float]:
    """Runs a world with `level_types[k]` in every factory at level `k` and returns mean scores per (type, level)."""
    agent_types = [t for t, n in zip(level_types, factories_per_level, strict=True) for _ in range(n)]
    agent_processes = [lvl for lvl, n in enumerate(factories_per_level) for _ in range(n)]
    config = world_type.generate(agent_types, agent_processes=agent_processes, n_steps=n_steps)
    # the placement is exactly what we asked for (config order is level order)
    assert [lvl for _, lvl in placement(config)] == agent_processes
    world = world_type(**config)
    world.run()
    scores = world.scores()
    per = defaultdict(list)
    for aid in world.non_system_agent_ids:
        per[(type(world.agents[aid]._obj).__name__, world.agents[aid].awi.level)].append(scores[aid])
    return {k: sum(v) / len(v) for k, v in per.items()}


def main(n_steps: int = 10) -> dict[str, dict[tuple[str, int], float]]:
    results = {
        "oneshot": run(SCML2024OneShotWorld, [GreedyOneShotAgent, RandomOneShotAgent], [3, 4], n_steps),
        "std": run(SCML2024StdWorld, [GreedyStdAgent, RandomStdAgent, GreedyStdAgent], [2, 3, 2], n_steps),
    }
    for name, r in results.items():
        print(name)
        for (t, lvl), s in sorted(r.items(), key=lambda x: x[0][1]):
            print(f"  level {lvl}: {t:<20} mean score {s:.3f}")
    return results


if __name__ == "__main__":
    main()
