"""Put a specific agent in a specific factory, keeping everything else at its defaults.

1. Generate a default ANAC-like configuration (built-in agents placed by the generator).
2. Pick a factory by level (here: the first factory of the last level).
3. Replace exactly that factory's agent (with its own constructor params) using
   `replace_agents_at`; every other factory and every other setting stays the same.

Run:
    python examples/placement/agent_in_specific_factory.py
"""

from __future__ import annotations

from scml.oneshot import RandomOneShotAgent, SCML2024OneShotWorld, SyncRandomOneShotAgent
from scml.oneshot.agents import GreedyOneShotAgent
from scml.placement import agent_indices_at_level, placement
from scml.std import RandomStdAgent, SCML2024StdWorld, SyncRandomStdAgent
from scml.std.agents import GreedyStdAgent


def place_one(world_type, defaults: list[type], my_type: type, my_params: dict, level: int = -1, n_steps: int = 10):
    """Puts `my_type(**my_params)` in the first factory at `level` of a default world and runs it."""
    config = world_type.generate(defaults, random_agent_types=True, n_steps=n_steps)
    n_levels = len(config["catalog_prices"]) - 1
    level = level % n_levels
    index = agent_indices_at_level(config, level)[0]
    config = world_type.replace_agents_at(config, {index: (my_type, my_params)})
    world = world_type(**config)
    aid = world.non_system_agent_ids[index]
    me = world.agents[aid]._obj
    assert type(me) is my_type and world.agents[aid].awi.level == level
    world.run()
    return aid, level, world.scores()[aid], placement(config)


def main(n_steps: int = 10):
    results = {}
    for name, world_type, defaults, mine in (
        ("oneshot", SCML2024OneShotWorld, [GreedyOneShotAgent, RandomOneShotAgent], SyncRandomOneShotAgent),
        ("std", SCML2024StdWorld, [GreedyStdAgent, RandomStdAgent], SyncRandomStdAgent),
    ):
        aid, level, score, where = place_one(world_type, defaults, mine, {"name": "mine"}, n_steps=n_steps)
        print(f"{name}: {mine.__name__} ran factory {aid} at level {level} and scored {score:.3f}")
        print("   placement:", [(t.split(".")[-1], lvl) for t, lvl in where])
        results[name] = (aid, level, score)
    return results


if __name__ == "__main__":
    main()
