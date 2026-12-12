"""Placement in the legacy SCML2020World generator (agent_processes)."""

from __future__ import annotations

from scml.scml2020 import BuyCheapSellExpensiveAgent, DecentralizingAgent, SCML2020World

D, B = DecentralizingAgent, BuyCheapSellExpensiveAgent


def test_scml2020_agent_processes_are_honoured():
    params = [{"name": f"a{i}"} for i in range(4)]
    config = SCML2020World.generate([D, B, B, D], agent_params=params, agent_processes=[1, 0, 0, 1], n_processes=2, n_steps=5)
    got = [(p["name"], int(prof.processes[0])) for p, prof in zip(config["agent_params"], config["profiles"], strict=True)]
    assert sorted(got) == [("a0", 1), ("a1", 0), ("a2", 0), ("a3", 1)]
    world = SCML2020World(**config)
    got_world = sorted(
        (type(a).__name__, int(world.agent_profiles[a.id].processes[0]))
        for a in world.agents.values()
        if a.id in world.agent_profiles and isinstance(a, (D, B))
    )
    assert got_world == sorted(
        [("DecentralizingAgent", 1), ("BuyCheapSellExpensiveAgent", 0), ("BuyCheapSellExpensiveAgent", 0), ("DecentralizingAgent", 1)]
    )
