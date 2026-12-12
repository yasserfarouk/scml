"""Tests for replacing agents in a world configuration (`replace_agents` / `replace_agents_at`)."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from negmas.helpers import get_class, get_full_type_name

from scml.oneshot.agents import (
    GreedyOneShotAgent,
    RandomOneShotAgent,
    SyncRandomOneShotAgent,
)
from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld
from scml.std.agents import GreedyStdAgent, RandomStdAgent, SyncRandomStdAgent
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld

W = SCML2024OneShotWorld
R, G, S = RandomOneShotAgent, GreedyOneShotAgent, SyncRandomOneShotAgent


class TaggedOneShot(SyncRandomOneShotAgent):
    def __init__(self, *args, tag=None, **kwargs):
        self.tag = tag
        super().__init__(*args, **kwargs)


class TaggedStd(SyncRandomStdAgent):
    def __init__(self, *args, tag=None, **kwargs):
        self.tag = tag
        super().__init__(*args, **kwargs)


def _types(config):
    return [get_class(p["controller_type"]) for p in config["agent_params"]]


def _cparams(config):
    return [p.get("controller_params", {}) for p in config["agent_params"]]


def _base(types=(R, G, G, R), processes=(0, 0, 1, 1), world_type=W):
    return world_type.generate(list(types), agent_processes=list(processes), n_steps=3)


def test_replace_one_type_replaces_all_of_it():
    config = W.replace_agents(_base(), [G], [S], [{"p": 1}])
    assert _types(config) == [R, S, S, R]
    assert _cparams(config) == [{}, {"p": 1}, {"p": 1}, {}]


def test_replace_same_new_type_from_two_old_types_keeps_params_apart():
    """The known bug: params were keyed by the *new* type name, so both got the last params."""
    config = W.replace_agents(_base(), [R, G], [S, S], [{"p": 1}, {"p": 2}])
    assert _types(config) == [S, S, S, S]
    assert _cparams(config) == [{"p": 1}, {"p": 2}, {"p": 2}, {"p": 1}]


def test_repeated_old_type_maps_occurrences_in_order():
    """placeholder_types=(X, X) with types=(A, B): the first X agent gets A, the second gets B."""
    config = W.replace_agents(_base(), [G, G], [S, R], [{"p": 1}, {"p": 2}])
    assert _types(config) == [R, S, R, R]
    assert _cparams(config) == [{}, {"p": 1}, {"p": 2}, {}]


def test_per_agent_list_maps_positionally():
    """Passing the full per-agent type list (as WorldRunner(control_all_agents=True) does) is positional."""
    base = _base()
    old = [p["controller_type"] for p in base["agent_params"]]
    config = W.replace_agents(base, old, [S, G, R, S], [{"i": i} for i in range(4)])
    assert _types(config) == [S, G, R, S]
    assert _cparams(config) == [{"i": i} for i in range(4)]


def test_params_are_independent_copies():
    params = {"p": [1]}
    config = W.replace_agents(_base(), [G], [S], [params])
    cps = _cparams(config)
    assert cps[1] == cps[2] == {"p": [1]}
    assert cps[1] is not cps[2] and cps[1] is not params


def test_explicit_indices():
    config = W.replace_agents(_base(), [R, G], [S, S], [{"p": 1}, {"p": 2}], indices=[3, 2])
    assert _types(config) == [R, G, S, S]
    assert _cparams(config) == [{}, {}, {"p": 2}, {"p": 1}]


def test_explicit_indices_must_match_old_types():
    with pytest.raises(ValueError, match="index 1"):
        W.replace_agents(_base(), [R], [S], indices=[1])


def test_placeholder_indices_in_info_are_used():
    base = _base(types=(G, G, G, G))
    base["info"]["placeholder_indices"] = [2, 0]
    config = W.replace_agents(base, [G, G], [S, R], [{"p": "a"}, {"p": "b"}])
    assert _types(config) == [R, G, S, G]
    assert _cparams(config) == [{"p": "b"}, {}, {"p": "a"}, {}]


def test_old_type_not_found_raises():
    with pytest.raises(ValueError, match="not found"):
        W.replace_agents(_base(), [S], [R])


def test_some_old_types_not_found_warns():
    with pytest.warns(UserWarning, match="not found"):
        config = W.replace_agents(_base(), [G, S], [S, R])
    assert _types(config) == [R, S, S, R]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        W.replace_agents(_base(), [R, G], [S])
    with pytest.raises(ValueError):
        W.replace_agents(_base(), [R], [S], [{}, {}])


def test_type_names_and_types_are_interchangeable():
    config = W.replace_agents(_base(), [get_full_type_name(G)], [get_full_type_name(S)])
    assert _types(config) == [R, S, S, R]


def test_input_config_is_not_modified():
    base = _base()
    before = [dict(p) for p in base["agent_params"]]
    W.replace_agents(base, [R, G], [S, S], [{"p": 1}, {"p": 2}])
    assert [dict(p) for p in base["agent_params"]] == before


def test_replace_agents_at():
    base = _base()
    config = W.replace_agents_at(base, {1: S, 3: (G, {"q": 3})})
    assert _types(config) == [R, S, G, G]
    assert _cparams(config) == [{}, {}, {}, {"q": 3}]
    with pytest.raises(ValueError, match="index"):
        W.replace_agents_at(base, {4: S})


@pytest.mark.parametrize(
    "world_type,agents",
    [
        (SCML2024OneShotWorld, (R, G, TaggedOneShot)),
        (SCML2027OneShotWorld, (R, G, TaggedOneShot)),
        (SCML2024StdWorld, (RandomStdAgent, GreedyStdAgent, TaggedStd)),
        (SCML2027StdWorld, (RandomStdAgent, GreedyStdAgent, TaggedStd)),
    ],
)
def test_world_gets_the_replaced_agents_with_their_params(world_type, agents):
    a, b, c = agents
    base = world_type.generate([a, b, b, a], agent_processes=[0, 0, 1, 1], n_steps=3)
    config = world_type.replace_agents(base, [b, b], [c, c], [{"tag": "first"}, {"tag": "second"}])
    world = world_type(**config)
    objs = [world.agents[aid]._obj for aid in world.non_system_agent_ids]
    assert [type(o) for o in objs] == [a, c, c, a]
    assert [objs[1].tag, objs[2].tag] == ["first", "second"]


def test_context_same_type_placeholders_get_their_own_params():
    """Contexts call replace_agents with repeated placeholder types."""
    context = ANACOneShotContext(placeholder_types=(TaggedOneShot, TaggedOneShot), n_steps=3)
    world, _ = context.generate(types=(TaggedOneShot, TaggedOneShot), params=({"tag": "p0"}, {"tag": "p1"}))
    tags = sorted(a._obj.tag for a in world.agents.values() if isinstance(a._obj, TaggedOneShot))
    assert tags == ["p0", "p1"]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data(), n=st.integers(2, 7))
def test_hypothesis_full_positional_replacement(data, n):
    """Replacing with the full per-agent list of old types puts types[i]/params[i] at agent i."""
    old = [data.draw(st.sampled_from((R, G))) for _ in range(n)]
    processes = [0, 1] + [data.draw(st.integers(0, 1)) for _ in range(n - 2)]
    base = W.generate(old, agent_processes=processes, n_steps=3)
    found = [p["controller_type"] for p in base["agent_params"]]
    new = [data.draw(st.sampled_from((R, G, S))) for _ in range(n)]
    params = [{"i": i} for i in range(n)]
    config = W.replace_agents(base, found, new, params)
    assert _types(config) == new
    assert _cparams(config) == params
