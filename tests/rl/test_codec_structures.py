"""The OneShot RL codec sizes itself from the context: one slot per partner, for any market structure.

Covered structures: 2-6 factories per level, single price and price band, quantity_multiplier 1 and 0.5. A codec
built for fewer partners per side than a world has groups partners with a `GroupingWarning` (never silently).
"""

from __future__ import annotations

import pytest

from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.common import _WARNED, GroupingWarning, group_partners
from scml.oneshot.rl.fastsim import FastOneShotEnv
from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder
from scml.oneshot.rl.single_price import make_single_price_context

from .band_world import band_context

N_STEPS = 3


def _context(per_level: int | tuple[int, int], band: int = 0, qm: float = 1.0):
    kw = {"n_agents_per_process": per_level, "n_steps": N_STEPS}
    params = {"quantity_multiplier": qm} if qm != 1.0 else {}
    if band:
        return band_context(ANACOneShotContext, price_band=band, world_params=params, **kw)
    return make_single_price_context(ANACOneShotContext, world_params=params, **kw)


def test_group_partners_one_slot_per_partner():
    assert group_partners(["a", "b"], 4, 1) == [["a"], ["b"], [], []]
    assert group_partners(["a", "b", "c"], 3, 1) == [["a"], ["b"], ["c"]]
    # the old behaviour stays available
    assert group_partners(["a", "b"], 4, 1, extend=True) == [["a"], ["b"], ["a"], ["b"]]
    assert group_partners(["a", "b", "c"], 2, 2) == [["a", "c"], ["b"]]


def test_group_partners_overflow_warns_and_groups():
    with pytest.warns(GroupingWarning, match="lower performance"):
        groups = group_partners(["a", "b", "c", "d", "e"], 3, 1)
    assert sorted(p for g in groups for p in g) == ["a", "b", "c", "d", "e"]


@pytest.mark.parametrize("per_level", [2, 3, 4, 6, (3, 5)])
@pytest.mark.parametrize("band,qm", [(0, 1.0), (1, 1.0), (0, 0.5), (1, 0.5)])
def test_codec_has_one_slot_per_partner(per_level, band, qm):
    ctx = _context(per_level, band, qm)
    om, am = make_observation_encoder(ctx), make_action_decoder(ctx)
    largest = per_level if isinstance(per_level, int) else per_level[1]
    assert om.n_suppliers == om.n_consumers == am.n_suppliers == am.n_consumers == largest
    env = FastOneShotEnv(action_decoder=am, observation_encoder=om, context=ctx)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(30):
        awi = env._sim.rl_awi  # type: ignore[union-attr]
        assert awi is not None
        action = env.action_space.sample()
        responses = am.decode(awi, action)
        partners = set(awi.current_nmis)
        # every response goes to a real negotiation partner and no partner is controlled by two slots
        assert set(responses) <= partners
        groups = [g for g in group_partners(awi.my_suppliers, am.n_suppliers, 1) + group_partners(awi.my_consumers, am.n_consumers, 1) if g]
        flat = [p for g in groups for p in g]
        assert len(flat) == len(set(flat))
        obs, _, terminated, _, _ = env.step(action)
        if terminated:
            break
        assert env.observation_space.contains(obs)


@pytest.mark.parametrize("trained,deployed", [(3, 4), (2, 6)])
def test_codec_for_fewer_partners_warns_and_runs(trained, deployed):
    om, am = make_observation_encoder(_context(trained)), make_action_decoder(_context(trained))
    env = FastOneShotEnv(action_decoder=am, observation_encoder=om, context=_context(deployed))
    _WARNED.clear()
    with pytest.warns(GroupingWarning):
        obs, _ = env.reset(seed=0)
        for _ in range(5):
            assert env.observation_space.contains(obs)
            obs, _, terminated, _, _ = env.step(env.action_space.sample())
            if terminated:
                break


@pytest.mark.parametrize("trained,deployed", [(6, 3), (4, 2)])
def test_codec_for_more_partners_leaves_slots_empty(trained, deployed):
    om, am = make_observation_encoder(_context(trained)), make_action_decoder(_context(trained))
    env = FastOneShotEnv(action_decoder=am, observation_encoder=om, context=_context(deployed))
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
