"""The discrete observations carry the needs and the negotiation time (they were always 0 before 0.10.0)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from scml.oneshot.context import ANACOneShotContext, BilateralContext, SupplierContext
from scml.oneshot.rl.env import make_rl_env
from scml.oneshot.rl.observation import FlexibleObservationEncoder, earliest_negotiation_time
from scml.oneshot.rl.onesided import make_onesided_codec
from scml.oneshot.rl.price_free import PriceFreeObservationEncoder, make_observation_encoder
from scml.oneshot.rl.single_price import make_single_price_context
from scml.oneshot.rl.situation import SituationObservationEncoder
from scml.std.context import BilateralStdContext
from scml.std.rl import StdEnv

N_EXTRA = 10
NEEDS_AND_TIME = [0, 1, 4]  # in the last `N_EXTRA` entries


def _play(encoder_type, context, fast, seeds=4, **kwargs):
    """Plays randomly. Returns the encoder, the last entries of all observations and the values that they should have."""
    encoder = encoder_type(context=context, **kwargs) if encoder_type else make_observation_encoder(context, **kwargs)
    seen, expected = [], []
    base = type(encoder).encode

    class Recording(type(encoder)):
        def encode(self, awi):
            v = base(self, awi)
            q, bins = self.max_quantity, 2 * self.n_bins
            expected.append(
                [
                    min(q, max(0, awi.needed_sales)),
                    min(q, max(0, awi.needed_supplies)),
                    min(bins - 1, int(0.5 + (bins - 1) * earliest_negotiation_time(awi))),
                ]
            )
            seen.append(np.asarray(v)[len(self.get_dims()) - N_EXTRA : len(self.get_dims())])
            return v

    recording = Recording(context=context, **kwargs)
    env = make_rl_env(context, fast=fast, observation_encoder=recording)
    env.action_space.seed(0)
    for seed in range(seeds):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            assert env.observation_space.contains(obs)
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
    return recording, np.asarray(seen), np.asarray(expected)


CASES = [
    (FlexibleObservationEncoder, lambda: ANACOneShotContext(year=2027, n_steps=6), True),
    (FlexibleObservationEncoder, lambda: ANACOneShotContext(year=2027, n_steps=6), False),
    (FlexibleObservationEncoder, lambda: ANACOneShotContext(year=2024, n_steps=6), False),
    (None, lambda: BilateralContext(side="supplier", year=2027, n_steps=6), True),
    (None, lambda: BilateralContext(side="consumer", year=2027, n_steps=6), False),
    (PriceFreeObservationEncoder, lambda: make_single_price_context(year=2027, n_steps=6), True),
]


@pytest.mark.parametrize("encoder_type,context,fast", CASES)
def test_needs_and_negotiation_time_are_observed(encoder_type, context, fast):
    _, seen, expected = _play(encoder_type, context(), fast)
    np.testing.assert_array_equal(seen[:, NEEDS_AND_TIME], expected)
    assert len(np.unique(seen[:, 0] + seen[:, 1])) > 1 and len(np.unique(seen[:, 4])) > 1


@pytest.mark.parametrize("encoder_type,context,fast", [CASES[0], CASES[-1]])
def test_zero_needs_and_time_gives_the_old_observations(encoder_type, context, fast):
    _, new, _ = _play(encoder_type, context(), fast)
    encoder, old, _ = _play(encoder_type, context(), fast, zero_needs_and_time=True)
    assert (old[:, NEEDS_AND_TIME] == 0).all()
    others = [i for i in range(N_EXTRA) if i not in NEEDS_AND_TIME]
    np.testing.assert_array_equal(old[:, others], new[:, others])


def test_situation_encoder_contains_the_needs_and_the_time():
    encoder, seen, expected = _play(SituationObservationEncoder, ANACOneShotContext(year=2027, n_steps=6), True)
    bins = np.asarray(encoder.get_dims())[-N_EXTRA:][NEEDS_AND_TIME]
    np.testing.assert_allclose(seen[:, NEEDS_AND_TIME], expected / (bins - 1), atol=1e-6)


def test_std_observes_the_needs():
    context = BilateralStdContext(side="supplier", n_steps=6)
    env = make_rl_env(context)
    assert isinstance(env, StdEnv)
    env.action_space.seed(0)
    needs = set()
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            needs.add(tuple(obs[-N_EXTRA:][:2].tolist()))
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            done = terminated or truncated
    assert len(needs) > 1


def test_encoder_pickled_without_the_option_keeps_the_old_observations():
    encoder = FlexibleObservationEncoder(context=ANACOneShotContext(year=2027))
    extra = [(0.5, 11), 0.5, (0.5, 80)]
    assert encoder._encode_extra(extra) == [5, 20, 40]
    assert pickle.loads(pickle.dumps(encoder))._encode_extra(extra) == [5, 20, 40]
    state = encoder.__getstate__()
    del state["zero_needs_and_time"]  # as saved by earlier versions
    old = FlexibleObservationEncoder.__new__(FlexibleObservationEncoder)
    old.__setstate__(state)
    assert old._encode_extra(extra) == [0, 20, 0]


@pytest.mark.parametrize("options", [{"others": True}, {"financial": True}, {"market": True, "others": True, "financial": True}])
def test_onesided_empty_slots_with_optional_features(options):
    large = SupplierContext(year=2027, n_steps=6)
    small = BilateralContext(side="supplier", year=2027, n_steps=6)
    encoder, _ = make_onesided_codec(large, **options)
    world, (agent,) = small.generate()
    assert encoder.n_partners > 1
    world.step()
    obs = encoder.encode(agent.awi)
    assert obs.shape == encoder.make_space().shape
    width = len(encoder.partner_features)
    blocks = obs[encoder.n_general :].reshape(encoder.n_partners, width)
    assert blocks[0, 0] == 1 and (blocks[1:] == 0).all()
