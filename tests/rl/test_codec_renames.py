"""The observation/action managers were renamed to observation encoders/action decoders (the codec): old names still work."""

from __future__ import annotations

import importlib
import pickle

import numpy as np
import pytest

from scml.oneshot.context import ANACOneShotContext
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES, CODEC_NAME_RENAMES

# every module that exposed an old name, with the names it exposed
EXPOSED = {
    "scml": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"]
    + ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.oneshot": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"]
    + ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.oneshot.rl": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"]
    + ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.oneshot.rl.observation": ["ObservationManager", "BaseObservationManager", "FlexibleObservationManager"]
    + ["DefaultObservationManager"],
    "scml.oneshot.rl.action": ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.oneshot.rl.price_free": ["PriceFreeObservationManager", "PriceFreeActionManager", "make_observation_manager"]
    + ["make_action_manager", "default_single_price_managers"],
    "scml.oneshot.rl.situation": ["SituationObservationManager", "PriceFreeSituationObservationManager"] + ["make_situation_managers"],
    "scml.oneshot.rl.selfplay": ["selfplay_managers"],
    "scml.std": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"]
    + ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.std.rl": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"]
    + ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
    "scml.std.rl.observation": ["ObservationManager", "FlexibleObservationManager", "DefaultObservationManager"],
    "scml.std.rl.action": ["ActionManager", "FlexibleActionManager", "DefaultActionManager"],
}

CASES = [(m, old) for m, names in EXPOSED.items() for old in names]


@pytest.mark.parametrize("module,old", CASES)
def test_old_name_is_the_new_object_and_warns(module, old):
    mod = importlib.import_module(module)
    new = CODEC_NAME_RENAMES[old]
    with pytest.warns(DeprecationWarning, match=new):
        obj = getattr(mod, old)
    assert obj is getattr(mod, new)


@pytest.mark.parametrize("module,old", CASES)
def test_old_name_can_be_imported_from(module, old):
    with pytest.warns(DeprecationWarning, match=CODEC_NAME_RENAMES[old]):
        ns: dict = {}
        exec(f"from {module} import {old}", ns)
    assert ns[old] is getattr(importlib.import_module(module), CODEC_NAME_RENAMES[old])


def test_unknown_names_still_raise_attribute_error():
    import scml.oneshot.rl as rl

    with pytest.raises(AttributeError):
        rl.NoSuchManager  # noqa: B018
    assert not hasattr(rl, "NoSuchManager")


def test_importing_the_packages_does_not_warn():
    """A fresh interpreter importing (and star-importing) every package emits none of the rename warnings."""
    import subprocess
    import sys

    code = (
        "import warnings; warnings.simplefilter('error', DeprecationWarning);"
        "import scml, scml.oneshot.rl, scml.std.rl, scml.oneshot.rl.fastsim, scml.oneshot.rl.marl,"
        " scml.oneshot.rl.selfplay, scml.oneshot.rl.situation, scml.oneshot.rl.price_free;"
        "from scml import *; from scml.oneshot import *; from scml.std import *;"
        "from scml.oneshot.rl import *; from scml.std.rl import *"
    )
    result = subprocess.run([sys.executable, "-W", "ignore::SyntaxWarning", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_old_names_are_not_exported():
    import scml.oneshot.rl as rl
    import scml.std.rl as srl

    for mod in (rl, srl):
        assert not set(mod.__all__) & set(CODEC_NAME_RENAMES)


def test_isinstance_with_old_names():
    from scml.oneshot.rl import FlexibleObservationEncoder

    obj = FlexibleObservationEncoder(ANACOneShotContext())
    with pytest.warns(DeprecationWarning):
        from scml.oneshot.rl import FlexibleObservationManager, ObservationManager
    assert isinstance(obj, FlexibleObservationManager)
    assert isinstance(obj, ObservationManager)


def test_pickles_referring_to_old_names_load():
    from scml.oneshot.rl import FlexibleActionDecoder

    obj = FlexibleActionDecoder(ANACOneShotContext())
    data = pickle.dumps(obj, protocol=2)
    assert b"FlexibleActionDecoder" in data
    old = data.replace(b"FlexibleActionDecoder", b"FlexibleActionManager")
    with pytest.warns(DeprecationWarning, match="FlexibleActionDecoder"):
        loaded = pickle.loads(old)
    assert type(loaded) is FlexibleActionDecoder
    assert loaded.make_space() == obj.make_space()


def test_old_functions_work():
    from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder

    ctx = ANACOneShotContext()
    with pytest.warns(DeprecationWarning, match="make_observation_encoder"):
        from scml.oneshot.rl.price_free import make_observation_manager
    with pytest.warns(DeprecationWarning, match="make_action_decoder"):
        from scml.oneshot.rl.price_free import make_action_manager
    assert type(make_observation_manager(ctx)) is type(make_observation_encoder(ctx))
    assert type(make_action_manager(ctx)) is type(make_action_decoder(ctx))
    with pytest.warns(DeprecationWarning, match="make_situation_codec"):
        from scml.oneshot.rl.situation import make_situation_managers
    o, a = make_situation_managers(2027)
    assert o.make_space() is not None and a.make_space() is not None


def _context():
    from scml.oneshot.rl.single_price import make_single_price_context

    return make_single_price_context(ANACOneShotContext, n_steps=5)


def _warns(old):
    return pytest.warns(DeprecationWarning, match=CODEC_KWARG_RENAMES[old])


def test_env_old_keywords():
    from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotEnv

    ctx = ANACOneShotContext(n_steps=5)
    a, o = FlexibleActionDecoder(ctx), FlexibleObservationEncoder(ctx)
    with _warns("action_manager"), _warns("observation_manager"):
        env = OneShotEnv(action_manager=a, observation_manager=o, context=ctx)
    assert env._action_decoder is a and env._obs_encoder is o
    with pytest.raises(TypeError, match="observation_encoder"):
        OneShotEnv(action_decoder=a, observation_manager=o, observation_encoder=o, context=ctx)


def test_std_env_old_keywords():
    from scml.std.context import ANACStdContext
    from scml.std.rl import FlexibleActionDecoder, FlexibleObservationEncoder, StdEnv

    ctx = ANACStdContext()
    a, o = FlexibleActionDecoder(ctx), FlexibleObservationEncoder(ctx)
    with _warns("action_manager"), _warns("observation_manager"):
        env = StdEnv(action_manager=a, observation_manager=o, context=ctx)
    assert env._action_decoder is a and env._obs_encoder is o


def test_ma_env_old_keywords_and_methods():
    from scml.oneshot.agents import Placeholder
    from scml.oneshot.rl import FlexibleActionDecoder, FlexibleObservationEncoder, OneShotMAEnv

    ctx = ANACOneShotContext(n_steps=5, placeholder_types=(Placeholder, Placeholder))
    a, o = FlexibleActionDecoder(ctx), FlexibleObservationEncoder(ctx)
    with _warns("action_managers"), _warns("observation_managers"):
        env = OneShotMAEnv(action_managers=a, observation_managers=o, context=ctx)
    env.reset(seed=0)
    agent = env.possible_agents[0]
    with pytest.warns(DeprecationWarning, match="observation_encoder"):
        assert env.observation_manager(agent) is env.observation_encoder(agent)
    with pytest.warns(DeprecationWarning, match="action_decoder"):
        assert env.action_manager(agent) is env.action_decoder(agent)


def test_fast_envs_old_keywords_and_methods():
    from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv
    from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder

    ctx = _context()
    a, o = make_action_decoder(ctx), make_observation_encoder(ctx)
    with _warns("action_manager"), _warns("observation_manager"):
        env = FastOneShotEnv(action_manager=a, observation_manager=o, context=ctx)
    assert env._action_decoder is a and env._obs_encoder is o
    with _warns("action_managers"), _warns("observation_managers"):
        menv = FastOneShotMAEnv(action_managers=a, observation_managers=o, context=ctx)
    agent = menv.possible_agents[0]
    with pytest.warns(DeprecationWarning, match="action_decoder"):
        assert menv.action_manager(agent) is menv.action_decoder(agent)
    with pytest.warns(DeprecationWarning, match="observation_encoder"):
        assert menv.observation_manager(agent) is menv.observation_encoder(agent)


def test_factories_old_keywords():
    from scml.oneshot.rl.env import make_rl_env
    from scml.oneshot.rl.marl import make_marl_env
    from scml.oneshot.rl.price_free import make_action_decoder, make_observation_encoder

    with _warns("observation_manager_params"), _warns("action_manager_params"):
        env = make_rl_env(n_steps=5, observation_manager_params={}, action_manager_params={})
    assert env.observation_space is not None
    with _warns("observation_manager"), _warns("action_manager"):
        menv = make_marl_env(n_agents=2, n_steps=5, observation_manager=make_observation_encoder, action_manager=make_action_decoder)
    assert menv.possible_agents


def test_selfplay_old_keywords():
    from scml.oneshot.rl.selfplay import make_selfplay_env, rl_competitor, selfplay_codec

    with _warns("observation_manager_params"):
        o, a = selfplay_codec(observation_manager_params={})
    with _warns("observation_manager"), _warns("action_manager"):
        env = make_selfplay_env(agents_per_level=(2, 2), n_steps=5, observation_manager=o, action_manager=a)
    assert env.possible_agents

    class _Model:
        def predict(self, obs, deterministic=True):
            return np.zeros(1), None

        def __call__(self, obs):
            return np.zeros(1)

    with _warns("observation_manager"), _warns("action_manager"):
        _, params = rl_competitor(_Model(), observation_manager=o, action_manager=a)
    assert set(params) >= {"observation_encoders", "action_decoders"}


def test_rl_agent_accepts_old_style_params():
    from scml.oneshot.rl import OneShotRLAgent
    from scml.oneshot.rl.price_free import default_single_price_codec

    fo, fa = default_single_price_codec()
    o, a = fo(), fa()
    with _warns("observation_managers"), _warns("action_managers"):
        agent = OneShotRLAgent(models=[lambda obs: obs], observation_managers=[o], action_managers=[a])
    assert agent._obs_encoders == [o] and agent._action_decoders == [a]
    with pytest.raises(TypeError, match="action_decoders"):
        OneShotRLAgent(models=[lambda obs: obs], observation_encoders=[o], action_managers=[a], action_decoders=[a])


def test_rl_agent_params_uses_new_keys():
    from scml.oneshot.rl.marl import rl_agent_params

    class _Model:
        def predict(self, obs, deterministic=True):
            return np.zeros(1), None

        def __call__(self, obs):
            return np.zeros(1)

    params = rl_agent_params(_Model())
    params = params[1] if isinstance(params, tuple) else params
    assert "observation_encoders" in params and "action_decoders" in params
    assert not {"observation_managers", "action_managers"} & set(params)


def test_greedy_policy_old_keyword():
    from scml.oneshot.rl import FlexibleObservationEncoder
    from scml.oneshot.rl.policies import greedy_policy

    o = FlexibleObservationEncoder(ANACOneShotContext())
    with pytest.raises(TypeError, match="obs_encoder"):
        greedy_policy(np.zeros(1), None, obs_encoder=o, obs_manager=o)  # type: ignore[arg-type]
    # the old keyword is mapped (then the policy itself rejects the missing AWI)
    with _warns("obs_manager"), pytest.raises(AssertionError):
        greedy_policy(np.zeros(1), None, obs_manager=o)  # type: ignore[arg-type]
