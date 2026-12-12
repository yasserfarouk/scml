import numpy as np
import pytest
from negmas.gb.common import ResponseType

from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents.rand import NiceAgent
from scml.oneshot.context import (
    ANACOneShotContext,
    ConsumerContext,
    LimitedPartnerNumbersOneShotContext,
    SupplierContext,
)
from scml.oneshot.rl.action import FlexibleActionManager
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.env import OneShotEnv
from scml.oneshot.rl.observation import FlexibleObservationManager
from scml.oneshot.rl.price_free import (
    PriceFreeActionManager,
    PriceFreeObservationManager,
    make_action_manager,
    make_observation_manager,
    single_prices,
)
from scml.oneshot.rl.single_price import (
    RULESET,
    is_single_price_context,
    is_single_price_world,
    make_single_price_context,
    single_price_value,
)

CONTEXTS = [ANACOneShotContext, LimitedPartnerNumbersOneShotContext, SupplierContext, ConsumerContext]


def test_ruleset_version_is_recorded():
    assert RULESET.startswith("oneshot-2027")


@pytest.mark.parametrize("p,v", [(0.2, 1), (1.4, 1), (16.5, 16), (16.51, 17), (17.0, 17), (29.49, 29)])
def test_single_price_value(p, v):
    assert single_price_value(p) == v


@pytest.mark.parametrize("context_type", CONTEXTS)
def test_single_price_context_gives_one_price_every_day(context_type):
    context = make_single_price_context(context_type)
    assert is_single_price_context(context)
    assert not is_single_price_context(context_type())
    world, _ = context.generate(types=(NiceAgent,))
    for _ in range(10):
        # the day's issues are created at the start of the step, from the trading prices at that time
        prices = np.asarray(world.trading_prices).copy()
        if not world.step():
            break
        assert is_single_price_world(world)
        for product, issues in enumerate(world._current_issues):
            if not issues or product == 0:  # product 0 (raw material) is never negotiated
                continue
            assert issues[2].min_value == single_price_value(prices[product])


@pytest.mark.parametrize("context_type", CONTEXTS)
def test_factories_select_managers_by_context(context_type):
    single = make_single_price_context(context_type)
    assert type(make_observation_manager(single)) is PriceFreeObservationManager
    assert type(make_action_manager(single)) is PriceFreeActionManager
    old = context_type()
    assert type(make_observation_manager(old)) is FlexibleObservationManager
    assert type(make_action_manager(old)) is FlexibleActionManager


def _env(context_type, continuous, extra_checks=True):
    context = make_single_price_context(context_type)
    return OneShotEnv(
        action_manager=make_action_manager(context, continuous=continuous),
        observation_manager=make_observation_manager(context, continuous=continuous, extra_checks=extra_checks),
        context=context,
    )


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("context_type", [ANACOneShotContext, SupplierContext])
def test_price_free_env_runs_and_observations_are_in_space(context_type, continuous):
    env = _env(context_type, continuous)
    om, am = env._obs_manager, env._action_manager
    # no price: one value per partner in actions and in each offer block of the observation
    assert env.action_space.shape == (am.n_partners,)
    assert env.observation_space.shape == (om.n_partners * (1 + om.n_past_received_offers) + 10,)
    obs, _ = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    for _ in range(100):
        obs, reward, terminated, _, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated:
            obs, _ = env.reset()


def test_price_free_decode_semantics():
    env = _env(SupplierContext, False)
    env.reset(seed=5)
    awi = env._agent.awi
    am: PriceFreeActionManager = env._action_manager  # type: ignore
    pin, pout = single_prices(awi)
    groups = am.n_partners
    # zero ends every negotiation
    responses = am.decode(awi, np.zeros(groups, dtype=np.int64))
    assert responses and all(r.response == ResponseType.END_NEGOTIATION for r in responses.values())
    # positive quantities are offers at the single price, today
    responses = am.decode(awi, np.full(groups, 3, dtype=np.int64))
    for partner, r in responses.items():
        assert r.outcome is not None
        assert r.outcome[1] == awi.current_step
        assert r.outcome[2] == (pin if partner in awi.my_suppliers else pout)
    # encode inverts decode (one partner per group)
    action = np.arange(1, groups + 1, dtype=np.int64) % (am.max_quantity + 1)
    action[action == 0] = 1
    decoded = am.decode(awi, action)
    if all(len(_) == 1 for _ in [awi.my_consumers]) and len(decoded) == groups:
        assert np.array_equal(am.encode(awi, decoded), action)


def test_price_free_accepts_matching_offers():
    env = _env(SupplierContext, False)
    env.reset(seed=7)
    offers = {}
    for _ in range(40):
        awi = env._agent.awi
        offers = awi.current_offers
        if offers:
            break
        env.step(env.action_space.sample())
    awi = env._agent.awi
    am: PriceFreeActionManager = env._action_manager  # type: ignore
    groups = am.n_suppliers  # suppliers have no suppliers: consumer groups follow
    consumers = awi.my_consumers
    assert offers, "no offers received"
    action = np.zeros(am.n_partners, dtype=np.int64)
    expected = set()
    for i, c in enumerate(consumers[: am.n_consumers]):
        if c in offers:
            action[groups + i] = offers[c][0]
            expected.add(c)
    responses = am.decode(awi, action)
    accepted = {c for c in expected if responses[c].response == ResponseType.ACCEPT_OFFER}
    assert expected
    if len(consumers) <= am.n_consumers:  # one consumer per group: the offered quantity is the partner's
        assert accepted == expected


def test_price_free_managers_refuse_multi_price_worlds():
    context = ANACOneShotContext()  # 2024 rules: two prices per negotiation
    env = OneShotEnv(
        action_manager=PriceFreeActionManager(context=context),
        observation_manager=PriceFreeObservationManager(context=context),
        context=context,
    )
    with pytest.raises(ValueError):
        env.reset(seed=1)


def test_offer_history_starts_empty_every_episode():
    context = make_single_price_context(SupplierContext)
    om = make_observation_manager(context, n_past_received_offers=2)
    env = OneShotEnv(action_manager=make_action_manager(context), observation_manager=om, context=context)
    env.reset(seed=1)
    for _ in range(30):
        env.step(env.action_space.sample())
    obs, _ = env.reset(seed=2)
    n = om.n_partners
    assert not np.any(obs[n : n * 3])


@pytest.mark.parametrize("context_type", [SupplierContext, ConsumerContext])
def test_deployed_rl_agent_uses_price_free_managers(context_type):
    context = make_single_price_context(context_type, n_steps=10)
    om, am = make_observation_manager(context), make_action_manager(context)
    ospace, aspace = om.make_space(), am.make_space()
    seen, decoded_prices = [], set()

    def model(obs):
        seen.append(ospace.contains(obs))
        return np.full(aspace.shape, 2)

    world, (agent,) = context.generate(
        types=(OneShotRLAgent,), params=({"models": [model], "observation_managers": [om], "action_managers": [am]},)
    )
    world.run()
    assert not agent.has_no_valid_model()
    assert seen and all(seen)
    for c in world.saved_contracts:
        if agent.id in c["partners"]:
            decoded_prices.add(c["unit_price"])
    assert decoded_prices


def test_native_single_price_parameter_is_detected():
    """Once the 2027 world accepts ``single_price`` natively, contexts use it instead of the override."""
    from scml.oneshot.world import SCML2024OneShotWorld, SCML2027OneShotWorld

    class Native2027(SCML2027OneShotWorld):
        def __init__(self, *args, single_price: bool = False, **kwargs):
            super().__init__(*args, **kwargs)

    class Native2024(SCML2024OneShotWorld):
        def __init__(self, *args, single_price: bool = False, **kwargs):
            super().__init__(*args, **kwargs)

    context = ANACOneShotContext(year=2027)
    object.__setattr__(context, "world_type", Native2027)
    assert is_single_price_context(context)
    object.__setattr__(context, "world_params", {"single_price": False})
    assert not is_single_price_context(context)
    old = ANACOneShotContext()
    object.__setattr__(old, "world_type", Native2024)
    assert not is_single_price_context(old)


def test_deployed_rl_agent_defaults_to_price_free_managers_in_single_price_worlds():
    context = make_single_price_context(ANACOneShotContext, n_steps=20)  # the default context needs >= 20 days
    # the managers one would train with for the default ANAC 2027 context
    train_context = make_single_price_context(ANACOneShotContext)
    train_om, train_am = make_observation_manager(train_context), make_action_manager(train_context)
    holder, n_same = [], [0, 0]

    def model(obs):
        # a training-side manager encoding the same awi in lock-step must give the same observation
        n_same[0] += int(np.array_equal(obs, train_om.encode(holder[0].awi)))
        n_same[1] += 1
        return np.full(train_am.make_space().shape, 2)

    world, (agent,) = context.generate(types=(OneShotRLAgent,), params=({"models": [model]},))
    holder.append(agent)
    world.step()  # init: managers chosen
    assert not agent.has_no_valid_model()
    om, am = agent._obs_managers[0], agent._action_managers[0]
    assert type(om) is PriceFreeObservationManager and type(am) is PriceFreeActionManager
    assert om.make_space() == train_om.make_space() and am.make_space() == train_am.make_space()
    world.run()
    assert n_same[1] > 0 and n_same[0] == n_same[1]


def test_deployed_rl_agent_keeps_old_defaults_in_multi_price_worlds():
    context = ANACOneShotContext(n_steps=5)  # 2024 rules
    om = FlexibleObservationManager(context=ANACOneShotContext())
    space = FlexibleActionManager(ANACOneShotContext()).make_space()

    world, (agent,) = context.generate(
        types=(OneShotRLAgent,), params=({"models": [lambda obs: space.sample()], "observation_managers": [om]},)
    )
    world.step()
    am = agent._action_managers[0]
    assert type(am) is FlexibleActionManager and type(am.context) is ANACOneShotContext and am.context.year == 2024
    assert type(agent._obs_managers[0]) is FlexibleObservationManager  # (agent params are copied by the world)
    # without observation managers there is no usable model in a multi-price world (today's behaviour)
    world2, (agent2,) = context.generate(types=(OneShotRLAgent,), params=({"models": [lambda obs: space.sample()]},))
    world2.step()
    assert agent2.has_no_valid_model()


class _ForeignAgent(OneShotAgent):
    """An agent type unknown to the contexts (like a competitor in a tournament)."""

    def propose(self, negotiator_id, state):
        return None

    def respond(self, negotiator_id, state, source=None):
        return ResponseType.END_NEGOTIATION


def test_default_managers_run_the_model_next_to_unknown_agent_types():
    from scml.oneshot.agents import GreedyOneShotAgent

    context = make_single_price_context(ANACOneShotContext, n_steps=20)
    shape = make_action_manager(make_single_price_context(ANACOneShotContext)).make_space().shape
    config = context.world_type.replace_agents(context.make_config(), (GreedyOneShotAgent,), (_ForeignAgent,), ({},))
    config = context.world_type.replace_agents(
        config, context.placeholder_types, (OneShotRLAgent,), ({"models": [lambda obs: np.full(shape, 2)]},)
    )
    world = context.world_type(**(context.world_params | config), one_offer_per_step=False)
    assert any(isinstance(a._obj, _ForeignAgent) for a in world.agents.values())
    (agent,) = [a._obj for a in world.agents.values() if isinstance(a._obj, OneShotRLAgent)]
    world.step()
    assert not agent.has_no_valid_model()


def test_default_action_manager_follows_a_given_price_aware_observation_manager():
    context = make_single_price_context(ANACOneShotContext, n_steps=20)
    om = FlexibleObservationManager(context=ANACOneShotContext())
    old_space = FlexibleActionManager(ANACOneShotContext()).make_space()
    world, (agent,) = context.generate(
        types=(OneShotRLAgent,), params=({"models": [lambda obs: np.zeros(old_space.shape, dtype=np.int64)], "observation_managers": [om]},)
    )
    world.step()
    assert type(agent._obs_managers[0]) is FlexibleObservationManager
    assert type(agent._action_managers[0]) is FlexibleActionManager
