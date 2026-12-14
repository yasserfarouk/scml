"""SCML2020 agents in the 2024+ OneShot/Std worlds and negotiation requests that are rejected.

A negotiation request rejected by the partner must fail cleanly, not crash the world.

negmas returns a truthy ``NegotiationInfo`` without a mechanism when a partner rejects a
request. ``SCMLBaseWorld._request_negotiation`` used to assert that the mechanism existed,
so SCML2020 agents (run through ``OneShotSCML2020Adapter``) crashed 2024+ OneShot and Std
worlds whenever they requested negotiations.
"""

from __future__ import annotations

import pytest
from negmas import SAONegotiator
from negmas.sao import SAOController, SAOMechanism
from negmas.sao.controllers import ControlledSAONegotiator
from negmas.situated import NegotiationInfo

from scml.common import create_negotiator_keeping_defaults
from scml.oneshot.adapter import OneShotSCML2020Adapter
from scml.oneshot.agents import RandomOneShotAgent
from scml.oneshot.helper import AWIHelper
from scml.oneshot.sysagents import DefaultOneShotAdapter
from scml.oneshot.world import (
    SCML2024OneShotWorld,
    SCML2027OneShotWorld,
)
from scml.scml2020.agents import (
    DecentralizingAgent,
    DoNothingAgent,
    IndDecentralizingAgent,
    MarketAwareDecentralizingAgent,
    MarketAwareIndDecentralizingAgent,
    MarketAwareMovingRangeAgent,
    MovingRangeAgent,
)
from scml.scml2020.services.controllers import SyncController
from scml.std.agents import RandomStdAgent
from scml.std.world import SCML2024StdWorld, SCML2027StdWorld

N_STEPS = 5


@pytest.mark.parametrize("agent_type", [DecentralizingAgent, DoNothingAgent])
@pytest.mark.parametrize(
    "world_type,other",
    [
        (SCML2024OneShotWorld, RandomOneShotAgent),
        (SCML2027OneShotWorld, RandomOneShotAgent),
        (SCML2024StdWorld, RandomStdAgent),
        (SCML2027StdWorld, RandomStdAgent),
    ],
)
def test_scml2020_agent_in_new_worlds_does_not_crash(world_type, other, agent_type):
    """SCML2020 agents reject requests (``DoNothingAgent`` rejects all of them) and request negotiations themselves."""
    world = world_type(
        **world_type.generate(
            agent_types=[agent_type, other],
            n_steps=N_STEPS,
            n_processes=2,
            random_agent_types=False,
        ),
        construct_graphs=False,
    )
    world.run()
    assert world.current_step == N_STEPS


def _world_with_adapter():
    world = SCML2024OneShotWorld(
        **SCML2024OneShotWorld.generate(
            agent_types=[DecentralizingAgent, RandomOneShotAgent],
            n_steps=3,
            n_processes=2,
            random_agent_types=False,
        ),
        construct_graphs=False,
    )
    world.step()
    adapter = next(a for a in world.agents.values() if isinstance(a, OneShotSCML2020Adapter) and world.agent_suppliers[a.id])
    return world, adapter


def _rejected(world):
    def rejected(*args, caller=None, partners=(), annotation=None, issues=None, **kwargs):
        return NegotiationInfo(
            mechanism=None,
            partners=list(partners),
            annotation=annotation or {},
            issues=issues or [],
            requested_at=world.current_step,
            rejectors=[_ for _ in partners if _ is not caller],
            caller=caller,
        )

    return rejected


@pytest.mark.parametrize("rejection", ["no_mechanism", "none"])
def test_rejected_request_returns_failure(monkeypatch, rejection):
    world, adapter = _world_with_adapter()
    aid = adapter.id
    monkeypatch.setattr(
        world,
        "request_negotiation_about",
        _rejected(world) if rejection == "no_mechanism" else (lambda *args, **kwargs: None),
    )
    product = world.agent_profiles[aid].input_product
    partner = next(iter(world.agent_suppliers[aid]))
    before = dict(world._agent_negotiations[aid]["buy"])

    result = world._request_negotiation(agent_id=aid, product=product, partner=partner, negotiator=SAONegotiator(), is_buy=True)
    assert result is None
    assert world._agent_negotiations[aid]["buy"] == before

    # the AWI used by SCML2020 agents in OneShot/Std worlds reports the failure as False
    helper = adapter._obj.awi
    assert isinstance(helper, AWIHelper)
    assert (
        helper.request_negotiation(
            is_buy=True,
            product=product,
            quantity=1,
            unit_price=1,
            time=world.current_step,
            partner=partner,
            negotiator=SAONegotiator(),
        )
        is False
    )


def test_scml2020_awi_rejected_request_returns_false(monkeypatch):
    """The SCML2020 AWI reports a rejected request as failed and does not count it as a registered negotiation."""
    from scml.scml2020 import SCML2020World

    world = SCML2020World(
        **SCML2020World.generate(agent_types=[DecentralizingAgent, DoNothingAgent], n_steps=5),
        construct_graphs=False,
    )
    world.step()
    calls = []
    reject = _rejected(world)

    def rejected(*args, **kwargs):
        calls.append(kwargs)
        return reject(*args, **kwargs)

    monkeypatch.setattr(world, "request_negotiation_about", rejected)
    agent = next(a for a in world.agents.values() if isinstance(a, DecentralizingAgent) and a.awi.my_suppliers)
    awi = agent.awi
    partner = awi.my_suppliers[0]
    key = tuple(sorted([partner, agent.id]))
    before = world._registered_negs[key]
    assert not awi.request_negotiation(
        is_buy=True,
        product=awi.my_input_product,
        quantity=(1, 2),
        unit_price=(1, 2),
        time=(world.current_step + 1, world.current_step + 2),
        partner=partner,
        negotiator=SAONegotiator(),
    )
    assert calls, "the request did not reach the world"
    assert world._registered_negs[key] == before


@pytest.mark.parametrize("agent_type", [IndDecentralizingAgent, MarketAwareIndDecentralizingAgent])
@pytest.mark.parametrize(
    "world_type,other",
    [
        (SCML2024OneShotWorld, RandomOneShotAgent),
        (SCML2024StdWorld, RandomStdAgent),
    ],
)
def test_scml2020_agent_requesting_several_negotiations_with_a_partner(world_type, other, agent_type):
    """These agents request several negotiations with the same partner in one step."""
    world = world_type(
        **world_type.generate(agent_types=[agent_type, other], n_steps=N_STEPS, random_agent_types=False),
        construct_graphs=False,
    )
    world.run()
    assert world.current_step == N_STEPS


def test_oneshot_agent_rejects_a_second_negotiation_with_the_same_partner():
    """A OneShot agent keys its negotiators by partner: a second request must not replace the running negotiator."""
    world = SCML2024OneShotWorld(
        **SCML2024OneShotWorld.generate(agent_types=RandomOneShotAgent, n_steps=3, n_processes=2),
        construct_graphs=False,
    )
    world.step()
    adapter = next(a for a in world.agents.values() if isinstance(a, DefaultOneShotAdapter))
    agent = adapter._obj
    issues = world._current_issues[world.agent_profiles[adapter.id].output_product]
    running = agent.create_negotiator(ControlledSAONegotiator, id="partner", name="partner")
    assert SAOMechanism(issues=issues, n_steps=10).add(running) is not False
    assert running.nmi is not None and not running.nmi.state.ended
    stale = agent.create_negotiator(ControlledSAONegotiator, id="stale", name="stale")  # its request was rejected

    def respond(partner):
        return adapter._respond_to_negotiation_request(partner, [partner, adapter.id], issues, {}, None, None, None)

    assert respond("partner") is None
    assert agent.negotiators["partner"][0] is running
    # a negotiator that never joined a negotiation is replaced, as are new partners
    replacement = respond("stale")
    assert replacement is not None and replacement is not stale
    assert respond("another") is not None


@pytest.mark.parametrize("agent_type", [MovingRangeAgent, MarketAwareMovingRangeAgent, MarketAwareDecentralizingAgent])
@pytest.mark.parametrize(
    "world_type,other",
    [
        (SCML2024OneShotWorld, RandomOneShotAgent),
        (SCML2024StdWorld, RandomStdAgent),
    ],
)
def test_scml2020_agent_creating_negotiators_without_ids(world_type, other, agent_type):
    """These agents create negotiators without IDs in the controllers the world creates negotiators in."""
    world = world_type(
        **world_type.generate(agent_types=[agent_type, other], n_steps=N_STEPS, random_agent_types=False),
        construct_graphs=False,
    )
    world.run()
    assert world.current_step == N_STEPS


def test_creating_a_negotiator_with_an_id_keeps_the_controller_defaults():
    controller = SyncController(is_seller=True, parent=None)
    assert create_negotiator_keeping_defaults(controller, ControlledSAONegotiator, name="partner", id="partner").id == "partner"
    assert controller.create_negotiator().id != "partner"


def test_world_requests_keep_the_requesting_controller_defaults():
    """The world creates the requester's negotiators (one per partner) in its controller, an SCML2020 agent's one here."""
    world, adapter = _world_with_adapter()
    controller = SyncController(is_seller=False, parent=None)
    world._request_negotiations(adapter.id, controller=controller)
    partners = set(world.agent_suppliers[adapter.id]) | set(world.agent_consumers[adapter.id])
    assert controller.create_negotiator().id not in partners


def test_sync_controller_counter_all_with_no_offers():
    """negmas calls counter_all with no offers when every offer came from a negotiation that ended meanwhile."""
    assert SyncController(is_seller=True, parent=None).counter_all({}, {}) == {}


def test_scml2020_adapter_forwards_accepted_requests_as_accepted(monkeypatch):
    world, adapter = _world_with_adapter()
    calls = []
    monkeypatch.setattr(adapter._obj, "on_neg_request_accepted", lambda *args: calls.append(("accepted", args)))
    monkeypatch.setattr(adapter._obj, "on_neg_request_rejected", lambda *args: calls.append(("rejected", args)))
    mechanism = object()
    adapter.on_neg_request_accepted("req", mechanism)
    adapter.on_neg_request_rejected("req2", ["partner"])
    assert calls == [("accepted", ("req", mechanism)), ("rejected", ("req2", ["partner"]))]


def test_scml2020_awi_request_negotiations_counts_each_negotiation_once(monkeypatch):
    from scml.scml2020 import SCML2020World

    world = SCML2020World(
        **SCML2020World.generate(agent_types=[DecentralizingAgent], n_steps=5),
        construct_graphs=False,
    )
    world.step()

    def accepted(*args, caller=None, partners=(), annotation=None, issues=None, **kwargs):
        return NegotiationInfo(
            mechanism=object(),
            partners=list(partners),
            annotation=annotation or {},
            issues=issues or [],
            requested_at=world.current_step,
            caller=caller,
        )

    monkeypatch.setattr(world, "request_negotiation_about", accepted)
    agent = next(a for a in world.agents.values() if isinstance(a, DecentralizingAgent) and a.awi.my_input_product > 0)
    awi = agent.awi
    partners = list(awi.my_suppliers)
    assert partners
    before = {p: world.negs_between(p, agent.id) for p in partners}
    assert awi.request_negotiations(
        is_buy=True,
        product=awi.my_input_product,
        quantity=(1, 2),
        unit_price=(1, 2),
        time=(world.current_step + 1, world.current_step + 2),
        controller=SAOController(),
        partners=partners,
    )
    assert {p: world.negs_between(p, agent.id) - before[p] for p in partners} == dict.fromkeys(partners, 1)
