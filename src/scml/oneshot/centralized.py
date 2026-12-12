"""Centralized control: one controller object decides for every factory in a world.

A *centralized* world is a world in which every factory runs a thin proxy agent
(`CentralizedProxy`) and all proxies forward every decision to one shared
`CentralizedController`. The controller sees every factory's state and decides
for all of them jointly.

Interface (what the controller observes and decides, and when):

- **Observes**: the `OneShotAWI` of every factory (`controller.awis`), giving each
  factory's profile, exogenous contracts, current negotiations (issues, partners),
  balance, inventory, and the public bulletin-board information. It also receives
  every negotiation event of every factory (offers, agreements, failures).
- **Decides**: for every factory, its first proposals (`first_proposals`) and its
  responses to all offers it currently faces (`counter_all`), exactly like a
  `OneShotSyncAgent` but with the factory id as the first argument.
- **Timing** (per simulation step / day):

  1. `init()` once, after every factory's `init` (step 0).
  2. `before_step()` once per day, after every factory's `before_step`. All
     negotiations of the day already exist and no offer has been exchanged yet:
     this is where a joint plan for all factories should be computed.
  3. Negotiation rounds: all negotiations advance in lockstep. In each round,
     `first_proposals(factory)` / `counter_all(factory, offers, states)` are called
     once per factory that has to act. Calls for different factories in the same
     round are sequential (in an unspecified order): the controller cannot see
     offers that a factory will receive later in the same round, but it can use
     everything it decided earlier (its own plan) to stay consistent.
     A negotiation between two controlled factories is still an alternating
     offers negotiation between two proxies; a consistent controller simply
     proposes the same agreement on both sides.
  4. `on_negotiation_success(factory, contract, mechanism)` /
     `on_negotiation_failure(factory, partners, annotation, mechanism, state)`.
  5. `step()` once per day, after every factory's `step` (end of day).

Usage:

    >>> from scml.oneshot import SCML2024OneShotWorld
    >>> from scml.oneshot.centralized import ChainPlannerController
    >>> world = SCML2024OneShotWorld.centralized(ChainPlannerController(), n_steps=5)
    >>> world.run()

Remarks:
    - The controller instance is attached to the proxies *after* the world is
      created (`CentralizedController.attach`) because world creation deep-copies
      agent parameters; this keeps configs free of live objects (serializable).
    - Proxies of a world that was never attached raise a clear error on first use.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from negmas import SAONMI, Contract, Outcome, ResponseType, SAOResponse, SAOState

from scml.oneshot.agent import OneShotSyncAgent
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE

if TYPE_CHECKING:
    from scml.oneshot.awi import OneShotAWI
    from scml.oneshot.world import SCMLBaseWorld

__all__ = [
    "CentralizedController",
    "CentralizedProxy",
    "ChainPlannerController",
]


class CentralizedProxy(OneShotSyncAgent):
    """A factory agent that forwards all its decisions to a shared `CentralizedController`.

    Every factory of a centralized world runs one proxy. Proxies hold no strategy:
    they forward their callbacks (with their own id) to `controller`.

    Remarks:
        - Proxies must be attached to a controller (`CentralizedController.attach`)
          before the world runs.
        - The same class works in OneShot and Std worlds.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._controller: CentralizedController | None = None

    @property
    def controller(self) -> CentralizedController:
        if self._controller is None:
            raise ValueError(
                f"{self.__class__.__name__} ({self.id}) is not attached to a controller. Call "
                "`controller.attach(world)` before running the world (or use `World.centralized`)."
            )
        return self._controller

    def init(self):
        super().init()
        self.controller._proxy_init(self)

    def before_step(self):
        super().before_step()
        self.controller._proxy_before_step(self)

    def step(self):
        super().step()
        self.controller._proxy_step(self)

    def first_proposals(self) -> dict[str, Outcome | None]:
        return self.controller.first_proposals(self.id)

    def counter_all(self, offers: dict[str, Outcome | None], states: dict[str, SAOState]) -> dict[str, SAOResponse]:
        return self.controller.counter_all(self.id, offers, states)

    def on_negotiation_success(self, contract: Contract, mechanism: SAONMI) -> None:
        super().on_negotiation_success(contract, mechanism)
        self.controller.on_negotiation_success(self.id, contract, mechanism)

    def on_negotiation_failure(self, partners: list[str], annotation: dict[str, Any], mechanism: SAONMI, state: SAOState) -> None:
        super().on_negotiation_failure(partners, annotation, mechanism, state)
        self.controller.on_negotiation_failure(self.id, partners, annotation, mechanism, state)


class CentralizedController(ABC):
    """One decision maker for all factories of a world (see the module docstring for the interface and timing).

    Subclass it and implement `first_proposals` and `counter_all`; optionally override
    `init`, `before_step`, `step`, `on_negotiation_success` and `on_negotiation_failure`.

    Attributes:
        proxies: Maps factory (agent) ids to their proxies.
        world: The world this controller is attached to.
    """

    def __init__(self) -> None:
        self.proxies: dict[str, CentralizedProxy] = {}
        self.world: SCMLBaseWorld | None = None
        self._init_done: set[str] = set()
        self._before_done: set[str] = set()
        self._step_done: set[str] = set()

    # ---------------------------------------------------------------- properties
    @property
    def factories(self) -> list[str]:
        """Ids of all controlled factories (agents), in the world's order."""
        return list(self.proxies.keys())

    @property
    def awis(self) -> dict[str, OneShotAWI]:
        """The AWI of every controlled factory."""
        return {fid: p.awi for fid, p in self.proxies.items()}

    def awi(self, factory: str) -> OneShotAWI:
        """The AWI of one factory."""
        return self.proxies[factory].awi

    def factories_at(self, level: int) -> list[str]:
        """Ids of the controlled factories at a production level."""
        return [fid for fid, p in self.proxies.items() if p.awi.level == level]

    # ------------------------------------------------------------------- wiring
    def attach(self, world: SCMLBaseWorld, require_all: bool = True) -> CentralizedController:
        """Attaches this controller to every `CentralizedProxy` in the world.

        Args:
            world: The world (not yet run).
            require_all: If `True`, raise a `ValueError` unless every factory runs a `CentralizedProxy`.

        Returns:
            The controller itself.
        """
        if self.world is not None and self.world is not world:
            raise ValueError("This controller is already attached to another world")
        proxies, others = {}, []
        for aid in world.non_system_agent_ids:
            obj = world.agents[aid]._obj  # type: ignore
            if isinstance(obj, CentralizedProxy):
                proxies[aid] = obj
            else:
                others.append(aid)
        if not proxies:
            raise ValueError("The world has no CentralizedProxy agents to control")
        if require_all and others:
            raise ValueError(f"Factories {others} are not controlled by a CentralizedProxy (pass require_all=False to allow this)")
        for proxy in proxies.values():
            if proxy._controller is not None and proxy._controller is not self:
                raise ValueError(f"Proxy {proxy.id} is already attached to another controller")
            proxy._controller = self
        self.proxies = proxies
        self.world = world
        return self

    def _proxy_init(self, proxy: CentralizedProxy) -> None:
        self._init_done.add(proxy.id)
        if len(self._init_done) == len(self.proxies):
            self.init()

    def _proxy_before_step(self, proxy: CentralizedProxy) -> None:
        self._before_done.add(proxy.id)
        if len(self._before_done) == len(self.proxies):
            self._before_done = set()
            self.before_step()

    def _proxy_step(self, proxy: CentralizedProxy) -> None:
        self._step_done.add(proxy.id)
        if len(self._step_done) == len(self.proxies):
            self._step_done = set()
            self.step()

    # -------------------------------------------------------------------- hooks
    def init(self) -> None:
        """Called once after every factory is initialized."""
        return None

    def before_step(self) -> None:
        """Called once per day after every factory's `before_step` (negotiations exist, no offers yet)."""
        return None

    def step(self) -> None:
        """Called once per day after every factory's `step` (end of the day)."""
        return None

    def on_negotiation_success(self, factory: str, contract: Contract, mechanism: SAONMI) -> None:
        """Called when a negotiation of `factory` ends with an agreement."""
        return None

    def on_negotiation_failure(
        self,
        factory: str,
        partners: list[str],
        annotation: dict[str, Any],
        mechanism: SAONMI,
        state: SAOState,
    ) -> None:
        """Called when a negotiation of `factory` ends without agreement."""
        return None

    @abstractmethod
    def first_proposals(self, factory: str) -> dict[str, Outcome | None]:
        """First proposals of `factory`: maps each partner id to an offer (or `None`)."""

    @abstractmethod
    def counter_all(self, factory: str, offers: dict[str, Outcome | None], states: dict[str, SAOState]) -> dict[str, SAOResponse]:
        """Responses of `factory` to the offers it faces (partner id -> `SAOResponse`, never WAIT)."""


class ChainPlannerController(CentralizedController):
    """A simple central planner that routes exogenous supply down the chain to exogenous demand.

    At the start of every day it computes a joint plan of how many units each factory
    sells to each of its consumers today:

    1. The total flow is the smallest of: the exogenous supply of the first level (capped
       by its lines), the production capacity (lines) of every level, and the exogenous
       demand of the last level (capped by its lines).
    2. At every level the flow is split greedily among the factories (each up to its
       capacity, and at the ends up to its exogenous quantity), then matched greedily
       between adjacent levels, respecting the quantity range of each negotiation.

    In negotiations it proposes exactly the planned agreement (quantity, earliest
    delivery time, mid-range price) and accepts an offer if and only if it equals the
    plan. Pairs with nothing planned end their negotiation. Since both sides of an
    internal negotiation follow the same plan, planned agreements are reached at once.

    Remarks:
        - Internal prices only move money between controlled factories; the price is
          the middle of the negotiation's price range.
        - It is a baseline that ignores inventory (Std), costs and future days.
        - Partners that are not controlled (mixed worlds) are never traded with.
    """

    def __init__(self) -> None:
        super().__init__()
        self.plan: dict[tuple[str, str], int] = {}

    def before_step(self) -> None:
        self.plan = self._make_plan()

    def _make_plan(self) -> dict[tuple[str, str], int]:
        awis = self.awis
        if not awis:
            return {}
        n_levels = max(a.n_processes for a in awis.values())
        levels = {k: self.factories_at(k) for k in range(n_levels)}
        if any(not levels[k] for k in range(n_levels)):
            return {}
        cap: dict[str, int] = {}
        for fid, a in awis.items():
            c = a.n_lines
            if a.is_first_level:
                c = min(c, a.current_exogenous_input_quantity)
            if a.is_last_level:
                c = min(c, a.current_exogenous_output_quantity)
            cap[fid] = max(0, int(c))
        flow = min(sum(cap[f] for f in levels[k]) for k in range(n_levels))
        # how much each factory processes today
        amount: dict[str, int] = {}
        for k in range(n_levels):
            remaining = flow
            for fid in levels[k]:
                q = min(cap[fid], remaining)
                amount[fid] = q
                remaining -= q
        plan: dict[tuple[str, str], int] = {}
        for k in range(n_levels - 1):
            sellers = {f: amount[f] for f in levels[k]}
            buyers = {f: amount[f] for f in levels[k + 1]}
            for s in sellers:
                for b in buyers:
                    if sellers[s] <= 0:
                        break
                    if buyers[b] <= 0:
                        continue
                    nmi = awis[s].current_nmis.get(b)
                    if nmi is None:
                        continue
                    qmax = nmi.issues[QUANTITY].max_value
                    q = min(sellers[s], buyers[b], qmax)
                    if q <= 0:
                        continue
                    plan[(s, b)] = q
                    sellers[s] -= q
                    buyers[b] -= q
        return plan

    def _planned_offer(self, factory: str, partner: str) -> Outcome | None:
        awi = self.awi(factory)
        pair = (factory, partner) if partner in awi.my_consumers else (partner, factory)
        q = self.plan.get(pair, 0)
        if q <= 0:
            return None
        nmi = awi.current_nmis.get(partner)
        if nmi is None:
            return None
        issues = nmi.issues
        q = max(int(issues[QUANTITY].min_value), q)
        t = int(issues[TIME].min_value)
        p = int((issues[UNIT_PRICE].min_value + issues[UNIT_PRICE].max_value) // 2)
        offer = [0, 0, 0]
        offer[QUANTITY], offer[TIME], offer[UNIT_PRICE] = q, t, p
        return tuple(offer)

    def first_proposals(self, factory: str) -> dict[str, Outcome | None]:
        proxy = self.proxies[factory]
        return {partner: self._planned_offer(factory, partner) for partner in proxy.negotiators}

    def counter_all(self, factory: str, offers: dict[str, Outcome | None], states: dict[str, SAOState]) -> dict[str, SAOResponse]:
        responses = {}
        for partner, offer in offers.items():
            planned = self._planned_offer(factory, partner)
            if planned is None:
                responses[partner] = SAOResponse(ResponseType.END_NEGOTIATION, None)
            elif offer is not None and tuple(offer) == planned:
                responses[partner] = SAOResponse(ResponseType.ACCEPT_OFFER, offer)
            else:
                responses[partner] = SAOResponse(ResponseType.REJECT_OFFER, planned)
        return responses
