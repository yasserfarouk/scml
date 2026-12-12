"""Writing your own centralized controller.

A `CentralizedController` sees every factory (`self.awis`) and answers, for each factory, the
calls a `OneShotSyncAgent` would get (`first_proposals(factory)`, `counter_all(factory, offers,
states)`). `before_step()` runs once a day after all negotiations of the day were created and
before any offer: compute the joint plan there.

This controller accepts any offer whose quantity does not exceed what the *buyer* factory
still needs today (computed jointly for all factories) and otherwise counters with that
quantity at the middle of the price range.

Run:
    python examples/placement/custom_controller.py
"""

from __future__ import annotations

from negmas import ResponseType, SAOResponse

from scml.oneshot import QUANTITY, TIME, UNIT_PRICE, SCML2024OneShotWorld
from scml.oneshot.centralized import CentralizedController
from scml.placement import all_factories_metrics
from scml.std import SCML2024StdWorld


class NeedsController(CentralizedController):
    def before_step(self):
        # joint view: how much every factory still needs to buy today
        self.needs = {fid: max(0, a.needed_supplies) for fid, a in self.awis.items()}

    def _offer(self, factory, partner, q):
        nmi = self.awi(factory).current_nmis[partner]
        issues = nmi.issues
        offer = [0, 0, 0]
        offer[QUANTITY] = max(int(issues[QUANTITY].min_value), min(int(issues[QUANTITY].max_value), q))
        offer[TIME] = int(issues[TIME].min_value)
        offer[UNIT_PRICE] = int((issues[UNIT_PRICE].min_value + issues[UNIT_PRICE].max_value) // 2)
        return tuple(offer)

    def _buyer(self, factory, partner):
        return partner if partner in self.awi(factory).my_consumers else factory

    def first_proposals(self, factory):
        out = {}
        for partner in self.proxies[factory].negotiators:
            q = self.needs.get(self._buyer(factory, partner), 0)
            out[partner] = self._offer(factory, partner, q) if q > 0 else None
        return out

    def counter_all(self, factory, offers, states):
        responses = {}
        for partner, offer in offers.items():
            buyer = self._buyer(factory, partner)
            need = self.needs.get(buyer, 0)
            if need <= 0:
                responses[partner] = SAOResponse(ResponseType.END_NEGOTIATION, None)
            elif offer is not None and offer[QUANTITY] <= need:
                self.needs[buyer] = need - offer[QUANTITY]
                responses[partner] = SAOResponse(ResponseType.ACCEPT_OFFER, offer)
            else:
                responses[partner] = SAOResponse(ResponseType.REJECT_OFFER, self._offer(factory, partner, need))
        return responses


def main(n_steps: int = 10):
    results = {}
    for world_type in (SCML2024OneShotWorld, SCML2024StdWorld):
        world = world_type.centralized(NeedsController(), n_steps=n_steps)
        world.run()
        m = all_factories_metrics(world)
        results[world_type.__name__] = m
        print(world_type.__name__, {k: round(m[k], 2) for k in ("total_profit", "n_negotiated_contracts", "shortfall_quantity")})
    return results


if __name__ == "__main__":
    main()
