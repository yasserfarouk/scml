"""An agent that treats all its negotiations as one big negotiation."""

from __future__ import annotations

import random
from typing import Any

from negmas import Outcome, ResponseType, SAOMechanism, SAONegotiator, SAOResponse, SAOState, make_issue, make_os
from negmas.preferences import MappingUtilityFunction
from negmas.sao import BoulwareTBNegotiator, RandomNegotiator

from scml.oneshot.agent import OneShotSyncAgent
from scml.oneshot.common import QUANTITY, UNIT_PRICE

__all__ = ["JointNegotiationOneShotAgent"]

Offers = dict[str, Outcome]
"""An offer for (or from) each partner."""

MAX_OUTCOMES = 500_000
"""The largest joint outcome space `JointNegotiationOneShotAgent` negotiates in."""


class JointNegotiationOneShotAgent(OneShotSyncAgent):
    """
    An agent that treats its negotiations as one big negotiation, so that any negmas negotiator can play OneShot.

    Args:
        negotiator_type: The negmas negotiator that conducts the big negotiation.
        negotiator_params: Parameters of the negotiator.
        mid_price_time: Relative negotiation time from which prices between the best and the worst are accepted.
        worst_price_time: Relative negotiation time from which any price is accepted.
        extra_quantity_time: Relative negotiation time from which an offer of more than the agent needs is accepted if
                             its utility is higher than that of not having it.

    Remarks:
        - Every day the agent runs a side negotiation between the negotiator and all the partners together. An outcome
          is a quantity and a price for every partner: ((10 + 1) * 3) ** 3 = 35,937 outcomes in SCML 2027. Its utility is
          the agent's utility for all these offers together (a quantity of 0 means no offer).
        - The offers received from the partners are one offer in this negotiation. If the negotiator accepts it, the
          agent accepts all of them. Otherwise, it accepts the offers that are good for it (see `acceptable_offers`) and sends the
          negotiator's counter offer to the other partners.
        - When some partners agree or leave, a new side negotiation starts between a new negotiator of the same type and
          the remaining partners. It is limited to the remaining rounds and its utilities include today's agreements.
        - The default parameters were tested using hyper-parameter tuning on the builtin agents.
        - It is designed for SCML 2027: worlds with more than `MAX_OUTCOMES` joint outcomes are not supported.
    """

    def __init__(
        self,
        *args,
        negotiator_type: type[SAONegotiator] = BoulwareTBNegotiator,
        negotiator_params: dict[str, Any] | None = None,
        mid_price_time: float = 0.0,
        worst_price_time: float = 2 / 3,
        extra_quantity_time: float = 0.9,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.negotiator_type = negotiator_type
        self.negotiator_params = negotiator_params or {}
        self.mid_price_time = mid_price_time
        self.worst_price_time = worst_price_time
        self.extra_quantity_time = extra_quantity_time

    def before_step(self):
        super().before_step()
        self._mechanism: SAOMechanism | None = None  # the current side negotiation
        self._joint_partners: list[str] = []  # and the partners in it

    def first_proposals(self) -> dict[str, Outcome | None]:
        proposals = dict.fromkeys(self.negotiators)  # None ends the negotiation
        partners, needs = self._partners(), self._needs()
        if needs <= 0 or all(self.get_nmi(k).state.current_offer is not None for k in partners):
            return proposals  # I need nothing or the partners started (these proposals are then never sent)
        self._start(partners, needs, i_start=True)
        return proposals | self._my_offers(self._mechanism.step())

    def counter_all(self, offers, states) -> dict[str, SAOResponse]:
        responses = {k: SAOResponse(ResponseType.END_NEGOTIATION, None) for k in self.negotiators}
        partners, needs = self._partners(), self._needs()
        t = min(s.relative_time for s in states.values())
        accepted: Offers = {}
        while partners and needs > 0:
            if partners != self._joint_partners:
                self._start(partners, needs, i_start=False, accepted=accepted)

            # tell the negotiator what the partners offered, as one offer, and get its reply
            received = {k: offers[k] for k in partners if k in offers}
            self._mechanism.step({self._others.id: SAOResponse(ResponseType.REJECT_OFFER, self._join(received))})
            state = self._mechanism.step()
            if state.agreement is not None:
                accepted |= received
                break

            # it rejected: accept what is good for me and negotiate again with the others, or send its offer if nothing is
            good = self.acceptable_offers(received, needs, t, accepted)
            if not good:
                responses |= {k: SAOResponse(ResponseType.REJECT_OFFER, offer) for k, offer in self._my_offers(state).items()}
                break
            accepted |= good
            needs -= sum(offer[QUANTITY] for offer in good.values())
            partners = [k for k in partners if k not in good]
        return responses | {k: SAOResponse(ResponseType.ACCEPT_OFFER, offer) for k, offer in accepted.items()}

    def acceptable_offers(self, offers: Offers, needs: int, t: float, accepted: Offers | None = None) -> Offers:
        """
        The offers to accept at relative time `t` when the negotiator does not accept all of them.

        Args:
            offers: The offers to choose from.
            needs: The quantity I still need.
            t: Relative negotiation time.
            accepted: Offers I am already accepting.

        Remarks:
            - Goes from the best price to the worst and accepts every offer that has a good enough price now and increases
              my utility.
            - Good enough prices are the best price at the start, middle prices from `mid_price_time` and any price from
              `worst_price_time`.
            - Getting more than I need may still be better than getting too little. Such offers are accepted from
              `extra_quantity_time`.
        """
        issue, accepted = self._issues[UNIT_PRICE], dict(accepted or {})
        best, worst = (issue.max_value, issue.min_value) if self._selling else (issue.min_value, issue.max_value)
        chosen, utility = {}, self._utility(accepted)
        for partner, offer in sorted(offers.items(), key=lambda x: abs(x[1][UNIT_PRICE] - best)):
            quantity, price = offer[QUANTITY], offer[UNIT_PRICE]
            accepted_from = 0 if price == best else self.worst_price_time if price == worst else self.mid_price_time
            if quantity > needs:
                accepted_from = max(accepted_from, self.extra_quantity_time)
            with_offer = self._utility(accepted | {partner: offer})
            if t >= accepted_from and with_offer > utility:
                chosen[partner] = accepted[partner] = offer
                utility = with_offer
                needs -= quantity
        return chosen

    def _utility(self, offers: Offers) -> float:
        """My utility if I get these offers on top of the agreements already signed today."""
        return self.ufun.from_offers(tuple(offers.values()), (self._selling,) * len(offers), ignore_signed_contracts=False)

    @property
    def _selling(self) -> bool:
        return self.awi.is_first_level

    @property
    def _issues(self):
        return self.awi.current_output_issues if self._selling else self.awi.current_input_issues

    def _needs(self) -> int:
        return int(self.awi.needed_sales if self._selling else self.awi.needed_supplies)

    def _partners(self) -> list[str]:
        """The partners still negotiating with me."""
        partners = self.awi.my_consumers if self._selling else self.awi.my_suppliers
        return [k for k in partners if k in self.negotiators and self.get_nmi(k)]

    def _start(self, partners: list[str], needs: int, i_start: bool, accepted: Offers | None = None) -> None:
        """
        Starts a side negotiation between my negotiator and `partners` for the remaining rounds.

        Args:
            partners: The partners still negotiating with me.
            needs: The quantity I still need.
            i_start: Whether I make the first offer.
            accepted: Offers I am accepting now (my ufun does not know about these agreements yet).
        """
        self._joint_partners = partners
        quantity, price, nmi = self._issues[QUANTITY], self._issues[UNIT_PRICE], self.get_nmi(partners[0])
        issues = []
        for k in partners:
            issues += [make_issue((0, quantity.max_value), f"quantity_{k}"), make_issue((price.min_value, price.max_value), f"price_{k}")]
        space = make_os(issues)
        if space.cardinality > MAX_OUTCOMES:
            raise ValueError(f"{len(partners)} partners have {space.cardinality} joint outcomes (at most {MAX_OUTCOMES} are supported)")

        def utility(outcome):
            return self._utility((accepted or {}) | self._split(outcome))

        # an offer of quantity 0 ends a negotiation: make one to every partner, unless I need fewer units than partners
        n_offers = min(needs, len(partners))
        utilities = {
            # equally good outcomes get slightly different utilities to have them in a random order
            outcome: utility(outcome) + 1e-6 * random.random() if len(self._split(outcome)) == n_offers else float("-inf")
            for outcome in space.enumerate()
        }
        ufun = MappingUtilityFunction(utilities, outcome_space=space, reserved_value=utility(self._join({})))

        n_rounds = max(1, (nmi.n_steps - nmi.state.step) // (2 if nmi.one_offer_per_step else 1))
        self._mechanism = SAOMechanism(outcome_space=space, n_steps=2 * n_rounds, one_offer_per_step=True)
        self._negotiator = self.negotiator_type(**self.negotiator_params)
        self._others = RandomNegotiator()  # never acts: it only says what the partners said
        for negotiator in (self._negotiator, self._others) if i_start else (self._others, self._negotiator):
            self._mechanism.add(negotiator, ufun=ufun if negotiator is self._negotiator else None)

    def _my_offers(self, state: SAOState) -> Offers:
        """The offers in my negotiator's last joint offer (nothing if it ended the negotiation)."""
        if state.current_offer is None or state.current_proposer != self._negotiator.id:
            return {}
        return self._split(state.current_offer)

    def _join(self, offers: Offers) -> Outcome:
        """One joint outcome from the partners' offers (quantity 0 at the highest price for partners without one)."""
        nothing = (0, self.awi.current_step, self._issues[UNIT_PRICE].max_value)
        return tuple(v for k in self._joint_partners for v in (offers.get(k, nothing)[QUANTITY], offers.get(k, nothing)[UNIT_PRICE]))

    def _split(self, outcome: Outcome) -> Offers:
        """The partners' offers in a joint outcome (without those of quantity 0)."""
        pairs = zip(self._joint_partners, outcome[::2], outcome[1::2], strict=True)
        return {k: (q, self.awi.current_step, p) for k, q, p in pairs if q > 0}
