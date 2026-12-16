"""
Fast ports of the default partner agents of the OneShot contexts.

Each port reproduces the decisions of the real agent (`GreedyOneShotAgent`, `RandDistOneShotAgent`,
`EqualDistOneShotAgent`) given the same AWI state and the same random state: the code follows the real
agents line by line and draws from the same generators (python's `random` and numpy's global generator, as
`scml.common.distribute` and negmas issues do). The partner parity tests run each port next to the real
agent inside real worlds and require identical outputs.

All ports expose the interface the fast simulator drives (`FastPartner`):

- `before_step()`: a new day starts (after the agent's AWI moved to that day).
- `first_proposals(partners)`: the first offers of the day (only called for agents that move first: buyers).
- `counter_all(offers, states)`: responses to the partners' offers of this round.
- `on_agreement(partner, outcome, selling)`: a negotiation of this agent ended with an agreement.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from negmas import ResponseType, SAOResponse

from scml.common import distribute
from scml.oneshot.agents.greedy import GreedyOneShotAgent
from scml.oneshot.agents.rand import (
    EqualDistOneShotAgent,
    RandDistOneShotAgent,
    SyncRandomOneShotAgent,
    aspiration_price,
    bargains_on_price,
    powerset,
)
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE

if TYPE_CHECKING:
    from .awi import FastAWI

__all__ = ["FastPartner", "FastGreedy", "FastSyncRandom", "FAST_PARTNERS", "make_fast_partner"]

ACCEPT, REJECT, END = ResponseType.ACCEPT_OFFER, ResponseType.REJECT_OFFER, ResponseType.END_NEGOTIATION


class FastPartner:
    """Base class of the fast partner ports (see the module docstring)."""

    def __init__(self, awi: FastAWI, n_neg_steps: int):
        self.awi = awi
        self.n_neg_steps = n_neg_steps
        self.negotiators: set[str] = set()

    def init(self) -> None:
        """Called once after construction (the real agents' `init`)."""

    def before_step(self) -> None:
        """Called at the start of each day."""

    def first_proposals(self, partners: list[str]) -> dict[str, Any]:
        raise NotImplementedError

    def counter_all(self, offers: dict[str, Any], states: dict[str, Any]) -> dict[str, SAOResponse]:
        raise NotImplementedError

    def on_agreement(self, partner: str, outcome: tuple, selling: bool) -> None:
        """Called when a negotiation of this agent ends with an agreement."""


class FastGreedy(FastPartner):
    """Port of `GreedyOneShotAgent` (a per-negotiation agent; `counter_all` treats each negotiation alone)."""

    def __init__(
        self,
        awi: FastAWI,
        n_neg_steps: int,
        concession_exponent=None,
        acc_price_slack=float("inf"),
        step_price_slack=None,
        opp_price_slack=None,
        opp_acc_price_slack=None,
        range_slack=None,
        price_aware: bool | None = None,
    ):
        super().__init__(awi, n_neg_steps)
        self.price_aware = price_aware
        # same draws, in the same order, as GreedyOneShotAgent.__init__
        if concession_exponent is None:
            concession_exponent = 0.2 + random.random() * 0.8
        if step_price_slack is None:
            step_price_slack = random.random() * 0.1 + 0.05
        if opp_price_slack is None:
            opp_price_slack = random.random() * 0.1 + 0.05
        if opp_acc_price_slack is None:
            opp_acc_price_slack = random.random() * 0.1 + 0.05
        if range_slack is None:
            range_slack = random.random() * 0.2 + 0.05
        self._e = concession_exponent
        self._acc_price_slack = acc_price_slack
        self._step_price_slack = step_price_slack
        self._opp_price_slack = opp_price_slack
        self._opp_acc_price_slack = opp_acc_price_slack
        self._range_slack = range_slack
        self._sales = self._supplies = 0

    @classmethod
    def from_agent(cls, agent: GreedyOneShotAgent, awi: Any, n_neg_steps: int) -> FastGreedy:
        """A port with the parameters of an existing real agent (for parity tests)."""
        return cls(
            awi,
            n_neg_steps,
            concession_exponent=agent._e,
            acc_price_slack=agent._acc_price_slack,
            step_price_slack=agent._step_price_slack,
            opp_price_slack=agent._opp_price_slack,
            opp_acc_price_slack=agent._opp_acc_price_slack,
            range_slack=agent._range_slack,
            price_aware=agent.price_aware,
        )

    def init(self):
        self._best_acc_selling, self._best_acc_buying = 0.0, float("inf")
        self._best_opp_acc_selling = defaultdict(float)
        self._best_opp_acc_buying = defaultdict(lambda: float("inf"))

    def before_step(self):
        self._best_selling, self._best_buying = 0.0, float("inf")
        self._best_opp_selling = defaultdict(float)
        self._best_opp_buying = defaultdict(lambda: float("inf"))
        self._sales = self._supplies = 0

    def on_agreement(self, partner: str, outcome: tuple, selling: bool) -> None:
        up = outcome[UNIT_PRICE]
        if selling:
            self._best_acc_selling = max(up, self._best_acc_selling)
            self._best_opp_acc_selling[partner] = max(up, self._best_opp_acc_selling[partner])
        else:
            self._best_acc_buying = min(up, self._best_acc_buying)
            self._best_opp_acc_buying[partner] = min(up, self._best_opp_acc_buying[partner])

    # --- the real agent's per-negotiation callbacks (negotiator ids are partner ids in OneShot)
    def _selling(self, partner: str) -> bool:
        return partner in self.awi.my_consumers

    def _issues(self, partner: str):
        return self.awi.current_output_issues if self._selling(partner) else self.awi.current_input_issues

    def propose(self, partner: str, step: int):
        offer = self.best_offer(partner)
        if not offer:
            return None
        offer = list(offer)
        offer[UNIT_PRICE] = self._find_good_price(partner, step)
        return tuple(offer)

    def respond(self, partner: str, offer: tuple, step: int):
        my_needs = self._needed(partner)
        if my_needs <= 0:
            return END
        response = ACCEPT if offer[QUANTITY] <= my_needs else REJECT
        if response != ACCEPT:
            return response
        response = response if self._is_good_price(partner, step, offer[UNIT_PRICE]) else REJECT
        up = offer[UNIT_PRICE]
        if self._selling(partner):
            self._best_selling = max(up, self._best_selling)
            self._best_opp_selling[partner] = self._best_selling
        else:
            self._best_buying = min(up, self._best_buying)
            self._best_opp_buying[partner] = self._best_buying
        return response

    def best_offer(self, partner: str):
        _need = self._needed(partner)
        my_needs = int(_need) if _need and not math.isinf(_need) else 0
        if my_needs <= 0:
            return None
        issues = self._issues(partner)
        quantity_issue, unit_price_issue = issues[QUANTITY], issues[UNIT_PRICE]
        offer = [-1] * 3
        mx = max(min(my_needs, quantity_issue.max_value), quantity_issue.min_value)
        offer[QUANTITY] = random.randint(max(1, int(0.5 + mx * self.awi.current_step / self.awi.n_steps)), mx)
        offer[TIME] = self.awi.current_step
        if self._selling(partner):
            offer[UNIT_PRICE] = unit_price_issue.max_value
        else:
            offer[UNIT_PRICE] = unit_price_issue.min_value
        return tuple(offer)

    def _needed(self, partner: str):
        summary = self.awi.exogenous_contract_summary
        secured = self._sales if self._selling(partner) else self._supplies
        demand = min(summary[0][0], summary[-1][0]) / (self.awi.n_competitors + 1)
        return demand - secured

    def _th(self, step, n_steps):
        return ((n_steps - step - 1) / (n_steps - 1)) ** self._e

    def _is_good_price(self, partner, step, price):
        mn, mx = self._price_range(partner)
        th = self._th(step, self.n_neg_steps)
        if self._selling(partner):
            return (price - mn) >= th * (mx - mn)
        return (mx - price) >= th * (mx - mn)

    def _find_good_price(self, partner, step):
        mn, mx = self._price_range(partner)
        th = self._th(step, self.n_neg_steps)
        if self._selling(partner):
            issue = self._issues(partner)[UNIT_PRICE]
            if bargains_on_price(self.price_aware, self.awi, issue.min_value, issue.max_value):
                return math.ceil(mn + th * (mx - mn))
            return int(mn + th * (mx - mn))
        return int(mx - th * (mx - mn))

    def _price_range(self, partner):
        issue = self._issues(partner)[UNIT_PRICE]
        mn, mx = issue.min_value, issue.max_value
        if self._selling(partner):
            mn = min(
                mx * (1 - self._range_slack),
                max(
                    [mn]
                    + [
                        p * (1 - slack)
                        for p, slack in (
                            (self._best_selling, self._step_price_slack),
                            (self._best_acc_selling, self._acc_price_slack),
                            (self._best_opp_selling[partner], self._opp_price_slack),
                            (self._best_opp_acc_selling[partner], self._opp_acc_price_slack),
                        )
                    ]
                ),
            )
        else:
            mx = max(
                mn * (1 + self._range_slack),
                min(
                    [mx]
                    + [
                        p * (1 + slack)
                        for p, slack in (
                            (self._best_buying, self._step_price_slack),
                            (self._best_acc_buying, self._acc_price_slack),
                            (self._best_opp_buying[partner], self._opp_price_slack),
                            (self._best_opp_acc_buying[partner], self._opp_acc_price_slack),
                        )
                    ]
                ),
            )
        # the slack-based limits above may leave the issue (e.g. a selling floor below the only allowed price);
        # clamp them so every price this agent offers or requires is an allowed one
        lo, hi = issue.min_value, issue.max_value
        mn = min(max(mn, lo), hi)
        mx = max(min(mx, hi), lo)
        return int(mn), int(mx)

    # --- the fast simulator's interface (SAONegotiator.__call__ semantics per negotiation)
    def first_proposals(self, partners: list[str]) -> dict[str, Any]:
        return {p: self.propose(p, 0) for p in partners}

    def counter_all(self, offers: dict[str, Any], states: dict[str, Any]) -> dict[str, SAOResponse]:
        result = {}
        for partner, offer in offers.items():
            step = states[partner].step
            response = self.respond(partner, offer, step)
            if response != REJECT:
                result[partner] = SAOResponse(response, offer if response == ACCEPT else None)
                continue
            result[partner] = SAOResponse(REJECT, self.propose(partner, step))
        return result


class FastSyncRandom(FastPartner):
    """Port of `SyncRandomOneShotAgent` (`RandDistOneShotAgent` with ``equal=False``, `EqualDistOneShotAgent` with ``equal=True``)."""

    def __init__(
        self,
        awi: FastAWI,
        n_neg_steps: int,
        equal: bool = False,
        overordering_max: float = 0.2,
        overordering_min: float = 0.0,
        overordering_exp: float = 0.4,
        mismatch_exp: float = 4.0,
        mismatch_max: float = 0.3,
        price_aware: bool | None = None,
        price_concession_exp: float = 1.0,
    ):
        super().__init__(awi, n_neg_steps)
        self.price_aware = price_aware
        self.price_concession_exp = price_concession_exp
        self.equal_distribution = equal
        self.overordering_max = overordering_max
        self.overordering_min = overordering_min
        self.overordering_exp = overordering_exp
        self.mismatch_exp = mismatch_exp
        self.mismatch_max = mismatch_max

    @classmethod
    def from_agent(cls, agent: SyncRandomOneShotAgent, awi: Any, n_neg_steps: int) -> FastSyncRandom:
        """A port with the parameters of an existing (initialized) real agent (for parity tests)."""
        port = cls(
            awi,
            n_neg_steps,
            equal=agent.equal_distribution,
            overordering_max=agent.overordering_max,
            overordering_min=agent.overordering_min,
            overordering_exp=agent.overordering_exp,
            mismatch_exp=agent.mismatch_exp,
            mismatch_max=agent.mismatch_max,
            price_aware=agent.price_aware,
            price_concession_exp=agent.price_concession_exp,
        )
        return port

    def init(self):
        if 0 < self.mismatch_max < 1:
            self.mismatch_max *= self.awi.n_lines

    def distribute_needs(self, t: float) -> dict[str, int]:
        dist = {}
        for needs, all_partners, issues in [
            (self.awi.needed_supplies, self.awi.my_suppliers, self.awi.current_input_issues),
            (self.awi.needed_sales, self.awi.my_consumers, self.awi.current_output_issues),
        ]:
            partners = [_ for _ in all_partners if _ in self.negotiators]
            n_partners = len(partners)
            if needs <= 0:
                dist.update(dict(zip(partners, [0] * n_partners, strict=False)))
                continue
            qmax = int(issues[QUANTITY].max_value) if issues else int(needs)
            dist.update(
                dict(
                    zip(
                        partners,
                        # no partner gets more than the negotiation's largest quantity (e.g. with a single partner)
                        (
                            min(q, qmax)
                            for q in distribute(
                                int(needs * (1 + self._overordering_fraction(t))),
                                n_partners,
                                equal=self.equal_distribution,
                                allow_zero=self.awi.allow_zero_quantity,
                            )
                        ),
                        strict=False,
                    )
                )
            )
        return dist

    def first_proposals(self, partners: list[str] | None = None) -> dict[str, Any]:
        s, p = self._step_and_price(best_price=True)
        distribution = self.distribute_needs(t=0)
        return {k: (q, s, p) if q > 0 or self.awi.allow_zero_quantity else None for k, q in distribution.items()}

    def counter_all(self, offers: dict[str, Any], states: dict[str, Any]) -> dict[str, SAOResponse]:
        response = {}
        future_partners = [k for k, v in offers.items() if v[TIME] != self.awi.current_step]
        offers = {k: v for k, v in offers.items() if v[TIME] == self.awi.current_step}
        for needs, all_partners, issues, selling in [
            (self.awi.needed_supplies, self.awi.my_suppliers, self.awi.current_input_issues, False),
            (self.awi.needed_sales, self.awi.my_consumers, self.awi.current_output_issues, True),
        ]:
            price = issues[UNIT_PRICE].rand()
            partners = [_ for _ in all_partners if _ in offers]
            random.shuffle(partners)
            candidates = partners
            if bargains_on_price(self.price_aware, self.awi, issues[UNIT_PRICE].min_value, issues[UNIT_PRICE].max_value):
                t = min(_.relative_time for _ in states.values())
                price = self.aspiration_price(issues, selling, t)
                candidates = [_ for _ in partners if (offers[_][UNIT_PRICE] >= price if selling else offers[_][UNIT_PRICE] <= price)]
            plist = list(powerset(candidates))[::-1]
            best_diff, best_indx = float("inf"), -1
            for i, partner_ids in enumerate(plist):
                offered = sum(offers[p][QUANTITY] for p in partner_ids)
                diff = abs(offered - needs)
                if diff < best_diff:
                    best_diff, best_indx = diff, i
                if diff == 0:
                    break
            unneeded_response = (
                SAOResponse(END, None) if not self.awi.allow_zero_quantity else SAOResponse(REJECT, (0, self.awi.current_step, 0))
            )
            th = self._allowed_mismatch(min(_.relative_time for _ in states.values()))
            if best_diff <= th:
                partner_ids = plist[best_indx]
                chosen = set(partner_ids)
                others = [p for p in partners if p not in chosen] + [p for p in future_partners if p not in chosen and p not in partners]
                response |= {k: SAOResponse(ACCEPT, offers[k]) for k in partner_ids} | dict.fromkeys(others, unneeded_response)
                continue
            t = min(_.relative_time for _ in states.values())
            distribution = self.distribute_needs(t)
            response.update(
                {
                    k: (unneeded_response if q == 0 else SAOResponse(REJECT, (q, self.awi.current_step, price)))
                    for k, q in distribution.items()
                }
            )
        return response

    def aspiration_price(self, issues, selling: bool, t: float) -> int:
        """As `SyncRandomOneShotAgent.aspiration_price` (a subclass of both may override it the same way)."""
        return aspiration_price(issues[UNIT_PRICE].min_value, issues[UNIT_PRICE].max_value, selling, t, self.price_concession_exp)

    def _allowed_mismatch(self, r: float):
        mn, mx = 0, self.mismatch_max
        return mn + (mx - mn) * (r**self.mismatch_exp)

    def _overordering_fraction(self, t: float):
        mn, mx = self.overordering_min, self.overordering_max
        return mx - (mx - mn) * (t**self.overordering_exp)

    def _step_and_price(self, best_price=False):
        s = self.awi.current_step
        seller = self.awi.is_first_level
        issues = self.awi.current_output_issues if seller else self.awi.current_input_issues
        pmin = issues[UNIT_PRICE].min_value
        pmax = issues[UNIT_PRICE].max_value
        if best_price:
            return s, pmax if seller else pmin
        return s, random.randint(pmin, pmax)


FAST_PARTNERS: dict[type, tuple[type[FastPartner], dict[str, Any]]] = {
    GreedyOneShotAgent: (FastGreedy, {}),
    RandDistOneShotAgent: (FastSyncRandom, {"equal": False}),
    EqualDistOneShotAgent: (FastSyncRandom, {"equal": True}),
}
"""Real agent type -> (port, fixed constructor arguments)."""


def make_fast_partner(agent_type: type, awi: FastAWI, n_neg_steps: int, params: dict[str, Any] | None = None) -> FastPartner:
    """Creates the port of `agent_type` (exact type match; raises `ValueError` for agents without a port)."""
    try:
        port, fixed = FAST_PARTNERS[agent_type]
    except KeyError:
        raise ValueError(
            f"No fast port of {agent_type.__name__}: the fast simulator supports {[t.__name__ for t in FAST_PARTNERS]}"
        ) from None
    kwargs = dict(params or {})
    kwargs.pop("name", None)
    kwargs.update(fixed)
    return port(awi, n_neg_steps, **kwargs)
