import random
from itertools import chain, combinations

from negmas import ResponseType
from negmas.outcomes import Outcome
from negmas.sao import SAOResponse, SAOState

from scml.common import distribute
from scml.oneshot.agent import (
    OneShotAgent,
    OneShotSingleAgreementAgent,
    OneShotSyncAgent,
)
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE

__all__ = [
    "RandomOneShotAgent",
    "RandDistOneShotAgent",
    "EqualDistOneShotAgent",
    "SyncRandomOneShotAgent",
    "SingleAgreementRandomAgent",
]

PROB_ACCEPTANCE = 0.1
PROB_END = 0.005


def bargains_on_price(price_aware: bool | None, awi, lo: int, hi: int) -> bool:
    """
    Whether a built-in agent with the given ``price_aware`` setting negotiates on price in a negotiation whose unit
    price can be any integer in ``[lo, hi]``: never (``False``), whenever ``lo < hi`` (``True``), or (``None``) when
    ``lo < hi`` and the world uses a price band (``awi.price_range`` is ``2 * price_band + 1``; it is 1 or 2 in
    worlds without a band).
    """
    if lo >= hi or price_aware is False:
        return False
    if price_aware is None:
        return getattr(awi, "price_range", 1) > 2
    return True


def aspiration_price(lo: int, hi: int, selling: bool, t: float, exp: float = 1.0) -> int:
    """
    A price going from the best price (``hi`` when selling, ``lo`` when buying) at relative time ``t = 0`` to the
    worst at ``t = 1``, following ``t ** exp`` and rounded to an integer price in ``[lo, hi]``.
    """
    conceded = round((hi - lo) * min(1.0, max(0.0, t)) ** exp)
    return hi - conceded if selling else lo + conceded


def powerset(iterable):
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


class RandomOneShotAgent(OneShotAgent):
    """An agent that randomly leaves the negotiation, accepts or counters with random outcomes"""

    def __init__(
        self,
        *args,
        p_accept=PROB_ACCEPTANCE,
        p_end=PROB_END,
        **kwargs,
    ):
        self.p_accept, self.p_end = p_accept + p_end, p_end
        super().__init__(*args, **kwargs)

    def _random_offer(self, negotiator_id: str):
        nmi = self.get_nmi(negotiator_id)
        if not nmi:
            return None  # will end the negotiation
        return nmi.random_outcome()

    def propose(self, negotiator_id, state) -> Outcome | None:
        return self._random_offer(negotiator_id)

    def respond(self, negotiator_id, state, source=None) -> ResponseType:
        r = random.random()
        if r < self.p_end:
            return ResponseType.END_NEGOTIATION
        if r < self.p_accept:
            return ResponseType.ACCEPT_OFFER
        return ResponseType.REJECT_OFFER


class NiceAgent(RandomOneShotAgent):
    """An agent that offers randomly and accepts anything"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, p_accept=0, p_end=0, **kwargs)

    def respond(self, negotiator_id, state, source=None) -> ResponseType:
        return ResponseType.ACCEPT_OFFER


class SyncRandomOneShotAgent(OneShotSyncAgent):
    """
    An agent that distributes its needs over its partners randomly.

    Args:
        equal: If given, it tries to equally distribute its needs over as many of its
               suppliers/consumers as possible
        overordering_max: Maximum fraction of needs to over-order. For example, it the
                          agent needs 5 items and this is 0.2, it will order 6 in the first
                          negotiation step.
        overordering_min: Minimum fraction of needs to over-order. Used in the last negotiation
                          step.
        overordering_exp: Controls how fast does the over-ordering quantity go from max to min.
        concession_exp: Controls how fast does the agent concedes on matching its needs exactly.
        mismatch_max: Maximum mismtach in quantity allowed between needs and accepted offers. If
                      a fraction, it is will be this fraction of the production capacity (n_lines).
        price_aware: Whether the agent also negotiates on price: it then counter-offers at its current
                     aspiration price (see `aspiration_price`) instead of a random price and accepts only
                     offers with a price at least as good as it. `None` (default) means automatic: on in
                     worlds with a price band (e.g. SCML 2027 OneShot) and off in other worlds, where the
                     agent behaves as before this option existed. `True`: whenever more than one price is
                     allowed. `False`: never (only quantities matter).
        price_concession_exp: Controls how fast the aspiration price goes from the agent's best price
                              (start of the negotiation) to its worst price (end of the negotiation):
                              1 is linear, larger values concede later, smaller values earlier.

    Remarks:
        - Agents that inherit from this class negotiate on price in SCML 2027 OneShot worlds without setting
          anything. Set ``price_aware=False`` to switch it off.
    """

    def __init__(
        self,
        *args,
        equal: bool = False,
        overordering_max: float = 0.2,
        overordering_min: float = 0.0,
        overordering_exp: float = 0.4,
        mismatch_exp: float = 4.0,
        mismatch_max: float = 0.3,
        price_aware: bool | None = None,
        price_concession_exp: float = 1.0,
        **kwargs,
    ):
        self.price_aware = price_aware
        self.price_concession_exp = price_concession_exp
        self.equal_distribution = equal
        self.overordering_max = overordering_max
        self.overordering_min = overordering_min
        self.overordering_exp = overordering_exp
        self.mismatch_exp = mismatch_exp
        self.mismatch_max = mismatch_max
        super().__init__(*args, **kwargs)

    def init(self):
        if 0 < self.mismatch_max < 1:
            self.mismatch_max *= self.awi.n_lines
        return super().init()

    def distribute_needs(self, t: float) -> dict[str, int]:
        """Distributes my needs randomly over all my partners"""

        dist = {}
        for needs, all_partners, issues in [
            (self.awi.needed_supplies, self.awi.my_suppliers, self.awi.current_input_issues),
            (self.awi.needed_sales, self.awi.my_consumers, self.awi.current_output_issues),
        ]:
            # find suppliers and consumers still negotiating with me
            partners = [_ for _ in all_partners if _ in self.negotiators]
            n_partners = len(partners)

            # if I need nothing, end all negotiations
            if needs <= 0:
                dist.update(dict(zip(partners, [0] * n_partners, strict=False)))
                continue

            # distribute my needs over my (remaining) partners.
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

    def first_proposals(self):
        # just randomly distribute my needs over my partners (with best price for me).
        s, p = self._step_and_price(best_price=True)
        distribution = self.distribute_needs(t=0)
        d = {k: (q, s, p) if q > 0 or self.awi.allow_zero_quantity else None for k, q in distribution.items()}
        return d

    def counter_all(self, offers, states):
        response = {}
        future_partners = [k for k, v in offers.items() if v[TIME] != self.awi.current_step]
        offers = {k: v for k, v in offers.items() if v[TIME] == self.awi.current_step}
        # process for sales and supplies independently
        for needs, all_partners, issues, selling in [
            (
                self.awi.needed_supplies,
                self.awi.my_suppliers,
                self.awi.current_input_issues,
                False,
            ),
            (
                self.awi.needed_sales,
                self.awi.my_consumers,
                self.awi.current_output_issues,
                True,
            ),
        ]:
            # get a random price
            price = issues[UNIT_PRICE].rand()
            # find active partners in some random order
            partners = [_ for _ in all_partners if _ in offers]
            random.shuffle(partners)
            # keep the (seeded) shuffled order: a set would reorder partners by
            # string hash, which changes between processes (PYTHONHASHSEED) and
            # makes runs irreproducible.

            # the partners whose offers I may accept: all of them, or (price aware) those offering a price
            # at least as good as my current aspiration price (which is also my counter-offer price)
            candidates = partners
            if bargains_on_price(self.price_aware, self.awi, issues[UNIT_PRICE].min_value, issues[UNIT_PRICE].max_value):
                price = self.aspiration_price(issues, selling, min(_.relative_time for _ in states.values()))
                candidates = [_ for _ in partners if (offers[_][UNIT_PRICE] >= price if selling else offers[_][UNIT_PRICE] <= price)]

            # find the set of partners that gave me the best offer set
            # (i.e. total quantity nearest to my needs)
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
                SAOResponse(ResponseType.END_NEGOTIATION, None)
                if not self.awi.allow_zero_quantity
                else SAOResponse(ResponseType.REJECT_OFFER, (0, self.awi.current_step, 0))
            )

            # If the best combination of offers is good enough, accept them and end all
            # other negotiations
            th = self._allowed_mismatch(min(_.relative_time for _ in states.values()))
            if best_diff <= th:
                partner_ids = plist[best_indx]
                chosen = set(partner_ids)
                others = [p for p in partners if p not in chosen] + [p for p in future_partners if p not in chosen and p not in partners]
                response |= {k: SAOResponse(ResponseType.ACCEPT_OFFER, offers[k]) for k in partner_ids} | dict.fromkeys(
                    others, unneeded_response
                )
                continue

            # If I still do not have a good enough offer, distribute my current needs
            # randomly over my partners.
            t = min(_.relative_time for _ in states.values())
            distribution = self.distribute_needs(t)
            response.update(
                {
                    k: (unneeded_response if q == 0 else SAOResponse(ResponseType.REJECT_OFFER, (q, self.awi.current_step, price)))
                    for k, q in distribution.items()
                }
            )
        return response

    def aspiration_price(self, issues, selling: bool, t: float) -> int:
        """
        The price the agent asks for at relative time `t` (0: start, 1: end of the negotiation).

        Remarks:
            - Goes from the agent's best price (highest when selling, lowest when buying) at `t = 0` to its
              worst price at `t = 1`, following ``t ** price_concession_exp``.
            - With a single allowed price, this is that price.
        """
        return aspiration_price(issues[UNIT_PRICE].min_value, issues[UNIT_PRICE].max_value, selling, t, self.price_concession_exp)

    def _allowed_mismatch(self, r: float):
        mn, mx = 0, self.mismatch_max
        return mn + (mx - mn) * (r**self.mismatch_exp)

    def _overordering_fraction(self, t: float):
        mn, mx = self.overordering_min, self.overordering_max
        return mx - (mx - mn) * (t**self.overordering_exp)

    def _step_and_price(self, best_price=False):
        """Returns current step and a random (or max) price"""
        s = self.awi.current_step
        seller = self.awi.is_first_level
        issues = self.awi.current_output_issues if seller else self.awi.current_input_issues
        pmin = issues[UNIT_PRICE].min_value
        pmax = issues[UNIT_PRICE].max_value
        if best_price:
            return s, pmax if seller else pmin
        return s, random.randint(pmin, pmax)


class RandDistOneShotAgent(SyncRandomOneShotAgent):
    """
    An agent that distributes its needs over its partners randomly.

    Args:
        equal: If given, it tries to equally distribute its needs over as many of its
               suppliers/consumers as possible
        overordering_max: Maximum fraction of needs to over-order. For example, it the
                          agent needs 5 items and this is 0.2, it will order 6 in the first
                          negotiation step.
        overordering_min: Minimum fraction of needs to over-order. Used in the last negotiation
                          step.
        overordering_exp: Controls how fast does the over-ordering quantity go from max to min.
        concession_exp: Controls how fast does the agent concedes on matching its needs exactly.
        mismatch_max: Maximum mismtach in quantity allowed between needs and accepted offers. If
                      a fraction, it is will be this fraction of the production capacity (n_lines).
    """

    def __init__(self, *args, **kwargs):
        kwargs["equal"] = False
        super().__init__(*args, **kwargs)


class EqualDistOneShotAgent(SyncRandomOneShotAgent):
    """Same as RandDistOneShotAgent but defaulting to equal distribution of needs

    Args:
        equal: If given, it tries to equally distribute its needs over as many of its
               suppliers/consumers as possible
        overordering_max: Maximum fraction of needs to over-order. For example, it the
                          agent needs 5 items and this is 0.2, it will order 6 in the first
                          negotiation step.
        overordering_min: Minimum fraction of needs to over-order. Used in the last negotiation
                          step.
        overordering_exp: Controls how fast does the over-ordering quantity go from max to min.
        concession_exp: Controls how fast does the agent concedes on matching its needs exactly.
        mismatch_max: Maximum mismtach in quantity allowed between needs and accepted offers. If
                      a fraction, it is will be this fraction of the production capacity (n_lines).
    """

    def __init__(self, *args, **kwargs):
        kwargs["equal"] = True
        super().__init__(*args, **kwargs)


class SingleAgreementRandomAgent(OneShotSingleAgreementAgent):
    """A controller that agrees randomly to one offer"""

    def __init__(self, *args, p_accept: float = PROB_ACCEPTANCE, **kwargs):
        super().__init__(*args, **kwargs)
        self._p_accept = p_accept

    def is_acceptable(self, offer: Outcome, source: str, state: SAOState) -> bool:
        return random.random() < self._p_accept

    def best_offer(self, offers: dict[str, Outcome]) -> str | None:
        return random.choice(list(offers.keys()))

    def is_better(self, a: Outcome | None, b: Outcome | None, negotiator: str, state: SAOState) -> bool:
        return random.random() < 0.5
