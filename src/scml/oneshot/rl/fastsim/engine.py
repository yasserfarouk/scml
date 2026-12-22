"""
`FastSim`: a fast simulator of single-price (or price-band), two-level OneShot worlds for RL training.

It keeps only the game rules and replaces negmas' worlds and mechanisms by plain python state:

- **Days** follow `SCML2024OneShotWorld.simulation_step`: exogenous contracts of the day, single price per
  product taken from the trading prices at the start of the day (or the band ``(max(1, v - b), v + b)`` around
  it with ``price_band = b``, or the two prices ``(ceil(p) - 1, ceil(p))`` of the 2024-2026 rules), negotiations, then profits (`day_utility`, identical to
  `OneShotUFun`, with each contract's own price), bankruptcy and the trading-price update.
- **Negotiations** follow the schedule that `SAOMechanism` (``one_offer_per_step=False``, ``check_offers``,
  ``end_on_no_response``) produces with synchronous OneShot agents, as a deployed `OneShotRLAgent`
  experiences it in a competition world: in each round ``r`` (``0 .. neg_n_steps - 1``) every buyer moves
  first on all its running negotiations (round 0: first proposals), then every seller responds to the
  buyers' offers of that round. With ``negotiation_initiator = "seller"`` the sellers move first and the buyers
  respond (``"random"`` is not supported: `FastMarket` rejects it). A move is accept (agreement), end, or a counter offer; a missing,
  ``None`` or invalid counter offer (wrong quantity range, day or price) ends the negotiation, as
  ``check_offers`` and ``end_on_no_response`` do. Negotiations still running after the last round time out.
- **Agents** are the RL agent (its moves come from `act`) and fast partner ports (see `partners`).

The simulator pauses whenever the RL agent has to move (`needs_action`); the RL agent then reads its
`FastAWI` (`rl_awi`) exactly as a deployed agent reads its `OneShotAWI`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from typing import Any

import numpy as np
from negmas import ResponseType, SAOResponse, make_issue, make_os

from scml.oneshot.common import FinancialReport

from .awi import FastAWI, FastNMI, FastState
from .market import FastMarket, day_utility
from .partners import FastPartner, make_fast_partner

__all__ = ["FastSim"]

ACCEPT, REJECT, END = ResponseType.ACCEPT_OFFER, ResponseType.REJECT_OFFER, ResponseType.END_NEGOTIATION

PartnerFactory = Callable[[type, FastAWI, int, dict[str, Any]], FastPartner]


class FastSim:
    """
    A fast single-price (or price-band) OneShot simulator (see the module docstring).

    Args:
        market: The episode's static data (`FastMarket.from_context` or `FastMarket.from_world`).
        partner_factory: Creates the partner of each non-RL agent from its real type, AWI, number of
                         negotiation rounds and parameters. Defaults to the fast ports.

    Remarks:
        - Call `reset` to start, then `act` with the RL agents' responses while `needs_action` is true.
        - Several agents can be controlled (``market.rl_indices``). The simulation pauses once per half-round
          (all buyers move, then all sellers) in which some controlled agents have running negotiations:
          `pending` is the set of these agents. Each gives its move with ``act(i, responses)`` (or all together
          with `act_all`); the simulation goes on when all of them did. Agents of the same half-round never
          share a negotiation, so none sees another's move of that half-round, as in negmas.
        - With a single controlled agent, ``act(responses)`` is enough.
        - Without controlled agents (``market.rl_indices == ()``), `reset` runs the whole episode.
    """

    def __init__(self, market: FastMarket, partner_factory: PartnerFactory | None = None):
        self.market = market
        self.partner_factory = partner_factory or make_fast_partner
        self.rl_indices: tuple[int, ...] = tuple(market.rl_indices)
        self.rl_index = market.rl_index
        self._controlled = frozenset(self.rl_indices)
        self.end_listener: Callable[[int, str, Any], None] | None = None
        """Called as ``end_listener(agent index, partner id, agreement or None)`` whenever a negotiation of a controlled
        agent ends, at that moment (as the world calls the agent's ``on_negotiation_success`` / ``on_negotiation_failure``)."""
        self.awis = [FastAWI(self, i) for i in range(market.n_agents)]
        self._ids = market.agent_ids
        self._index = {aid: i for i, aid in enumerate(self._ids)}
        n_steps = market.neg_n_steps
        self._rel = [(r + 1) / (n_steps + 1) for r in range(n_steps)]

    # ------------------------------------------------------------------ public API
    @property
    def rl_awi(self) -> FastAWI | None:
        return self.awis[self.rl_index] if self.rl_index is not None else None

    @property
    def needs_action(self) -> bool:
        """True while the simulation waits for moves of controlled agents."""
        return bool(self._pending)

    @property
    def pending(self) -> frozenset[int]:
        """The controlled agents (indices) whose moves the simulation waits for (empty if none)."""
        return self._pending or frozenset()

    @property
    def done(self) -> bool:
        return self._done

    @property
    def is_first_move(self) -> bool:
        """True if the pending moves are first proposals (no offers to respond to)."""
        return bool(self._pending) and self._first_phase

    def reset(self) -> None:
        """Starts a new episode on the same market and runs it to the first RL move (or to its end)."""
        m = self.market
        n = m.n_agents
        self.day = 0
        self.round = 0
        self.balances = m.initial_balances.astype(float)
        self.profits: list[list[float]] = [[] for _ in range(n)]
        self.is_bankrupt = np.zeros(n, dtype=bool)
        self.breaches: list[list[bool]] = [[] for _ in range(n)]
        self.reports: list[dict[int, FinancialReport]] = [{} for _ in range(n)]
        self.trading_prices = m.catalog_prices.astype(float).copy()
        self._betas_sum = m.catalog_quantities.astype(float).copy()
        self.sold = np.zeros(n, dtype=np.int64)
        self.bought = np.zeros(n, dtype=np.int64)
        self.n_agreements = 0
        self.invalid_offers: list[list[tuple[int, str, int, str, Any]]] = [[] for _ in range(n)]
        self.partners: list[FastPartner | None] = [None] * n
        for i in range(n):
            if i in self._controlled:
                continue
            t = m.controller_types[i]
            assert t is not None
            self.partners[i] = self.partner_factory(t, self.awis[i], m.neg_n_steps, m.controller_params[i])
        for p in self.partners:
            if p is not None:
                p.init()
        self.raw_issues = self._make_issues(0)
        self.issues: list[Any] = [self.raw_issues] + [None] * (m.n_products - 1)
        self._done = False
        self._pending: frozenset[int] | None = None
        self._first_phase = False
        self._moves: dict[int, dict[str, SAOResponse]] = {}
        self._loop = self._run()
        self._advance(None)

    def act(self, *args) -> None:
        """
        Gives a controlled agent's move: ``act(i, responses)``, or ``act(responses)`` if one agent is pending.

        Args:
            i: The agent (index) moving. It must be in `pending`.
            responses: Partner id -> `SAOResponse` (as returned by an action decoder's ``decode``).

        Remarks:
            The simulation runs on (to the next half-round with pending agents, or to the end) once every pending
            agent has moved.
        """
        if len(args) == 1:
            if len(self.pending) != 1:
                raise ValueError(f"act(responses) needs exactly one pending agent; pending: {sorted(self.pending)}")
            (i,) = self.pending
            responses = args[0]
        elif len(args) == 2:
            i, responses = args
        else:
            raise TypeError("act(responses) or act(agent_index, responses)")
        if i not in self.pending:
            raise RuntimeError(f"Agent {i} has no pending move (pending: {sorted(self.pending)})")
        self._moves[i] = responses
        if len(self._moves) == len(self.pending):
            moves, self._moves = self._moves, {}
            self._advance(moves)

    def act_all(self, moves: dict[int, dict[str, SAOResponse]]) -> None:
        """Gives the moves of all pending agents (agent index -> responses) and runs on."""
        missing = set(self.pending) - set(moves) - set(self._moves)
        if missing:
            raise ValueError(f"No moves for pending agents {sorted(missing)}")
        for i, responses in moves.items():
            self.act(i, responses)

    def run(self) -> None:
        """Runs the episode to its end (only without an RL agent)."""
        if self.rl_indices:
            raise RuntimeError("run() is for markets without RL agents; use act()")
        if not hasattr(self, "_loop"):
            self.reset()

    def score(self, i: int) -> float:
        return float(self.balances[i] / self.market.initial_balances[i])

    # ------------------------------------------------------------------ views used by FastAWI
    def offers_for(self, i: int) -> dict[str, Any]:
        running, started, offer = self._running, self._started, self._offer
        return {pid: offer[k] for k, pid in zip(self._negs_of[i], self._pids_of[i], strict=True) if running[k] and started[k]}

    def states_for(self, i: int) -> dict[str, FastState]:
        r, running, started, offer = self.round, self._running, self._started, self._offer
        rel = self._rel[r]
        return {
            pid: FastState(r, rel if started[k] else 0.0, offer[k], started[k], True)
            for k, pid in zip(self._negs_of[i], self._pids_of[i], strict=True)
            if running[k]
        }

    def nmis_for(self, i: int) -> dict[str, FastNMI]:
        os, day, product, n_steps, aid = self._os, self.day, self._product, self.market.neg_n_steps, self._ids[i]
        selling = self.market.levels[i] == 0
        return {
            pid: FastNMI(
                os,
                state,
                {"buyer": pid if selling else aid, "seller": aid if selling else pid, "product": product, "sim_step": day},
                n_steps,
            )
            for pid, state in self.states_for(i).items()
        }

    def secured(self, i: int, selling: bool) -> dict[str, int]:
        if selling != (self.market.levels[i] == 0):  # each agent negotiates on one side
            return {}
        agreement = self._agreement
        return {pid: a[0] for k, pid in zip(self._negs_of[i], self._pids_of[i], strict=True) if (a := agreement[k]) is not None}

    # ------------------------------------------------------------------ internals
    def _partner_id(self, i: int, k: int) -> str:
        return self._ids[self._seller[k]] if self._buyer[k] == i else self._ids[self._buyer[k]]

    def _make_issues(self, product: int):
        m = self.market
        if m.price_rule != "single":
            lo, hi = (int(_) for _ in m.price_ranges(self.trading_prices)[product])
        else:
            v = int(m.single_prices(self.trading_prices)[product])
            lo = hi = v
        step = min(self.day, m.n_steps - 1)
        return [
            make_issue(m.quantity_range, name="quantity"),
            make_issue((step, step), name="time"),
            make_issue((lo, hi), name="unit_price"),
        ]

    def _advance(self, moves: dict[int, dict[str, SAOResponse]] | None) -> None:
        try:
            self._pending = next(self._loop) if moves is None else self._loop.send(moves)
        except StopIteration:
            self._pending = None
            self._done = True

    def _begin_day(self) -> None:
        m = self.market
        for product in range(1, m.n_products):
            self.issues[product] = self._make_issues(product)
        self._product = 1
        self.exogenous_summary = [(a, b) for a, b in m.exogenous_summary[self.day]] if m.publish_exogenous_summary else []
        self._os = make_os(self.issues[1])
        self._pmin, self._pmax = int(self.issues[1][2].min_value), int(self.issues[1][2].max_value)
        self._qmin, self._qmax = m.quantity_range
        buyers = [i for i in range(m.n_agents) if m.levels[i] == 1 and not self.is_bankrupt[i]]
        sellers = [i for i in range(m.n_agents) if m.levels[i] == 0 and not self.is_bankrupt[i]]
        self._buyers, self._sellers = buyers, sellers
        self._buyer: list[int] = []
        self._seller: list[int] = []
        self._negs_of: list[list[int]] = [[] for _ in range(m.n_agents)]
        for b in buyers:
            for s in sellers:
                k = len(self._buyer)
                self._buyer.append(b)
                self._seller.append(s)
                self._negs_of[b].append(k)
                self._negs_of[s].append(k)
        self._pids_of = [[self._partner_id(i, k) for k in negs] for i, negs in enumerate(self._negs_of)]  # partner ids, as _negs_of
        n = len(self._buyer)
        self._running = [True] * n
        self._started = [False] * n
        self._offer: list[Any] = [None] * n
        self._agreement: list[Any] = [None] * n
        self.sold[:] = 0
        self.bought[:] = 0
        self._contracts: list[list[tuple[int, float, bool]]] = [[] for _ in range(m.n_agents)]
        for i, p in enumerate(self.partners):
            if p is not None:
                p.negotiators = {self._partner_id(i, k) for k in self._negs_of[i]}
                p.before_step()

    def _valid(self, outcome: Any) -> bool:
        if outcome is None:
            return False
        try:
            q, t, p = outcome
        except (TypeError, ValueError):
            return False
        if not (self._qmin <= q <= self._qmax and t == self.day):
            return False
        if self._pmin == self._pmax:
            return p == self._pmin
        # a price band: any integer price of the issue
        return self._pmin <= p <= self._pmax and p == int(p)

    def _agree(self, k: int, outcome: tuple) -> None:
        b, s = self._buyer[k], self._seller[k]
        q = int(outcome[0])
        self._stop(k, outcome)
        self._agreement[k] = outcome
        self.n_agreements += 1
        self.bought[b] += q
        self.sold[s] += q
        self._contracts[b].append((q, outcome[2], False))
        self._contracts[s].append((q, outcome[2], True))
        pb, ps = self.partners[b], self.partners[s]
        if pb is not None:
            pb.on_agreement(self._ids[s], outcome, selling=False)
        if ps is not None:
            ps.on_agreement(self._ids[b], outcome, selling=True)

    def _stop(self, k: int, agreement: Any = None) -> None:
        """Ends negotiation k (with `agreement`, or none) and tells `end_listener` about the controlled agents in it."""
        self._running[k] = False
        listener = self.end_listener
        if listener is None:
            return
        b, s = self._buyer[k], self._seller[k]
        for i, j in ((b, s), (s, b)):
            if i in self._controlled:
                listener(i, self._ids[j], agreement)

    def _invalid(self, i: int, k: int, outcome: Any) -> None:
        """Ends negotiation k after agent i's invalid offer (recorded as the world's `invalid_offers` does)."""
        self._stop(k)
        if outcome is not None:
            self.invalid_offers[i].append((self.day, f"fast-{self.day}-{k}", self.round, self._partner_id(i, k), outcome))

    def _apply(self, i: int, negs: list[int], responses: dict[str, Any], first: bool) -> None:
        """Applies agent i's move on `negs` (first: proposals given as outcomes, else `SAOResponse`s)."""
        for k in negs:
            r = responses.get(self._partner_id(i, k))
            self._started[k] = True
            if first:
                outcome = r
                if not self._valid(outcome):
                    self._invalid(i, k, outcome)
                    continue
                self._offer[k] = tuple(outcome)
                continue
            if r is None or r.response == END:
                self._stop(k)
                continue
            if r.response == ACCEPT:
                if self._offer[k] is None:
                    self._stop(k)
                    continue
                self._agree(k, self._offer[k])
                continue
            if r.response == REJECT:
                outcome = r.outcome
                if not self._valid(outcome):
                    self._invalid(i, k, outcome)
                    continue
                self._offer[k] = tuple(outcome)
                continue
            # any other response (e.g. NO_RESPONSE) ends the negotiation (end_on_no_response)
            self._stop(k)

    def _phase(self, movers: list[int], first: bool) -> Generator[frozenset[int], Any, None]:
        """One half-round: the controlled movers (all at once, if any), then the partners (world order)."""
        if self._controlled:
            pending: dict[int, list[int]] = {}
            for i in movers:
                if i not in self._controlled:
                    continue
                negs = [k for k in self._negs_of[i] if self._running[k]]
                if not negs:
                    continue
                if first:
                    # only the first negotiation of the agent was started when its first proposals are asked for
                    self._started[negs[0]] = True
                pending[i] = negs
            if pending:
                self._first_phase = first
                moves = yield frozenset(pending)
                for i, negs in pending.items():
                    responses = (moves or {}).get(i, None) or {}
                    if first:
                        responses = {pid: (None if r is None or r.response == END else r.outcome) for pid, r in responses.items()}
                    self._apply(i, negs, responses, first)
        for i in movers:
            if i not in self._controlled:
                self._move(i, first)

    def _move(self, i: int, first: bool) -> None:
        negs = [k for k in self._negs_of[i] if self._running[k]]
        if not negs:
            return
        partner = self.partners[i]
        assert partner is not None
        if first:
            proposals = partner.first_proposals([self._partner_id(i, k) for k in negs])
            self._apply(i, negs, proposals or {}, first)
            return
        rel = self._rel[self.round]
        offers, states = {}, {}
        for k in negs:
            pid = self._partner_id(i, k)
            offers[pid] = self._offer[k]
            states[pid] = FastState(self.round, rel, self._offer[k], True, True)
        self._apply(i, negs, partner.counter_all(offers, states) or {}, first)

    def _run(self) -> Generator[frozenset[int], Any, None]:
        m = self.market
        while self.day < m.n_steps:
            self._begin_day()
            running = self._running
            first_movers, responders = (
                (self._buyers, self._sellers) if m.negotiation_initiator == "buyer" else (self._sellers, self._buyers)
            )
            for r in range(m.neg_n_steps):
                if not any(running):
                    break
                self.round = r
                yield from self._phase(first_movers, first=r == 0)
                yield from self._phase(responders, first=False)
            self.round = m.neg_n_steps - 1
            for k in range(len(self._running)):
                if self._running[k]:
                    self._stop(k)
            self._end_day()
            self.day += 1

    def _end_day(self) -> None:
        m = self.market
        d = self.day
        sold_q = np.zeros(m.n_products)
        sold_p = np.zeros(m.n_products)
        for i in range(m.n_agents):
            if self.is_bankrupt[i] and not m.penalize_bankrupt_for_future_contracts:
                continue
            inputs = [(q, p) for q, p, is_out in self._contracts[i] if not is_out]
            outputs = [(q, p) for q, p, is_out in self._contracts[i] if is_out]
            iscale, oscale = m.penalty_scales(i, self.trading_prices)
            u, *_ = day_utility(
                inputs,
                outputs,
                int(m.ex_qin[i, d]),
                float(m.ex_pin[i, d]),
                int(m.ex_qout[i, d]),
                float(m.ex_pout[i, d]),
                float(m.costs[i]),
                float(m.disposal_costs[i, d]),
                float(m.shortfall_penalties[i, d]),
                float(m.storage_costs[i, d]),
                iscale,
                oscale,
                iscale,
                int(m.n_lines[i]),
                float(self.balances[i]),
            )
            self.profits[i].append(u)
            self.balances[i] += u
            if self.balances[i] < m.bankruptcy_limit:
                self.is_bankrupt[i] = True
            self.breaches[i].append(_is_breach(m, i, d, inputs, outputs))
            # negotiated sales (the buyer side counts each contract once)
            for q, p, is_out in self._contracts[i]:
                if is_out and q > 0:
                    sold_q[self._product] += q
                    sold_p[self._product] += q * p
        if d % m.financial_report_period == 0:
            self._publish_reports()
        # exogenous contracts are executed too
        sold_q += m.exogenous_summary[d, :, 0]
        sold_p += m.exogenous_summary[d, :, 1]
        self._update_trading_prices(sold_q, sold_p)

    def _publish_reports(self) -> None:
        """Financial reports of every agent, as the real world publishes them at the end of every report day (the
        assets are not published in OneShot worlds)."""
        m, d = self.market, self.day
        for i in range(m.n_agents):
            b = self.breaches[i]
            self.reports[i][d] = FinancialReport(
                agent_id=m.agent_ids[i],
                step=d,
                cash=self.balances[i],
                assets=0,
                breach_prob=sum(b) / len(b) if b else 0.0,
                breach_level=0.0,
                is_bankrupt=bool(self.is_bankrupt[i]),
                agent_name=m.agent_ids[i],
            )

    def _update_trading_prices(self, sold_q: np.ndarray, sold_p: np.ndarray) -> None:
        m = self.market
        has_trade = sold_q > 0
        real = np.divide(sold_p, sold_q, out=np.zeros_like(sold_p), where=has_trade)
        tp, bs, disc = self.trading_prices, self._betas_sum, m.trading_price_discount
        new_tp = tp.copy()
        new_bs = bs.copy()
        new_tp[has_trade] = tp[has_trade] * bs[has_trade] * disc + real[has_trade] * sold_q[has_trade]
        new_bs[has_trade] = bs[has_trade] * disc + sold_q[has_trade]
        new_tp[has_trade] /= new_bs[has_trade]
        self.trading_prices, self._betas_sum = new_tp, new_bs


def _is_breach(m: FastMarket, i: int, d: int, inputs: list, outputs: list) -> bool:
    """Whether agent `i` breached on day `d`, as the real world counts it (`OneShotUFun.is_breach` of the day's
    negotiated quantities plus the exogenous ones; perishable worlds keep no inventory)."""
    qin = sum(q for q, _ in inputs) + int(m.ex_qin[i, d])
    qout = sum(q for q, _ in outputs) + int(m.ex_qout[i, d])
    return qout > min(qin, int(m.n_lines[i]))
