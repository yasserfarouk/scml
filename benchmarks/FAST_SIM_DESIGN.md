# Design proposal: an RL-only fast OneShot simulator

Status: **implemented for single-price (SCML 2027) OneShot worlds** in `scml.oneshot.rl.fastsim`
(approved 2026-12-12). Differences from this proposal:

- The target is what a deployed `OneShotRLAgent` experiences in a competition world, not `OneShotEnv`.
- Negotiations are simulated as synchronous rounds (buyers move, then sellers), which is the schedule
  negmas produces with synchronous OneShot agents; the replay parity test checks it against real worlds.
- Partner agents are line-by-line ports that draw from the same random generators as the real agents, checked
  decision by decision inside real worlds (partner parity test).
- See `docs/rl_training_speed.rst` for usage and limits, and `tests/rl/test_fastsim.py` for the validation.

The original proposal follows.

On hold (coordinator, 2026-12-12): the game rules are under evaluation and may change for
2027, and a second rule implementation would have to mirror them. The sim-speed work has
also replaced the pandas-based `_make_negotiation_record` in `world.py`, so the per-step
cost below is smaller once that lands.

Note from the marl-tests work: today's `OneShotEnv` does not match deployment exactly.
Its first observation of a day has no offers, while a deployed `OneShotRLAgent` already
sees its partners' offers. The number of calls per day differs, and the env never plays the last
day. A fast simulator must choose whether to match `OneShotEnv` or the deployed agent;
these are different targets.

## Why

After the per-step logging fix, one `OneShotEnv.step()` costs ~8 ms, of which the RL
layer (observation encoding, action decoding, reward) is ~4%. The rest is the negmas
`World`/`SAOMechanism` machinery: per-negotiation records built with pandas
(`_make_negotiation_record`, ~30%), thread-pool time-limit wrappers around every
negotiator call (`sync_calls=False`, ~18%), controlled-negotiator indirection,
state copies (`state4history`, `copy`/`deepcopy`), contract registration, etc.
None of that is needed to compute what an RL agent observes. A purpose-built
simulator that keeps only the game rules can be expected to be 20-50x faster per step.

## Goal and what "behaves the same" means

1. **The trained policy is unchanged when deployed.** The simulator exposes an
   AWI-compatible read-only object, so the *existing* `ObservationManager`,
   `ActionManager` and `RewardFunction` classes run unmodified on it. A model trained
   on it is packaged exactly as today (`OneShotRLAgent` + the same managers) and runs
   in normal SCML worlds / the competition.
2. **Same rules, same encoding** - not bit-identical trajectories. Under identical
   conditions (same profiles, exogenous contracts, partner offers and agent actions)
   the fast simulator must produce the same observations, agreements, profits and
   rewards as the real world. Random streams (world generation, partner agents'
   randomness) are *not* reproduced, so episodes generated from the same seed will
   differ from `OneShotEnv`'s.

## Scope (first version)

- OneShot (perishable) only: `SCML2024OneShotWorld` rules, 2 processes, the
  contexts used for RL (`FixedPartnerNumbersOneShotContext`, `SupplierContext`,
  `ConsumerContext`, `ANACOneShotContext` ...). Std later.
- Partner agents: re-implementations of the default non-competitors
  (`GreedyOneShotAgent`, `RandDistOneShotAgent`, `EqualDistOneShotAgent`) written
  against the same small state interface; plus an adapter that runs *any* real
  `OneShotAgent` (slower, but exact) for validation.
- World generation: reuse `context.make_config()` (same distribution of worlds), then
  build the fast simulator from the config instead of instantiating the negmas world.

## Architecture (new, additive module `scml/oneshot/rl/fastsim/`)

| part | content |
| --- | --- |
| `config.py` | takes the dict from `context.make_config()`: profiles, exogenous contracts, catalog prices, penalties, n_steps, neg_n_steps |
| `market.py` | numpy arrays per agent: exogenous quantities/prices per day, production cost, disposal/shortfall penalties, trading prices update rule (same as world) |
| `negotiation.py` | vectorised SAO with `one_offer_per_step` semantics for all (buyer, seller) pairs of a day: offer matrix, accept/reject/end flags, round counter, relative time |
| `profit.py` | end-of-day contract execution and profit/penalty computation identical to `OneShotUFun` / world `_execute` |
| `awi.py` | `FastAWI`: implements the ~35 AWI members the RL managers and rewards read (`current_offers`, `current_states`, `current_nmis`, `current_*_outcome_space`, `needed_sales/supplies`, `exogenous_contract_summary`, `trading_prices`, `current_score`, ...) |
| `env.py` | `FastOneShotEnv(gym.Env)` with the same constructor arguments and spaces as `OneShotEnv` |

## Validation plan (written before the simulator)

1. **Replay parity test**: run real `OneShotEnv` episodes and record per step the world
   config, every partner offer and response, and the RL agent's actions. Replay them in
   the fast simulator with partners forced to the recorded responses. Require identical
   observations (bitwise), agreements, per-day profits and rewards.
2. **Rule unit tests**: profit/penalty of hand-made days against `OneShotUFun`.
3. **Partner-agent parity**: run each re-implemented partner agent and the real one on
   the same states with the same RNG and compare responses.
4. **Deployment test** (shared with the marl-tests work): a policy run in
   `FastOneShotEnv`, then in a normal world through `OneShotRLAgent`, gets the same
   observations and makes the same decisions under the same conditions.
5. Distribution check: compare score/agreement-rate statistics of random and greedy
   policies in both simulators over many seeds.

## Risks

- Rule drift: any future change in `world.py`/`ufun.py` must be mirrored. The replay
  parity test in CI catches it.
- Partner behaviour fidelity: training against re-implemented partners can exploit
  differences. The exact-agent adapter and the distribution check limit this.
- Effort: roughly 1.5-3k lines plus tests.
