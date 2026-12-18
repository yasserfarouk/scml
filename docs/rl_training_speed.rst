Training RL agents faster
=========================

Each step of an RL environment runs a full SCML world until the agent's next
decision (``OneShotEnv``, which asks the policy when a deployed agent would) or
by one negotiation round (``StdEnv``, and ``OneShotEnv(deployment_timing=False)``),
so almost all the cost of training is the simulation itself. This page explains
how to get the most out of it.

What the environments already do
--------------------------------

- When the world is created without logs (the default), the environment stops
  negmas from rewriting its simulation, negotiation and offer tables to disk
  after every step. This is done in ``reset()`` and does not change contracts,
  scores, observations or rewards; it made a step about five times cheaper.
  Pass ``saved_details_level`` in the context's ``world_params`` if you do want
  these tables.
- Negotiators are called synchronously (``sync_calls``, see below).

Synchronous negotiator calls (``sync_calls``)
---------------------------------------------

By default, negmas runs every call to a negotiator (proposing an offer or
responding to one) in a thread pool so that it can stop a call that exceeds
its per-call time limit. This protects tournaments from slow or hanging
agents but the thread hop is a large part of the cost of a negotiation round.

The RL environments (``OneShotEnv``, ``StdEnv``, ``OneShotMAEnv`` and
``StdMAEnv``) make the worlds they generate call negotiators directly
(negmas's ``sync_calls=True``). The partner agents in a training context are
trusted (built-in agents and the learner itself), so the per-call time limit
is not needed. The responses are the same either way: observations, rewards,
contracts and scores are identical for the same seeds and actions. Only the
per-call time limit is no longer enforced; the time limits of the negotiation
and of the world still apply (``OneShotEnv`` with its default deployment timing
removes the wall-clock limits of its worlds, because the world waits for the learner).
This gave about 1.3 to 1.6 times more environment steps per second
(measured with ``benchmarks/ab_rl.py`` on the built-in OneShot, supplier and
standard environments, with one step per negotiation round; a step of
``OneShotEnv`` now answers one policy call, so its steps per second are not
directly comparable).

Turn it off if your training context contains partner agents that may be
slow or never return (a hanging call would then block training instead of
timing out):

.. code:: python

    env = OneShotEnv(
        action_decoder=FlexibleActionDecoder(context=context),
        observation_encoder=FlexibleObservationEncoder(context=context),
        context=context,
        sync_calls=False,
    )

A ``sync_calls`` value given in the context's ``world_params`` (directly, or
for ``negmas.sao.SAOMechanism`` under ``mechanisms``) always takes precedence
over the environment's option. The environment only changes the worlds it
generates: the context, the worlds' own defaults and tournaments are not
changed, and trained agents deployed in normal worlds (``OneShotRLAgent``,
``StdRLAgent``) run with whatever the world uses (per-call time limits are
enforced in tournaments).

Run several environments in parallel
------------------------------------

A single environment runs on one core. Use a vector environment to run one
environment per core. ``make_vector_env`` wraps gymnasium's
``AsyncVectorEnv`` (one process per environment) and ``SyncVectorEnv``:

.. code:: python

    from functools import partial

    from scml.oneshot.context import FixedPartnerNumbersOneShotContext
    from scml.oneshot.rl import (
        FlexibleActionDecoder,
        FlexibleObservationEncoder,
        OneShotEnv,
    )
    from scml.oneshot.rl.env import make_vector_env


    def make_env(context_type=FixedPartnerNumbersOneShotContext):
        # create everything inside the factory: every environment needs its own
        # observation encoder (it remembers previously received offers)
        context = context_type()
        return OneShotEnv(
            action_decoder=FlexibleActionDecoder(context=context),
            observation_encoder=FlexibleObservationEncoder(context=context),
            context=context,
        )


    if __name__ == "__main__":  # required for multiprocessing on macOS and Windows
        venv = make_vector_env(partial(make_env), n_envs=8)
        obs, info = venv.reset(seed=42)  # environment i is seeded with 42 + i
        obs, rewards, terminated, truncated, info = venv.step(venv.action_space.sample())
        venv.close()

The factory is pickled and sent to each worker process, so it must be a
module-level function (or a ``functools.partial`` of one), not a lambda or a
local function.

Seeded episodes are reproducible across processes (including the worker
processes of ``AsyncVectorEnv``) only if Python's hash seed is fixed: start
training with the environment variable ``PYTHONHASHSEED=0`` (or any fixed
value) if you need reproducible runs.

With stable-baselines3 use its own vector environments, which take the same
kind of factory:

.. code:: python

    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    if __name__ == "__main__":
        venv = make_vec_env(make_env, n_envs=8, vec_env_cls=SubprocVecEnv)
        model = PPO("MlpPolicy", venv)
        model.learn(total_timesteps=100_000)

The trained model is used exactly as when training with a single environment
(e.g. with ``OneShotRLAgent`` and the same codec).

A fast simulator for SCML 2024-2027 OneShot worlds
--------------------------------------------------

In SCML 2027 OneShot every negotiation has the unit prices ``max(1, v - 1) .. v + 1`` around one price ``v``
(the product's trading price, rounded): a price band ``b = 1``. RL observations and actions have one price
index per price of the band (``FlexibleObservationEncoder`` and ``FlexibleActionDecoder`` with
``n_prices = 2b + 1``). In single-price worlds (``make_single_price_context()``) they ignore the price
(``PriceFreeObservationEncoder`` and ``PriceFreeActionDecoder``). In SCML 2024-2026 OneShot worlds every negotiation
has the two prices ``max(1, ceil(p) - 1)`` and ``max(1, ceil(p))`` of the trading price ``p``
(``scml.oneshot.rl.single_price.two_price_range``). For all of them, ``scml.oneshot.rl.fastsim``
provides ``FastOneShotEnv``. It is a gymnasium environment backed by a
simulator that keeps only the game rules: the days, the negotiation schedule,
profits, bankruptcy and trading prices, written in plain python with no negmas
world or mechanisms. It is much faster than ``OneShotEnv`` per simulated day
(see ``benchmarks/bench_fastsim.py``). Use it with any parallel or vector
environment as above:

.. code:: python

    from scml.oneshot.context import ANACOneShotContext
    from scml.oneshot.rl.fastsim import FastOneShotEnv, FastOneShotMAEnv

    env = FastOneShotEnv(context=ANACOneShotContext(year=2027))
    # train, e.g. PPO("MlpPolicy", env).learn(...)

Deploy the trained model with ``OneShotRLAgent(models=[model])``. A
``OneShotRLAgent`` created without a codec uses the same codec as the
environment's defaults (price-aware with ``n_prices = 2b + 1`` in a price-band
world, price-free in a single-price world). The environment
matches what a deployed agent experiences in a competition world:

- one step per negotiation round in which the agent has running
  negotiations;
- the partners' offers are already visible when they move first;
- the last day is played;
- the offer history is empty at the start of an episode.

``OneShotEnv`` also plays the last day, starts every episode with an empty
offer history and asks the policy exactly when a deployed agent would (it runs
the real world and hands each policy call of its ``OneShotRLAgent`` to the
learner; see ``scml.oneshot.rl.driver.WorldDriver``). It works for every year
and price rule but is much slower than the fast simulator.

For several learning agents in one world, ``FastOneShotMAEnv`` is the fast
counterpart of ``OneShotMAEnv``. It has the same PettingZoo-parallel API:

- agents are keyed ``agent_0``, ``agent_1``, ... in the order of the
  context's placeholders, honouring ``placeholder_levels``;
- observations, rewards and infos are dicts keyed by agent;
- an agent with nothing to decide in a step is inactive
  (``infos[agent]["active"]`` is ``False``).

One step is half a negotiation round: buyers act, then sellers. A seller
therefore sees the offers buyers made in the same round, as deployed agents
do:

.. code:: python

    from scml.oneshot.agents import Placeholder

    env = FastOneShotMAEnv(
        context=ANACOneShotContext(year=2027, placeholder_types=(Placeholder,) * 3)
    )
    obs, infos = env.reset(seed=0)
    actions = {k: env.action_space(k).sample() for k in env.active_agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)

Switching between the fast and the standard simulator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``make_rl_env`` (single agent) and ``make_marl_env`` (several agents) build
the environment with the fast or the standard simulator from one switch,
with the same codec and rewards either way:

.. code:: python

    from scml.oneshot.rl import make_rl_env, make_vector_env
    from scml.oneshot.rl.marl import make_marl_env

    env = make_rl_env(fast="auto", n_steps=20)  # FastOneShotEnv in 2027 OneShot worlds
    slow = make_rl_env(fast=False, n_steps=20)  # OneShotEnv: real worlds
    # OneShotEnv: the fast simulator does not support worlds before 2024
    old = make_rl_env(fast="auto", year=2023, n_steps=20)
    multi = make_marl_env(n_agents=3, fast="auto", n_steps=20)  # FastOneShotMAEnv
    venv = make_vector_env(
        n_envs=2, asynchronous=False, fast="auto", env_params={"n_steps": 20}
    )

``fast=True`` (or ``"fast"``) always uses the fast simulator and raises
``ValueError`` for contexts it does not support (std, years before 2024,
partners without a fast port, ``negotiation_initiator="random"``); ``fast=False`` (or ``"standard"``) runs real
worlds; ``fast="auto"`` uses the fast simulator whenever it supports the
context. Train with the fast simulator for speed and use the standard one for
other years, the Std track, other partners, or to double-check a policy in
real worlds.

The simulator is validated against real worlds (``tests/rl/test_fastsim.py``):

- **replay parity:** a deployed agent's calls, observations, decoded actions,
  every agent's daily profits and the trading prices are identical when the
  same market is replayed with the same moves. This also holds with 2-3
  deployed agents in one world, including agents negotiating with each other,
  with sellers making the first offers (``negotiation_initiator="seller"``)
  and in worlds where most agents go bankrupt;
- **training markets:** a market generated from a context for training is the
  world the context builds from the same seed (static data, daily penalties,
  partner types and parameters);
- **partner parity:** the fast ports of ``GreedyOneShotAgent``,
  ``RandDistOneShotAgent`` and ``EqualDistOneShotAgent`` take the same
  decisions as the real agents, from the same state and random state;
- **rule tests:** profits are computed as ``OneShotUFun`` computes them;
- **distribution checks** on markets of partner agents only.

What it does not do:

- It supports only the default partner types of the OneShot contexts, two
  production levels, perishable goods, same-day negotiations and buyers or
  sellers making the first offers (not ``negotiation_initiator="random"``).
  Other settings raise ``ValueError``.
- Episodes generated from a seed differ from the real world's episodes for the
  same seed, because random numbers are drawn in a different order. The
  distributions are the same.
- When an agent cannot pay for all of a day's inputs and several of them have
  the same price, its profit depends on the order of those contracts, which
  can differ from the real world's (this only happens close to bankruptcy).
- The relative times in observations are step-based. In real worlds with
  finite time limits, negmas also mixes in wall-clock time.

Tips
----

- Keep ``extra_checks=False`` (in the environment and the codec) for long
  training runs; the checks are meant for debugging.
- ``benchmarks/bench_rl.py`` measures steps/second, reset and episode times
  for the built-in environments and can profile one of them
  (``--profile oneshot``).
