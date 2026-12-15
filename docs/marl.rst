=====================================
Multi-agent reinforcement learning
=====================================

.. note::

   To train with the policy in EVERY factory (no built-in agents, the worlds of the self-play evaluation), or one
   learner against frozen copies of itself, see :doc:`rl_selfplay`.

Why MARL in SCML
----------------

The SCML 2027 MARL track is **evaluated like the normal OneShot competition**: your agent controls
**one factory** of a standard 2027 world, next to built-in agents and other teams' agents.
Multi-agent RL is the **training method**: one policy controls several factories of each training
world at once (self-play). The hope is that a policy trained against copies of itself learns an
equilibrium-like strategy that is hard to exploit and still scores well when it is the only learner in
the world. So you

1. train with several controlled factories (a shared policy, or a population of policies),
2. deploy the policy as an ordinary ``OneShotRLAgent`` controlling ONE factory, and
3. evaluate it in one factory of normal worlds: against built-in agents, past winners, and by its
   exploitability (what a best response trained against it gains).

A world in which ALL factories are controlled (one strategy runs the whole market) is supported (pass
such a context to ``make_marl_env``) and may become a separate track, but it is not the main target.

Install the trainers with ``pip install "scml[marl]>=0.9.0"`` (stable-baselines3, PettingZoo, SuperSuit) or
``pip install "scml[rllib]>=0.9.0"`` (RLlib). Every snippet below is run by ``tests/rl/test_marl_docs.py``
with tiny budgets.

Train, deploy, evaluate (stable-baselines3)
-------------------------------------------

.. code-block:: python

    from scml.oneshot.agents import GreedyOneShotAgent, SyncRandomOneShotAgent
    from scml.oneshot.rl.marl import (
        evaluate_single_factory,
        rl_agent_params,
        train_shared_policy,
    )

    # one PPO policy controls 4 factories of every 20-day training world (2027 rules)
    model = train_shared_policy(
        total_timesteps=TIMESTEPS, n_agents=4, n_steps=20, fast=True
    )

    # the same factory of the same worlds for every candidate: scores are comparable
    results = evaluate_single_factory(
        {
            "marl": rl_agent_params(model),
            "greedy": GreedyOneShotAgent,
            "sync-random": SyncRandomOneShotAgent,
        },
        n_worlds=N_WORLDS,
        n_steps=20,
    )
    for name, r in results.items():
        print(name, r["mean"], "fallbacks:", r["fallbacks"])

``train_shared_policy`` turns every controlled factory into one sub-environment of a
stable-baselines3 ``VecEnv`` (via SuperSuit), so any SB3 algorithm supporting ``MultiDiscrete``
actions (PPO, A2C) trains one shared policy. ``rl_agent_params`` gives the parameters of a
``OneShotRLAgent`` that runs the model in any world. ``fallbacks`` counts worlds in which the agent did
**not** use the policy (see `Deployment`_); those scores are not the policy's.

The environment
---------------

.. code-block:: python

    from scml.oneshot.rl.marl import make_marl_env

    env = make_marl_env(n_agents=3, n_steps=10)  # 2027 worlds, 3 controlled factories
    observations, infos = env.reset(seed=42)
    while env.agents:
        actions = {
            agent: env.action_space(agent).sample()
            for agent in env.agents
            if infos[agent]["active"]  # inactive agents need no action
        }
        observations, rewards, terminations, truncations, infos = env.step(actions)

``make_marl_env`` returns a ``OneShotMAEnv`` (PettingZoo parallel API): every step takes one action per
agent and returns dicts keyed ``agent_0``, ``agent_1``, ... It uses the fast settings (synchronous
negotiator calls, no per-step logs) and, by default, the codec of a deployed ``OneShotRLAgent``, chosen from
the world rules of the context: in 2027 (currently a price band of ``b = 1`` around one price per negotiation) the
price-aware codec with one price index per price of the band (``n_prices = 2b + 1``), in single-price worlds
(e.g. ``make_single_price_context()``) the price-free codec (quantities only), for earlier years
(``year=2024``) the flexible price-aware codec. A context's ``world_params`` replace the year's world rules (e.g.
``ANACOneShotContext(year=2027, world_params={"price_band": 2})``; the worlds then issue a
``WorldRuleOverrideWarning``), and the codec and both simulators follow them. Options:

- ``context=``: any context; its ``placeholder_types`` are the controlled factories (use
  ``placeholder_levels`` to fix their levels). A context generating only placeholders controls ALL
  factories.
- ``observation_encoder=`` / ``action_decoder=``: any encoder or decoder (or a function of the context), e.g. the
  situation-aware codec of ``scml.oneshot.rl.situation``. Each agent gets its own copy. Pass
  ``check_context=False`` for a codec whose context is broader than the environment's.
- ``reward_function=``: one for all agents or one per agent (default: the change of the agent's score).
- ``fast=True``: use ``FastOneShotMAEnv`` (single-price or price-band OneShot worlds such as 2027, with built-in partners): about 25x
  more simulated days per second, and the policy is asked for actions exactly when a deployed
  ``OneShotRLAgent`` is. ``fast="auto"`` uses it whenever it supports the context and ``OneShotMAEnv``
  otherwise; ``fast=True`` raises ``ValueError`` when it does not. ``"fast"``/``"standard"`` are aliases of
  ``True``/``False``. The same switch exists for single-agent RL (``scml.oneshot.rl.make_rl_env``) and is
  forwarded by ``train_shared_policy``, ``train_best_response`` and ``make_sb3_vec_env``. The MARL template
  exposes it as ``SIMULATOR`` in ``myagent/common.py`` and ``python -m myagent.train --simulator
  auto|fast|standard`` (both modes).
- ``deployment_timing=True``: for worlds the fast simulator does not cover (Std, earlier years, other
  partners), run the real world and ask each policy to act exactly when a deployed agent is asked
  (needs ``scml.oneshot.rl.driver``). Policy calls come one at a time, so each step has one active agent.

``as_pettingzoo(env)`` wraps it as a real ``pettingzoo.ParallelEnv`` (it passes
``pettingzoo.test.parallel_api_test``) for libraries that check the type.

For the standard track pass ``track="std"`` to ``make_marl_env``, ``evaluate_single_factory`` (and pass the
std training context to ``rl_agent_params``; the policy then runs in a ``StdRLAgent``). It uses ``StdMAEnv``
and the std flexible codec; every helper above works the same way.

Best responses and exploitability
---------------------------------

.. code-block:: python

    from functools import partial

    from scml.oneshot.rl import model_wrapper
    from scml.oneshot.rl.marl import exploitability, make_marl_env

    policy = model_wrapper(model, deterministic=True)
    gap = exploitability(
        policy,
        partial(make_marl_env, n_agents=4, n_steps=20),
        total_timesteps=TIMESTEPS,
        n_episodes=N_WORLDS,
    )
    print(gap)  # {'policy': ..., 'best_response': ..., 'gap': ...}

``SingleAgentView(env, others=policy)`` is a gymnasium environment for one controlled factory while
the others follow fixed policies; ``train_best_response`` trains on it. Use it also for independent
learners (train each seat in turn) or as the single-agent baseline with ``n_agents=1``.

RLlib (per-agent or shared policies)
------------------------------------

``examples/marl/rllib_selfplay.py`` trains with RLlib's multi-agent PPO on
``ParallelPettingZooEnv(as_pettingzoo(make_marl_env(...)))``, with either one shared policy
(``policy_mapping_fn=lambda agent_id, *a, **k: "shared"``) or one policy per factory, and deploys an
RLlib module as a ``OneShotRLAgent`` policy. Observations are ``MultiDiscrete``: add RLlib's
``FlattenObservations(multi_agent=True)`` connector.

Deployment
----------

A ``OneShotRLAgent`` uses its model only if its codec's context accepts the world; otherwise it
silently plays its ``fallback_type`` (``GreedyOneShotAgent``). A training context rejects worlds
with other teams' agent types and worlds whose length is outside its ``n_steps`` range.
``rl_agent_params`` (and ``deployment_context(context)`` if you build the codec yourself) use a
context that accepts any agent type and any number of days, with unchanged spaces. A competitor
class simply loads the model in its constructor, see ``examples/templates/marl`` (the 2027 MARL
template: train, evaluate, submit).

Known limitations
-----------------

- ``OneShotMAEnv`` (and ``StdMAEnv``) query the policy at slightly different moments than a deployed agent:
  they ask for an action at every negotiation step (the first observation of a day has no offers yet),
  while a deployed agent is first asked when its partners' offers arrive. ``fast=True`` and
  ``deployment_timing=True`` do not have this gap. Always evaluate the deployed agent (``evaluate_single_factory``), not only training returns.
- With parameter sharing, agents without running negotiations in a step still appear in the SB3
  ``VecEnv``; their actions are ignored.
- Each placeholder gets its own agent type and parameters (``agent_types=`` / ``agent_params=`` of
  ``OneShotMAEnv``; ``OneShotRLAgent`` instances with different policies in one world). Contexts record
  which factory each placeholder is (``placeholder_indices``), so agent keys map exactly to factories.
