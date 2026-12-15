=====================================================
Bilateral worlds: one supplier, one consumer
=====================================================

A bilateral world has exactly two factories: a supplier (level 0) and a consumer (level 1). It is the simplest
SCML setting: every factory has one partner. It follows the rules of the chosen year (its world type and the defaults
of its ``generate``). Only the size is fixed.

Creating worlds
---------------

.. code-block:: python

    from scml.oneshot import bilateral_world
    from scml.oneshot.agents import GreedyOneShotAgent, RandDistOneShotAgent

    world = bilateral_world(
        GreedyOneShotAgent, RandDistOneShotAgent, n_steps=20
    )  # both sides chosen
    world = bilateral_world(
        consumer=GreedyOneShotAgent, n_steps=20
    )  # the supplier is drawn
    world = bilateral_world(year=2024, seed=3)  # both drawn, 2024 rules
    world.run()

A side left as ``None`` is drawn from ``pool`` (default: the background agents of the year,
``scml.oneshot.bilateral_pool(year)``). A side can also be ``(type, params)``. Other keyword arguments go to the world
type's ``generate`` (e.g. ``n_lines``) or to the world's constructor (e.g. ``neg_n_steps``), depending on their name.
With ``seed``, two calls give the same world, including the per-day penalties drawn when the world is created.
``bilateral_config`` returns the configuration instead of the world. ``scml.std.bilateral_world`` and
``scml.std.bilateral_config`` are the Std counterparts.

The context
-----------

``scml.oneshot.context.BilateralContext`` (``scml.std.context.BilateralStdContext`` for Std) generates these worlds
for RL. Its placeholders (the controlled factories) are on one side:

=================  ==========================================================  =================================
``side``           controlled factories                                        codec slots (default codec)
=================  ==========================================================  =================================
``"supplier"``     the supplier                                                one consumer
``"consumer"``     the consumer                                                one supplier
``"either"``       one factory, on a side drawn for every world                one supplier and one consumer
``"both"``         both factories (self-play in the simplest setting)          one supplier and one consumer
=================  ==========================================================  =================================

The other factory runs an agent drawn from ``non_competitors`` (default: the year's background agents). A single
type fixes the partner. ``repeat_world=True`` generates one world and repeats it exactly in every episode. Every world
gets a copy of the same config and is created from the same random state, so the per-day penalties repeat too, in both
simulators. Pass ``world_seed`` to get the same world in every process.

.. code-block:: python

    from scml.oneshot.context import BilateralContext
    from scml.oneshot.rl import make_rl_env
    from scml.oneshot.rl.marl import evaluate_single_factory, make_marl_env, rl_agent_params
    from scml.oneshot.rl.selfplay import make_selfplay_env, train_selfplay_policy

    context = BilateralContext(
        side="supplier", non_competitors=(GreedyOneShotAgent,), n_steps=20
    )
    env = make_rl_env(
        context, fast="auto"
    )  # the fast simulator (its partners have fast ports)

    both = BilateralContext(side="both", n_steps=20)
    marl = make_marl_env(both, fast="auto")  # agent_0: the supplier, agent_1: the consumer
    selfplay = make_selfplay_env(context=both, fast="auto")  # codec sized from the context
    model = train_selfplay_policy(total_timesteps=TIMESTEPS, context=both, fast="auto")

``fast="auto"`` uses the fast simulator whenever every agent in ``non_competitors`` has a fast port. A deployed model
(``rl_agent_params(model, context)``) only uses its model on the side(s) of the context. On the other side it falls
back to its fallback agent.

Training a policy
-----------------

.. code-block:: python

    from stable_baselines3 import PPO

    model = PPO("MlpPolicy", make_rl_env(context, fast="auto")).learn(TIMESTEPS)
    print(
        evaluate_single_factory(
            {"PPO": rl_agent_params(model, context), "Greedy": GreedyOneShotAgent},
            n_worlds=20,
            context=context,
        )
    )

``benchmarks/bilateral_rl.py`` trains PPO and SAC (with the continuous codec) for both sides against a fixed partner,
a random partner from the pool and a repeated world. It compares them on the same real worlds with the built-in
agents, a random policy and a fixed-offer reference. It also records the learning curves (``--plot``) and counts
the invalid offers of every evaluated agent. ``--codecs default,onesided`` also trains with the one-sided codec
(``scml.oneshot.rl.onesided.make_onesided_codec``) on the supplier and consumer sides.
``examples/rl/bilateral.py`` shows the one-line creation, a self-play run and an RL run.
