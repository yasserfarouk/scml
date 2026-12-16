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

    env = make_rl_env(context, fast="auto")
    model = PPO("MlpPolicy", env, gamma=1.0).learn(TIMESTEPS)
    print(
        evaluate_single_factory(
            {"PPO": rl_agent_params(model, context), "Greedy": GreedyOneShotAgent},
            n_worlds=20,
            context=context,
        )
    )

Use ``gamma=1.0`` (no discounting). One environment step is one negotiation round, not one day, and the profit of a day
is paid when the day ends. With the usual ``gamma=0.99``, a policy that closes every day in the first round collects its
20 daily profits within 20 steps, and one that holds out for a better price collects them over 400 steps, discounted much
more. Closing at once at the worst price of the band is then worth more than bargaining, although its score is much
lower, and PPO converges to it. The score is the undiscounted sum of the daily profits and episodes are short (at most
``n_steps`` days times the rounds of a negotiation), so no discount is needed. Learning to hold out takes longer than
learning to close at once: expect a first plateau, and train for about a million steps.

What to expect
~~~~~~~~~~~~~~

Scores of PPO (the stable-baselines3 defaults with ``gamma=1.0``, the default codec, 1M steps) in 2027 worlds of 20 days,
without and with a bonus for keeping negotiations open early in training (see below):

==========  ==============  =====================  =====================  ========  ================
Side        Partner         PPO                    PPO with the bonus     RandDist  Best fixed offer
==========  ==============  =====================  =====================  ========  ================
supplier    repeated world  1.168 (1.136 - 1.204)  1.203 (1.196 - 1.205)  1.123     1.184
supplier    fixed           1.035 (1.028 - 1.036)  1.037 (1.035 - 1.049)  1.014     1.045
supplier    random          1.078 (1.076 - 1.106)  1.108 (1.091 - 1.126)  1.093     1.155
consumer    repeated world  1.139 (1.116 - 1.145)  1.159 (1.023 - 1.160)  1.066     1.161
consumer    fixed           1.086 (1.080 - 1.095)  1.108 (1.096 - 1.116)  1.100     1.161
consumer    random          1.103 (1.101 - 1.113)  1.102 (1.095 - 1.116)  1.094     1.159
==========  ==============  =====================  =====================  ========  ================

- A score of 1 is no profit. Every score is the mean over the same 40 real worlds, and the PPO columns give the median
  and the range of four training seeds.
- *Repeated world*: one world against ``GreedyOneShotAgent``, repeated in every episode. *Fixed*: the same partner in a
  new world every episode. *Random*: also a new partner from the year's background agents every episode.
- *RandDist* is ``RandDistOneShotAgent`` in the same seat. *Best fixed offer* always offers the quantity it needs at one
  price of the band, the best one for these worlds.
- Without the bonus, some seeds settle for the middle price of the band instead of holding out for the best one, and PPO
  is below RandDist in two settings. With it, the median is above RandDist in all six, and above the best fixed offer in
  one.
- The table was measured before a fix of the default discrete observations: these policies did not see how much they
  still needed or how late the negotiation was. Scores after the fix may differ (not measured yet).
- The last updates of PPO can spoil a good policy: the seed that scored 1.023 played as well as the others until 8k steps
  before the end. Keeping the best policy of the training run should avoid it (not tested here).

We recommend the bonus for both sides. It is a reward function that you pass to the environment. It adds a small reward
for every round after which the negotiation is still open, and decays to zero during training, so that the final policy
is trained on the score alone:

.. code-block:: python

    from scml.oneshot.rl import OpenNegotiationReward

    # 0.0005 of the initial balance per round, decaying to 0 over the first half of training
    reward = OpenNegotiationReward(bonus=0.0005, decay_steps=max(1, TIMESTEPS // 2))
    env = make_rl_env(context, fast="auto", reward_function=reward)
    model = PPO("MlpPolicy", env, gamma=1.0).learn(TIMESTEPS)

Keep it small: staying in the negotiation all day must earn less than an agreement.

``benchmarks/bilateral_rl.py`` trains PPO and SAC (with the continuous codec) for both sides against a fixed partner,
a random partner from the pool and a repeated world. It compares them on the same real worlds with the built-in
agents, a random policy and a fixed-offer reference. It also records the learning curves (``--plot``) and counts
the invalid offers of every evaluated agent. ``--codecs default,onesided`` also trains with the one-sided codec
(``scml.oneshot.rl.onesided.make_onesided_codec``) on the supplier and consumer sides. PPO uses
``gamma=1`` and the bonus described above (``--open-bonus 0`` turns it off).
``examples/rl/bilateral.py`` shows the one-line creation, a self-play run and an RL run.
