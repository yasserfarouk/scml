============================================
The built-in RL agent and how it was trained
============================================

``PretrainedRLOneShotAgent`` plays OneShot with a small neural network shipped with scml. It is a **baseline**: it shows a
complete recipe that you can copy and improve when you design your own RL agent.

.. code-block:: python

    from scml.oneshot.agents import EqualDistOneShotAgent, PretrainedRLOneShotAgent
    from scml.oneshot.world import SCML2027OneShotWorld

    world = SCML2027OneShotWorld(
        **SCML2027OneShotWorld.generate(
            [PretrainedRLOneShotAgent, EqualDistOneShotAgent], n_steps=20
        )
    )
    world.run()

Playing needs numpy only. Training needs ``pip install scml[rl]`` (stable-baselines3).

Buyer and seller
----------------

In OneShot a factory either only buys (last level) or only sells (first level). These are different problems, so each
has its own policy, and the agent uses the one that fits its position:

* **Buyer:** ``oneshot_2027_buyer``
* **Seller:** ``oneshot_2027_seller``

In worlds of exactly one supplier and one consumer (see :doc:`rl_bilateral`), two other policies play instead:

* **Buyer:** ``oneshot_2027_bilateral_buyer``
* **Seller:** ``oneshot_2027_bilateral_seller``

Where none fits, such as in worlds of earlier years, the built-in ``SyncRandomOneShotAgent`` plays. The rest of this page is
about the first two policies. :doc:`rl_bilateral` describes how the bilateral ones were trained.

The network
-----------

Both policies are plain multilayer perceptrons of the same shape (buyer: 10,441 parameters, seller: 12,297). The seller
has more inputs. A policy is called every negotiation round and answers all partners at once.

.. figure:: _static/rl_agent_network.svg
   :width: 100%
   :alt: 88 inputs (16 general and 24 for each of three partners; 117 for the seller), two hidden layers of 64 units, and 9 outputs
         (response, quantity and price for each partner). Two critics of the same size are used only in training.

**Inputs** (all scaled to 0-1):

* *General:* what the agent still needs, its exogenous quantity and what it has secured; the time; its costs, penalties
  and break-even price; its market share; how many negotiations are running; how past days went.
* *Per partner:* the state of the negotiation, the partner's current and three previous offers, the agent's last offer,
  and averages over past days with that partner (agreement rate, quantity, price and time, its first offers, and how
  often it accepted the agent's offers).
* *Seller only:* the balance of supply and demand and the price trend of the market; for each partner, what is happening
  in the agent's other negotiations, and the partner's latest financial report.

**Outputs** (three per partner): end, accept or counter-offer; the quantity to offer; the price to offer. Each output's
range is cut into intervals, one per choice. The seller uses ``hold_prior=True``: the middle of the range, where a new
policy starts, means "counter at my best price", so it must learn to give way instead of learning to hold.

**Reward:** the change of the agent's score at each step (the default of ``make_rl_env``).

``GENERAL_FEATURES`` and ``PARTNER_FEATURES`` in ``scml.oneshot.rl.onesided`` list the exact inputs.

Training
--------

Both were trained with SAC (soft actor-critic) on a CPU, in one to two hours each.

* **Buyer:** first in the fast simulator against built-in agents, then in full worlds with finalists of past competitions
  added to the opponents.
* **Seller:** in the fast simulator only, against built-in agents and *price-blind* buyers. These offer a low price but
  accept any price, as many past agents do, so they teach the seller not to accept the first offer.

.. figure:: _static/rl_agent_training.svg
   :width: 100%
   :alt: Evaluation return of the shipped policies during training. The buyer rises steadily in stage 1 and is noisy in
         stage 2. The seller peaks at 600,000 steps.

   Training of the shipped policies (band: standard error). Each panel has its own opponents, so compare values only
   within a panel. A checkpoint was saved every 100,000 steps, and the best ones were then compared in full worlds.

Training parameters
~~~~~~~~~~~~~~~~~~~

=====================  ==============  ===================  =====================
Differs                Buyer, stage 1  Buyer, stage 2       Seller
=====================  ==============  ===================  =====================
Simulator              fast            full worlds          fast
Opponents              built-in        built-in, finalists  built-in, price-blind
Training steps         1,500,000       800,000              1,500,000
Shipped checkpoint                     700,000              600,000
Starts from            random          end of stage 1       random
Random steps at start  5,000           10,000               5,000
Shipped seed           1               1                    0
=====================  ==============  ===================  =====================

==================================  =================================
Same for all                        Value
==================================  =================================
Worlds                              2027 rules, price band 1, 50 days
Hidden layers (policy and critics)  64, 64 (ReLU)
Optimizer                           Adam, learning rate 0.0003
Batch size                          256
Replay buffer                       1,000,000 steps (starts empty)
Discount (gamma)                    0.99
Target update (tau)                 0.005
Updates                             1 per step
Entropy coefficient                 automatic (target -9)
Reward normalization                ``VecNormalize``
Observation normalization           none (inputs are already 0-1)
Parallel environments               1
Random seeds tried                  0 and 1
==================================  =================================

Versions: stable-baselines3 2.9, PyTorch 2.15, gymnasium 1.2.

The built-in opponents are ``GreedyOneShotAgent``, ``RandDistOneShotAgent`` and ``EqualDistOneShotAgent``. The finalists, from
the ``scml-agents`` package, are all 2024 and 2025 OneShot finalists, plus ``Neko``, ``QuantityOrientedAgent``, ``CCAgent`` and
``KanbeAgent`` from 2022 and 2023.

Train your own
--------------

This is stage 1 of the buyer:

.. code-block:: python

    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from scml.oneshot.context import ConsumerContext
    from scml.oneshot.rl.env import make_rl_env
    from scml.oneshot.rl.onesided import make_onesided_codec
    from scml.oneshot.rl.pretrained import export_policy, onesided_policy_meta
    from scml.oneshot.rl.single_price import make_price_band_context

    TIMESTEPS = 1_500_000


    def make_env(fast=True, **kwargs):
        context = make_price_band_context(ConsumerContext, year=2027, n_steps=50, **kwargs)
        encoder, decoder = make_onesided_codec(context, continuous_actions=True)
        return make_rl_env(
            context=context,
            fast=fast,
            observation_encoder=encoder,
            action_decoder=decoder,
        )


    def normalized(make):
        return VecNormalize(DummyVecEnv([make]), norm_obs=False, norm_reward=True)


    model = SAC(
        "MlpPolicy",
        normalized(make_env),
        learning_starts=5_000,
        buffer_size=1_000_000,
        batch_size=256,
        policy_kwargs={"net_arch": [64, 64]},
        seed=1,
    )
    model.learn(TIMESTEPS)
    model.save("stage1.zip")

Stage 2 continues in full worlds. Pass any opponents you like, including your own agents:

.. code-block:: python

    from scml.oneshot.agents import EqualDistOneShotAgent, GreedyOneShotAgent

    OPPONENTS = (GreedyOneShotAgent, EqualDistOneShotAgent)  # add stronger agents here

    model = SAC.load(
        "stage1.zip",
        env=normalized(lambda: make_env(fast=False, non_competitors=OPPONENTS)),
        custom_objects={"learning_starts": 10_000},
    )
    model.learn(TIMESTEPS // 2)

For a seller, use ``SupplierContext``, the role ``"seller"`` and the codec
``make_onesided_codec(context, continuous_actions=True, hold_prior=True, market=True, others=True, financial=True)``, and
add the price-blind buyers to the opponents. The fast simulator needs its own version of every opponent, registered in
``FAST_PARTNERS``:

.. code-block:: python

    from negmas import ResponseType, SAOResponse

    from scml.oneshot.agents import RandDistOneShotAgent
    from scml.oneshot.common import UNIT_PRICE
    from scml.oneshot.rl.fastsim.partners import FAST_PARTNERS, FastSyncRandom


    class BestPriceOffers:
        """Every counter-offer carries the agent's own best price."""

        def counter_all(self, offers, states):
            responses = super().counter_all(offers, states)
            for partner, r in responses.items():
                if r.response != ResponseType.REJECT_OFFER or r.outcome is None:
                    continue
                selling = partner in self.awi.my_consumers
                issues = (
                    self.awi.current_output_issues
                    if selling
                    else self.awi.current_input_issues
                )
                price = issues[UNIT_PRICE]
                best = price.max_value if selling else price.min_value
                responses[partner] = SAOResponse(r.response, (*r.outcome[:2], best))
            return responses


    class PriceBlindRandDist(BestPriceOffers, RandDistOneShotAgent):
        """Accepts on quantity, whatever the price. Runs in full worlds."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **(kwargs | {"price_aware": False}))


    class FastPriceBlind(BestPriceOffers, FastSyncRandom):
        """The same in the fast simulator."""


    FAST_PARTNERS[PriceBlindRandDist] = (
        FastPriceBlind,
        {"equal": False, "price_aware": False},
    )
    fast_env = make_env(non_competitors=(GreedyOneShotAgent, PriceBlindRandDist))

The shipped seller also met the same variant of ``EqualDistOneShotAgent`` (``"equal": True``).

Save the policy with a description of its inputs and outputs, then play with it:

.. code-block:: python

    from scml.oneshot.agents import PretrainedRLOneShotAgent
    from scml.oneshot.world import SCML2027OneShotWorld

    context = make_price_band_context(ConsumerContext, year=2027, n_steps=50)
    encoder, decoder = make_onesided_codec(context, continuous_actions=True)
    export_policy(
        model, "my_buyer.npz", meta=onesided_policy_meta(encoder, decoder, "buyer")
    )


    class MyAgent(PretrainedRLOneShotAgent):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("policy", "my_buyer.npz")
            super().__init__(*args, **kwargs)


    world = SCML2027OneShotWorld(
        **SCML2027OneShotWorld.generate([MyAgent, EqualDistOneShotAgent], n_steps=20)
    )
    world.run()

Tips
----

* Compare your agent with a built-in one in the same position of the same worlds. Scores vary a lot between worlds.
* Keep some opponents out of training and test on them once, at the end.
* Look at what the policy does, not only at its score. Our first sellers accepted the first offer, which the training curve
  did not show. New opponents and ``hold_prior`` fixed most of it.
* There is room to improve: the shipped seller is still weaker than ``SyncRandomOneShotAgent`` against some past finalists,
  and the shipped buyer is weaker than it against the built-in agents, where it accepts their highest price.
* Normalize the rewards: the reward of a single step is very small.
* Test the discount factor for your own setup. Each negotiation round is one step, so a low ``gamma`` can favour closing
  early over holding out for a better price. With PPO in bilateral worlds, ``gamma=1`` was better than 0.99 (see
  :doc:`rl_bilateral`). With the recipes of this page it was the opposite: 0.999 and 1 gave weaker buyers and sellers
  than 0.99 (two seeds each), and stage 2 of the buyer became unstable.

See also :doc:`rl_training_speed`, :doc:`rl_selfplay` and :doc:`marl`.
