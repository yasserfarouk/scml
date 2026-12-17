===========================================
The built-in OneShot agents and their level
===========================================

scml ships with OneShot agents that you can use as opponents and as baselines for your own agent. This page says how well
they play under the SCML 2027 rules.

Tournament results
------------------

* **Run on:** 2026-12-17, with scml 0.10.0 (before its release)
* **Setup:** ``anac2027_oneshot``, the official 2027 OneShot tournament, with the 12 agents below as competitors
* **Size:** 1,980 worlds (3 random world configurations; 3 competitors in each world, every group of 3 agents meets 9 times).
  Each agent played 495 worlds.

The score is the agent's final balance divided by its initial balance: 1 means that it neither gained nor lost money.

======================================  ==========  ===============  =======  =======
Agent                                   Mean score  95% confidence   Seller   Buyer
======================================  ==========  ===============  =======  =======
``JointNegotiationOneShotAgent``        **1.051**   ± 0.008          1.049    1.057
``RandDistOneShotAgent``                1.022       ± 0.007          1.025    1.011
``SyncRandomOneShotAgent``              1.018       ± 0.008          1.019    1.014
``PretrainedRLOneShotAgent``            1.014       ± 0.007          1.021    0.984
``EqualDistOneShotAgent``               1.013       ± 0.009          1.015    1.004
``GreedyOneShotAgent``                  0.931       ± 0.009          0.919    0.969
``GreedySyncAgent``                     0.905       ± 0.008          0.897    0.946
``SingleAgreementAspirationAgent``      0.885       ± 0.014          0.934    0.665
``RandomOneShotAgent``                  0.829       ± 0.008          0.822    0.851
``SingleAgreementRandomAgent``          0.584       ± 0.010          0.534    0.731
``GreedySingleAgreementAgent``          0.578       ± 0.008          0.539    0.695
``OneshotDoNothingAgent``               0.559       ± 0.005          0.537    0.651
======================================  ==========  ===============  =======  =======

Read the table with care:

* The four agents from ``RandDistOneShotAgent`` to ``EqualDistOneShotAgent`` are too close to rank.
* The scores depend on the opponents. Agents submitted to past competitions (see the ``scml-agents`` package) are stronger
  than most of these.
* There were only 3 world configurations, and the confidence intervals do not include how much the scores change between
  configurations. Agents were sellers (first level) in about three quarters of their worlds.

An agent that cannot beat ``SyncRandomOneShotAgent`` needs more work before it is submitted.

To repeat the tournament:

.. code-block:: python

    from scml.oneshot.agents import (
        EqualDistOneShotAgent,
        JointNegotiationOneShotAgent,
        SyncRandomOneShotAgent,
    )
    from scml.utils import anac2027_oneshot

    results = anac2027_oneshot(
        competitors=[
            EqualDistOneShotAgent,
            JointNegotiationOneShotAgent,
            SyncRandomOneShotAgent,
        ],
        n_configs=3,
        max_worlds_per_config=3,
        n_competitors_per_world=3,
    )
    print(results.total_scores)

One negotiation instead of many
-------------------------------

``JointNegotiationOneShotAgent`` shows how to use any negmas negotiator in OneShot. It treats its negotiations as one big
negotiation, in which an outcome is a quantity and a price for every partner, and lets the negotiator choose what to offer
in it. When some partners agree or leave, it starts a smaller one with the others for the remaining rounds.

.. code-block:: python

    from negmas.sao import MiCRONegotiator
    from scml.oneshot.agents import JointNegotiationOneShotAgent


    class MyAgent(JointNegotiationOneShotAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, negotiator_type=MiCRONegotiator, **kwargs)

It accepts offers that increase its utility: those with the best and middle prices at any time, and those with the worst
price in the last third of the negotiation. It accepts more than it needs only in the last tenth. These times and the
default negotiator (``BoulwareTBNegotiator``) were tested using hyper-parameter tuning on the builtin agents, in other worlds
than those of the tournament above.

``PretrainedRLOneShotAgent`` is described in :doc:`rl_agent`.
