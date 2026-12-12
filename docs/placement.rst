=========================================
Placement experiments and single strategy
=========================================

This page explains how to decide exactly which agent runs which factory in OneShot and
Standard worlds, and how to build worlds in which one strategy controls *every* factory.
Everything here works with any world class derived from ``SCMLBaseWorld``: ``SCML2024OneShotWorld``,
``SCML2024StdWorld``, the 2027 classes ``SCML2027OneShotWorld`` / ``SCML2027StdWorld`` and the
older year classes.

Runnable versions of all the snippets are in ``examples/placement`` (they are run by
``tests/core/test_placement_examples.py``).

Factories, levels and config order
----------------------------------

A world configuration (the dict returned by ``World.generate``) lists factories in **level
order**: the factories at level 0 first, then level 1 and so on. ``config["agent_params"][i]``
and ``config["profiles"][i]`` describe factory ``i`` and the world creates its agents in the
same order (``world.non_system_agent_ids[i]``). ``scml.placement`` has small helpers to inspect
this:

.. code-block:: python

    from scml.placement import agent_levels, agent_indices_at_level, placement

    agent_levels(config)  # [0, 0, 0, 1, 1]
    agent_indices_at_level(config, 1)  # [3, 4]
    placement(config)  # [("scml.oneshot.agents.greedy.GreedyOneShotAgent", 0), ...]

All of them also accept a world.

Ways to control placement
-------------------------

**1. An explicit level for every agent** (``agent_processes``). Each type (with its params) lands
on its level. The order of ``agent_types`` does not matter: the config is stably sorted by level.
``agent_processes`` also defines the number of levels and the number of factories per level.

.. code-block:: python

    from scml.oneshot import SCML2024OneShotWorld, GreedyOneShotAgent, RandomOneShotAgent

    config = SCML2024OneShotWorld.generate(
        [RandomOneShotAgent, GreedyOneShotAgent, GreedyOneShotAgent, RandomOneShotAgent],
        agent_params=[{"name": "r0"}, {"name": "g0"}, {"name": "g1"}, {"name": "r1"}],
        agent_processes=[1, 0, 0, 1],
        n_steps=10,
    )
    world = SCML2024OneShotWorld(**config)

**2. Fixed order with counts per level.** Pass ``random_agent_types=False`` (the default),
``n_agents_per_process`` as a list with one count per level and exactly one type per factory: the
first ``n_agents_per_process[0]`` types go to level 0 and so on. A list whose length differs from
``n_processes`` is *not* a list of counts: it is a pool from which the count of every level is
sampled (a warning is issued).

.. code-block:: python

    config = SCML2024OneShotWorld.generate(
        [GreedyOneShotAgent] * 2 + [RandomOneShotAgent] * 3,
        n_agents_per_process=[2, 3],
        n_processes=2,
    )

**3. One type everywhere.** Pass a single type (or its full name): every factory gets its own
instance and its own copy of the params (see `Single strategy worlds`_).

**4. Random placement.** With ``random_agent_types=True`` (or a number of types different from the
number of factories) every factory gets a type sampled from ``agent_types``.

**5. Changing an existing config.** ``World.replace_agents_at(config, {index: type_or_(type, params)})``
changes individual factories; everything else (exogenous contracts, costs, other agents) stays
the same. ``World.replace_agents(config, old_types, types, params)`` replaces by type:

- an old type listed once replaces all factories of that type with ``types[i]`` / ``params[i]``;
- an old type listed ``k`` times maps its ``j``-th factory (config order) to its ``j``-th entry,
  so passing the full per-factory list of types is a positional replacement;
- ``indices=`` gives the factory of every entry explicitly (contexts record theirs in
  ``config["info"]["placeholder_indices"]``, which is used automatically);
- every replaced factory gets its own copy of its params (so two factories of the same new type
  can have different params).

**6. Contexts.** ``placeholder_types`` / ``placeholder_levels`` of the contexts in
``scml.oneshot.context`` / ``scml.std.context`` put placeholders at given levels and fill the rest
with ``non_competitors``. ``scml.placement.AllFactoriesContext`` puts a placeholder in *every*
factory of a fixed-size chain, placeholder ``i`` being factory ``i``.

**7. Runners.** ``scml.runner.WorldRunner(context, ...)`` evaluates types in the placeholder
positions of a context; with ``control_all_agents=True`` the tested types replace every factory.

Invalid requests (levels with no agent, ``n_processes`` that contradicts ``agent_processes``,
``agent_params`` of the wrong length, invalid indices in ``replace_agents``/``replace_agents_at``, or
old types none of which is in the config) raise a ``ValueError``. Old types that are missing while
others are found only produce a warning (this happens with configs generated with
``random_agent_types=True``).

Reproducibility
---------------

Generation uses python's ``random`` and numpy's global generator. Seed both (for example with
``negmas.helpers.rand.seed_all(seed)``) before calling ``generate`` to get the same config, and
compare strategies on the *same* config (``replace_agents_at``) rather than on freshly
generated ones.

Examples
--------

- ``one_type_per_level.py``: one agent type per level (OneShot and Std).
- ``agent_in_specific_factory.py``: a specific agent in a specific factory, everything else default.
- ``mirrored_comparison.py``: two strategies compared in mirrored placements of the same configs.
- ``placement_grid.py``: a small experiment grid (world class x placement) with ``scml.experiment.run``.
  Keys starting with ``_`` (e.g. ``_placement``) are labels copied to the results; the key
  ``world_type`` selects the world class.
- ``single_strategy_worlds.py``: self-play and centralized worlds, OneShot/Std, 2024/2027 classes.
- ``custom_controller.py``: writing a centralized controller.

Single strategy worlds
----------------------

A *single strategy* world has the same strategy in every factory at every level, with no built-in
fillers. There are two modes.

Per-factory copies (self-play)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every factory runs its own instance of the same class:

.. code-block:: python

    from scml.std import SCML2027StdWorld, GreedyStdAgent

    world = SCML2027StdWorld.single_strategy(GreedyStdAgent, params=None, n_steps=20)
    world.run()

``World.single_strategy_config(agent_type, params, **generate_kwargs)`` returns the config instead
(``config["info"]["single_strategy"]`` holds the strategy's name), for contexts, runners or RL
environments. Passing ``agent_types`` or ``random_agent_types`` raises a ``ValueError``.

Centralized control
~~~~~~~~~~~~~~~~~~~

One ``CentralizedController`` (``scml.oneshot.centralized``) decides for all factories. Every
factory runs a ``CentralizedProxy`` that forwards its decisions to the controller:

.. code-block:: python

    from scml.oneshot import SCML2024OneShotWorld
    from scml.oneshot.centralized import ChainPlannerController

    world = SCML2024OneShotWorld.centralized(ChainPlannerController(), n_steps=20)
    world.run()
    world.controller  # the controller

What the controller **observes**: ``self.awis`` (the AWI of every factory: profile, exogenous
contracts, negotiation issues and partners, balance, inventory, public information) and every
negotiation event of every factory.

What it **decides**: for each factory, its first proposals (``first_proposals(factory)``) and its
responses to all the offers it faces (``counter_all(factory, offers, states)``), with the same
meaning as in ``OneShotSyncAgent``.

**Timing** (every day):

1. ``init()`` once after all factories are initialized (first day).
2. ``before_step()`` once, after every factory's ``before_step``. The day's negotiations already
   exist and no offer was made: compute a joint plan here.
3. Negotiation rounds run in lockstep. In each round ``first_proposals``/``counter_all`` are called
   once for every factory that has to act, sequentially. Within a round the controller does not see
   offers that other factories receive later in that round, but it can keep its decisions
   consistent through its own state. A negotiation between two controlled factories is still an
   alternating-offers negotiation between two proxies: a consistent controller proposes the same
   agreement on both sides, which is then accepted immediately.
4. ``on_negotiation_success`` / ``on_negotiation_failure`` with the factory id.
5. ``step()`` once at the end of the day.

``ChainPlannerController`` is a simple baseline: every morning it routes the first level's exogenous
supply down the chain to the last level's exogenous demand (limited by every level's lines) and
agrees on exactly that plan. ``centralized_config`` returns the config with proxies (it contains no
live objects); ``CentralizedController.attach(world)`` connects a controller to such a world.

Metrics
~~~~~~~

``scml.placement.all_factories_metrics(world)`` reports market-level values for these worlds, in
money units: ``total_profit`` (sum of final minus initial balances, i.e. the welfare),
``mean/min/max_profit``, ``total_score`` (the sum of normalized scores that ``world.welfare()``
returns), ``relative_welfare``, ``n_negotiated_contracts``, ``negotiated_quantity``,
``negotiated_value``, ``n_exogenous_contracts``, ``exogenous_quantity``, ``agreement_fraction``,
``shortfall_quantity``, ``shortfall_penalty``, ``disposal_cost``, ``storage_cost``,
``inventory_penalized`` and ``n_bankrupt``.

RL environments that control all factories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``AllFactoriesContext(world_type=..., agents_per_level=(2, 3), generate_kwargs=dict(n_steps=50))``
generates worlds with a placeholder in every factory. ``generate(types, params)`` returns the world
and the agents in the order of ``types`` (factory ``i`` gets ``types[i]``), so it can be used by
multi-agent environments in which every factory is learning.
