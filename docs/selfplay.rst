=====================
Self-play evaluation
=====================

A self-play evaluation asks how well a market does when **every** factory runs the same strategy. The
factories are not controlled centrally: every factory gets its own, independent instance of the
competitor, which sees only its own AWI, exactly as in a normal world. Competitors are compared by how
well their copies do together. It builds on the single strategy worlds of :doc:`placement`.

.. code-block:: python

    from scml.oneshot.agents import (
        GreedyOneShotAgent,
        RandDistOneShotAgent,
        EqualDistOneShotAgent,
        RandomOneShotAgent,
    )
    from scml.utils import anac2027_oneshot_selfplay

    results = anac2027_oneshot_selfplay(
        [
            GreedyOneShotAgent,
            RandDistOneShotAgent,
            EqualDistOneShotAgent,
            RandomOneShotAgent,
        ],
        n_configs=20,
        tournament_path="~/selfplay/oneshot",
    )
    results.ranking()  # one row per competitor, best first
    results.pairwise()  # paired tests between every two competitors

The same from the command line (``--std`` for the standard track):

.. code-block:: bash

    scml selfplay2027 --oneshot --competitors GreedyOneShotAgent RandDistOneShotAgent \
        EqualDistOneShotAgent RandomOneShotAgent --configs 20 --path ~/selfplay/oneshot

``scml.selfplay.selfplay_evaluation(competitors, track="oneshot"|"std", year=2027, ...)`` is the
general function (the runners above fix ``track`` and ``year``). It works for every year with a
OneShot-based world class: OneShot from 2021 on and Std from 2024 on.

How it works
------------

1. **Configurations are generated once.** ``n_configs`` world configurations are generated with the
   year's tournament generator (the same one ``anac2027_oneshot``/``anac2027_std`` use: for 2027
   OneShot two levels of exactly ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories, for 2027 Std
   2-4 levels of 3-5 factories (``SCML2027_STD_TOURNAMENT_SIZE``), 50-200 days, the tournament's
   negotiation settings; see ``selfplay_world_size``), with a placeholder in every factory. Each config fixes the factories, levels,
   profiles, exogenous contracts and catalog prices. ``selfplay_configs`` returns them.
2. **Every competitor plays every configuration.** For each (competitor, config) pair a fresh
   instance of the competitor is put in every factory (``selfplay_world``) and the world runs.
3. **Paired design.** All competitors play exactly the same configurations, and every world of a
   config runs with the same seed (common random numbers). Differences between competitors are
   therefore measured config by config. ``worlds["config_hash"]`` identifies the config of every
   world.
4. **Parallel and resumable.** Worlds run in a process pool (``parallelism="parallel"``,
   ``"parallel:<n>"``) or one by one (``"serial"``). With a ``path`` the configs are saved first and
   every finished world is written to its own file immediately: running the same call again loads the
   configs and runs only the missing worlds. ``n_configs`` can grow between runs (config ``i`` depends
   only on the seed and ``i``). Worlds that raise are recorded with an ``error`` but not saved, so a
   resumed run retries them.

``seed`` fixes everything. Without one a random base seed is drawn and saved in the results
(``results.settings["seed"]``) so the run can be reproduced. Wall-clock time limits of the worlds
are the tournament's (large); an overloaded machine could still hit them and break exact
reproducibility.

Metrics
-------

Every world records (``results.worlds``):

**Primary: mean factory score** (``mean_factory_score``). The mean over factories of the normal
SCML score (``world.scores()``: final balance / initial balance), i.e. exactly what a factory earns
in a normal tournament. Competitors are ranked by its mean over the configurations.

**Normalized welfare** (``normalized_welfare``). The total profit (sum over factories of final
minus initial balance) divided by the generator's expected welfare of the configuration
(``world.info["expected_welfare"]``, also in the ``expected_welfare`` column): the income of producing
every exogenously required item at catalog prices minus production costs, summed over factories and
days. It is a property of the configuration only, never of other competitors' results, and it exists
for both tracks. It is NaN if it is unknown or not positive.

**Fairness.** ``min_profit``, ``profit_std`` and ``profit_spread`` (max - min) of the factories'
profits, plus ``min_factory_score`` and ``factory_score_std``.

**Health.** ``n_bankrupt``, ``agreement_fraction``, ``shortfall_quantity``, ``shortfall_penalty``,
``disposal_cost``, ``storage_cost``, ``idle_line_cost`` (Std 2027: the cost of idle lines of
middle-level factories, derived from every factory's daily productivity; it is already included in
profits and scores) and the rest of ``scml.placement.all_factories_metrics`` (contract counts,
quantities and values, ``inventory_penalized``).

Ranking and significance
------------------------

``results.ranking(metric="mean_factory_score")`` averages every metric over the configurations that
every competitor finished, adds a bootstrap confidence interval of ``metric``
(``<metric>_low``/``<metric>_high``, configurations resampled) and sorts by it.
``results.summary()`` is the same table unsorted.

``results.pairwise(metric)`` compares every two competitors on the configurations both finished: the
mean difference with a bootstrap interval, per-config wins, losses and ties, the Wilcoxon signed-rank
test of the paired differences (``p_value``; 1 when all differences are zero), and the
Holm-Bonferroni corrected p-value over all pairs (``p_holm``) with ``significant = p_holm < alpha``.

``results.save(path)`` writes ``worlds.csv``, ``summary.csv``, ``pairwise.csv`` and
``settings.json``; ``SelfPlayResults.load(path)`` reads them back (or the finished worlds of an
interrupted run).

Isolation
---------

The copies of a competitor live in the same Python process, so in a normal world they *can* share
state through class attributes or module globals, for example to coordinate. ``isolation=`` controls
this:

``"check"`` (default)
    Worlds run normally. Before and after every world the class-level data of the competitor's own
    classes and the module-level variables of its own modules are fingerprinted (deeply, so in-place
    changes of lists or dicts count); everything that changed is listed in the world's
    ``isolation_flags`` and the competitor is marked ``flagged`` in the summary. Watched are the
    competitor's class and its non-framework base classes, every class defined in its modules and every
    module-level variable of its modules (its top-level package, or only its module for the built-in
    agents). Flagged competitors
    are kept in the results. Caches and counters kept on the class are flagged too: a flag means
    "shared state changed", not proof of collusion.

``"process"``
    Every factory's instance is created from its own class object loaded from a **fresh import** of
    the competitor's modules (``scml.selfplay.fresh_class``): those modules are taken out of
    ``sys.modules``, imported again and the originals are put back. The copies therefore do not share
    class attributes or module globals of the competitor's code. The re-imported modules are the
    competitor's top-level package (all its modules that the class's module imports), or only the
    class's module when it is part of scml (the built-in agents); ``extra_modules=`` adds more (a
    helper package of the competitor's, for example).

    This is **not** operating system process isolation. It does not prevent sharing through modules
    that are not re-imported (scml, negmas, the standard library, other third-party packages,
    ``builtins``, ``sys``), through files, environment variables or other operating system resources,
    or by reaching other objects through references (for example from the AWI to the world, or with
    ``gc``). It stops accidental and naive sharing (class-level caches, registries, counters), not a
    competitor that is determined to collude. A class that cannot be imported again (defined in
    ``__main__``, a notebook or a function) is replaced by a subclass with its own copy of every
    class-level data attribute instead (with a warning); module globals stay shared in that case.

    Running every copy in its own operating system process was evaluated and not implemented: every
    agent callback, every negotiator call and every AWI query the agent makes (dozens per factory per
    negotiation round) would become a remote call in both directions, negotiators are live objects
    owned by the world's mechanisms, and agents read AWI properties freely. That is a re-design of
    the agent/world interface, would make worlds orders of magnitude slower, and would break agents
    that rely on object identity.

    Fresh imports cost time once per factory per world: about 2 ms for a built-in agent or an agent of
    the ``scml_agents`` package, more for packages that import heavy libraries or load models at import
    time. Re-importing re-executes the modules, so their import-time side effects (registrations with
    other libraries, file reads) happen once per copy.

``"off"``
    Nothing is checked or enforced.

In every mode different worlds never see each other's agents, but class or module state left by one
world is visible to the next world run in the same worker process (``"process"`` avoids this as
well; ``"check"`` flags it).

API
---

``scml.selfplay``:

- ``selfplay_evaluation(competitors, competitor_params=None, track, year, n_configs, n_steps, isolation,
  parallelism, path, seed, n_jobs, ...)`` returns ``SelfPlayResults``.
- ``SelfPlayResults``: ``worlds``, ``settings``, ``summary()``, ``ranking()``, ``pairwise()``,
  ``matrix(metric)`` (configs x competitors), ``save()``, ``load()``.
- ``selfplay_configs``, ``selfplay_world``, ``selfplay_metrics``: the building blocks.
- ``fresh_class``, ``isolation_roots``, ``state_snapshot``, ``state_changes``: the isolation machinery.

``scml.utils``: ``anac2027_oneshot_selfplay`` and ``anac2027_std_selfplay``.

CLI: ``scml selfplay2027 --oneshot|--std --competitors A B C --configs 20 [--steps N]
[--isolation check|process|off] [--path FOLDER] [--parallel/--serial] [--jobs N] [--seed N]
[--pythonpath FOLDERS]``. Bare names are built-in agents of the track; other competitors are full
class names (``--pythonpath`` adds folders to search; ``--path`` is the results folder here, unlike in
the tournament commands).

Examples
--------

``examples/selfplay``:

- ``oneshot_selfplay.py``: Greedy, RandDist, EqualDist and Random on 20 OneShot 2027 configurations.
- ``std_selfplay.py``: a small Std 2027 evaluation with ``isolation="process"``.

Reference
---------

.. automodule:: scml.selfplay
    :members: selfplay_evaluation, SelfPlayResults, selfplay_configs, selfplay_world, selfplay_metrics, fresh_class, isolation_roots, state_snapshot, state_changes
