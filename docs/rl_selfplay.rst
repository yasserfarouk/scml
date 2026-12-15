===========================================
Self-play RL training (every factory)
===========================================

The :doc:`marl` page trains one shared policy that controls *some* factories of every world, next to built-in
agents. This page covers training in which the policy plays against copies of itself in *every* factory, with no
built-in agents. These are the same worlds as the :doc:`selfplay` (``scml.selfplay``): they come from the same
generator, and every factory runs its own copy of the agent.

Everything lives in ``scml.oneshot.rl.selfplay``. It works for the OneShot and the Std tracks (``track="std"``) and
with both simulators. The fast simulator covers 2027 OneShot only.

Modes
-----

Three modes train a policy by self-play. All of them deploy the same way (see `Evaluating`_):

============================  =====================================================  ==================================
mode                          who controls the factories                             entry points
============================  =====================================================  ==================================
partial self-play             one shared policy in ``n_agents`` factories,           ``make_marl_env(n_agents=4)``,
                              built-in agents in the others                          ``train_shared_policy``
all-factory MARL              one shared policy in EVERY factory, each with its      ``make_marl_env(control="all")``,
                              own observation and its own negotiations               ``make_selfplay_env``,
                                                                                     ``train_selfplay_policy``
single learner vs. frozen     one learning factory (a random one each episode);      ``make_rl_env(opponents="self")``,
copies                        every other factory plays a frozen snapshot of the     ``SelfPlayCallback``,
                              same policy, refreshed every K updates                 ``train_selfplay_single``
============================  =====================================================  ==================================

All-factory MARL
~~~~~~~~~~~~~~~~

.. code-block:: python

    from scml.oneshot.rl.marl import make_marl_env
    from scml.oneshot.rl.selfplay import train_selfplay_policy

    # one PPO policy controls every factory of 20-day worlds of the 2027 OneShot size
    # (SCML2027_ONESHOT_FACTORIES_PER_LEVEL factories at each of the two levels)
    model = train_selfplay_policy(total_timesteps=TIMESTEPS, n_steps=20, fast="auto")

    env = make_marl_env(control="all", n_steps=20)
    observations, infos = env.reset(seed=0)
    print(env.possible_agents)  # agent_0, agent_1, ...: one per factory, in level order

*World size.* By default every training run uses ONE size. Pass ``agents_per_level`` (e.g. ``(4, 5)`` for Std) to
choose it, or leave it out to draw one from the generator's range with ``size_seed``. The range is the year's
tournament size (``scml.selfplay.selfplay_world_size``): exactly ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` factories
at both levels for 2027 OneShot (one size), 2-4 levels of 3-5 factories for 2027 Std. With ``pad=True`` every episode
instead draws a size from the whole range (``selfplay_sizes()``: 117 sizes for 2027 Std), and the agent list is
padded to the largest size. Padding agents are never active, observe zeros, get no reward and end with
the others (``infos[agent]["padding"]``). The policy can ignore them, and SuperSuit/stable-baselines3 vector
environments work unchanged. Training on padding agents costs some samples: their actions are ignored.

*Spaces.* By default the codec is that of a deployed agent (``selfplay_codec``).
They are sized from the year's tournament context (``make_marl_context(1, year)``), so one policy fits every
competition world of that year.

Single learner against frozen copies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    from scml.oneshot.rl.env import make_rl_env
    from scml.oneshot.rl.selfplay import SelfPlayCallback, train_selfplay_single

    # any stable-baselines3 algorithm: snapshots refreshed every 4 rollouts, a league of the last 5 snapshots
    single = train_selfplay_single(
        TIMESTEPS, refresh_every=4, pool_size=5, n_steps=20, fast="auto"
    )

    # any other trainer: a plain gymnasium environment whose snapshots you refresh yourself
    env = make_rl_env(opponents="self", n_steps=20, fast="auto")
    env.add_snapshot(
        lambda obs: env.action_space.sample()
    )  # e.g. your current policy, frozen
    obs, info = env.reset(seed=0)

``SelfPlayCallback(refresh_every=K)`` adds a frozen copy (``FrozenPolicy``: the weights are copied to the CPU) to
every sub-environment through ``env_method``. This also works for ``SubprocVecEnv``. ``pool_size=1`` (the default)
always plays the latest snapshot. A larger pool plays the latest one with probability ``latest_probability`` and
otherwise an older one, drawn separately for every frozen factory at the start of every episode.

Contextual self-play
~~~~~~~~~~~~~~~~~~~~

By default the worlds come from the self-play evaluation's generator. To train on your own worlds, pass a context.
This works with ``make_selfplay_env``, ``make_marl_env(control="all")``, ``make_rl_env(opponents="self")``,
``train_selfplay_policy`` and ``train_selfplay_single``. The policy (or the learner and its frozen copies) then
controls every placeholder of the context:

* With a placeholder in every factory (``scml.placement.AllFactoriesContext``), there are no built-in agents.
* With placeholders in only some factories (for example ``make_marl_context(3)``), the context's built-in agents run
  the other factories. The learner meets both copies of itself and the built-in agents.

.. code-block:: python

    from scml.oneshot.rl.env import make_rl_env
    from scml.oneshot.rl.marl import make_marl_context, make_marl_env
    from scml.oneshot.world import SCML2027_ONESHOT_FACTORIES_PER_LEVEL as N
    from scml.oneshot.world import SCML2027OneShotWorld
    from scml.placement import AllFactoriesContext

    every_factory = AllFactoriesContext(
        agents_per_level=(N, N),
        world_type=SCML2027OneShotWorld,
        generate_kwargs=dict(n_steps=20),
    )
    marl = make_marl_env(every_factory, control="all", fast="auto")

    # three copies of the learner among built-in agents
    mixed = make_rl_env(make_marl_context(3, 2027, n_steps=20), opponents="self")

The context's world type sets the track. ``year`` still selects the default codec, and it must agree with the
context on the prices per negotiation (single price or price band), so pass ``year=2024`` for a 2024 context. Set the
world size and the number of days in the
context: ``agents_per_level``, ``pad``, ``n_steps``, ``n_processes`` and ``tournament_kwargs`` are rejected with a
context. The default ``check_context=True`` samples worlds from the context and checks that the codec accepts them
(same rules, number of levels and lines). Worlds with more partners per side than the codec has slots are accepted
with a ``GroupingWarning``: partners then share slots, which usually lowers performance. The model deploys as usual with ``rl_agent_params(model)``.

Rewards
-------

``reward=`` sets the reward of both MARL and single-learner self-play:

* ``"own"`` (default): the change of the factory's own score. This is what a factory earns in a tournament.
* ``"mean"``: the change of the mean score of all factories. This is what the self-play evaluation ranks.
* a number ``w`` in [0, 1]: ``(1 - w) * own + w * mean``. The own reward is always in ``infos[agent]["own_reward"]``.

.. warning::

   The mean reward trains **cooperation** with copies of oneself. It raises the self-play score, but it may make
   the policy exploitable in a normal tournament, where it controls one factory among other teams' agents. Partners
   who do not reciprocate can take advantage of a cooperative policy. Check both evaluations, and its
   exploitability, before choosing.

Evaluating
----------

A self-play-trained model is evaluated in two ways:

1. **Normal tournament view** (one factory among built-in or other agents): ``evaluate_single_factory`` with
   ``rl_agent_params(model)``, and ``exploitability`` (see :doc:`marl`). Nothing changes for self-play models.
2. **Self-play view** (every factory runs a copy): ``rl_competitor(model)`` returns ``(agent type, params)`` for
   ``scml.selfplay.selfplay_evaluation``, and ``evaluate_selfplay`` takes named models and agent types directly.
   Training and evaluation worlds come from the same generator.

.. code-block:: python

    from scml.oneshot.rl.marl import evaluate_single_factory, rl_agent_params
    from scml.oneshot.rl.selfplay import evaluate_selfplay, rl_competitor
    from scml.selfplay import selfplay_evaluation

    normal = evaluate_single_factory(
        {"all": rl_agent_params(model), "single": rl_agent_params(single)},
        n_worlds=N_WORLDS,
        n_steps=20,
    )
    results = evaluate_selfplay(
        {"all": model, "single": single, "greedy": "GreedyOneShotAgent"},
        n_configs=N_WORLDS,
        n_steps=20,
        seed=0,
    )
    print(results.summary()[["competitor", "mean_factory_score", "n_rl_fallbacks"]])

    # the same with the plain API
    agent_type, params = rl_competitor(model)
    selfplay = selfplay_evaluation(
        [agent_type],
        competitor_params=[params],
        competitor_names=["all"],
        n_configs=N_WORLDS,
        n_steps=20,
        seed=0,
    )

``n_rl_fallbacks`` (in every world row and in the summary) counts the factories in which an RL agent used its
fallback agent instead of the model because its codec rejected the world. Those scores are not the model's.
The policy is frozen into a picklable copy, so the evaluation runs in worker processes (``parallelism="parallel"``).

The MARL template (``examples/templates/marl``) has a ``--mode selfplay-all`` next to ``selfplay`` and ``single``.
Its ``run_experiment.sh`` trains the three modes on the same budget and scores each by both evaluations.
