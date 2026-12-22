Changelog
=========

0.10.0 (2026.12.16)
-------------------

**Faster one-sided codec**

* The one-sided codec (``make_onesided_codec``) encodes and decodes faster, with identical observations and actions
  (policies trained with it are not affected). It reads the negotiations' states once per observation. The fast
  simulator also builds these states faster. Self-play environments with six learning agents step about 1.35x faster.

**Fast simulator: SCML 2024-2026 OneShot worlds**

* The fast simulator (``fast=True`` / ``"auto"``, ``FastOneShotEnv``, ``FastOneShotMAEnv``) now runs 2024-2026 OneShot
  worlds (two prices per negotiation, ``two_price_range``), at the speed of 2027 worlds (about 13x the standard
  simulator in environment steps). Their replay parity with real worlds is tested as for single-price and price-band
  worlds (schedule, observations, decisions, agreements, profits and trading prices identical), as are the partner
  ports and the score distributions. Worlds before 2024 still use the standard simulator.
* ``scml.oneshot.rl.single_price``: ``two_price_range``, ``is_two_price_context`` and ``is_two_price_world``.
* A deployed ``OneShotRLAgent`` no longer computes first proposals that negmas would discard in single-price,
  price-band and two-price worlds, whatever its codec (before: only with the price-free codec or in price-band
  worlds). It is now asked exactly when the fast simulator asks it in training (one decision per round). Its
  agreements do not change.

**New built-in OneShot agent: JointNegotiationOneShotAgent**

* ``JointNegotiationOneShotAgent`` treats its negotiations as one big negotiation, so any negmas negotiator
  (``negotiator_type``) can play OneShot with it. It supports worlds with up to 500,000 joint outcomes (35,937 in
  SCML 2027).
* New documentation page, "The built-in OneShot agents and their level": the results of a tournament between all the
  built-in agents under the 2027 rules. The new agent has the highest score.

**Bilateral worlds: one supplier, one consumer**

* ``scml.oneshot.bilateral_world`` / ``bilateral_config`` (and ``scml.std.bilateral_world`` / ``bilateral_config``)
  create worlds with exactly one supplier and one consumer under the rules of a year. A side left unspecified is drawn
  from a pool (default: the year's background agents, ``bilateral_pool``). With ``seed``, the same arguments give the
  same world.
* ``scml.oneshot.context.BilateralContext`` and ``scml.std.context.BilateralStdContext`` generate these worlds for RL,
  with the controlled factories on the supplier side, the consumer side, either side or both. Default codecs size
  themselves from the context (one partner slot per side). ``make_rl_env``, ``make_marl_env``, the fast simulator
  (``fast="auto"``) and ``make_selfplay_env(context=...)`` accept them. ``repeat_world=True`` repeats one world
  exactly (the same config, the same random state at creation and the same parameters of a built-in greedy partner).
* ``make_selfplay_env(context=...)`` builds its default codec on contexts that set ``codec_from_context``.
* ``FastMarket.from_context`` draws the per-day penalties from the context's ``construction_seed`` when it has one.
* New reward function ``scml.oneshot.rl.OpenNegotiationReward``: the default reward plus a small bonus for every round
  after which the agent still negotiates, decaying to zero during training. ``make_rl_env`` and the trainers keep the
  default reward.
* ``benchmarks/bilateral_rl.py``, ``examples/rl/bilateral.py`` and the "Bilateral worlds" documentation page. They train
  PPO with this bonus and without discounting (``gamma=1``): an environment step is a negotiation round, so a discount
  of 0.99 makes closing every day at once at the worst price worth more than bargaining.

* ``PretrainedRLOneShotAgent`` plays 2027 worlds of one supplier and one consumer with two new policies,
  ``oneshot_2027_bilateral_buyer`` and ``oneshot_2027_bilateral_seller`` (it used its fallback agent there). Its policies
  for larger worlds are unchanged. ``scml.oneshot.rl.pretrained.bilateral_policy_meta`` describes such a policy.

**Fixed: discrete observations hid the needs and the negotiation time**

* The discrete observations of ``FlexibleObservationEncoder`` (the default) and ``PriceFreeObservationEncoder`` always had
  0 for the needed sales, the needed supplies and the relative negotiation time. They now have their values. The
  situation encoders contain these entries too. Continuous observations and the one-sided codec (the shipped 2027
  policies) did not have this bug.
* The observation space is unchanged, so a discrete model trained before loads without an error but gets inputs it never
  saw. Retrain it, or pass ``zero_needs_and_time=True`` to its observation encoder to get the old observations.
  Policy files (``.npz``) saved by earlier versions get them automatically.
* ``policy_codec`` built the single-price codec for a policy trained with ``train_default_policy(codec="situation")`` in
  2027 (price band) worlds, so ``PretrainedRLOneShotAgent`` could not load it.
* The one-sided codec with ``others`` or ``financial`` returned an observation longer than its space when the world had
  fewer partners than slots.

**Windows**

* The test suite runs on Windows too in CI. Text files are always read and written as UTF-8.

**New world parameter: negotiation_breakdown_probability**

* OneShot worlds accept ``negotiation_breakdown_probability`` (default ``0.0``, in ``[0, 1)``): the probability that a
  negotiation still running after each round ends without agreement. No year's world rules set it. The AWI exposes
  the value to agents.

**SCML 2027 OneShot rules: price band and profit means**

* ``SCML2027_ONESHOT_WORLD_RULES`` sets ``price_band = 1``: the unit prices of every negotiation are the integers
  ``max(1, v - 1) .. v + 1`` around ``v``, the trading price of the product, rounded (the band overrides
  ``single_price``). The delivery day stays fixed.
* ``SCML2027_ONESHOT_PROFIT_MEANS_TWO_LEVELS`` (the profit means of two-level ``SCML2027OneShotWorld.generate`` worlds
  and of year-2027 OneShot contexts) is ``[0.25, 0.25]``.
* Earlier years and Std 2027 are unchanged.
* RL defaults follow the world rules of the context instead of assuming a single price in 2027: ``make_marl_context``,
  ``make_rl_env``, ``make_marl_env``, ``make_selfplay_env`` / ``selfplay_codec``, ``rl_agent_params``,
  ``evaluate_single_factory``, ``FastOneShotEnv`` / ``FastOneShotMAEnv`` and ``make_situation_codec`` /
  ``situation_training_context`` use the year's own context, so 2027 OneShot gets the price-aware codec with
  ``n_prices = 2b + 1`` (as ``default_price_band_codec``) and the fast simulator simulates the band. A deployed
  ``OneShotRLAgent`` without a codec already picked its codec from the world.
* ``make_single_price_context`` and ``make_price_band_context`` use a rule variant of the year's world type
  (new ``scml.oneshot.rl.single_price.price_band_world_type``, picklable) when its rules set another band, so
  ``make_single_price_context()`` still gives single-price 2027 worlds. OneShot year contexts keep a rule variant of
  their year passed as ``world_type`` (also through ``attrs.evolve``).
* ``situation_training_context`` / ``make_situation_codec`` default to ``price_band=None`` (the band of the year's
  worlds) and choose the codec from the context's world rules. ``is_single_price_context`` reads ``single_price``
  from the context's ``world_params``, else from the world type's ``world_rules``.
* The deployment codec of ``rl_agent_params`` / ``make_marl_env`` rejects worlds with another price band (or several
  prices for a single-price codec). ``RULESET`` is ``oneshot-2027 v0.4``.

**Year world rules apply to the parameters that are not passed**

* ``SCML2027OneShotWorld`` and ``SCML2027StdWorld`` (and their rule variants) use a parameter passed to the world or
  to ``generate`` instead of the value in their ``world_rules``, and issue a ``WorldRuleOverrideWarning`` naming the
  parameter, the rule value and the passed value (e.g. ``SCML2027OneShotWorld.generate(..., price_band=2)`` gives
  2027 worlds with the band 2). Before, the rules replaced any passed value. A passed value equal to the rule's gives
  no warning. Rule variants (``make_candidate_world``, ``price_band_world_type``) change rules without a warning.
* New in ``scml.oneshot.world``: ``apply_world_rules``, ``world_rule_overrides`` and ``WorldRuleOverrideWarning``.
  New ``scml.oneshot.rl.single_price.context_world_params``: the rule and extra parameters of a context's worlds.
* Contexts, codecs and the fast simulator follow the same order: ``context_price_band``, ``is_single_price_context``,
  ``context_quantity_multiplier``, ``context_negotiation_initiator`` and ``FastMarket.from_context`` read the
  context's ``world_params`` first, then the world type's ``world_rules``. ``make_selfplay_env`` / ``selfplay_codec``
  / ``rl_competitor`` warn for ``world_params`` that replace a world rule (they raised ``ValueError`` before) and
  build the codec for the passed values.
* ``GeneralStdContext`` fields that are world parameters (e.g. ``price_range_fraction``) are not passed to the world
  while they keep their default value and the world type's ``world_rules`` set them.

**SCML 2027 Std rules: prices, factory profiles and world size**

* ``SCML2027_STD_WORLD_RULES``: the unit-price range is +/-15% around the catalog price (``price_range_fraction``
  0.15; was 0.25).
* ``SCML2027_STD_GENERATE_RULES`` adds factory-profile defaults of ``SCML2027StdWorld.generate``:
  ``production_costs=(2, 3)`` (scaled by the level as before), ``profit_means=(0.45, 0.55)`` and
  ``profit_stddevs=(0.02, 0.02)`` (a markup std. dev. of 0.02 at every level; a scalar ``profit_stddevs`` is
  truncated to an integer, so the earlier default 0.05 gives 0). Year-2027 Std contexts use them too. Passing a
  parameter to ``generate`` still wins.
* ``SCML2027_STD_TOURNAMENT_SIZE``: 2-4 levels of 3-5 factories (was 4-6), used by ``anac2027_std``, the year-2027
  Std contexts (and their partner ranges), Std self-play sizes and the default Std RL codecs. It is also part of
  ``SCML2027_STD_GENERATE_RULES``: ``SCML2027StdWorld.generate`` without ``n_processes`` / ``n_agents_per_process``
  generates worlds of this size (it used to draw 2-3 levels of 4-8 factories).
* Earlier years are unchanged.

**New: a one-sided RL codec, policies stored as plain arrays, and an agent that runs them (OneShot)**

* ``scml.oneshot.rl.onesided``: an observation encoder and action decoder for first-level sellers and last-level buyers
  (``make_onesided_codec``; train a seller on ``SupplierContext`` and a buyer on ``ConsumerContext`` worlds). The
  observation is a ``Box`` in ``[0, 1]``: a general block (needs, negotiation and simulation time, costs and penalties,
  break-even price, market share, summaries of past days) and one block per partner (today's offers, the agent's own
  last offer, running averages over past days with that partner). The action gives, per partner, the response, the
  quantity (every quantity of the issue) and the price (every price of the band) of a counter-offer; ``MultiDiscrete``
  or ``Box`` (e.g. for SAC).
* ``scml.oneshot.rl.pretrained``: ``MLPPolicy`` runs the actor of a trained stable-baselines3 PPO/A2C/SAC model with
  numpy only; ``export_policy``, ``load_policy`` and ``train_default_policy`` (a training recipe whose files record
  the codec they were trained with).
* ``scml.oneshot.rl.networks``: a partner-set policy network (a network shared by partners combined with a network
  over the general state and a summary of all partners) for stable-baselines3 (``PartnerSetPolicy``) and its numpy
  runner ``SetPolicy`` (``export_set_policy``).
* ``scml.oneshot.agents.PretrainedRLOneShotAgent``: runs one or several policy files, each where its codec accepts the
  agent's position, and falls back to another agent elsewhere (default ``SyncRandomOneShotAgent``, the strongest
  built-in at the first level of 2027 worlds). Its default policies are the shipped 2027 last-level buyer and
  first-level seller (``oneshot_2027_buyer`` and ``oneshot_2027_seller``: one-sided codec, SAC, 10,441 and 12,297
  parameters). The "built-in RL agent" documentation page explains how they were trained. The agent is not among the built-in agents of tournaments. One-sided policies run in worlds of any length (their codec sees only
  the relative day).
* ``policy_codec`` rebuilds one-sided codecs (``codec="onesided"``; ``onesided_policy_meta`` gives the meta to store).
* One-sided encoder options (off by default, so the original observation and policies trained on it are unchanged):
  ``market`` adds the balance of today's exogenous supply and demand of the market and the trading-price trend of the
  agent's product to the general block; ``others`` adds, to every partner slot, today's negotiations with the agent's
  other partners (share still negotiating, quantities agreed, offered and asked, mean and best offered price);
  ``financial`` adds the partner's latest financial report (cash trend, breach rate, bankruptcy).
* ``make_onesided_codec(..., hold_prior=True)`` (``Box`` actions; off by default): the middle of the action space
  counters at the agent's best price, so accepting or conceding needs a deliberate action.
* The fast simulator publishes financial reports as the world does (every ``financial_report_period`` days, after the
  day; ``FastAWI.reports_of_agent``), with the world's per-day breaches.
* Observation encoders can keep any history they need: ``on_negotiation_end(awi, partner, agreement)`` (a no-op by
  default) is called by ``OneShotRLAgent`` from its ``on_negotiation_success`` / ``on_negotiation_failure`` callbacks
  and, the same way, by the real and fast training environments (``FastSim.end_listener``).
* ``rl_agent_params`` accepts ``observation_encoder_params`` and ``action_decoder_params``; contexts with a fixed
  ``level`` (``SupplierContext``, ``ConsumerContext``) deploy only on agents at that level.

**Renamed: RL observation managers and action managers are now observation encoders and action decoders**

The pair of an observation encoder and an action decoder is called the *codec*. The old names keep working (the same
class objects, so ``isinstance`` checks and saved models keep working) but emit a ``DeprecationWarning`` naming the
replacement; they will be removed in a future version.

* Classes: ``ObservationManager`` -> ``ObservationEncoder``, ``ActionManager`` -> ``ActionDecoder``, and their
  subclasses ``BaseObservationManager``, ``FlexibleObservationManager``, ``DefaultObservationManager``,
  ``PriceFreeObservationManager``, ``SituationObservationManager``, ``PriceFreeSituationObservationManager``,
  ``FlexibleActionManager``, ``DefaultActionManager``, ``PriceFreeActionManager`` -> ``...ObservationEncoder`` /
  ``...ActionDecoder`` (OneShot and Std).
* Functions: ``make_observation_manager`` -> ``make_observation_encoder``, ``make_action_manager`` ->
  ``make_action_decoder``, ``default_single_price_managers`` -> ``default_single_price_codec``,
  ``make_situation_managers`` -> ``make_situation_codec``, ``selfplay_managers`` -> ``selfplay_codec``.
* Keyword arguments (``OneShotRLAgent``/``StdRLAgent``, ``OneShotEnv``/``StdEnv``, ``OneShotMAEnv``/``StdMAEnv``,
  ``FastOneShotEnv``, ``FastOneShotMAEnv``, ``make_rl_env``, ``make_marl_env``, ``make_selfplay_env``,
  ``selfplay_codec``, ``rl_competitor``, ``greedy_policy``): ``observation_manager(s)`` -> ``observation_encoder(s)``,
  ``action_manager(s)`` -> ``action_decoder(s)``, ``observation_manager_params`` -> ``observation_encoder_params``,
  ``action_manager_params`` -> ``action_decoder_params``, ``obs_manager`` -> ``obs_encoder``. Passing both an old
  and its new keyword raises ``TypeError``. ``rl_agent_params`` returns the new keys.
* Methods: ``OneShotMAEnv.observation_manager(agent)`` / ``action_manager(agent)`` (and ``FastOneShotMAEnv``'s) ->
  ``observation_encoder(agent)`` / ``action_decoder(agent)``.

**RL codec spaces: one slot per partner** (OneShot RL observation encoders and action decoders)

* ``FlexibleObservationEncoder``, ``FlexibleActionDecoder`` and their subclasses (price-free and situation codecs)
  default to ``reduce_space_size=False`` and ``max_group_size=1``: one slot per partner, as many slots per side as
  the largest number of suppliers/consumers the context allows. Previously the defaults were
  ``reduce_space_size=True`` and ``max_group_size=2`` (the smallest number of slots, two partners per slot).
  **The default observation and action spaces change**: policies trained with the old defaults load with
  ``reduce_space_size=True, max_group_size=2`` passed to both the encoder and the decoder.
* ``group_partners`` leaves spare slots empty (``extend=False``) instead of repeating partners in them; pass
  ``extend=True`` for the old behaviour. A world with more partners on a side than slots still works: partners
  share slots as needed and a ``GroupingWarning`` (``scml.oneshot.rl.common``) is issued once per world size.
* ``SituationWrapper`` sizes its default features from the wrapped encoder and raises ``ValueError`` for features
  with other slot counts. ``AnyOneShotWorldContext`` accepts OneShot worlds of any size by default;
  ``max_agents_per_level`` (default ``None``) rejects larger worlds only when given, and checks both sides.
  ``partner_limit()`` gives the number of slots per side of codecs built on it.
* ``deployment_context`` (``scml.oneshot.rl.marl``) and ``make_selfplay_env(context=..., check_context=True)`` accept
  worlds with more factories per level than the codec's slots, with a ``GroupingWarning`` naming both counts;
  worlds with other rules, number of levels or more production lines are still rejected.

**Self-play evaluation** (``scml.selfplay``, see ``docs/selfplay.rst``)

* ``selfplay_evaluation(competitors, track="oneshot"|"std", year=2027, n_configs=20, ...)``: every factory runs its own,
  independent copy of one competitor; all competitors play the same configurations generated once with the year's
  tournament generator (paired design, one seed per config). Worlds run in parallel or serially; with ``path`` the
  configs and every finished world are saved so an interrupted evaluation resumes.
* Metrics per world: the mean factory score (the normal SCML score, primary), welfare normalized by the generator's
  expected welfare, fairness (min profit, profit std and spread), bankruptcies, agreement rate, shortfall, disposal,
  storage and (Std 2027) idle-line costs, plus ``all_factories_metrics``.
* ``SelfPlayResults``: per-world table, per-competitor summary with paired bootstrap confidence intervals,
  ``ranking()``, ``pairwise()`` (Wilcoxon signed-rank with Holm correction), ``save()``/``load()``.
* ``isolation="check"`` (default) flags competitors whose class-level or module-level state changes during a world;
  ``"process"`` gives every factory a class from a fresh import of the competitor's modules (no shared class
  attributes or module globals; not operating-system isolation); ``"off"``.
* ``anac2027_oneshot_selfplay``/``anac2027_std_selfplay`` in ``scml.utils``, the ``scml selfplay2027`` command and
  ``examples/selfplay``.

**Self-play RL training** (``scml.oneshot.rl.selfplay``, see ``docs/rl_selfplay.rst``; OneShot and Std)

* All-factory MARL: ``make_marl_env(control="all")`` / ``make_selfplay_env`` control EVERY factory of worlds drawn by
  the self-play evaluation's generator (``SelfPlayTrainingContext``, an ``AllFactoriesContext``; no built-in
  agents), each factory with its own observation and its own negotiations. One world size per training run by
  default (``agents_per_level``, or drawn from the 2027 range), or ``pad=True`` for every size of the range padded
  to the largest (padding agents are inactive, observe zeros, get no reward; works with SuperSuit/SB3).
  ``train_selfplay_policy`` is a thin layer over ``train_shared_policy``. Both simulators: the fast simulator runs
  worlds without built-in partners, with step-by-step replay parity tests against real worlds.
* Rewards: ``reward="own"`` (default: own score change), ``"mean"`` (mean score change of all factories, what the
  self-play evaluation ranks; it trains cooperation that may be exploitable in a normal tournament) or a weight in
  [0, 1] mixing them.
* Single learner against frozen copies: ``make_rl_env(opponents="self")`` (a gymnasium environment with a random
  learning seat each episode; ``add_snapshot``/``set_opponents`` for any trainer), ``SelfPlayCallback`` (refreshes
  frozen snapshots every K rollouts in any stable-baselines3 algorithm and vector environment), an ``OpponentPool`` of
  past snapshots (league) and ``train_selfplay_single``.
* Evaluation hooks: ``rl_competitor(model)`` returns ``(agent type, params)`` for ``selfplay_evaluation`` (the policy
  is frozen into a picklable copy, so worlds run in worker processes) and ``evaluate_selfplay`` evaluates named
  models and agent types. ``selfplay_evaluation`` takes ``competitor_names``; ``selfplay_config`` generates one
  configuration with an optional pinned ``agents_per_level``; ``selfplay_metrics`` reports ``n_rl_fallbacks``.
* MARL template: ``--mode selfplay-all`` next to ``selfplay`` and ``single``; ``evaluate --selfplay N`` adds the
  self-play evaluation; ``run_experiment.sh`` compares the three modes on the same budget under both evaluations.
* Fixes: the price-aware action decoders decoded price indices into prices below the negotiation's price range when
  the range had more prices than ``n_prices`` (all Std RL agents offered invalid prices and never agreed with each
  other); indices are now spread over the range. Deployment contexts accept every number of levels in their range
  (the Std 2027 codec rejected 2-level worlds) and can be pickled (RL agents can run in worker processes).
  Generating self-play configs and running self-play worlds serially no longer leave the global generators (and
  negmas' global seed) changed (``scml.selfplay.preserved_random_state``).
* Contextual self-play: ``make_selfplay_env``, ``make_marl_env(control="all")``, ``make_rl_env(opponents="self")``,
  ``train_selfplay_policy`` and ``train_selfplay_single`` accept ``context=``. The policy (or the learner and its
  frozen copies) controls every placeholder of the context's worlds; any built-in agents of the context run the other
  factories. ``check_context`` (default on) checks the codec against worlds sampled from the context.
  ``context_size`` gives the environment's size key.

**Fast RL simulator: negotiation initiator**

* The fast simulator (``FastSim``, ``FastOneShotEnv``, ``FastOneShotMAEnv``) follows the world parameter
  ``negotiation_initiator``: with ``"seller"`` the sellers make the first offers. It used to simulate every world
  with the buyers first. ``"random"`` is not supported: ``FastMarket`` raises ``ValueError`` and
  ``fast_simulator_unsupported`` reports it, so ``fast="auto"`` uses the standard simulator.
* New ``context_negotiation_initiator`` (``scml.oneshot.rl.single_price``) and ``SUPPORTED_INITIATORS``
  (``scml.oneshot.rl.fastsim``).

**Built-in OneShot agents negotiate on price in price-band worlds** (``price_aware``)

* ``SyncRandomOneShotAgent``, ``RandDistOneShotAgent`` and ``EqualDistOneShotAgent`` accept ``price_aware`` and
  ``price_concession_exp`` (default 1). When they negotiate on price, they counter-offer at their aspiration price
  (new ``aspiration_price``: from their best price at the start of the negotiation to their worst price at the end)
  instead of a random price, and accept only offers at least as good as it.
* ``GreedyOneShotAgent`` (and ``GreedySyncAgent``) accept ``price_aware``: when it negotiates on price, the prices it
  offers are rounded in its favour (up when selling) instead of always down.
* ``price_aware=None`` (default): negotiate on price only in worlds with a price band (SCML 2027 OneShot). Every
  other world (earlier years, the 2027 single-price variant, Std) behaves exactly as before. ``True``: whenever more
  than one price is allowed; ``False``: never. New helper ``bargains_on_price`` (``scml.oneshot.agents.rand``).
* The fast RL simulator's ports of these agents (``scml.oneshot.rl.fastsim``) follow ``price_aware`` and
  ``price_concession_exp``.

**Bug fixes**

* OneShot worlds counted exogenous quantities twice in breaches: the executed quantities passed to
  ``OneShotUFun.is_breach`` / ``breach_level`` already included the exogenous contracts, which the ufun adds again.
  Breaches (the ``breaches`` bulletin-board section) and the ``breach_prob`` / ``breach_level`` of financial reports
  now count every unit once (last-level factories showed a breach on almost every day). Scores are unchanged. The fast
  RL simulator follows.
* ``SyncRandomOneShotAgent`` and the agents built on it (``RandDistOneShotAgent``, ``EqualDistOneShotAgent``) cap
  each partner's share of the distributed quantity at the negotiation's largest quantity; with one partner left on a
  side, a share above it was an invalid offer. The fast simulator's port does the same.
* ``anac_config_generator`` (and ``anac<year>_config_generator_oneshot`` / ``_std``) uses the year's tournament world
  size (``year_world_size``) when ``n_processes``, ``min_factories_per_level`` or ``max_factories_per_level`` is not
  passed, so calling a 2027 config generator directly generates worlds of the 2027 size. Earlier years keep
  ``(2, 4)`` levels and 2 to 6 factories per level.
* Contexts generate worlds on the tournament's negotiation schedule (a full round per mechanism step, the world's
  default): ``generate``, ``make`` and ``make_world`` used to force ``one_offer_per_step=True`` (a step is half a
  round and each negotiation has twice the steps), so worlds used for RL training in real environments, self-play,
  MARL and evaluations differed from tournament and fast-simulator worlds. Pass ``one_offer_per_step=True`` to get
  half-round steps; the real environments' per-round ``step_with`` mode (``deployment_timing=False``) does.
* RL observation encoders (``FlexibleObservationEncoder``, the situation and one-sided encoders) count negotiation
  time in rounds (``negotiation_time``, ``negotiation_rounds``, ``earliest_negotiation_time`` in
  ``scml.oneshot.rl.observation``): worlds created with ``one_offer_per_step=True`` (a mechanism step is half a round)
  now give the same observations as worlds with a full round per step, as in tournaments and the fast simulator.
* ``FlexibleActionDecoder`` (and the decoders built on it) ends a negotiation when the action gives the partner a
  quantity below the quantity issue's minimum (quantity 0 with a non-zero price, or a zero share of a partner group's
  quantity) instead of sending that offer, which the world recorded as an invalid offer and also ended.
* Year contexts (e.g. ``ANACOneShotContext(year=2027)``, ``make_marl_context(..., year=2027)``) keep the fields passed
  explicitly to their constructor, also when the value equals the field's 2024 default, and copies made with
  ``attrs.evolve`` (``deployment_context``) keep every field. Explicit world sizes were silently replaced by the year's.
* RL deployment contexts check the world's own factories per level and production lines. They used to read
  ``world.info``, which keeps the generator's arguments (e.g. the ``(4, 8)`` range of factories per level), so a
  world with more partners than the codec handles was accepted.

* A negotiation request rejected by the partner no longer crashes OneShot and Std worlds (2024+):
  ``SCMLBaseWorld._request_negotiation`` returns ``None`` (and the AWI's ``request_negotiation`` ``False``) when negmas
  reports the rejection as a ``NegotiationInfo`` without a mechanism. SCML2020 agents running through
  ``OneShotSCML2020Adapter`` (which reject or request negotiations) crashed these worlds with an ``AssertionError``.
* SCML2020/2021 worlds: ``SCML2020AWI.request_negotiation`` returns ``False`` for a request the partner rejected
  (it returned the truthy ``NegotiationInfo``, so the rejection was reported as a success, counted towards the pair's
  registered negotiations and its negotiator added to the controller).
* OneShot/Std worlds (2024+): a OneShot or Std agent rejects a negotiation request from a partner it is already
  negotiating with (its negotiators are keyed by the partner's ID). SCML2020 agents that request several negotiations
  with the same partner in a step (e.g. ``IndDecentralizingAgent``, ``MarketAwareIndDecentralizingAgent``,
  ``DecentralizingAgent``) replaced the running negotiator, and the world crashed with a ``KeyError`` in ``get_nmi``.
* Creating a negotiator with an explicit ID no longer changes the controller's default negotiator parameters (negmas'
  ``Controller.make_negotiator`` updates them in place), so later negotiators created without an ID no longer share
  that ID and replace each other in the controller. The world created the requester's negotiators this way in the
  SCML2020 agents' controllers, and ``MovingRangeAgent``, ``MarketAwareMovingRangeAgent`` and
  ``MarketAwareDecentralizingAgent`` crashed OneShot/Std worlds with ``ValueError: attempt to get argmax of an empty
  sequence`` in ``scml2020.services.SyncController.counter_all``, which now also returns no responses when it gets no
  offers.
* ``OneShotSCML2020Adapter.on_neg_request_accepted`` reported accepted requests to the SCML2020 agent as rejected.
* SCML2020/2021 worlds: ``SCML2020AWI.request_negotiations`` counted every accepted negotiation twice towards the
  pair's limit (``n_concurrent_negs_between_partners``; no effect with the default unlimited value).

0.9.0 (2026.12.14)
------------------

* Compatibility with negmas 0.18.0 (now the minimum required version). An offer given as a list (e.g. ``[q, t, p]``) is turned into a tuple before
  negmas sees it (negmas 0.18 keeps offers in sets, so list offers crashed the world).

**New competition years (every year 2019-2027 is now complete)**

* SCML 2025 and 2026: adding ``SCML2025World``/``SCML2026World``, ``SCML2025OneShotWorld``/``SCML2026OneShotWorld``,
  ``SCML2025StdWorld``/``SCML2026StdWorld``, ``STD_DEFAULT_PARAMS2025``/``STD_DEFAULT_PARAMS2026``, the
  ``anac2025_oneshot``/``anac2025_std``/``anac2026_oneshot``/``anac2026_std`` tournament runners (with their config and
  world generators), ``DefaultAgentsOneShot2025/2026`` and ``DefaultAgentsStd2025/2026``, and ``year=2025``/``2026`` in
  the ANAC and limited-partner contexts. Both years use the 2024 rules unchanged. Every track now forms the chain
  2024 -> 2025 -> 2026 -> 2027 (the 2027 classes derive from the 2026 ones).
* SCML 2027: adding ``SCML2027World``, ``SCML2027OneShotWorld``, ``SCML2027StdWorld`` and ``STD_DEFAULT_PARAMS2027``,
  the ``anac2027_oneshot``/``anac2027_std`` tournament runners (with their config and world generators),
  ``DefaultAgentsOneShot2027``/``DefaultAgentsStd2027``, ``year=2027`` in the ANAC contexts, and the
  ``scml run2027``/``scml tournament2027`` commands. Each year's rule changes live only in that year's world classes.
* ``scml run2025``/``run2026``/``tournament2025``/``tournament2026`` are now real commands that use their own year's
  classes and runners (``run2025``/``tournament2025`` used to be aliases of the 2024 commands).
* Adding ``DefaultAgents2020`` and ``DefaultAgentsOneShot2021`` (the non-competitors the 2020 std/collusion and 2021
  oneshot runners use by default), ``default_non_competitors(year, oneshot)``, and exporting every year's default-agent
  tuples and ``anac2021/2022/2023_tournament`` from ``scml.utils``.

**SCML 2027 OneShot rules (``SCML2027_ONESHOT_WORLD_RULES``, ``SCML2027_ONESHOT_GENERATE_RULES``)**

* Single price: one unit price per product (the trading price, rounded) and the delivery day are fixed; only quantities
  are negotiated (new ``single_price`` world flag, default off in other years).
* New generated-profile defaults: production costs 2-3 (still multiplied by the level factor), shortfall penalty
  0.4-0.8 (dev 0-0.05), disposal cost 0.05-0.15 (dev 0-0.01), and profit means 0.15/0.40 for the two levels of the
  official two-level worlds (also when the levels come from ``agent_processes``).
* ``private_scoring_ufun`` and ``isolate_agent_exceptions`` are on (see below).
* Tournament settings: ``anac2027_oneshot`` defaults to 20 configurations (like ``anac2027_std``; older years keep 5),
  and ``scml tournament2027`` uses it unless ``--configs`` is given.
* World size: exactly ``SCML2027_ONESHOT_FACTORIES_PER_LEVEL`` (3) factories at each of the two levels, from
  ``SCML2027_ONESHOT_GENERATE_RULES["n_agents_per_process"]``. ``anac2027_oneshot`` (built-in agents fill the levels
  after the competitors; more competitors per world than factories raises ``ValueError``),
  ``SCML2027OneShotWorld.generate``, every year-2027 OneShot context (``ANACOneShotContext``, ``SupplierContext``,
  ``ConsumerContext`` and their strength variants, ``make_marl_context``, single-price and price-band contexts),
  self-play (``scml.selfplay``, ``scml.oneshot.rl.selfplay``) and the RL codecs built on these contexts follow it.
  ``anac_config_generator`` gives every level exactly ``min_factories_per_level`` factories when it equals
  ``max_factories_per_level``. Year-2027 contexts with a strength their partner ranges cannot satisfy (e.g.
  ``WeakSupplierContext``) raise ``ValueError``. ``scml.oneshot.context.year_world_size`` gives a year's sizes.
* Placeholders of a context that would not fit on their randomly drawn levels are put in random distinct factories
  instead of raising.

**SCML 2027 Std rules (``SCML2027_STD_WORLD_RULES``, ``SCML2027_STD_GENERATE_RULES``)**

* The unit-price range is anchored at the catalog price with a +/-25% range (new ``StdWorld`` parameters
  ``price_range_anchor`` and ``price_range_fraction``; 2024: around the trading price).
* Idle line cost: a middle-level factory pays ``idle_line_cost_fraction`` (0.2 in 2027, 0 otherwise) times its
  output's catalog price per idle line per day. Each factory's ``OneShotProfile.idle_line_cost`` holds this cost in
  money per idle line per day (0 elsewhere); agents read it as ``awi.profile.idle_line_cost`` and it is in
  ``world.info['agent_profiles']``.
* Exogenous quantities are capped at the factory's number of lines (``cap_exogenous_quantities``).
* ``DefaultAgentsStd2027 = (GreedyStdAgent,)``, ``anac2027_std`` defaults to 20 configurations, and year-2027 std
  contexts use the 2027 background agents. ``private_scoring_ufun`` and ``isolate_agent_exceptions`` are on.
* World size: ``SCML2027_STD_TOURNAMENT_SIZE`` (2-4 levels of 4-6 factories) is used by ``anac2027_std``, the
  year-2027 std contexts (``ANACStdContext(year=2027)`` used to draw 2-3 levels of 4-8 factories) and std self-play.
  ``SCML2027StdWorld.generate`` keeps its defaults.

**Security and robustness**

* ``private_scoring_ufun`` world flag: agents are scored with a private copy of their utility function taken when
  negotiations are created, so modifying ``self.ufun`` cannot change the score (default off before 2027).
* ``isolate_agent_exceptions`` world flag: an exception in one agent no longer aborts the world, and raising is never
  cheaper than behaving (default off before 2027).
* Offers the mechanism discards as invalid are recorded (logging only) in ``world.invalid_offers`` and readable by each
  agent through ``awi.invalid_offers``.
* bugfix: ``agent_names_reveal_type=False`` now really hides agent types in ANAC tournaments (it never reached the
  world). The 2027 runners hide types; 2021-2026 are unchanged.
* The 2027 CLI commands hide agent types in names by default (``--reveal-names``/``--hide-names``).

**Bug fixes**

* bugfix: std input inventory used in production is now consumed in every year (``StdWorld(conserve_inventory=True)``,
  the default). Before, one purchase could be produced from every day for the rest of the game. Pass
  ``conserve_inventory=False`` only to reproduce results of the old simulator.
* bugfix: ``GreedyOneShotAgent`` and ``GreedyStdAgent`` now keep their prices inside the unit-price issue (counter-offers
  outside it were discarded and ended the negotiation); a buying ``GreedyStdAgent`` now buys future deliveries near the
  minimum price. This changes their behaviour in every year.
* bugfix: ``scml.common.distribute`` respects the per-bin maximum ``mx`` (built-in agents offered quantities above the
  issue maximum).
* bugfix: the default random agents no longer depend on ``PYTHONHASHSEED`` (seeded worlds are reproducible).
* bugfix: agent placement in ``generate``: ``agent_processes`` is honoured per agent (also in
  ``SCML2020World.generate``) and defines ``n_processes``; invalid placements raise ``ValueError``; each factory gets
  its own copy of its params and its own name when one ``agent_params`` entry is shared; a warning when
  ``n_agents_per_process`` is not one count per process.
* bugfix: ``replace_agents`` is positional (the j-th factory of an old type gets the j-th entry) and the new
  ``replace_agents_at`` replaces agents at given indices.
* bugfix: ``scml.experiment``: ``run_config`` supports OneShot/Std worlds of any year (``world_type``), ``jobs(n)``
  returns ``n``, ``_``-prefixed keys are labels, and ``--variables`` is split correctly.
* bugfix: collusion tournaments measure every competitor in fair assignment and work when competitors include the
  default agents.
* bugfix: the caller's ``non_competitors`` (and the CLI ``--non-competitors``) are honoured by the ANAC OneShot/Std
  config generators, which used to replace them with the defaults.
* bugfix: the CLI tournament commands' ``--configs`` defaults to the year runner's number of configurations.
* bugfix: ``scml run2020``..``run2023`` (std) crashed with ``KeyError: 'partners'`` after the simulation, and
  ``scml tournament2020`` turned its default non-competitors into one invalid type name.
* bugfix: contexts: a deployed RL agent's model is chosen by checking only its own position; ``generate()`` returns
  the agents created for the given types, in order; ``contains_context`` is meaningful; ``isinfloat`` compared a list
  with a ``(min, max)`` range as if the range were a set of two values (a ``OneShotRLAgent`` fell back to
  ``GreedyOneShotAgent`` in every 2027 world).
* Contexts made for an ANAC year (``ANACOneShotContext``, ``ANACStdContext``, the limited-partner, supplier and consumer
  contexts) accept only worlds and contexts of years with the same rules (OneShot 2021-2022, 2023, 2024-2026, 2027;
  std 2024-2026, 2027): a model trained in a 2024 context no longer runs in a single-price 2027 world, or the reverse (it
  falls back). Contexts given only a ``world_type`` keep accepting its subclasses. New helpers: ``rule_group`` and
  ``world_type_matches`` in ``scml.oneshot.context``.
* bugfix: std RL contexts now generate proper (non-perishable) std worlds with the structure they promise
  (``LimitedPartnerNumbersStdContext``, ``Supplier*StdContext``/``Consumer*StdContext``,
  ``FixedPartnerNumbersStdContext``, ``RepeatingStdContext``, ``MiddleMan*StdContext``); ``year`` maps to that year's
  std world (``STD_YEAR_WORLDS``). ``StdEnv`` is constructible and usable with extra checks.
* bugfix: ``OneShotEnv`` is seeded properly (``reset(seed=...)``), plays the last day, clears the offer history
  between episodes (observation managers get ``reset()``) and returns a bool ``terminated``.
* bugfix: ``FlexibleObservationManager`` keeps its discrete observations inside its space in std worlds, and the
  default action managers of ``OneShotRLAgent`` use the observation manager's context.
* bugfix: tutorial models paired with the right contexts, and typos in ``SCML2020World.generate``'s documentation.

**Speed**

* Negotiation records are built without pandas, and ``no_logs=True`` defaults ``saved_details_level`` to 0 (no detail
  tables rewritten after every step): about 1.6x faster oneshot and 1.45x faster std worlds. Results are unchanged.
* The RL training environments (``OneShotEnv``, ``StdEnv``, ``OneShotMAEnv``, ``StdMAEnv``) run the negotiations of
  their worlds with negmas's ``sync_calls=True`` and do not save per-step details. Pass ``sync_calls=False`` to enforce
  per-call time limits; a ``sync_calls`` value in the context's ``world_params`` takes precedence.
* ``make_vector_env`` builds several environments for parallel training.

**Reinforcement learning and MARL**

* Price-free observation/action managers for single-price worlds (``scml.oneshot.rl.price_free``); a deployed
  ``OneShotRLAgent`` defaults to them in single-price (2027) worlds and calls its model once per negotiation round.
* ``FastOneShotEnv`` and ``FastOneShotMAEnv``: fast single-price OneShot simulators for training (2027 rules), checked
  against the real world and AWI. ``make_rl_env``, ``make_vector_env`` and ``make_marl_env`` choose the fast or standard
  simulator with ``fast=`` (standard by default in ``make_rl_env``).
* ``OneShotMAEnv``/``StdMAEnv``: PettingZoo-style multi-agent environments, and ``scml.oneshot.rl.marl`` with
  ``make_marl_context``, ``make_marl_env``, ``make_sb3_vec_env``, ``train_shared_policy``, ``train_best_response``,
  ``deployment_context`` and ``evaluate_single_factory`` (OneShot and std). Same-type placeholders can take different
  types or params. Deployed policies run in real 2027 competition worlds and fall back in worlds of years with other
  rules.
* Situation-aware observation managers for one policy across market situations (``scml.oneshot.rl.situation``,
  ``SituationObservationManager``, ``PriceFreeSituationObservationManager``, ``MixtureEnv``).
* **RL training behaviour change:** ``OneShotEnv`` now asks the policy exactly when a deployed ``OneShotRLAgent``
  asks its model (when it responds to its partners' offers and makes first proposals),
  instead of at every negotiation step. Each ``step()`` answers one such call; the world runs normally in between (new
  ``scml.oneshot.rl.driver.WorldDriver``). Policies therefore see the same observations in training and in deployment.
  Generated training worlds have no wall-clock limits. ``agent_type`` must be ``Placeholder`` or a ``OneShotRLAgent``
  subclass. Pass ``deployment_timing=False`` for the previous behaviour. ``OneShotMAEnv``/``StdMAEnv`` accept
  ``deployment_timing=True`` (default ``False``); ``StdEnv`` is unchanged.
* A 2027 MARL/RL competitor template (``examples/templates/marl``, with a ``SIMULATOR`` setting and ``--simulator``
  flag), an RLlib self-play example and a contextual training/evaluation example.
* Optional extras ``rl``, ``marl`` and ``rllib``.

**Placement**

* ``scml.placement``: placement helpers, single strategy worlds (``single_strategy_config``/``single_strategy_world``,
  self-play), centralized controllers (``centralized_config``/``centralized_world`` with
  ``CentralizedController``, ``CentralizedProxy`` and ``ChainPlannerController`` from ``scml.oneshot``), ``AllFactoriesContext`` (also sizes RL spaces) and ``all_factories_metrics``.

**Documentation**

* New pages: ``marl.rst`` (multi-agent RL), ``rl_training_speed.rst``, ``rl_situation.rst`` and ``placement.rst``, with
  examples; every year's CLI commands are listed.
* Adding world, tournament and RL benchmarks with seeded result fingerprints (``benchmarks/``).


0.8.4 (2026.09.01)
------------------

* Compatibility with negmas 0.16.0 (now the minimum required version)
* bugfix: ``_request_negotiations`` handled the buying and the selling side in one loop but assigned the negotiators it created to the parameter it was reading, so the selling side reused the buying side's negotiators. A negotiator that already joined a mechanism cannot join another, so the selling mechanism was registered with a single negotiator and never started. Agents that both buy from and sell to non-system partners (which needs at least four processes) silently lost all of their selling negotiations, and the dead mechanisms made the world spin until its real-time limit, ending simulations after zero steps with no contracts executed. Affected both oneshot and standard worlds
* ``scml.experiment.run_configs`` now gives every configuration its own reproducible seed (via negmas's ``task_seed``) when ``NEGMAS_RAND_SEED`` is set. joblib workers each re-apply the environment seed on import, so without this every repetition of a configuration collapsed onto one identical outcome. Unseeded runs are dispatched exactly as before.
* The RL environments (``OneShotEnv``/``StdEnv``) now honor negmas's global seed. When ``NEGMAS_RAND_SEED`` is set, the first ``reset()`` of every environment seeds the gymnasium action/observation spaces (which negmas does not cover) as well, making random policies reproducible. With the variable unset, behavior is unchanged.


0.8.3 (2026.06.16)
------------------

* Compatibility with negmas 0.15.6 (now the minimum required version)
* bugfix: Correcting a crash in the ANAC world generators when ``year`` was passed explicitly (e.g. on tournament resume). The world generators and score calculators are now real named functions so negmas can persist and reconstruct them by name
* bugfix: negmas compatibility by routing ``neg_hidden_time_limit`` to the negotiation mechanism, which restores the SCML2020 standard and collusion tournaments
* bugfix: Correcting collusion tournament configuration and scoring when more than one competitor shares a world
* Upgrading vulnerable development and documentation dependencies (Dependabot and Snyk security alerts)
* CI: Raising the coverage job timeout and scoping coverage to ``src/scml``
* tests: Ensuring the test suite never blocks on interactive plot windows


0.7.7 (2025.05.28)
------------------

* bugfix: Always loading first context OneshotRLAgent
* Adding 2025 commands as aliases


0.7.6 (2025.03.16)
------------------

* Compatibility with negmas 0.11.2
* Guaranteeing all time ranges are valid in oneshot
* Upgrading GitHub actions to avoid node 16
* Adding timeout to all github actions
* Getting CLI tests to pass on CI
* Synchrony between AWI and counter_all inputs Ensure and test that offers and states inputs to counter_all() are the same as what is accessible from the AWI through self.awi.current_offers, self.awi.current_states. Also check that self.awi.current_amis has the same keys as the other two.
* Saving exogenous unit-price and trading in details
* Saving sim_step in annotations
* Using is_clean from base controller in negmas
* Getting all CLI commands to avoid using adapters
* Getting some old SCML2020 agents to work in oneshot
* Avoiding double-resetting introduced recently
* Allowing 2020 agents to run in oneshot again. This is very brittle and should be removed in the future
* Avoiding test failures in SCML 2020 and 2019
* Setting timing limits for oneshot and standard

    * 15 min simulation time-limit
    * 20 seconds step time-limit
    * 1 min negotiation time-limit

* Better handling of exact-config params in generator
* Adding more details to logs (needs negmas>=0.10.24)
* Make AWI.exogenous_summary always work
* Slightly better formatting
* Adding exogenous to stats
* Always keeping issues in contracts
* Properly resetting agents at the end of each step
* Always return a list from exogenous_summary in AWI
* bugfix: Correcting negotiation stats in CLI

0.7.5 (2024.04.07)
------------------

* bugfix in greedy (when needs cannot be found)
* requiring latest negams (0.10.23) to improve tournament timeout
* Adding a 30min simulation timeout while keeping the 2min negotiation timeout

0.7.4 (2024.04.03)
------------------

* AWI: Correcting n_competitors and adding my_competitors
* slightly faster random oneshot
* bugfix in builtin_std_agents
* Adding more contexts
* Adding loading sklearn to FAQ

0.7.3 (2024.03.15)
------------------

* Requiring negmas 0.10.18

0.7.2 (2024.03.02)
------------------

* requiring negmas >=0.10.17
* minor bugfix correcting method name in 2022 version
* correcting NMI type in some agents
* bugfix CLI failed because "method" is not in World
* WorldRunner improvements: Allowing separation of agent addition and running
* WorldRunner improvements: Controlling order of plotting in runner.
* replacing lambdas in AWI to allow pickling
* adding names to contexts
* avoiding testing exact decoding in obs manager

0.7.1 (2024.03.02)
------------------

* Adding WorldRunner to simplify experimenting with new agent designs
* Compatibility with negmas 0.10.16
* Adding more contexts to oneshot and standard
* improved documentation

0.7.0 (2024.03.02)
------------------

* Major improvements to RL support
* Added more contexts that make more sense.
* Improved support of SCML OneShot environments in FlexibleActionManager
* Added FlexibleObservationManager which supports any SCML OneShot
* environment.
* SCML Std is not well supported by RL components right now
* Moving context out of rl
* Adding plot_stats to world and plot_combined_stats in world
* supporting py3.12 again
* switching to ruff  for formatting
* Improving implementations of greedy and random for Std
* removing MIP from requirements
* adding dynamic switching to RLAgent
* Making contexts callable (and minor other changes)
* Adding access to future supply and demand in AWI.  In OneShotAWI if you are not using perishable products, you can now access future supply and demand (according to your signed contracts) using self.awi.future_*
* Small fixes for OneShotEnv registration and warnings raised by UnconstrainedActionManager
* bugfix: incorrect setting of perishable in std
* bugfixes in adapter and inheriting std

0.6.3 (2023.12.11)
------------------

* typing update
* removing unnecessary sphinxtesters
* requiring latest stable_baselines
* doc update
* bugfix in scml2020 adapter to run oneshot
* Adding skeleton for the new std simulation
* Adding 2024 utility functions and worlds
* Switching docs to scml.readthedocs.io

0.6.2 (2023.11.27)
------------------

* upgrading CI to python 3.12
* importing observations
* dropping support for python < 3.10
* Completing first draft of the RL environment

0.6.1 (2023.7.9)
----------------

* Moving scml.scml2020.utils to scml.utils (to avoid a circular import in rl/factory)
* This is an initial effort to have RL work for scml. Currently we are disabling the extra checks on observation and
  world construction because they lead to failures. This needs to be rectified later.
* Added the concept of a WorldFactory to generate worlds with predefined characteristics from the point of view of the learning agent.
* Now environments, action managers, and observation managers all receive WorldFactory objects and automatically check for compatibility.

0.6.0 (2023.7.9)
----------------

* Upgrading to be compatible with NegMAS 0.10.0
* Adding step_with() to oneshot allowing for single counter-offer set stepping of the simulation (to be used to expose the simulation as RL and MARL environments later).
* Adding current_negotiation_details to OneShotAWI to get details of running negotiation
* Adding managed sales, supplies, total_sales, total_supplies, needed_sales, and needed_supplies to the OneShotAWI
* Extending OneShotState returned from awi.state and awi.default_state_encoder(mechanism_states) to expose more information about the simulation

0.5.6 (2023.3.8)
----------------

* Upgrading to be compatible with NegMAS 0.9.8
* Updating notebooks for 2023 release
* Adding 2023 specific classes and utility functions
* Supporting most recent negmas version on Github
* Adding the ability to use raw collusion scores
	In the collusion track, it is now possible to control how much does the
	raw collusion score affect the final score relative to the difference
	between raw collusion score and standard score.
* more reobust renaming when reveal-names is set

0.5.5 (2022.5.18)
-----------------
* bugfix in anac2022_* methods: Score reporting was not accurate because of a change in naming convention in negmas.
* adding agent-processes to SCML2022World.generate
* Adding SCML2022World which is just an alias for SCML2021World
* bugfix #96 Partial List of Agent Scores: Also discussion $94
    * Incorrect agent types and mysterious agents appearing in the scores
      list.
    * Inaccurate placement of agents in the simulation
* disabling tests taking too long on CI
* commenting members of Profile, Contract in oneshot

0.5.4 (2022.5.15)
-----------------
* Disabling adapter testing. Adapting SCML2020 and OneShot agents is too much effort and is not reallly that useful. We will eventually remove support for that.
* Improving control over oneshot world generation. SCML2020OneShotWorld.generat() method now is more consistent in the way it creates agents.
* Adding wide_price_range to control the unit-price range

0.5.3 (2022.5.14)
-----------------
* randomizing starting agents in oneshot
* improving AWI typing in oneshot
* Resetting agents before making negotiations
*   - before_step() was also resetting agents in oneshot. This meant that all
*   negotiators that were created in _make_negotiations() were deleted in
*   reset().
*   - Now we call  reset() before making negotaitions and before_step() after
*   that.
*   - This guarantees that the agent has access to its negotiators in
*   before_step() as in 2020.
* Adding new collusion evaluation
* Goal: Disentangle the quality of the collusion strategy and the standard
* strategy.
* Method: Each agent now has 3 factories in collusion. We run four
* simulations:
* - s0: The agent controls all of the three factories
* - s1-s3: The agent controls one of them
* The final score of the agent is its score in s0 minus the average score
* it got in s1-s3
* Avoid calling counter_all before first_offers
* github actions update
* improved testing of sync behavior
* Confirming that OneShotSync gets all offers every counter_all() call and upper limiting the difference in negotiation speeds based on Jackson's code

0.5.2 (2022.4.8)
----------------

* Minor fixes in the utilities module to simplify running anac 2022 tournaments.

0.5.1 (2022.3.10)
-----------------

* giving more time to testing 2020 with random
* avoiding a hashing issue in second tutorial
* rejecting crazy offers in satisficer
* ensuring that from_offers recevied tuple[tuple]
* oneshto ufun speedup
* adding ANAC 2022 running functions scml2020.utils
* import cleanup
* control sync_calls when creating oneshot worlds
* fix: requirements.txt to reduce vulnerabilities

0.5.0 (2022.2.17)
-----------------

* Compatibility with NegMAS 0.9.0

0.4.9 (2021.7.30)
-----------------

* [bugfix] #73 ufun was sometimes one-step back

0.4.8 (2021.7.28)
-----------------

* [bugfix] Bankrupt agents kepts requesting negotiations
* [bugfix] trading prices inaccurate during step
* [std] Adding spot_market_quantity/loss to the AWI
* [oneshot] Adding helpers to avoid crazy prices

0.4.7 (2021.7.15)
-----------------

* [std/collusion] keeping compatibility with 2020
* [std/collusion] Avoiding crash when agent class names is shorter than 2
* letters
* [std/collusion] rare division by zero error
* [oneshot] forcing n_processes to 2 in tournaments

0.4.6 (2021.6.15)
-----------------

*  [all tracks] Adding convenience methods to AWIs. closes #49
*  [all tracks] reducing production cost range
*  [all tracks] casting offers to ints explicitly to avoid bugs in agents offering fractional quantities/unit_prices
*  [oneshot] avoiding ultimatum in oneshot (was disabled)
*  [oneshot] Add `current-inventory` to OneshotAWI which will always return zero for compatibility with the other tracks
*  [onesht] adding public_* to summary.
*  [oneshot] penalty scale was incaccurate
*  [std/collusion] Adding satisficer agent
*  [std/collusion] adding guarnteed_profit method of world generation
*  [std/collusion] better handling of predictions in builtin
*  [std/collusion] experimental better decentralizing agent
*  [std/collusion] Increasing profit potential
*  [speedup] avoid saving negotiations online

0.4.5 (2021.6.14)
-----------------

* [oneshot] refactoring using before_step in greedy
* [minor] formating update
* [bugfix] production costs were not increasing.  closes #38
* [API] Adding before_step() to all agents. If a method called `before_step()` is defined for an agent, it will be called once every simulated day before any other calls to the agent but after all exogenous contracts and ufun parameters are fixed.  Note that `step()` is called at the *end* not the beginning of the day.
* [oneshot] limiting exogenous quantities to n lines. This closes #37
* [oneshot] Aspiration negotiator gets more agreements
* [oneshot] allowing agents to skip their turn. Agents can skip their turn now by returning REJECT_OFFER, None
* [oneshot] GreedyOneShotAgent is more rational now
* [bugfix] avoiding an inconsistency in path names for logs
* [oneshot] improved builtin agents (aspiration)
* [tournament] avoiding a possible edge case that would have led to competitor agents appearing as non-competitors
* [tournament] Saving negotiatinos by default in the CLI and utils
* [std/coll] defaulting to narrower worlds

0.4.4 (2021.6.1)
----------------

* [oneshot] Matching default parameters of world generation to game description.

0.4.3 (2021.6.1)
----------------

* [oneshot] Adding OneshotIndNegotiatorsAgent to use independent negotiators in oneshot
* [std/coll] updating builtin compoenents to be more rational
* [bugfix] failure in distributing products when the number of agents per process becomes large.
* [cli] changes on default competitors in the CLI
* [oneshot] adding the option to disable avoid-ultimatum (and disabling it for now)
* [oneshot] making sure needs are integers in greedy
* [bugfix] negotiator id is not the same as partner id sometimes
* [cli] adding --name to run2021 command to control world name
* [bugfix] negotiator_id and partner_id were not equal
* [eval] ensuring that ageents are run in exactly the same conditions
* [eval] adding zscore, iqr, fraction (old iqr -> iqr_fraction) to truncated  mean
* [cli] changing default n. competitors to 2
* [oneshot] adding an option not to count/not count future contracts on bankrruptcy

0.4.2 (2021.5.10)
-----------------
* [bugfix] Avoiding an error if an agent gave a fractional unit-price
* [bugfix] avoiding a test failure in CI that cannt be reproduced (I hate doing that :-( )
* [bugfix] added current_inventory to 2020's awi fixes $31
* [cli] Changing default agents for oneshot in cli
* [tournament] adding truncated-mean as an evaluation criterion and making it the default for scml2021

0.4.1 (2021.5.2)
-----------------
**This is an important update. All participants in SCML 2021 should upgrade
to this version**

*  [visualizer] adding run information for the visualizer
*  [bugfix] Std agents running in OneShot were able to request selling from the wrong agents.
*  [docs] doc update (storage cost -> disposal, deilvery penalty -> shortfall)
*  [core] supporting 3.9
*  [oneshot] better optimized ufun calculation
*  [oneshot] improved ufun calculation. Still not exact.
*  [2021] Adding current_balance to all AWIs and using it in oneshot ufun
*  [2020] Exporting AWI, Failure from scml2020.world for backward comp.

0.4.0 (2021.3.18)
-----------------
**This is an important update. All participants in SCML 2021 should upgrade
to this version**

* compatibility with negmas 0.8.0
* [oneshot] bugfix in random negotiator with ami is None
* [scml2020] all market aware agents work now and are parametrized
* [onshot] calculating ufun limits only for normalized ufuns.  Agents now MUST
* call find_limit() explicitly on the ufun to calculate limits except for ufuns
* created passing normalized=True in which find_limit() is called to calculate
* best and worst in construction.
* [oneshot][bugfix] my_consumers was wrong issue fix #13
* [docs] documentation update
* [oneshot] adding running_negotiations and unsigned_contracts
* [oneshot] changing breach conditions
* [docs] Update README.rst

0.3.4 (2021.3.8)
-----------------

* compatibility with negmas 0.7.4
* minor bugfixes

0.3.3 (2021.2.22)
-----------------
**This is an important update. All participants in SCML 2021 should upgrade to this version**

* Allowing std/collusion agents to run in OneShot track
* Adding min_utility, max_utility to ufun
* Adding exogenous_*_predictability parameters
* Using these parameters SCML2020/2021/OneShot worlds can be configured so that the exogenous contracts of the same agents at different time-steps are predictable (or not). If predictability is zero then each agent can have any quantity for its exogenous contracts. If predictability is 1.0 then it will have the same quantity at every time-step and if it is somewhere in between, the quantity at different steps will be similar to each other.
* Allowing OneShot agents to run in std track
* balance in one-shot plus bug fixes (lots of them)
* Adding oneshot module for SCML2020-Oneshot track
* Adding disallow_concurrent_negs_with_same_partners If given, avoids concurrent negotiations between the same partners.  Avoiding adding assignment number twice to world names
* Adding an upper/lower limit on buying/selling prices
* Adding extra scores for collusion league
* Do not sign clearly bad contracts (Decnetralizing)
* Dropping contracts with time >= current step.  These were already being dropped but may not have had a dropped_at value
* Never save videos/logs in tournaments
* avoiding test failure if PyQT was not installed
* Explicitly dropping invalid contracts
* Contracts with 0 price/quantity are nullified

0.3.0 (2020.7.2)
----------------
**This is an important update. All participants in SCML 2020 should upgrade to this version**

* [bugfix] Production cost is not properly discounted. This is an important issue.
  All simulations were conducted using the same zero production cost for all factories.
* Speeding up tournament tests (smaller worlds)
* consistent naming of non-competitors
* Adding dynamic choice of non-competitors
* Removing random from the set of default agents
* Compatibility with NegMAS 0.6.14

0.2.14 (2020.5.05)
------------------

* [docs] documentation and testing update.
* [setup] Making PyQT optional.
* [setup] Requiring negmas 0.6.13.

0.2.13 (2020.4.15)
------------------

* [docs] Adding more tutorials
* minor. Maing the controller optional in request_negotiations
* adding score to FactorySimulator to estimate final score

0.2.12 (2020.4.13)
------------------

* forcing negmas 0.6.11 or newer
* documentation update
* enabling setting the mechanism parameters in SCML2020World
* bugfix in PredictionBasedTradingStrategy

0.2.11 (2020.3.29)
------------------

*  bugfix in the CLI when running tournament2019
*  bugfix in MeanERPrediction for breached contracts
*  making CheapBuyer compatible with the latest negmas version
*  doc update
*  removing all agent logs in built-in agents to speedup simulations
*  changing cli script name back to cli.py. This was done to avoid a weird import error when running configs that use the cli in pycharm
*  adding profiling info snapshot to the repository

0.2.10 (2020.3.25)
------------------

* minor updates to be compatible with the latest negmas
* documentation update
* avoid exception if gui is not installed

0.2.9 (2020.3.19)
-----------------

* CI using Github Actions
* consolidating tests outside src directory
* Adding advanced script and upgrading negmas
* removing unnecessary init function from simulator
* showing shorter names in tournament run results

0.2.8 (2020.3.13)
-----------------
* documentation update (specially the scripts section)
* Adding a --gui option to scml CLI to run it as a simple GUI
* Simplifying the parameters of SCML CLI by keeping only the onese that
  do not conflict with the default parameters used in the competition
* adding a script call scmladv.py which keep all the detailed parameters
  used earlied in SCML.

0.2.7 (2020.3.09)
-----------------
* Documentation update
* Adding trading_strategy_init/step functions.
* Correcting a bug in n_competitors_per_world.
* allowing control of the number of participants per simulation explicitly in scml2020
* [SCML2020] Activating negotiation step quota
* [Doc] Adding a tutorial about logs and stats
* correcting the display in scml run2020
* removing the docs from the package to save space

0.2.6 (2020.2.27)
-----------------

* [testing] correcting a test to ignore system agents when checking for
  bankruptcy
* [minor] Reformating using Black
* [bugfix] Resolving a but in the CLI tournament command that prevented it from
  running with default parameters

0.2.5 (2020.2.27)
-----------------

* [Documentation] Removing inherited members to make the documentation easier to
  follow
* [CLI] Improving the display of run2020 command

0.2.4 (2020.2.21)
-----------------

* [speed] improvement in tournament running
* [bugfix] handling very short simulations

0.2.3 (2020.2.15)
-----------------

* adding more details to tournament runs
* update to tournament utilities of SCML2020
* doc update and correcting a bug in world generation
* better initialization of production graph depth
* correcting default factory assignments (if any)
* making do_nothing agent really do nothing in scml2020
* removing unnecessary assertion
* correcting world generation using the new width first approach
* correcting world generation using the new width first approach
* documentation update
* adding no_logs option to SCMLWorld2019 and SCMLWorld2020
* changing default logging location for SCML2019 and SCML2020 to ~/negmas/logs/tournament
* changing the way worlds are generated in SCML2020 to minimize the number of agents per level allowing the depth to increase
* removing built docs from the repository
* modification to .gitignore
* updating .gitignore


0.2.2 (2020.1.31)
-----------------

* adding components
* adding second tutorial

0.2.1 (2020.1.23)
-----------------

* better tutorial
* better strategies

0.2.0 (2020.1.8)
----------------

* new interface for singing and callbacks
* new interface for exogenous contracts
* improved decentralizing strategy

0.1.5 (2019.12.11)
------------------

* correcting tournament implementation for SCML2020
* updates to SCML2019 agents to be compatible with newer versions of negmas

0.1.3 (2019-12-08)
------------------

* adding run2020 to scml commands (see the command line tool's documentation)
* Now tournaments run for SCML 2020 configuration

0.1.2 (2019-12-01)
------------------

* Adding SCML 2020 simulation.


0.1.1 (2019-11-25)
------------------

* Adding all agents from SCML 2019 competition to the `scml2019` package.
* Adding first draft of SCML 2020 implementation.

0.1.0 (2019-11-20)
------------------

* First release on PyPI.
