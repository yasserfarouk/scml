One RL policy for every market situation
========================================

The best strategy in SCML depends on the market and on where the agent sits in
it: a supplier with many competitors should not behave like a consumer facing
a few suppliers. Contexts (``scml.oneshot.context``) handle this by training
one model per context. At deployment, ``OneShotRLAgent`` runs the model whose
context accepts the world and falls back to a built-in agent when none does.

``scml.oneshot.rl.situation`` provides an alternative. The policy observes its
situation and adapts to it, so one model covers every situation and needs no
context matching.

What the policy observes
------------------------

``SituationFeatures`` builds a vector of values in ``[0, 1]``.

Static features (fixed for the episode)
   Position in the chain, number of suppliers, consumers and competitors,
   market power, production lines and cost, penalties (relative to prices),
   single price or not, exogenous regime, number of days and of negotiation
   rounds.
Dynamic features (change during the episode)
   Day and negotiation time, today's exogenous quantities and prices, needs and
   secured quantities, trading prices and margin, the market's exogenous supply
   and demand, today's penalties, balance, the partners' current offers, and
   running fill rates per side.
Per-slot features
   Partners occupy a fixed number of slots, the same slots the action decoder
   uses: one slot per partner, as many supplier and consumer slots as the
   largest number of partners per side the context allows (spare slots stay
   empty). Each slot has a mask (it holds a real partner), its group size, and
   running summaries of the quantities agreed with and offered by its partners.
Coarse context id (optional)
   A one-hot code of position × market power, computed from the world itself
   (``coarse_context_id``). Deployment therefore needs no context.

Quantities are relative to the production capacity and counts are relative to
fixed maxima, so one policy runs in worlds of any size. The observation size
depends only on the constructor arguments, never on the world or the agent's
level. This is what parameter sharing in MARL needs.

Two observation encoders append these features to the existing observation, normalized to
``[0, 1]``, and return a ``Box`` space:

- ``SituationObservationEncoder`` for multi-price worlds (2024, and the price band of 2027, with one price
  index per price of the band);
- ``PriceFreeSituationObservationEncoder`` for single-price worlds (e.g. ``make_single_price_context()``). It
  drops every price part.

``make_situation_codec`` picks the encoder from the world rules of the year (or of ``context``) unless
``single_price`` or ``price_band`` is passed.

``SituationWrapper`` adds the features to any other observation encoder.

Training and deployment
-----------------------

.. code-block:: python

    from scml.oneshot.rl.agent import OneShotRLAgent
    from scml.oneshot.rl.common import model_wrapper
    from scml.oneshot.rl.fastsim import FastOneShotEnv
    from scml.oneshot.rl.situation import (
        make_situation_codec,
        situation_training_context,
    )
    from stable_baselines3 import PPO

    # train ONE policy on every ANAC 2027 world, using the fast simulator
    obs_encoder, action_decoder = make_situation_codec(year=2027, deployment=False)
    env = FastOneShotEnv(
        action_decoder=action_decoder,
        observation_encoder=obs_encoder,
        context=situation_training_context(year=2027),
    )
    model = PPO("MlpPolicy", env).learn(1_000_000)

    # deploy it in any OneShot world: no context matching, no fallback
    obs_encoder, action_decoder = make_situation_codec(year=2027)
    agent_params = dict(
        models=[model_wrapper(model, deterministic=True)],
        observation_encoders=[obs_encoder],
        action_decoders=[action_decoder],
    )
    # e.g. world_type.replace_agents(config, placeholder_types, (OneShotRLAgent,), (agent_params,))

With ``deployment=True`` (the default), the codec's context is an
``AnyOneShotWorldContext``. It accepts every OneShot world, whatever its
agent types, number of days and number of factories per level (beyond the
codec's slots, partners share slots and a ``GroupingWarning`` is issued). A
``OneShotRLAgent`` with this codec therefore always runs its model.

For 2024 worlds, use ``make_situation_codec(year=2024)`` and train with
``OneShotEnv``. The fast simulator supports single-price and price-band worlds only.

Combining situations and contexts
---------------------------------

Contexts are still useful for shaping the training distribution:

- ``MixtureEnv`` samples one of several environments, for example one per
  context, at every reset. One situation-aware policy then trains on the
  mixture and is deployed alone.
- ``make_situation_codec(include_context_id=True)`` adds the coarse
  context id to the features.
- For MARL, pass the same codec to ``OneShotMAEnv``. All agents share the
  same spaces, so parameter sharing (self-play) works.
- If an environment rejects the codec's context, build the codec with
  ``context=`` set to the environment's training context. The spaces stay the
  same as long as that context keeps the ANAC ranges of partners and lines.

Experiments
-----------

``benchmarks/situation_experiments.py`` compares the approaches on the same
training budget. It covers contextual models, one situation-aware policy, the
combinations above, MARL self-play, and a no-situation ablation. Evaluation
runs on held-out normal worlds of 2027 and 2024.
Run it with ``--help`` for its options; ``benchmarks/run_situation_experiments.sh`` runs all of them.
