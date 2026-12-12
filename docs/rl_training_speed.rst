Training RL agents faster
=========================

Each step of an RL environment (``OneShotEnv`` / ``StdEnv``) advances a full
SCML world by one negotiation round, so almost all the cost of training is
the simulation itself. This page explains how to get the most out of it.

What the environments already do
--------------------------------

- When the world is created without logs (the default), the environment stops
  negmas from rewriting its simulation, negotiation and offer tables to disk
  after every step. This is done in ``reset()`` and does not change contracts,
  scores, observations or rewards; it made a step about five times cheaper.
  Pass ``saved_details_level`` in the context's ``world_params`` if you do want
  these tables.

Run several environments in parallel
------------------------------------

A single environment runs on one core. Use a vector environment to run one
environment per core. ``make_vector_env`` wraps gymnasium's
``AsyncVectorEnv`` (one process per environment) and ``SyncVectorEnv``:

.. code:: python

    from functools import partial

    from scml.oneshot.context import FixedPartnerNumbersOneShotContext
    from scml.oneshot.rl import (
        FlexibleActionManager,
        FlexibleObservationManager,
        OneShotEnv,
    )
    from scml.oneshot.rl.env import make_vector_env


    def make_env(context_type=FixedPartnerNumbersOneShotContext):
        # create everything inside the factory: every environment needs its own
        # observation manager (it remembers previously received offers)
        context = context_type()
        return OneShotEnv(
            action_manager=FlexibleActionManager(context=context),
            observation_manager=FlexibleObservationManager(context=context),
            context=context,
        )


    if __name__ == "__main__":  # required for multiprocessing on macOS and Windows
        venv = make_vector_env(partial(make_env), n_envs=8)
        obs, info = venv.reset(seed=42)  # environment i is seeded with 42 + i
        obs, rewards, terminated, truncated, info = venv.step(venv.action_space.sample())
        venv.close()

The factory is pickled and sent to each worker process, so it must be a
module-level function (or a ``functools.partial`` of one), not a lambda or a
local function.

Seeded episodes are reproducible across processes (including the worker
processes of ``AsyncVectorEnv``) only if Python's hash seed is fixed: start
training with the environment variable ``PYTHONHASHSEED=0`` (or any fixed
value) if you need reproducible runs.

With stable-baselines3 use its own vector environments, which take the same
kind of factory:

.. code:: python

    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    if __name__ == "__main__":
        venv = make_vec_env(make_env, n_envs=8, vec_env_cls=SubprocVecEnv)
        model = PPO("MlpPolicy", venv)
        model.learn(total_timesteps=100_000)

The trained model is used exactly as when training with a single environment
(e.g. with ``OneShotRLAgent`` and the same observation and action managers).

Tips
----

- Keep ``extra_checks=False`` (in the environment and the managers) for long
  training runs; the checks are meant for debugging.
- ``benchmarks/bench_rl.py`` measures steps/second, reset and episode times
  for the built-in environments and can profile one of them
  (``--profile oneshot``).
