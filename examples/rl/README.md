# Contextual RL training for SCML OneShot

`contextual_training.py` trains PPO policies (stable-baselines3) for SCML 2027 OneShot
worlds with the fast simulator (`FastOneShotEnv`) and evaluates them in real `SCML2027OneShotWorld`
worlds against the built-in agents. The run is self-contained.

| setting    | training worlds                                  | codec (spaces)                                    |
|------------|--------------------------------------------------|------------------------------------------------------|
| `supplier` | `SupplierContext` (agent on the first level)     | default codec of `SupplierContext`                |
| `consumer` | `ConsumerContext` (agent on the last level)      | default codec of `ConsumerContext`                |
| `mixture`  | half the environments supplier, half consumer    | default codec of `ANACOneShotContext` (both)      |

The default codec is the one `make_observation_encoder` / `make_action_decoder` choose for the context's world
rules: price-aware with one price index per price of the band in 2027 worlds (`price_band = 1`).

`--setting all` trains the three settings and then evaluates in real worlds:

- `rl-supplier` and `rl-consumer` in their own contexts;
- `rl-mixture` in supplier, consumer and ANAC worlds;
- `rl-contextual` (one `OneShotRLAgent` holding both the supplier and the consumer models; it uses the
  model whose context accepts its position in the world) in ANAC worlds.

The baselines are placed in the *same* worlds (same seeds), so the comparison is paired:
`random-policy(...)` (a random policy using the same codec, i.e. an untrained model),
`GreedyOneShotAgent`, `RandDistOneShotAgent`, `EqualDistOneShotAgent` and `SyncRandomOneShotAgent`.
The script fails if an RL agent did not call its model in any evaluation world, so a silent fallback
to `GreedyOneShotAgent` cannot pass for a trained policy.

## Environment

```bash
git clone <this repository> scml && cd scml   # the branch with the context fixes
curl -LsSf https://astral.sh/uv/install.sh | sh  # if uv is missing
uv venv && uv pip install -e . stable-baselines3
```

stable-baselines3 is not one of the package's extras: install it as above. A GPU is not needed (the
policy is a small MLP and the simulator runs on the CPU).

## Command

```bash
export OMP_NUM_THREADS=1   # one thread per process: the environments run in parallel processes
uv run python examples/rl/contextual_training.py --setting all --timesteps 3000000 --n-envs 16 \
    --eval-worlds 30 --eval-n-steps 50 --out runs/contextual
```

Options: `--setting supplier|consumer|mixture|all`, `--timesteps` (per setting), `--n-envs` (parallel
environments, one process each: use the number of physical cores), `--eval-worlds` (real worlds per
context), `--eval-n-steps` (days per evaluation world, within the contexts' range 20-200), `--seed`,
`--algo` (any stable-baselines3 algorithm supporting MultiDiscrete actions, default PPO) and
`--eval-only` (evaluate models saved in `--out`).

Run several seeds (`--seed 0`, `--seed 1`, ... with different `--out`) to get the spread over training
runs.

## Expected runtime

Measured on an Apple-silicon laptop with 4 parallel environments (`--n-envs 4`), single-price
worlds (the 2027 rules before the price band) with the fast simulator: about 2,300 training steps/s (400k steps in under 3 minutes).
Training scales roughly with the number of environment processes (one per core) until the PPO
update dominates.

| run                                                              | 4 cores    | 16 cores (estimate) |
|------------------------------------------------------------------|------------|---------------------|
| one setting, 400k steps                                          | 3 min      | 1-2 min             |
| `--setting all --timesteps 3000000` (3 settings, 9M steps)       | 70 min     | 20-30 min           |
| evaluation, `--eval-worlds 30 --eval-n-steps 50` (`--setting all`) | 30-40 min | 30-40 min (one process) |

Smoke result on the laptop (one seed, consumer setting, 400k steps, 10 paired evaluation worlds of
50 days): the trained consumer policy scored 0.987 +- 0.012 (sem). Paired differences: +0.062 +- 0.029
to the untrained policy with the same codec (better in 8/10 worlds), +0.322 +- 0.083 to Greedy
(9/10), and -0.075 +- 0.013 to the random-distribution built-ins (about 1.06; 0/10). The learning
curve (mean episode reward -0.116 -> -0.035 over 400k steps) was still improving, hence the
longer run above.

## Outputs (in `--out`)

- `<setting>/model.zip`: the trained model (`PPO.load(...)`).
- `<setting>/curve.csv`: learning curve: mean episode reward (sum of score changes, i.e. final score
  minus initial score) over the last 100 episodes after every rollout, with the elapsed time.
- `<setting>/progress.csv`: the full stable-baselines3 log; `<setting>/train.json`: steps per second.
- `eval.csv`: one row per (context, world, agent) with the agent's final score, its level, the
  number of days and the number of model calls of RL agents.
- `summary.md`: mean, standard deviation and standard error of the score of every agent in every
  context, best first.

## How to read the evaluation

The score of an agent is its final balance divided by its initial balance (1.0 means no profit).
Compare an RL agent with the other agents of the same context: all were evaluated in the same worlds
(only the evaluated agent changes), so the paired differences are what matter. A trained policy
should beat `random-policy(...)` (an untrained policy with the same codec) and
`GreedyOneShotAgent`; whether it reaches the random-distribution built-ins is what the long run tests. The random-distribution built-ins
(`RandDistOneShotAgent`, `EqualDistOneShotAgent`, `SyncRandomOneShotAgent`) are strong in these worlds.

To deploy a trained model (e.g. in a tournament):

```python
from stable_baselines3 import PPO
from scml.oneshot.rl import OneShotRLAgent
from scml.oneshot.rl.common import model_wrapper
from examples.rl.contextual_training import codec_for  # or rebuild the same codec


class MyAgent(OneShotRLAgent):
    def __init__(self, *args, **kwargs):
        settings = ("supplier", "consumer")
        obs, act = zip(*(codec_for(s) for s in settings))
        models = [
            model_wrapper(
                PPO.load(f"runs/contextual/{s}/model.zip"), deterministic=True
            )
            for s in settings
        ]
        super().__init__(
            *args,
            models=models,
            observation_encoders=obs,
            action_decoders=act,
            **kwargs,
        )
```
