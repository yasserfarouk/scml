# Situation-aware observations vs contexts: running the experiments

`benchmarks/situation_experiments.py` trains, evaluates and compares:

| arm | what is trained and deployed | training env |
|---|---|---|
| `context` | one model per context (Supplier, Consumer), budget split equally; at deployment the model whose context accepts the world runs, else Greedy | FastOneShotEnv |
| `context6` | the same with six contexts (Weak/Balanced/Strong × Supplier/Consumer) | FastOneShotEnv |
| `baseline` | ONE model with the default price-free observation (no situation features), broad ANAC 2027 worlds (ablation) | FastOneShotEnv |
| `situation` | ONE model, situation-aware observation, broad ANAC 2027 worlds | FastOneShotEnv |
| `situation_ctxid` | `situation` plus the coarse context id (position × market power, computed from the world) | FastOneShotEnv |
| `situation_mixture` | `situation` trained on a mixture of the six contexts and broad worlds (`MixtureEnv`) | FastOneShotEnv |
| `marl` | ONE situation-aware model trained by parameter-sharing self-play (3 controlled factories per world) | OneShotMAEnv (real worlds) |
| `context2024`, `baseline2024`, `situation2024` | the same for 2024 (multi-price) worlds | OneShotEnv (real worlds) |

Every arm gets the same total number of environment steps per seed. The `context*` arms split this budget
over their models.

Evaluation is paired. Each held-out world (seeds from 1,000,003 on, never used in training) is a normal
ANAC world of the year. The evaluated agent controls one factory, and the built-in agents run the others.
Every trained model, Greedy, EqualDist and a uniformly random policy run in the same factory of the same
world. The report gives, per arm:

- the mean score, with its spread over training seeds;
- the paired difference from Greedy, with a 95% CI;
- scores by level (0 or 1) and by number of partners (≤4 or >4);
- the fraction of worlds in which the agent fell back to Greedy;
- learning curves from held-out evaluations of the 25/50/75% checkpoints, and training episode returns per
  quarter of training.

## Setup (any Linux/macOS machine, Python 3.11+, CPU only)

The branch `rl-market-features` (based on the unmerged `rl-speed`) is not pushed. Either push it, or
carry it as a git bundle:

```bash
# on the development machine
git bundle create situation.bundle master..rl-market-features
# copy situation.bundle to the remote machine, then there:
git clone https://github.com/yasserfarouk/scml.git && cd scml
git fetch /path/to/situation.bundle rl-market-features:rl-market-features && git checkout rl-market-features
```

If the branch has been merged, check out the merge instead. Then:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                          # if uv is missing
uv venv && uv pip install -e ".[dev]" "stable-baselines3>=2.3" joblib
export OMP_NUM_THREADS=1
uv run python benchmarks/situation_experiments.py --out smoke smoke      # ~5 min end-to-end check
```

## Full run

`benchmarks/run_situation_experiments.sh` runs every training job in parallel (`JOBS` jobs at a time, each
using `N_ENVS` processes), then evaluates and writes `situation_runs/REPORT.md`:

```bash
JOBS=6 N_ENVS=8 TIMESTEPS=2000000 TIMESTEPS2024=500000 SEEDS="0 1 2" N_WORLDS=60 \
  bash benchmarks/run_situation_experiments.sh
```

Use `JOBS × N_ENVS ≈` the number of cores. Expected runtime, measured on an Apple M-series laptop with 4
processes per run and scaled linearly:

| part | throughput | per run | all runs (3 seeds) |
|---|---|---|---|
| 2027 fast-sim arms (6 arms) | ~700 steps/s (4 envs), ~1200 (8 envs) | 2M steps ≈ 30–45 min | 18 runs ≈ 12 CPU-h of wall time per job slot |
| `marl` (real worlds) | ~300 steps/s | 2M ≈ 2 h | ≈ 6 h |
| 2024 arms (real worlds) | ~110 steps/s (4 envs), ~200 (8 envs) | 500k ≈ 45–75 min | 9 runs ≈ 9 h |
| evaluation (60 worlds × ~75 agents with checkpoints) | ~2–15 s per world (≈6 s for 90 days) | – | ≈ 10 CPU-h (≈40 min on 16 cores) |

On a 48-core machine (`JOBS=6 N_ENVS=8`) the whole run takes about 6–8 hours. To halve the time, drop the
2024 arms or `--checkpoints`.

## Running parts by hand

```bash
uv run python benchmarks/situation_experiments.py train --arms situation baseline --seeds 0 1 2 --timesteps 2000000 --n-envs 8
uv run python benchmarks/situation_experiments.py evaluate --n-worlds 60 --jobs 16 --checkpoints
uv run python benchmarks/situation_experiments.py report      # prints and writes situation_runs/REPORT.md
```

- Outputs go to `situation_runs/<arm>/seed<k>/`: the models (`*.zip`), the checkpoints, the training curves
  (`*_curve.csv`) and `meta.json`. Evaluation writes `situation_runs/evaluation.jsonl` (one row per world and
  agent).
- `--n-steps` limits the days per world, for both training and evaluation. Keep the default (the ANAC range)
  for conclusive results. Contextual models fall back to Greedy in worlds outside their contexts' ranges:
  the fallback column shows how often this happens.

## What to send back

Send `situation_runs/REPORT.md` and `situation_runs/evaluation.jsonl`, plus the `*_curve.csv` and `meta.json`
files. The models are not needed.
