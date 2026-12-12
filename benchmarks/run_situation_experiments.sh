#!/usr/bin/env bash
# Runs all situation-vs-context experiments (see benchmarks/SITUATION_EXPERIMENTS.md).
set -uo pipefail  # no -e: a failed training job must not stop the others or the evaluation
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
JOBS=${JOBS:-4}
N_ENVS=${N_ENVS:-8}
TIMESTEPS=${TIMESTEPS:-2000000}
TIMESTEPS2024=${TIMESTEPS2024:-500000}
SEEDS=${SEEDS:-"0 1 2"}
N_WORLDS=${N_WORLDS:-60}
EVAL_JOBS=${EVAL_JOBS:-$((JOBS * N_ENVS))}
OUT=${OUT:-situation_runs}
EVAL_N_STEPS=${EVAL_N_STEPS:-}  # empty: the ANAC range of days (use for conclusive results)
ARMS2027=${ARMS2027-"context context6 baseline situation situation_ctxid situation_mixture marl"}
ARMS2024=${ARMS2024-"context2024 baseline2024 situation2024"}
PY="uv run python benchmarks/situation_experiments.py --out $OUT"
mkdir -p "$OUT/logs"

{
  for seed in $SEEDS; do
    for arm in $ARMS2027; do echo "$arm $seed $TIMESTEPS"; done
    for arm in $ARMS2024; do echo "$arm $seed $TIMESTEPS2024"; done
  done
} | xargs -P "$JOBS" -L 1 sh -c "$PY train --arms \$0 --seeds \$1 --timesteps \$2 --n-envs $N_ENVS > $OUT/logs/\$0_seed\$1.log 2>&1 && echo done \$0 \$1 || echo FAILED \$0 \$1 | tee -a $OUT/logs/FAILED"

[ -s "$OUT/logs/FAILED" ] && echo "failed training jobs (see $OUT/logs):" && cat "$OUT/logs/FAILED"
$PY evaluate --n-worlds "$N_WORLDS" --jobs "$EVAL_JOBS" --checkpoints ${EVAL_N_STEPS:+--n-steps "$EVAL_N_STEPS"} > "$OUT/logs/evaluate.log" 2>&1
$PY report
