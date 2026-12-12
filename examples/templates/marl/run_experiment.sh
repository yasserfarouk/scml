#!/bin/sh
# Self-play MARL vs single-agent RL on the same budget, evaluated as the competition does (one factory).
# Usage: sh run_experiment.sh [TIMESTEPS] [CPUS] [SIMULATOR]   (e.g. sh run_experiment.sh 2000000 4 auto; takes hours)
# SIMULATOR: auto (default), fast or standard (see README)
# Needs: pip install "scml[marl]>=0.9.0" scml-agents
set -e
STEPS=${1:-2000000}
CPUS=${2:-4}
SIMULATOR=${3:-auto}
export OMP_NUM_THREADS=1
mkdir -p results
python -m myagent.train --mode selfplay --timesteps "$STEPS" --envs "$CPUS" --cpus "$CPUS" --simulator "$SIMULATOR" | tee results/train_selfplay.txt
python -m myagent.train --mode single --timesteps "$STEPS" --out myagent/models/single.zip --simulator "$SIMULATOR" | tee results/train_single.txt
python -m myagent.evaluate --worlds 32 --days 50 --baseline myagent/models/single.zip | tee results/eval_builtins.txt
python -m myagent.evaluate --worlds 32 --days 50 --baseline myagent/models/single.zip --winners 2025 | tee results/eval_winners2025.txt
python -m myagent.evaluate --worlds 8 --days 50 --exploitability "$((STEPS / 4))" | tee results/exploitability.txt
