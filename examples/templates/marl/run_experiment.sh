#!/bin/sh
# Three training modes on the same budget, each scored by the normal evaluation (one factory among built-in agents,
# as the competition does) and by the self-play evaluation (every factory runs a copy of the candidate):
#   selfplay      one policy controls N_AGENTS factories per world, built-in agents the others  -> models/policy.zip
#   selfplay-all  one policy controls EVERY factory (worlds as in the self-play evaluation)    -> models/selfplay_all.zip
#   single        single-agent RL, one factory per world, built-in agents the others           -> models/single.zip
# Usage: sh run_experiment.sh [TIMESTEPS] [CPUS] [SIMULATOR] [SELFPLAY_WORLDS]
#        (e.g. sh run_experiment.sh 2000000 4 auto 20; takes hours)
# SIMULATOR: auto (default), fast or standard (see README)
# Needs: pip install "scml[marl]>=0.10.0" scml-agents
set -e
STEPS=${1:-2000000}
CPUS=${2:-4}
SIMULATOR=${3:-auto}
SELFPLAY_WORLDS=${4:-20}
export OMP_NUM_THREADS=1
mkdir -p results
python -m myagent.train --mode selfplay --timesteps "$STEPS" --envs "$CPUS" --cpus "$CPUS" --simulator "$SIMULATOR" | tee results/train_selfplay.txt
python -m myagent.train --mode selfplay-all --timesteps "$STEPS" --envs "$CPUS" --cpus "$CPUS" --out myagent/models/selfplay_all.zip --simulator "$SIMULATOR" | tee results/train_selfplay_all.txt
python -m myagent.train --mode single --timesteps "$STEPS" --out myagent/models/single.zip --simulator "$SIMULATOR" | tee results/train_single.txt
BASELINES="--baseline myagent/models/single.zip --baseline myagent/models/selfplay_all.zip"
python -m myagent.evaluate --worlds 32 --days 50 $BASELINES --selfplay "$SELFPLAY_WORLDS" | tee results/eval_builtins_and_selfplay.txt
python -m myagent.evaluate --worlds 32 --days 50 $BASELINES --winners 2025 | tee results/eval_winners2025.txt
python -m myagent.evaluate --worlds 8 --days 50 --exploitability "$((STEPS / 4))" | tee results/exploitability.txt
