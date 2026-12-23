# SCML 2027 Agent Skeleton (OneShot, multi-agent RL)

## What this template does

The MARL track is **evaluated like the normal OneShot competition**: your agent controls **one factory** of
a standard 2027 world, next to built-in agents and other teams' agents. Multi-agent RL is the **training
method**: during training one policy controls several factories of the same world at once (self-play with a
shared policy). The hope is that a policy trained against copies of itself learns an equilibrium-like
strategy that is hard to exploit and still scores well when it is the only learner in the world.

So the template:

1. **trains** a single policy by self-play: `N_AGENTS` factories of every training world are controlled by
   it (stable-baselines3 PPO with parameter sharing through PettingZoo/SuperSuit);
2. **deploys** it as `MyAgent`, an ordinary `OneShotRLAgent` controlling one factory;
3. **evaluates** it as the competition does: one factory in normal 2027 worlds, against built-in agents,
   against past winners, and by its exploitability (how much a best response trained against it gains).

In 2027 OneShot, the delivery day is always the current day and the unit
price is one of the integers `max(1, v - 1) .. v + 1` around `v`, the product's trading price rounded when the negotiation is created
(`price_band = 1` in `SCML2027_ONESHOT_WORLD_RULES`). So the policy decides a quantity and one of these prices
(the price-aware codec that `make_observation_encoder` / `make_action_decoder` of `scml.oneshot.rl.price_free`
choose for the training context, with one price index per price of the band).

To train a single-agent policy only, the 2027 OneShot RL template is simpler (one factory, one policy per role).

## Files

- `myagent/myagent.py`: the agent you submit (`MyAgent`). It loads `models/policy.zip`.
- `myagent/common.py`: settings shared by training and the agent: number of controlled factories, days per
  training world, codec, algorithm, model path. Most of your work happens here.
- `myagent/train.py`: trains and saves the policy (self-play in some factories, `--mode selfplay-all` for every
  factory, or a single-agent baseline with `--mode single`).
- `myagent/evaluate.py`: evaluates the saved policy in one factory of normal 2027 worlds (and, with `--selfplay N`,
  in the self-play evaluation where every factory runs a copy).
- `myagent/helpers/runner.py`: a small ANAC 2027 tournament (not needed for submission).
- `myagent/report/`: put your 2-4 page report here (see the earlier templates for latex/docx skeletons).

## Using the skeleton

1. Create a virtual environment and install scml with the MARL extras:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install "scml[marl]>=0.10.0"       # scml + stable-baselines3 + pettingzoo + supersuit
   ```

2. Rename `MyAgent` (class) and `myagent` (folder) to your agent's name.

3. Smoke test (about a minute):

   ```bash
   python -m myagent.train --timesteps 2048 --days 10
   python -m myagent.evaluate --worlds 2 --days 10
   ```

4. Train for real (hours on a laptop; use `--envs` / `--cpus` to run several worlds in parallel):

   ```bash
   python -m myagent.train --timesteps 2000000 --envs 4 --cpus 4
   python -m myagent.train --mode single --timesteps 2000000 --out myagent/models/single.zip  # baseline
   python -m myagent.evaluate --worlds 32 --baseline myagent/models/single.zip
   python -m myagent.evaluate --worlds 32 --winners 2025      # partners are the 2025 winners (pip install scml-agents)
   python -m myagent.evaluate --exploitability 200000
   ```

   `sh run_experiment.sh 2000000 4` runs all of the above and saves the outputs in `results/`. It trains three
   modes on the same budget and scores each one by both evaluations below:

   | mode (`--mode`) | who the policy controls in training | saved to |
   | --- | --- | --- |
   | `selfplay` (default) | `N_AGENTS` factories; built-in agents run the others | `models/policy.zip` |
   | `selfplay-all` | EVERY factory (no built-in agents; the worlds of the self-play evaluation) | `models/selfplay_all.zip` |
   | `single` | one factory; built-in agents run the others | `models/single.zip` |

   **Two evaluations.** The normal one (`evaluate`) puts each candidate in ONE factory next to built-in agents
   (or past winners), as the competition does. The self-play evaluation (`evaluate --selfplay 20`) runs a copy of
   the candidate in EVERY factory of 20 shared 2027 worlds and ranks candidates by the mean factory score (see
   `scml.selfplay`). A policy can rank well in one and badly in the other.

   **`selfplay-all` reward** (`SELFPLAY_REWARD` in `common.py` or `--reward`): `own` (each factory's own score
   change, the default), `mean` (the mean score change of all factories, which is what the self-play evaluation
   ranks) or a weight in [0, 1] mixing them. `mean` teaches the policy to cooperate with its own copies. In the
   competition, other teams' agents may exploit that cooperation, so check the normal evaluation and the
   exploitability too. `SELFPLAY_SIZE` and `SELFPLAY_PAD` choose the size of the training worlds.

   **Simulator.** All modes train with the simulator chosen by `SIMULATOR` in `myagent/common.py` (or
   `--simulator auto|fast|standard`; third argument of `run_experiment.sh`). `fast` is a plain-python
   simulator of 2027 OneShot worlds with the built-in partners: many times faster, and it asks the policy
   exactly when the deployed agent does, so use it for training. `standard` runs real scml worlds (asking the policy at the same points): use it for
   years before 2024, the Std track or other partners, or to double-check a policy trained with `fast`. `auto`
   (default) picks `fast` whenever it supports the training worlds and `standard` otherwise.

   `evaluate` places every candidate in the same factory of the same worlds, so the scores are directly
   comparable. It also reports worlds in which an RL agent used its **fallback** agent instead of the policy
   (that happens when the codec does not accept the world); such scores are not the policy's.

5. Ideas: change the observation encoder (`common.observation_encoder`, any `ObservationEncoder` works), the
   reward (`make_marl_env(reward_function=...)`), the number of self-play factories, train a population
   (per-agent policies, e.g. with RLlib: `examples/marl/rllib_selfplay.py` in the scml repository) or mix
   self-play with built-in partners.

## Submission

Zip the `myagent` folder (renamed, **including `models/policy.zip`** and the report PDF) into
`your-team-name_your-agent-name.zip` and submit it. The agent needs `stable-baselines3` at run time (it loads
the policy with it); do not depend on other training-only packages in `myagent.py`.

## Agent information

- Agent Name: my-agent-name
- Team Name: my-team-name
- Contact Email: <my-email@some-server.xyz>
- Affiliation: Institute, Department
- Country: country-name
