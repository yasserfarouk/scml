"""RL in the simplest SCML setting: one supplier and one consumer (bilateral worlds).

Trains PPO (and SAC, with the continuous codec) in a `BilateralContext` against a fixed partner and against a
partner drawn from the year's background agents, for the supplier side and the consumer side. Every learned policy is
then evaluated in real worlds (standard simulator) and compared on the SAME seeded worlds with:

- the built-in agents of the year's background set in the learner's seat,
- a random policy (the default codec),
- a reference: an agent that always offers exactly its remaining exogenous need at one fixed price of the band and
  accepts offers not above that need (at that price or better, or at any price). The best of these fixed strategies
  (brute force over every price of the band and both acceptance rules, chosen on the evaluation worlds themselves)
  is reported.

Usage:
    python benchmarks/bilateral_rl.py                               # defaults (PPO and SAC, both sides, both partners)
    python benchmarks/bilateral_rl.py --algorithms ppo --timesteps 50000 --eval-worlds 20
    python benchmarks/bilateral_rl.py --out results.json            # also save the numbers
    python benchmarks/bilateral_rl.py --partners repeat --codecs default,onesided --plot curves.png

Remarks:
    - Scores are those of `world.scores()` (1.0 = no profit), as mean +- standard error over the evaluation worlds.
    - The invalid offers (`world.invalid_offers`) of every evaluated agent are counted; RL agents must make none.
    - Training uses the fast simulator whenever it supports the context (``fast="auto"``).
    - PPO does not discount (`PPO_GAMMA`): with 0.99 per negotiation round it learns to close every day at once at the
      worst price, however long it trains.
    - Runs the configurations in parallel processes (``--jobs``), one torch thread each.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from negmas import ResponseType

from scml.oneshot.agent import OneShotAgent
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE
from scml.oneshot.context import BilateralContext
from scml.oneshot.rl import OpenNegotiationReward, make_rl_env
from scml.oneshot.rl.agent import OneShotRLAgent
from scml.oneshot.rl.common import model_wrapper
from scml.oneshot.rl.marl import _default_codec, _evaluated_type, _seed_all, deployment_context
from scml.oneshot.rl.onesided import make_onesided_codec
from scml.oneshot.rl.single_price import context_price_band
from scml.utils import default_non_competitors


class MatchedOfferAgent(OneShotAgent):
    """Offers its remaining exogenous need at a fixed price of the band and accepts offers not above that need.

    Args:
        price_index: The price offered, from 0 (the worst price of the negotiation for this agent) to the number of
                     prices minus one (the best one), clipped to the negotiation's prices.
        any_price: Accept offers at any price (otherwise only at `price_index` or better).
    """

    def __init__(self, *args, price_index: int = 0, any_price: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.price_index, self.any_price = price_index, any_price

    def _selling(self, nid: str) -> bool:
        return nid in self.awi.my_consumers

    def _need(self, nid: str) -> int:
        return int(self.awi.needed_sales if self._selling(nid) else self.awi.needed_supplies)

    def _price(self, nid: str) -> int:
        issue = self.get_nmi(nid).issues[UNIT_PRICE]
        lo, hi = int(issue.min_value), int(issue.max_value)
        i = min(self.price_index, hi - lo)
        # index 0 is the worst price for this agent: the lowest for a seller, the highest for a buyer
        return lo + i if self._selling(nid) else hi - i

    def propose(self, negotiator_id: str, state):
        need = self._need(negotiator_id)
        if need <= 0:
            return None
        issue = self.get_nmi(negotiator_id).issues[QUANTITY]
        q = max(int(issue.min_value), min(need, int(issue.max_value)))
        offer = [0, 0, 0]
        offer[QUANTITY], offer[TIME], offer[UNIT_PRICE] = q, self.awi.current_step, self._price(negotiator_id)
        return tuple(offer)

    def respond(self, negotiator_id: str, state, source=None):
        offer = state.current_offer
        need = self._need(negotiator_id)
        if need <= 0:
            return ResponseType.END_NEGOTIATION
        if offer is None or offer[QUANTITY] > need:
            return ResponseType.REJECT_OFFER
        if self.any_price:
            return ResponseType.ACCEPT_OFFER
        p = self._price(negotiator_id)
        good = offer[UNIT_PRICE] >= p if self._selling(negotiator_id) else offer[UNIT_PRICE] <= p
        return ResponseType.ACCEPT_OFFER if good else ResponseType.REJECT_OFFER


PARTNERS = ("fixed", "random", "repeat")
"""``fixed``: the first background agent of the year, a new world every episode; ``random``: a partner drawn from the
year's background agents every episode; ``repeat``: the fixed partner in ONE world repeated exactly in every episode
(training and evaluation; `BilateralContext(repeat_world=True)`)."""


def _context(side: str, partner: str, year: int, n_steps: int, seed: int = 0) -> BilateralContext:
    if partner not in PARTNERS:
        raise ValueError(f"Unknown partner setting {partner!r}: use one of {PARTNERS}")
    pool = default_non_competitors(year, True)
    partners = tuple(pool) if partner == "random" else (pool[0],)
    if partner == "repeat":
        return BilateralContext(side=side, year=year, non_competitors=partners, n_steps=n_steps, repeat_world=True, world_seed=seed)
    return BilateralContext(side=side, year=year, non_competitors=partners, n_steps=n_steps)


CODECS = ("default", "onesided")
"""``default``: the default codec of the context (`make_observation_encoder` / `make_action_decoder`); ``onesided``: the
one-sided codec (`scml.oneshot.rl.onesided.make_onesided_codec`, supplier and consumer sides only)."""


def _codec(context: Any, codec: str, continuous: bool) -> tuple[Any, Any]:
    """A fresh (observation encoder, action decoder) pair of the named codec on `context`."""
    if codec == "onesided":
        return make_onesided_codec(context, continuous_actions=continuous)
    if codec != "default":
        raise ValueError(f"Unknown codec {codec!r}: use one of {CODECS}")
    params = {"continuous": True} if continuous else {}
    return _default_codec(context, params, dict(params))


def _rl_params(model: Any, context: BilateralContext, codec: str, continuous: bool) -> dict[str, Any]:
    """`OneShotRLAgent` parameters with the training codec, on the deployment copy of the context."""
    obs, act = _codec(deployment_context(context), codec, continuous)
    policy = model_wrapper(model, deterministic=True) if hasattr(model, "predict") else model
    return {"models": [policy], "observation_encoders": [obs], "action_decoders": [act]}


class _RandomPolicy:
    def __init__(self, space):
        self.space = space

    def predict(self, obs, deterministic=True):
        return self.space.sample(), None


def _curve_callback(curve: list[tuple[int, float]], every: int):
    """Records (timesteps, mean return of the last 100 episodes) about every `every` steps."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _Curve(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % every == 0 and self.model.ep_info_buffer:
                curve.append((int(self.num_timesteps), float(np.mean([e["r"] for e in self.model.ep_info_buffer]))))
            return True

    return _Curve()


PPO_GAMMA = 1.0
"""PPO's discount factor. One environment step is one negotiation ROUND and a day's profit is paid when the day ends, so
with stable-baselines3's default (0.99) the 20 rounds it takes to get a good price cost more than the price is worth:
closing every day in its first round at the worst price has the highest discounted return, and PPO converges to it. The
score is the undiscounted sum of the rewards and an episode has at most days x rounds steps."""


OPEN_BONUS = 0.0005
"""PPO's bonus per round that the negotiation stays open, decaying to 0 over the first half of training (see
`OpenNegotiationReward`). Without it some seeds settle for the middle price of the band."""


def _train(
    algorithm: str,
    codec: str,
    context: BilateralContext,
    timesteps: int,
    seed: int,
    gamma: float = PPO_GAMMA,
    open_bonus: float = OPEN_BONUS,
) -> tuple[Any, float, list[tuple[int, float]]]:
    from stable_baselines3 import PPO, SAC

    continuous = algorithm == "sac"
    obs, act = _codec(context, codec, continuous)
    reward = OpenNegotiationReward(open_bonus, max(1, timesteps // 2)) if open_bonus and not continuous else None
    env = make_rl_env(context, fast="auto", observation_encoder=obs, action_decoder=act, reward_function=reward)
    start = time.perf_counter()
    model = SAC("MlpPolicy", env, seed=seed, verbose=0) if continuous else PPO("MlpPolicy", env, seed=seed, verbose=0, gamma=gamma)
    curve: list[tuple[int, float]] = []
    model.learn(total_timesteps=timesteps, callback=_curve_callback(curve, max(1, timesteps // 100)))
    return model, time.perf_counter() - start, curve


def evaluate(candidates: dict[str, Any], context: BilateralContext, n_worlds: int, seed: int) -> dict[str, dict[str, Any]]:
    """Each candidate in the controlled factory of the same seeded real worlds (as
    `scml.oneshot.rl.marl.evaluate_single_factory`), also counting fallbacks and the invalid offers of the candidate."""
    results: dict[str, dict[str, Any]] = {}
    for name, candidate in candidates.items():
        if isinstance(candidate, dict):
            atype, params = OneShotRLAgent, candidate
        elif isinstance(candidate, tuple):
            atype, params = candidate
        else:
            atype, params = candidate, {}
        if not issubclass(atype, OneShotRLAgent):
            atype = _evaluated_type(atype)  # marks the evaluated factory when the partner has the same type
        scores, fallbacks, invalid = [], 0, 0
        for i in range(n_worlds):
            _seed_all(seed + i)
            world, (agent,) = context.generate(types=(atype,), params=(params,))
            world.run()
            if isinstance(agent, OneShotRLAgent) and agent.has_no_valid_model():
                fallbacks += 1
            invalid += len(world.invalid_offers.get(agent.id, []))
            scores.append(float(world.scores()[agent.id]))
        results[name] = {"scores": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores)), "fallbacks": fallbacks,
                         "invalid_offers": invalid}  # fmt: skip
    return results


def _name(algorithm: str, codec: str) -> str:
    return algorithm.upper() if codec == "default" else f"{algorithm.upper()}-{codec}"


def run_configuration(side: str, partner: str, algorithms: list[str], timesteps: int, sac_timesteps: int, n_steps: int,
                      eval_worlds: int, year: int, seed: int, codecs: tuple[str, ...] = ("default",), gamma: float = PPO_GAMMA,
                      open_bonus: float = OPEN_BONUS) -> dict[str, Any]:  # fmt: skip
    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    context = _context(side, partner, year, n_steps, seed)
    candidates: dict[str, Any] = {t.__name__: t for t in default_non_competitors(year, True)}
    candidates["random-policy"] = _rl_params(_RandomPolicy(make_rl_env(context).action_space), context, "default", False)
    n_prices = 2 * context_price_band(context) + 1
    references = {
        f"matched(price={i},any={a})": (MatchedOfferAgent, {"price_index": i, "any_price": a})
        for i, a in itertools.product(range(n_prices), (False, True))
    }
    train_seconds: dict[str, float] = {}
    curves: dict[str, list[tuple[int, float]]] = {}
    for algorithm, codec in itertools.product(algorithms, codecs):
        name = _name(algorithm, codec)
        model, seconds, curve = _train(
            algorithm, codec, context, sac_timesteps if algorithm == "sac" else timesteps, seed, gamma, open_bonus
        )
        candidates[name] = _rl_params(model, context, codec, algorithm == "sac")
        train_seconds[name] = seconds
        curves[name] = curve
    results = evaluate(candidates | references, context, eval_worlds, seed + 1000)
    best = max(references, key=lambda k: results[k]["mean"])
    summary = {
        name: {
            "mean": r["mean"],
            "se": r["std"] / np.sqrt(max(1, len(r["scores"]) - 1)),
            "fallbacks": r["fallbacks"],
            "invalid_offers": r["invalid_offers"],
            "scores": r["scores"],
        }
        for name, r in results.items()
    }
    return {"side": side, "partner": partner, "results": summary, "best_reference": best, "train_seconds": train_seconds,
            "curves": curves, "rl": list(curves)}  # fmt: skip


def _print(report: dict[str, Any], year: int) -> None:
    builtins = [t.__name__ for t in default_non_competitors(year, True)]
    print(f"\n=== {report['side']} vs {report['partner']} partner ===")
    rows = [(n, n) for n in report["rl"]] + [("random-policy", "random-policy")]
    rows += [(b, b) for b in builtins] + [(f"reference: {report['best_reference']}", report["best_reference"])]
    for label, key in rows:
        r = report["results"][key]
        extra = f"  (fallbacks: {r['fallbacks']})" if r["fallbacks"] else ""
        extra += f"  (INVALID OFFERS: {r['invalid_offers']})" if r["invalid_offers"] else ""
        t = report["train_seconds"].get(key)
        extra += f"  [trained {t:.0f}s]" if t else ""
        print(f"  {label:42s} {r['mean']:.4f} +- {r['se']:.4f}{extra}")
    for name, curve in report.get("curves", {}).items():
        if curve:
            k = max(1, len(curve) // 5)
            points = ", ".join(f"{t // 1000}k:{v:+.3f}" for t, v in curve[::k] + [curve[-1]])
            print(f"  learning curve {name} (mean episode return): {points}")
    invalid = sum(report["results"][n]["invalid_offers"] for n in report["rl"])
    print(f"  invalid offers of the RL agents: {invalid}")


def plot_curves(reports: list[dict[str, Any]], path: str) -> None:
    """Saves the learning curves of all configurations (one panel each) as an image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(reports)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)
    for ax, report in zip(axes.flat, reports, strict=False):
        for name, curve in report.get("curves", {}).items():
            if curve:
                t, v = zip(*curve, strict=True)
                ax.plot(t, v, label=name)
        ax.set_title(f"{report['side']} vs {report['partner']} partner")
        ax.set_xlabel("training steps")
        ax.set_ylabel("mean episode return")
        ax.legend()
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithms", default="ppo,sac", help="comma-separated: ppo, sac")
    parser.add_argument("--sides", default="supplier,consumer")
    parser.add_argument("--partners", default="fixed,random", help=f"comma-separated, of {PARTNERS} (see PARTNERS)")
    parser.add_argument(
        "--timesteps", type=int, default=1_000_000, help="PPO training steps (learning to hold out for a price takes about 1M)"
    )
    parser.add_argument("--gamma", type=float, default=PPO_GAMMA, help="PPO discount factor (per negotiation round; see PPO_GAMMA)")
    parser.add_argument(
        "--open-bonus",
        type=float,
        default=OPEN_BONUS,
        help="PPO's bonus per round that the negotiation stays open, decaying to 0 over the first half of training (0: none; "
        "see OPEN_BONUS; the learning curves include it)",
    )
    parser.add_argument("--sac-timesteps", type=int, default=50_000, help="SAC training steps")
    parser.add_argument("--n-steps", type=int, default=20, help="days per world (training and evaluation)")
    parser.add_argument("--eval-worlds", type=int, default=40)
    parser.add_argument("--year", type=int, default=2027)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default=None, help="save the results as JSON")
    parser.add_argument("--codecs", default="default", help=f"comma-separated, of {CODECS} (see CODECS)")
    parser.add_argument("--plot", default=None, help="save the learning curves as an image (e.g. curves.png)")
    args = parser.parse_args()
    algorithms = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
    configurations = list(itertools.product(args.sides.split(","), args.partners.split(",")))
    codecs = tuple(c.strip() for c in args.codecs.split(",") if c.strip())
    common = (
        algorithms,
        args.timesteps,
        args.sac_timesteps,
        args.n_steps,
        args.eval_worlds,
        args.year,
        args.seed,
        codecs,
        args.gamma,
        args.open_bonus,
    )
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(configurations))) as pool:
        reports = list(pool.map(run_configuration, *zip(*[(s, p, *common) for s, p in configurations], strict=True)))
    for report in reports:
        _print(report, args.year)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "reports": reports}, f, indent=2)
    if args.plot:
        plot_curves(reports, args.plot)


if __name__ == "__main__":
    main()
