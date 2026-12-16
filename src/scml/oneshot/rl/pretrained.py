"""
Small trained policies stored as plain arrays, and the recipe that trains them.

A `MLPPolicy` runs the actor network of a trained stable-baselines3 model with numpy only, so a trained policy can be
shipped with scml and used without the ``rl`` extra (stable-baselines3 and torch are needed only to train and export).

Example:

    Train a policy with the default codec (needs ``pip install scml[rl]``), then deploy it::

        from scml.oneshot.agents import GreedyOneShotAgent, PretrainedRLOneShotAgent
        from scml.oneshot.rl.pretrained import train_default_policy
        from scml.oneshot.world import SCML2027OneShotWorld

        train_default_policy("my_policy.npz", timesteps=100_000)
        world = SCML2027OneShotWorld(
            **SCML2027OneShotWorld.generate(
                [PretrainedRLOneShotAgent, GreedyOneShotAgent],
                agent_params=[{"controller_params": {"policy": "my_policy.npz"}}, {}],
                n_steps=10,
            )
        )

    A policy file records the codec it was trained with, so `PretrainedRLOneShotAgent` rebuilds the same codec.
    `scml.oneshot.rl.networks.SetPolicy` files (a partner-set network) load the same way.

Remarks:
    - The file is a compressed ``.npz`` holding the weights of every layer and a JSON ``meta`` entry: the observation
      and action spaces, the activation and the codec parameters the policy was trained with. `MLPPolicy.load`
      needs nothing else.
    - `export_policy` supports feed-forward actors of PPO/A2C and SAC (``MlpPolicy``), with ``Box`` or ``MultiDiscrete``
      observation spaces and ``Box``, ``Discrete`` or ``MultiDiscrete`` action spaces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces

__all__ = [
    "MLPPolicy",
    "export_policy",
    "train_default_policy",
    "codec_parameters",
    "load_policy",
    "policy_codec",
    "onesided_policy_meta",
    "bilateral_policy_meta",
    "PRETRAINED_DIR",
    "ONESIDED_ROLES",
]

PRETRAINED_DIR = Path(__file__).parent / "models"
"""The folder of the policies shipped with scml."""

_ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "identity": lambda x: x,
    "elu": lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))),
    "leakyrelu": lambda x: np.where(x > 0, x, 0.01 * x),
}


def _space_to_dict(space: spaces.Space) -> dict[str, Any]:
    if isinstance(space, spaces.MultiDiscrete):
        return {"type": "MultiDiscrete", "nvec": np.asarray(space.nvec).tolist()}
    if isinstance(space, spaces.Discrete):
        return {"type": "Discrete", "n": int(space.n)}
    if isinstance(space, spaces.Box):
        return {"type": "Box", "low": np.asarray(space.low).tolist(), "high": np.asarray(space.high).tolist()}
    raise ValueError(f"Unsupported space {space}")


def _space_from_dict(d: dict[str, Any]) -> spaces.Space:
    if d["type"] == "MultiDiscrete":
        return spaces.MultiDiscrete(np.asarray(d["nvec"]))
    if d["type"] == "Discrete":
        return spaces.Discrete(int(d["n"]))
    return spaces.Box(np.asarray(d["low"], dtype=np.float32), np.asarray(d["high"], dtype=np.float32), dtype=np.float32)


class MLPPolicy:
    """
    A deterministic feed-forward policy evaluated with numpy (the actor of a trained stable-baselines3 model).

    Args:
        weights: ``(W, b)`` per layer (``W`` of shape ``(n_out, n_in)``, as in torch).
        activation: The activation after every layer but the last (a key of ``_ACTIVATIONS``).
        observation_space: The observation space it was trained on (``MultiDiscrete`` observations are one-hot
                           encoded as stable-baselines3 does).
        action_space: The action space it was trained on.
        squash: The last layer's output goes through ``tanh`` and is rescaled to the ``Box`` bounds (SAC/TD3).
                Otherwise a ``Box`` action is the output clipped to the bounds (PPO), and discrete actions are
                the argmax of each dimension's logits.
        meta: Free information kept with the policy (e.g. the codec parameters, the training recipe).

    Remarks:
        - Calling the policy with one observation returns one action, as `scml.oneshot.rl.common.RLModel`.
    """

    def __init__(
        self,
        weights: list[tuple[np.ndarray, np.ndarray]],
        activation: str,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        squash: bool = False,
        meta: dict[str, Any] | None = None,
    ):
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation} (supported: {sorted(_ACTIVATIONS)})")
        self.weights = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in weights]
        self.activation = activation
        self.observation_space = observation_space
        self.action_space = action_space
        self.squash = squash
        self.meta = dict(meta or {})
        self._act = _ACTIVATIONS[activation]

    def preprocess(self, obs: np.ndarray) -> np.ndarray:
        """The network input of one observation (stable-baselines3's preprocessing)."""
        space = self.observation_space
        if isinstance(space, spaces.MultiDiscrete):
            nvec = np.asarray(space.nvec).ravel()
            x = np.zeros(int(nvec.sum()), dtype=np.float32)
            offsets = np.concatenate(([0], np.cumsum(nvec)[:-1]))
            x[offsets + np.clip(np.asarray(obs, dtype=np.int64).ravel(), 0, nvec - 1)] = 1.0
            return x
        if isinstance(space, spaces.Discrete):
            x = np.zeros(int(space.n), dtype=np.float32)
            x[int(obs)] = 1.0
            return x
        return np.asarray(obs, dtype=np.float32).ravel()

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """The raw output of the network (logits or the unsquashed action)."""
        x = self.preprocess(obs)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(self.weights):
            x = w @ x + b
            if i < last:
                x = self._act(x)
        return x

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        y = self.forward(obs)
        space = self.action_space
        if isinstance(space, spaces.MultiDiscrete):
            nvec = np.asarray(space.nvec).ravel()
            return np.asarray([int(np.argmax(part)) for part in np.split(y, np.cumsum(nvec)[:-1])], dtype=np.int64)
        if isinstance(space, spaces.Discrete):
            return np.asarray(int(np.argmax(y)))
        assert isinstance(space, spaces.Box)
        if self.squash:
            y = space.low + 0.5 * (np.tanh(y) + 1.0) * (space.high - space.low)
        return np.clip(y, space.low, space.high).astype(np.float32).reshape(space.shape)

    @property
    def n_parameters(self) -> int:
        return int(sum(w.size + b.size for w, b in self.weights))

    def save(self, path: str | Path) -> Path:
        """Saves the policy as a compressed ``.npz`` file (returns its path)."""
        arrays = {}
        for i, (w, b) in enumerate(self.weights):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        info = {"kind": "mlp", "activation": self.activation, "squash": self.squash}
        return _save_npz(path, arrays, info, self.observation_space, self.action_space, self.meta)

    @classmethod
    def load(cls, path: str | Path) -> Any:
        """Loads a policy saved by `save` or `export_policy` (or a `scml.oneshot.rl.networks.SetPolicy`: the file says
        which)."""
        with np.load(Path(path), allow_pickle=False) as data:
            info = json.loads(str(data["meta"]))
            if info.get("format") != 1:
                raise ValueError(f"Unsupported policy file format {info.get('format')} in {path}")
            arrays = {k: data[k] for k in data.files if k != "meta"}
        encoder_params = info["meta"].get("observation_encoder")
        if encoder_params is not None and info["meta"].get("codec", "default") in _CODECS:
            # a file that does not record it was saved before 0.10.0: its policy never saw the needs and the time
            encoder_params.setdefault("zero_needs_and_time", True)
        obs_space, act_space = _space_from_dict(info["observation_space"]), _space_from_dict(info["action_space"])
        if info.get("kind", "mlp") == "partner_set":
            from scml.oneshot.rl.networks import SetPolicy

            return SetPolicy(arrays, info["n_general"], info["n_slots"], info["nvec"], obs_space, act_space, info["meta"])
        n = sum(1 for k in arrays if k.startswith("w"))
        weights = [(arrays[f"w{i}"], arrays[f"b{i}"]) for i in range(n)]
        return cls(weights, info["activation"], obs_space, act_space, squash=info["squash"], meta=info["meta"])


def _save_npz(
    path: str | Path,
    arrays: dict[str, np.ndarray],
    info: dict[str, Any],
    observation_space: spaces.Space,
    action_space: spaces.Space,
    meta: dict[str, Any],
) -> Path:
    """Saves a policy's arrays and a JSON ``meta`` entry (format, kind, spaces, ``meta``) as a compressed ``.npz``."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        {"format": 1}
        | info
        | {
            "observation_space": _space_to_dict(observation_space),
            "action_space": _space_to_dict(action_space),
            "meta": meta,
        }
    )
    np.savez_compressed(path, meta=np.asarray(json.dumps(header)), **arrays)
    return path


def _linear_layers(modules: list[Any]) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    import torch.nn as nn

    weights, activations = [], set()
    for m in modules:
        if isinstance(m, nn.Linear):
            weights.append((m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()))
        elif isinstance(m, nn.Sequential):
            w, a = _linear_layers(list(m))
            weights += w
            if a != "identity":
                activations.add(a)
        elif isinstance(m, nn.Identity | nn.Flatten):
            continue
        else:
            name = type(m).__name__.lower()
            if name not in _ACTIVATIONS:
                raise ValueError(f"Cannot export the layer {m}")
            activations.add(name)
    if len(activations) > 1:
        raise ValueError(f"Cannot export a network with several activations {activations}")
    return weights, activations.pop() if activations else "identity"


def export_policy(model: Any, path: str | Path | None = None, meta: dict[str, Any] | None = None) -> MLPPolicy:
    """
    Converts the actor of a trained stable-baselines3 model to a `MLPPolicy` (and saves it if `path` is given).

    Args:
        model: A PPO/A2C model with an ``MlpPolicy`` (not sharing layers between actor and critic), or a SAC model.
        path: Where to save the policy (``.npz``). Not saved if `None`.
        meta: Stored with the policy (e.g. the codec parameters it was trained with).

    Remarks:
        - The policy is deterministic: it gives the same actions as ``model.predict(obs, deterministic=True)``.
        - Models trained on a ``VecNormalize`` with normalized observations are not supported (normalize rewards
          only).
    """
    policy = model.policy
    actor = getattr(policy, "actor", None)
    if actor is not None and hasattr(actor, "latent_pi"):  # SAC
        weights, act = _linear_layers([actor.latent_pi, actor.mu])
        squash = True
    elif actor is not None:
        raise ValueError(f"Cannot export the actor of {type(model).__name__} (PPO, A2C and SAC are supported)")
    else:
        weights, act = _linear_layers([policy.mlp_extractor.policy_net, policy.action_net])
        squash = False
    result = MLPPolicy(weights, act, model.observation_space, model.action_space, squash=squash, meta=meta)
    if path is not None:
        result.save(path)
    return result


def train_default_policy(
    path: str | Path | None = None,
    timesteps: int = 2_000_000,
    algo: str = "PPO",
    n_envs: int = 4,
    seed: int = 0,
    net_arch: tuple[int, ...] = (64, 64),
    year: int = 2027,
    n_days: tuple[int, int] = (50, 200),
    codec: str = "default",
    codec_params: dict[str, Any] | None = None,
    subprocess: bool = True,
    log_dir: str | Path | None = None,
    verbose: int = 0,
    **algo_params: Any,
) -> MLPPolicy:
    """
    Trains a policy with the default codec of `scml.oneshot.rl.env.make_rl_env` in the fast simulator, against
    built-in partners, and exports it as a `MLPPolicy` (the recipe of the policies shipped with scml).

    Args:
        path: Where to save the policy (``.npz``). Not saved if `None`.
        timesteps: Training steps (policy calls).
        algo: ``"PPO"`` (discrete actions) or ``"SAC"`` (continuous actions, rewards normalized).
        n_envs: Parallel environments.
        seed: The random seed.
        net_arch: The hidden layers of the actor (and critic).
        year: The competition year of the training worlds (single-price years only: the fast simulator).
        n_days: The range of the number of days of training worlds.
        codec: ``"default"``: the default codec of `scml.oneshot.rl.env.make_rl_env` (offered quantities and a few
               scalars). ``"situation"``: the codec of `scml.oneshot.rl.situation.make_situation_codec` (adds the
               agent's situation and per-partner summaries). See `policy_codec`.
        codec_params: Space parameters given to both the observation encoder and the action decoder (e.g.
                      ``{"reduce_space_size": True, "max_group_size": 2}``).
        log_dir: If given, the episode returns (``monitor.csv``) and the stable-baselines3 model (``model.zip``)
                 are saved there.
        subprocess: Run the environments in subprocesses.
        verbose: Passed to stable-baselines3.
        **algo_params: Passed to the stable-baselines3 algorithm (override the recipe).

    Returns:
        The trained policy. Its ``meta`` records the recipe and the codec parameters (``observation_encoder`` and
        ``action_decoder``): pass them as ``rl_agent_params(policy, observation_encoder_params=...,
        action_decoder_params=...)`` to deploy it with the same codec (`PretrainedRLOneShotAgent` does).

    Remarks:
        - Needs the ``rl`` extra (stable-baselines3).
    """
    try:
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
    except ImportError as e:  # pragma: no cover
        raise ImportError("Training needs stable-baselines3: pip install 'scml[rl]'") from e
    from functools import partial

    from scml.oneshot.rl.env import make_rl_env

    algo = algo.upper()
    if algo not in ("PPO", "SAC"):
        raise ValueError(f"Unknown algorithm {algo} (PPO or SAC)")
    if codec not in _CODECS:
        raise ValueError(f"Unknown codec {codec} ({_CODECS})")
    continuous = algo == "SAC"
    shared = dict(codec_params or {}) | {"continuous": continuous}
    spec = {"codec": codec, "year": year, "observation_encoder": dict(shared), "action_decoder": dict(shared)}
    make = partial(_make_training_env, year=year, n_days=n_days, spec=spec, make_rl_env=make_rl_env)
    fns = [partial(make, seed=seed + i) for i in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if subprocess and n_envs > 1 else DummyVecEnv(fns)
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(venv, filename=str(Path(log_dir) / "monitor.csv") if log_dir is not None else None)
    if algo == "PPO":
        params = {"n_steps": 1024, "batch_size": 256, "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "ent_coef": 0.01}
        params |= algo_params
        model = PPO("MlpPolicy", venv, seed=seed, verbose=verbose, policy_kwargs={"net_arch": list(net_arch)}, **params)
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
        params = {"learning_rate": 3e-4, "batch_size": 256, "gamma": 0.99, "ent_coef": "auto", "buffer_size": 300_000}
        params |= algo_params
        model = SAC("MlpPolicy", venv, seed=seed, verbose=verbose, policy_kwargs={"net_arch": list(net_arch)}, **params)
    model.learn(total_timesteps=timesteps)
    if log_dir is not None:
        model.save(Path(log_dir) / "model.zip")
    venv.close()
    encoder, decoder = policy_codec(spec)
    meta = {
        "year": year,
        "codec": codec,
        "context": _context_size(encoder.context),
        "observation_encoder": codec_parameters(encoder),
        "action_decoder": codec_parameters(decoder),
        "recipe": {
            "algo": algo,
            "timesteps": timesteps,
            "n_envs": n_envs,
            "seed": seed,
            "net_arch": list(net_arch),
            "n_days": list(n_days),
            "algo_params": {k: v for k, v in params.items() if isinstance(v, int | float | str)},
        },
    }
    return export_policy(model, path, meta=meta)


_CODECS = ("default", "situation")
_ENCODER_FIELDS = (
    "include_context_id",
    "include_slots",
    "continuous",
    "max_group_size",
    "reduce_space_size",
    "n_past_received_offers",
    "n_bins",
    "n_sigmas",
    "max_production_cost",
    "capacity_multiplier",
    "exogenous_multiplier",
    "zero_needs_and_time",
)
_DECODER_FIELDS = ("continuous", "max_group_size", "reduce_space_size", "capacity_multiplier")


def codec_parameters(codec: Any, fields: tuple[str, ...] | None = None) -> dict[str, Any]:
    """The space-setting parameters of an observation encoder or action decoder (those of the default codec by default),
    to pin them when deploying a policy (see `train_default_policy`)."""
    if fields is None:
        fields = _DECODER_FIELDS if hasattr(codec, "decode") else _ENCODER_FIELDS
    return {f: getattr(codec, f) for f in fields if hasattr(codec, f)}


def policy_codec(meta: dict[str, Any]) -> tuple[Any, Any]:
    """
    The observation encoder and action decoder of a policy, from its ``meta`` (as recorded by `train_default_policy`).

    Args:
        meta: ``codec`` (``"default"``, ``"situation"``, ``"onesided"``: see `onesided_policy_meta`, or ``"bilateral"``: see
              `bilateral_policy_meta`), ``year``, the training ``context``'s world size
              (``n_processes``, ``n_agents_per_process``) and the ``observation_encoder`` and ``action_decoder``
              parameters (see `codec_parameters`).

    Remarks:
        - The codec is built for deployment: its context accepts any OneShot world of the year's rules (see
          `scml.oneshot.rl.marl.deployment_context` and `scml.oneshot.rl.situation.AnyOneShotWorldContext`), and
          it has the same spaces as in training.
    """
    import attrs

    from scml.oneshot.rl.marl import _default_codec, deployment_context, make_marl_context

    kind, year = meta.get("codec", "default"), int(meta.get("year", 2027))
    size = {k: tuple(v) if isinstance(v, list) else v for k, v in meta.get("context", {}).items()}
    encoder_params, decoder_params = dict(meta.get("observation_encoder", {})), dict(meta.get("action_decoder", {}))
    if kind == "default":
        context = _with_size(deployment_context(make_marl_context(1, year=year)), size)
        return _default_codec(context, encoder_params, decoder_params)
    if kind == "situation":
        from scml.oneshot.rl.single_price import make_single_price_context
        from scml.oneshot.rl.situation import AnyOneShotWorldContext, make_situation_codec

        context = _with_size(make_single_price_context(AnyOneShotWorldContext, year=year), size) if size else None
        encoder, decoder = make_situation_codec(year, deployment=True, context=context, **encoder_params)
        return encoder, attrs.evolve(decoder, **decoder_params)
    if kind == "onesided":
        return _onesided_codec(meta, year, size, encoder_params, decoder_params)
    if kind == "bilateral":
        return _default_codec(_bilateral_context(meta.get("role", ""), year), encoder_params, decoder_params)
    raise ValueError(f"Unknown codec {kind} ({(*_CODECS, 'onesided', 'bilateral')})")


ONESIDED_ROLES = ("seller", "buyer")
"""Roles of one-sided policies: a first-level seller (`SupplierContext` worlds) or a last-level buyer (`ConsumerContext`)."""

_ONESIDED_ENCODER_FIELDS = ("n_history", "decay", "market", "others", "financial")
_ONESIDED_DECODER_FIELDS = ("continuous", "relative_quantities", "hold_prior")


def _onesided_context(role: str, year: int, price_band: int, size: dict[str, Any]) -> Any:
    from scml.oneshot.context import ConsumerContext, SupplierContext
    from scml.oneshot.rl.single_price import make_price_band_context

    if role not in ONESIDED_ROLES:
        raise ValueError(f"Unknown role {role} of a one-sided policy ({ONESIDED_ROLES})")
    context = make_price_band_context(SupplierContext if role == "seller" else ConsumerContext, price_band=price_band, year=year)
    # the codec sees only the relative day, so a world of any length is supported (the context's n_steps is the range
    # of the worlds it generates, not a limit of the policy)
    object.__setattr__(context, "n_steps", (1, _ANY_LENGTH))
    return _with_size(context, size)


_ANY_LENGTH = 1_000_000


def _onesided_codec(meta: dict[str, Any], year: int, size: dict[str, Any], encoder_params: dict, decoder_params: dict) -> tuple[Any, Any]:
    """The codec of a one-sided policy (see `onesided_policy_meta`)."""
    import attrs

    from scml.oneshot.rl.onesided import make_onesided_codec

    context = _onesided_context(meta.get("role", ""), year, int(meta.get("price_band", 1)), size)
    decoder_params = dict(decoder_params)
    encoder, decoder = make_onesided_codec(context, continuous_actions=bool(decoder_params.pop("continuous", True)), **encoder_params)
    return encoder, attrs.evolve(decoder, **decoder_params) if decoder_params else decoder


def onesided_policy_meta(encoder: Any, decoder: Any, role: str, price_band: int = 1, year: int = 2027, **extra: Any) -> dict[str, Any]:
    """
    The ``meta`` of a policy trained with the one-sided codec (`scml.oneshot.rl.onesided.make_onesided_codec`), from
    which `policy_codec` (and so `PretrainedRLOneShotAgent`) rebuilds the same codec.

    Args:
        encoder: The `OneSidedObservationEncoder` used in training.
        decoder: The `OneSidedActionDecoder` used in training.
        role: ``"seller"`` (first level) or ``"buyer"`` (last level).
        price_band: The price band of the training worlds.
        year: The competition year of the training worlds.
        **extra: Kept in the meta (e.g. the training ``recipe``).
    """
    if role not in ONESIDED_ROLES:
        raise ValueError(f"Unknown role {role} of a one-sided policy ({ONESIDED_ROLES})")
    return {
        "year": year,
        "codec": "onesided",
        "role": role,
        "price_band": int(price_band),
        "context": _context_size(encoder.context),
        "observation_encoder": codec_parameters(encoder, _ONESIDED_ENCODER_FIELDS),
        "action_decoder": codec_parameters(decoder, _ONESIDED_DECODER_FIELDS),
    } | extra


def _bilateral_context(role: str, year: int) -> Any:
    from scml.oneshot.context import BilateralContext

    if role not in ONESIDED_ROLES:
        raise ValueError(f"Unknown role {role} of a bilateral policy ({ONESIDED_ROLES})")
    # its own check suits deployment: any number of days and any partner, but exactly one factory per level and the year's
    # rules (`deployment_context` would also accept larger worlds)
    return BilateralContext(side="supplier" if role == "seller" else "consumer", year=year)


def bilateral_policy_meta(encoder: Any, decoder: Any, role: str, year: int = 2027, **extra: Any) -> dict[str, Any]:
    """
    The ``meta`` of a policy trained with the default codec in worlds of one supplier and one consumer
    (`scml.oneshot.context.BilateralContext`), from which `policy_codec` rebuilds the same codec. Such a policy plays
    in bilateral worlds only.

    Args:
        encoder: The observation encoder used in training.
        decoder: The action decoder used in training.
        role: ``"seller"`` (``side="supplier"``) or ``"buyer"`` (``side="consumer"``).
        year: The competition year of the training worlds.
        **extra: Kept in the meta (e.g. the training ``recipe``).
    """
    if role not in ONESIDED_ROLES:
        raise ValueError(f"Unknown role {role} of a bilateral policy ({ONESIDED_ROLES})")
    return {
        "year": year,
        "codec": "bilateral",
        "role": role,
        "context": _context_size(encoder.context),
        "observation_encoder": codec_parameters(encoder) | {"n_prices": encoder.n_prices},
        "action_decoder": codec_parameters(decoder) | {"n_prices": decoder.n_prices},
    } | extra


_SIZE_FIELDS = ("n_processes", "n_agents_per_process")


def _with_size(context: Any, size: dict[str, Any]) -> Any:
    """`context` with the given world-size fields (set after construction: year contexts replace size fields equal to
    the generic defaults by the year's world size)."""
    if not size:
        return context
    from scml.oneshot.context import _fit_partner_ranges

    for k, v in size.items():
        object.__setattr__(context, k, v)
    if "n_agents_per_process" in size:
        _fit_partner_ranges(context, _as_range(size["n_agents_per_process"]))
    return context


def _as_range(x: Any) -> tuple[int, int]:
    return (min(x), max(x)) if isinstance(x, tuple | list) else (int(x), int(x))


def _context_size(context: Any) -> dict[str, Any]:
    """The world-size fields of a context: with the codec parameters they fix the codec's spaces (pinned in a policy
    so that a change of the default world size does not change the spaces of a trained policy)."""
    result = {}
    for k in _SIZE_FIELDS:
        v = getattr(context, k, None)
        if v is not None:
            result[k] = list(v) if isinstance(v, tuple | list) else v
    return result


def _make_training_env(seed: int, year: int, n_days: tuple[int, int], spec: dict[str, Any], make_rl_env: Any):
    encoder, decoder = policy_codec(spec)
    env = make_rl_env(fast=True, year=year, n_steps=n_days, observation_encoder=encoder, action_decoder=decoder)
    env.reset(seed=seed)
    return env


def load_policy(policy: Any) -> Any:
    """A policy, from a policy object (`MLPPolicy`, `scml.oneshot.rl.networks.SetPolicy`), a ``.npz`` path or the name of
    a policy shipped with scml (a file of `PRETRAINED_DIR`)."""
    if not isinstance(policy, str | Path):
        return policy
    path = Path(policy)
    if not path.exists():
        shipped = PRETRAINED_DIR / path.with_suffix(".npz").name
        if not shipped.exists():
            names = sorted(_.stem for _ in PRETRAINED_DIR.glob("*.npz"))
            raise FileNotFoundError(f"No policy file {policy} and no shipped policy of that name (shipped: {names})")
        path = shipped
    return MLPPolicy.load(path)
