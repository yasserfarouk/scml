"""
A policy network for codecs with a general block and per-partner blocks (`scml.oneshot.rl.onesided`).

The network (a "partner set" network) treats partners as a set:

1. a per-partner encoder (shared by all partners) embeds each partner's features;
2. a common network reads the general features and a summary of all partners (masked mean and max of their
   embeddings) and gives a context vector;
3. a second per-partner layer combines each partner's embedding with the context, so every partner's decision knows
   the general state and the other partners;
4. a per-partner head (shared) gives the partner's action logits (response, quantity, price).

Empty slots are masked. The number of parameters does not depend on the number of partners.

`PartnerSetPolicy` is the stable-baselines3 policy used to train it (PPO, ``MultiDiscrete`` actions; needs torch).
`SetPolicy` runs a trained one with numpy (`export_set_policy` converts it); `scml.oneshot.rl.pretrained.MLPPolicy.load`
loads both kinds of files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces

__all__ = ["SetPolicy", "export_set_policy", "set_policy_kwargs"]  # and PartnerSetPolicy (built on access: needs torch)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _split(obs: np.ndarray, n_general: int, n_slots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = obs[:n_general]
    p = obs[n_general:].reshape(n_slots, -1)
    return g, p, p[:, 0] > 0.5


class SetPolicy:
    """
    A partner-set policy evaluated with numpy (deterministic: the argmax of each action dimension).

    Args:
        weights: name -> array (as produced by `export_set_policy`).
        n_general: The number of general features (the first entries of the observation).
        n_slots: The number of partner slots.
        nvec: The ``MultiDiscrete`` sizes of ONE slot's action (e.g. ``[3, 10, 3]``).
        observation_space, action_space: The spaces it was trained on.
        meta: Free information kept with the policy.
    """

    kind = "partner_set"

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        n_general: int,
        n_slots: int,
        nvec: list[int],
        observation_space: spaces.Space,
        action_space: spaces.Space,
        meta: dict[str, Any] | None = None,
    ):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.n_general, self.n_slots, self.nvec = int(n_general), int(n_slots), [int(x) for x in nvec]
        self.observation_space, self.action_space = observation_space, action_space
        self.meta = dict(meta or {})

    @property
    def n_parameters(self) -> int:
        return int(sum(v.size for v in self.w.values()))

    def _lin(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def logits(self, obs: np.ndarray) -> np.ndarray:
        g, p, mask = _split(np.asarray(obs, dtype=np.float32).ravel(), self.n_general, self.n_slots)
        h = _relu(self._lin("phi2", _relu(self._lin("phi1", p))))
        m = mask[:, None].astype(np.float32)
        n = max(1.0, float(m.sum()))
        mean = (h * m).sum(0) / n
        mx = np.where(m > 0, h, -1e9).max(0) if m.any() else np.zeros(h.shape[1], dtype=np.float32)
        c = _relu(self._lin("gamma", np.concatenate([g, mean, mx])))
        z = _relu(self._lin("mix", np.concatenate([h, np.repeat(c[None], self.n_slots, 0)], axis=1))) * m
        return self._lin("head", z)  # (slots, sum(nvec))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = self.logits(obs)
        bounds = np.cumsum(self.nvec)[:-1]
        return np.asarray([[int(np.argmax(part)) for part in np.split(row, bounds)] for row in out], dtype=np.int64).reshape(-1)

    def save(self, path: str | Path) -> Path:
        from scml.oneshot.rl.pretrained import _save_npz

        info = {"kind": self.kind, "n_general": self.n_general, "n_slots": self.n_slots, "nvec": self.nvec}
        return _save_npz(path, self.w, info, self.observation_space, self.action_space, self.meta)


def set_policy_kwargs(n_general: int, n_slots: int, hidden: int = 32) -> dict[str, Any]:
    """``policy_kwargs`` of `PartnerSetPolicy` for a one-sided codec."""
    return {"n_general": n_general, "n_slots": n_slots, "hidden": hidden}


def _torch_policy_class():  # built on demand: torch and stable-baselines3 are optional
    import torch as th
    from stable_baselines3.common.policies import ActorCriticPolicy
    from torch import nn

    class _Body(nn.Module):
        def __init__(self, n_general: int, n_slots: int, n_partner: int, hidden: int):
            super().__init__()
            self.n_general, self.n_slots, self.n_partner, self.hidden = n_general, n_slots, n_partner, hidden
            self.phi1 = nn.Linear(n_partner, hidden)
            self.phi2 = nn.Linear(hidden, hidden)
            self.gamma = nn.Linear(n_general + 2 * hidden, hidden)
            self.mix = nn.Linear(2 * hidden, hidden)
            self.latent_dim_pi = n_slots * hidden
            self.latent_dim_vf = 2 * hidden

        def _encode(self, x):
            g = x[:, : self.n_general]
            p = x[:, self.n_general :].reshape(-1, self.n_slots, self.n_partner)
            m = (p[:, :, :1] > 0.5).float()
            h = th.relu(self.phi2(th.relu(self.phi1(p))))
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            mx = th.where(m > 0, h, th.full_like(h, -1e9)).max(1).values
            mx = th.where(m.sum(1) > 0, mx, th.zeros_like(mx))
            c = th.relu(self.gamma(th.cat([g, mean, mx], dim=1)))
            z = th.relu(self.mix(th.cat([h, c[:, None, :].expand(-1, self.n_slots, -1)], dim=2))) * m
            return z, c, m

        def forward_actor(self, x):
            return self._encode(x)[0].reshape(x.shape[0], -1)

        def forward_critic(self, x):
            z, c, m = self._encode(x)
            return th.cat([c, (z * m).sum(1) / m.sum(1).clamp(min=1.0)], dim=1)

        def forward(self, x):
            return self.forward_actor(x), self.forward_critic(x)

    class _SlotHead(nn.Module):
        def __init__(self, n_slots: int, hidden: int, n_out: int):
            super().__init__()
            self.n_slots, self.hidden = n_slots, hidden
            self.head = nn.Linear(hidden, n_out)

        def forward(self, latent):
            return self.head(latent.reshape(-1, self.n_slots, self.hidden)).reshape(latent.shape[0], -1)

    class PartnerSetPolicy(ActorCriticPolicy):
        """stable-baselines3 actor-critic policy with a partner-set body (see the module docstring)."""

        def __init__(self, *args, n_general: int = 16, n_slots: int = 3, hidden: int = 32, **kwargs):
            self._set_args = (n_general, n_slots, hidden)
            kwargs.setdefault("net_arch", [])
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            n_general, n_slots, hidden = self._set_args
            n_partner = (self.features_dim - n_general) // n_slots
            self.mlp_extractor = _Body(n_general, n_slots, n_partner, hidden)

        def _build(self, lr_schedule) -> None:
            super()._build(lr_schedule)
            n_general, n_slots, hidden = self._set_args
            nvec = self.action_space.nvec  # type: ignore[union-attr]
            per_slot = int(np.sum(nvec)) // n_slots
            self.action_net = _SlotHead(n_slots, hidden, per_slot)
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    return PartnerSetPolicy


def __getattr__(name: str):
    if name == "PartnerSetPolicy":
        return _torch_policy_class()
    raise AttributeError(name)


def export_set_policy(model: Any, path: str | Path | None = None, meta: dict[str, Any] | None = None) -> SetPolicy:
    """Converts a PPO model with a `PartnerSetPolicy` to a numpy `SetPolicy` (saved if `path` is given)."""
    policy = model.policy
    body, head = policy.mlp_extractor, policy.action_net
    weights = {}
    for name in ("phi1", "phi2", "gamma", "mix"):
        layer = getattr(body, name)
        weights[f"{name}.weight"] = layer.weight.detach().cpu().numpy()
        weights[f"{name}.bias"] = layer.bias.detach().cpu().numpy()
    weights["head.weight"] = head.head.weight.detach().cpu().numpy()
    weights["head.bias"] = head.head.bias.detach().cpu().numpy()
    nvec = np.asarray(model.action_space.nvec).reshape(body.n_slots, -1)[0].tolist()
    result = SetPolicy(weights, body.n_general, body.n_slots, nvec, model.observation_space, model.action_space, meta)
    if path is not None:
        result.save(path)
    return result
