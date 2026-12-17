"""Conditional Flow Matching (OT-CFM) Generalist Policy in pure NumPy.

Implements Optimal-Transport Conditional Flow Matching (Lipman et al., ICLR 2023;
OmniPianist, Chen et al., 2025) for multi-song bimanual Shadow Hand control:
  - Interpolant: a_tau = (1 - tau) * a_0 + tau * a_1,  a_0 ~ N(0, I)
  - Target velocity field: u(a_tau | a_1) = a_1 - a_0
  - Conditional velocity MLP: v_theta(a_tau, sin/cos(tau), o_t) with exact
    analytical backpropagation + AdamW training.
  - Inference: 8-step midpoint/Euler ODE integration from tau=0 -> 1.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _time_embed(tau: np.ndarray, dim: int = 16) -> np.ndarray:
    """Sinusoidal flow-time embedding for tau in [0, 1]."""
    half = dim // 2
    freqs = np.exp(np.linspace(0.0, np.log(50.0), half, dtype=np.float32))
    ang = tau[:, None] * freqs[None, :] * (2.0 * np.pi)
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


class ConditionalFlowMatchingPolicy:
    """3-layer SiLU/tanh Conditional Flow Matching velocity network in NumPy."""

    def __init__(
        self,
        obs_dim: int = 130,
        act_dim: int = 50,
        hidden_dim: int = 192,
        time_dim: int = 16,
        seed: int = 42,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)
        self.in_dim = self.obs_dim + self.act_dim + self.time_dim

        rng = np.random.default_rng(seed)
        s1 = np.sqrt(2.0 / (self.in_dim + self.hidden_dim))
        s2 = np.sqrt(2.0 / (self.hidden_dim + self.hidden_dim))
        s3 = np.sqrt(2.0 / (self.hidden_dim + self.act_dim))

        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, s1, (self.in_dim, self.hidden_dim)).astype(np.float32),
            "b1": np.zeros(self.hidden_dim, dtype=np.float32),
            "W2": rng.normal(0.0, s2, (self.hidden_dim, self.hidden_dim)).astype(np.float32),
            "b2": np.zeros(self.hidden_dim, dtype=np.float32),
            "W3": rng.normal(0.0, s3, (self.hidden_dim, self.act_dim)).astype(np.float32),
            "b3": np.zeros(self.act_dim, dtype=np.float32),
        }
        self.obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        self.obs_std = np.ones(self.obs_dim, dtype=np.float32)
        self.act_mean = np.zeros(self.act_dim, dtype=np.float32)
        self.act_std = np.ones(self.act_dim, dtype=np.float32)

    def fit_normalizers(self, obs: np.ndarray, act: np.ndarray) -> None:
        self.obs_mean = obs.mean(axis=0).astype(np.float32)
        self.obs_std = np.maximum(obs.std(axis=0), 1e-3).astype(np.float32)
        self.act_mean = act.mean(axis=0).astype(np.float32)
        self.act_std = np.maximum(act.std(axis=0), 1e-3).astype(np.float32)

    def _forward(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        z1 = x @ self.params["W1"] + self.params["b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.tanh(z2) + 0.5 * h1  # residual skip for fast flow convergence
        out = h2 @ self.params["W3"] + self.params["b3"]
        return out, (x, h1, z2, h2)

    def velocity(self, obs_norm: np.ndarray, a_tau: np.ndarray, tau: np.ndarray) -> np.ndarray:
        te = _time_embed(tau, self.time_dim)
        x = np.concatenate([obs_norm, a_tau, te], axis=1)
        v, _ = self._forward(x)
        return v

    def train_cfm(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        epochs: int = 80,
        batch_size: int = 128,
        lr: float = 2.5e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Train conditional velocity network with OT-CFM objective + AdamW."""
        self.fit_normalizers(obs, act)
        obs_n = ((obs - self.obs_mean) / self.obs_std).astype(np.float32)
        act_n = ((act - self.act_mean) / self.act_std).astype(np.float32)

        n = len(obs_n)
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        first_loss = 0.0
        last_loss = 0.0

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                ob = obs_n[idx]
                a1 = act_n[idx]
                bs = len(idx)

                # OT-CFM sampling
                a0 = rng.normal(0.0, 1.0, size=a1.shape).astype(np.float32)
                tau = rng.uniform(0.0, 1.0, size=(bs,)).astype(np.float32)
                a_tau = (1.0 - tau[:, None]) * a0 + tau[:, None] * a1
                u_target = a1 - a0

                te = _time_embed(tau, self.time_dim)
                x = np.concatenate([ob, a_tau, te], axis=1)
                pred, (x_in, h1, z2, h2) = self._forward(x)

                diff = pred - u_target
                loss = float(np.mean(diff * diff))
                ep_loss += loss
                n_batches += 1

                # Exact analytical backprop
                d_out = (2.0 / (bs * self.act_dim)) * diff
                gW3 = h2.T @ d_out
                gb3 = d_out.sum(axis=0)
                dh2 = d_out @ self.params["W3"].T

                dtanh2 = dh2 * (1.0 - np.tanh(z2) ** 2)
                gW2 = h1.T @ dtanh2
                gb2 = dtanh2.sum(axis=0)

                dh1 = dtanh2 @ self.params["W2"].T + 0.5 * dh2
                dtanh1 = dh1 * (1.0 - h1 * h1)
                gW1 = x_in.T @ dtanh1
                gb1 = dtanh1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
                step += 1
                lr_t = lr * (0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs))))
                for k, g in grads.items():
                    if k.startswith("W"):
                        g = g + weight_decay * self.params[k]
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    m_hat = m[k] / (1.0 - 0.9**step)
                    v_hat = v_adam[k] / (1.0 - 0.999**step)
                    self.params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)

            avg_loss = ep_loss / max(1, n_batches)
            if ep == 1:
                first_loss = avg_loss
            last_loss = avg_loss

        return {"first_loss": first_loss, "final_loss": last_loss, "epochs": float(epochs)}

    def sample_action(
        self,
        obs: np.ndarray,
        num_steps: int = 8,
        deterministic: bool = True,
        rng: np.random.Generator = None,
    ) -> np.ndarray:
        """Integrate flow ODE from tau=0 to tau=1 using midpoint RK2."""
        single = obs.ndim == 1
        ob = obs[None, :] if single else obs
        ob_n = ((ob - self.obs_mean) / self.obs_std).astype(np.float32)
        bs = ob_n.shape[0]
        if deterministic:
            a = np.zeros((bs, self.act_dim), dtype=np.float32)
        else:
            gen = rng or np.random.default_rng()
            a = gen.normal(0.0, 1.0, size=(bs, self.act_dim)).astype(np.float32)

        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            t0 = np.full((bs,), s * dt, dtype=np.float32)
            t_mid = np.full((bs,), (s + 0.5) * dt, dtype=np.float32)
            v0 = self.velocity(ob_n, a, t0)
            a_mid = a + 0.5 * dt * v0
            v_mid = self.velocity(ob_n, a_mid, t_mid)
            a = a + dt * v_mid

        out = a * self.act_std + self.act_mean
        return out[0] if single else out

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            obs_dim=np.array(self.obs_dim),
            act_dim=np.array(self.act_dim),
            hidden_dim=np.array(self.hidden_dim),
            time_dim=np.array(self.time_dim),
            obs_mean=self.obs_mean,
            obs_std=self.obs_std,
            act_mean=self.act_mean,
            act_std=self.act_std,
            **self.params,
        )

    @classmethod
    def load(cls, path: str) -> "ConditionalFlowMatchingPolicy":
        d = np.load(path)
        pol = cls(
            obs_dim=int(d["obs_dim"]),
            act_dim=int(d["act_dim"]),
            hidden_dim=int(d["hidden_dim"]),
            time_dim=int(d["time_dim"]),
        )
        pol.obs_mean = d["obs_mean"]
        pol.obs_std = d["obs_std"]
        pol.act_mean = d["act_mean"]
        pol.act_std = d["act_std"]
        for k in pol.params:
            pol.params[k] = d[k]
        return pol
