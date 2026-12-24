"""Lightweight NumPy MLP Residual Policy for `BimanualPianoResidualEnv`.

Zero-initialized output layer guarantees that at initialization the policy
outputs `action == 0` everywhere, exactly reproducing the high-accuracy nominal
DP + IK + Layer A QP controller before residual RL optimization begins.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class ResidualMLPPolicy:
    """2-layer tanh MLP policy (`obs_dim -> hidden_dim -> act_dim`) in pure NumPy."""

    def __init__(
        self,
        obs_dim: int = 134,
        act_dim: int = 16,
        hidden_dim: int = 64,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)

        # Xavier init for hidden layer, exact zero init for output layer (nominal start!)
        scale1 = np.sqrt(2.0 / (self.obs_dim + self.hidden_dim))
        self.w1 = rng.normal(0.0, scale1, size=(self.obs_dim, self.hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.w2 = np.zeros((self.hidden_dim, self.act_dim), dtype=np.float32)
        self.b2 = np.zeros(self.act_dim, dtype=np.float32)

    @property
    def num_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()])

    def set_params(self, flat: np.ndarray) -> None:
        flat = np.asarray(flat, dtype=np.float32).ravel()
        if flat.size != self.num_params:
            raise ValueError(f"Expected {self.num_params} params, got {flat.size}")
        i0 = self.w1.size
        i1 = i0 + self.b1.size
        i2 = i1 + self.w2.size
        self.w1 = flat[:i0].reshape(self.obs_dim, self.hidden_dim).copy()
        self.b1 = flat[i0:i1].reshape(self.hidden_dim).copy()
        self.w2 = flat[i1:i2].reshape(self.hidden_dim, self.act_dim).copy()
        self.b2 = flat[i2:].reshape(self.act_dim).copy()

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        h = np.tanh(x @ self.w1 + self.b1)
        return np.tanh(h @ self.w2 + self.b2).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(
            path,
            obs_dim=np.array(self.obs_dim),
            act_dim=np.array(self.act_dim),
            hidden_dim=np.array(self.hidden_dim),
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )

    @classmethod
    def load(cls, path: str) -> "ResidualMLPPolicy":
        data = np.load(path)
        pol = cls(
            obs_dim=int(data["obs_dim"]),
            act_dim=int(data["act_dim"]),
            hidden_dim=int(data["hidden_dim"]),
        )
        pol.w1 = data["w1"].astype(np.float32)
        pol.b1 = data["b1"].astype(np.float32)
        pol.w2 = data["w2"].astype(np.float32)
        pol.b2 = data["b2"].astype(np.float32)
        return pol


def evaluate_policy(
    env,
    policy: ResidualMLPPolicy,
    seed: int = 0,
) -> Tuple[float, dict]:
    """Run one complete episode and return `(total_reward, final_info)`."""
    obs, info = env.reset(seed=seed)
    total_r = 0.0
    terminated = False
    while not terminated:
        action = policy.act(obs)
        obs, r, terminated, truncated, info = env.step(action)
        total_r += float(r)
        if truncated:
            break
    return total_r, info
