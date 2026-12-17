"""Contact-Aware Residual Latent World Model + Online MPPI/CEM MPC (TD-MPC2 style).

Learns a compact latent dynamics & reward model on top of `BimanualPianoResidualEnv`
for rapid sim-to-real / perturbed-physics adaptation (e.g., stiff keys, actuator
gain drop, lateral calibration drift):

  - Encoder:  z_t = tanh(o_t @ W_e + b_e)
  - Dynamics: z_{t+1} = z_t + f_theta(z_t, a_t)   (residual latent transition)
  - Reward:   r_hat_t = R_theta(z_t, a_t)         (predicts dense hit - stray - collision reward)
  - Planner:  Vectorized MPPI over horizon H in latent space (<0.5ms per tick).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class ResidualLatentWorldModel:
    """TD-MPC2-inspired latent dynamics + reward world model in pure NumPy."""

    def __init__(
        self,
        obs_dim: int = 110,
        act_dim: int = 16,
        latent_dim: int = 48,
        hidden_dim: int = 96,
        seed: int = 7,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)

        rng = np.random.default_rng(seed)
        se = np.sqrt(2.0 / (obs_dim + latent_dim))
        sd1 = np.sqrt(2.0 / (latent_dim + act_dim + hidden_dim))
        sd2 = np.sqrt(2.0 / (hidden_dim + latent_dim))
        sr1 = np.sqrt(2.0 / (latent_dim + act_dim + hidden_dim))
        sr2 = np.sqrt(2.0 / (hidden_dim + 1))

        self.params: Dict[str, np.ndarray] = {
            # Encoder o -> z
            "We": rng.normal(0.0, se, (obs_dim, latent_dim)).astype(np.float32),
            "be": np.zeros(latent_dim, dtype=np.float32),
            # Latent dynamics (z, a) -> dz
            "Wd1": rng.normal(0.0, sd1, (latent_dim + act_dim, hidden_dim)).astype(np.float32),
            "bd1": np.zeros(hidden_dim, dtype=np.float32),
            "Wd2": rng.normal(0.0, sd2, (hidden_dim, latent_dim)).astype(np.float32) * 0.2,
            "bd2": np.zeros(latent_dim, dtype=np.float32),
            # Reward head (z, a) -> r
            "Wr1": rng.normal(0.0, sr1, (latent_dim + act_dim, hidden_dim)).astype(np.float32),
            "br1": np.zeros(hidden_dim, dtype=np.float32),
            "Wr2": rng.normal(0.0, sr2, (hidden_dim, 1)).astype(np.float32) * 0.2,
            "br2": np.zeros(1, dtype=np.float32),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return np.tanh(obs @ self.params["We"] + self.params["be"]).astype(np.float32)

    def predict_next(self, z: np.ndarray, act: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized single-step latent imagination: returns `(z_next, r_pred)`."""
        za = np.concatenate([z, act], axis=-1)
        hd = np.tanh(za @ self.params["Wd1"] + self.params["bd1"])
        dz = hd @ self.params["Wd2"] + self.params["bd2"]
        z_next = np.tanh(z + dz).astype(np.float32)

        hr = np.tanh(za @ self.params["Wr1"] + self.params["br1"])
        r_pred = (hr @ self.params["Wr2"] + self.params["br2"]).squeeze(-1).astype(np.float32)
        return z_next, r_pred

    def fit(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        next_obs: np.ndarray,
        reward: np.ndarray,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 3e-3,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Train joint encoder + latent dynamics + reward predictor via AdamW."""
        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.float32)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        reward = np.asarray(reward, dtype=np.float32).reshape(-1, 1)

        n = len(obs)
        rng = np.random.default_rng(seed)
        dyn_loss_last = 0.0
        rew_loss_last = 0.0

        for _ in range(epochs):
            perm = rng.permutation(n)
            d_sum = 0.0
            r_sum = 0.0
            nb = 0
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                ob = obs[idx]
                ab = act[idx]
                nob = next_obs[idx]
                rb = reward[idx]
                bs = len(idx)

                # Forward
                z = np.tanh(ob @ self.params["We"] + self.params["be"])
                # Stop-gradient target latent (BYOL/TD-MPC2 style prevents collapse)
                z_tgt = np.tanh(nob @ self.params["We"] + self.params["be"])
                za = np.concatenate([z, ab], axis=1)

                hd = np.tanh(za @ self.params["Wd1"] + self.params["bd1"])
                z_lin = z + hd @ self.params["Wd2"] + self.params["bd2"]
                z_pred = np.tanh(z_lin)

                hr = np.tanh(za @ self.params["Wr1"] + self.params["br1"])
                r_pred = hr @ self.params["Wr2"] + self.params["br2"]

                diff_z = z_pred - z_tgt
                diff_r = r_pred - rb
                d_loss = float(np.mean(diff_z * diff_z))
                r_loss = float(np.mean(diff_r * diff_r))
                d_sum += d_loss
                r_sum += r_loss
                nb += 1

                # Backprop dynamics head (weight 1.0) + reward head (weight 2.0)
                dz_pred = (2.0 / (bs * self.latent_dim)) * diff_z
                dz_lin = dz_pred * (1.0 - z_pred * z_pred)
                gWd2 = hd.T @ dz_lin
                gbd2 = dz_lin.sum(axis=0)
                dhd = dz_lin @ self.params["Wd2"].T
                dzad = (dhd * (1.0 - hd * hd)) @ self.params["Wd1"].T
                gWd1 = za.T @ (dhd * (1.0 - hd * hd))
                gbd1 = (dhd * (1.0 - hd * hd)).sum(axis=0)

                dr_pred = (4.0 / bs) * diff_r
                gWr2 = hr.T @ dr_pred
                gbr2 = dr_pred.sum(axis=0)
                dhr = dr_pred @ self.params["Wr2"].T
                dzar = (dhr * (1.0 - hr * hr)) @ self.params["Wr1"].T
                gWr1 = za.T @ (dhr * (1.0 - hr * hr))
                gbr1 = (dhr * (1.0 - hr * hr)).sum(axis=0)

                # Backprop into encoder z
                dz_total = dz_lin + dzad[:, : self.latent_dim] + dzar[:, : self.latent_dim]
                dze = dz_total * (1.0 - z * z)
                gWe = ob.T @ dze
                gbe = dze.sum(axis=0)

                grads = {
                    "We": gWe, "be": gbe,
                    "Wd1": gWd1, "bd1": gbd1, "Wd2": gWd2, "bd2": gbd2,
                    "Wr1": gWr1, "br1": gbr1, "Wr2": gWr2, "br2": gbr2,
                }
                self._step += 1
                for k, g in grads.items():
                    if k.startswith("W"):
                        g = g + 1e-4 * self.params[k]
                    self._m[k] = 0.9 * self._m[k] + 0.1 * g
                    self._v[k] = 0.999 * self._v[k] + 0.001 * (g * g)
                    mh = self._m[k] / (1.0 - 0.9**self._step)
                    vh = self._v[k] / (1.0 - 0.999**self._step)
                    self.params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

            dyn_loss_last = d_sum / max(1, nb)
            rew_loss_last = r_sum / max(1, nb)

        return {"dyn_mse": dyn_loss_last, "rew_mse": rew_loss_last}


class LatentMPPIPlanner:
    """Fast vectorized MPPI planner rolling out candidates inside `ResidualLatentWorldModel`."""

    def __init__(
        self,
        world_model: ResidualLatentWorldModel,
        horizon: int = 4,
        num_samples: int = 64,
        temperature: float = 2.0,
        action_std: float = 0.35,
        action_penalty: float = 0.03,
        seed: int = 0,
    ) -> None:
        self.wm = world_model
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.action_std = float(action_std)
        self.action_penalty = float(action_penalty)
        self.rng = np.random.default_rng(seed)
        self.mean_plan = np.zeros((self.horizon, self.wm.act_dim), dtype=np.float32)

    def reset(self) -> None:
        self.mean_plan[:] = 0.0

    def plan(self, obs: np.ndarray) -> np.ndarray:
        """Sample N action sequences, roll out in latent space, return MPPI first action."""
        z0 = self.wm.encode(obs[None, :])  # (1, D)
        z = np.repeat(z0, self.num_samples, axis=0)  # (N, D)

        # Warm-started candidate trajectories + include explicit zero-action anchor (index 0)
        noise = self.rng.normal(
            0.0, self.action_std, size=(self.num_samples, self.horizon, self.wm.act_dim)
        ).astype(np.float32)
        cands = np.clip(self.mean_plan[None, :, :] + noise, -1.0, 1.0)
        cands[0] = 0.0  # nominal DP+IK anchor always evaluated

        returns = np.zeros(self.num_samples, dtype=np.float32)
        gamma = 0.95
        for h in range(self.horizon):
            ah = cands[:, h, :]
            z, r_hat = self.wm.predict_next(z, ah)
            reg = self.action_penalty * np.sum(ah * ah, axis=1)
            returns += (gamma**h) * (r_hat - reg)

        # Softmax importance weights (MPPI)
        adv = returns - np.max(returns)
        w = np.exp(self.temperature * adv)
        w /= float(np.sum(w)) + 1e-8

        new_plan = np.tensordot(w, cands, axes=([0], [0])).astype(np.float32)
        act0 = np.clip(new_plan[0], -1.0, 1.0)
        # Shift warm-start plan forward by 1 step
        self.mean_plan[:-1] = new_plan[1:]
        self.mean_plan[-1] = 0.0
        return act0
