"""Contact-Aware Residual Latent World Models & MPPI/TD-MPC2 Planners (PyTorch & NumPy).

Provides two tiers of latent world-model MPC over `BimanualPianoResidualEnv`:

1. `TDMPC2WorldModel` & `TDMPC2Planner` (PyTorch, MPS/CUDA/CPU — Hansen et al., ICLR 2024):
   - SimNorm Latent Encoder: `z_t = h_theta(o_t)` (LayerNorm + Mish + Simplicial Norm)
   - Online Tactile/Proprioceptive System-ID Context Encoder: `c = g_theta({o', a, r, tactile})`
     with auxiliary 5-D physics system-ID head `(stiff, gain, rh_drift, lh_drift, damp)` and
     Test-Time Latent Context Adaptation (TTCA)
   - Context-Conditioned Residual Latent Dynamics: `z_{t+1} = d_theta(z_t, a_t, c)`
   - Two-Hot SymLog Distributional Reward Head `R_theta(z_t, a_t, c)` (51 bins)
   - Distributional Q-Value Ensemble `Q_1..Q_E(z_t, a_t, c)` (`E = 5`) + Polyak EMA target
   - 10-D Fingertip Tactile Force Prediction Head `F_theta(z_t, a_t, c)` (contact-aware latent)
   - Context-Conditioned Gaussian Prior Policy `pi_theta(z_t, c)` + Multi-Iteration MPPI Planner
   - Multi-piece domain-randomized training + `.pt` checkpoint save/load.
2. `ResidualLatentWorldModel` & `LatentMPPIPlanner` (pure NumPy fallback):
   - Compact zero-dependency latent dynamics + reward predictor with analytical backprop.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.checkpoint import safe_torch_load

from src.rl.flow_policy import HAS_TORCH, _no_grad, resolve_torch_device

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


# ======================================================================
# 1. Pure-NumPy Latent World Model + MPPI (Zero-Dependency Fallback)
# ======================================================================


class ResidualLatentWorldModel:
    """TD-MPC2-inspired latent dynamics + reward world model in pure NumPy."""

    def __init__(
        self,
        obs_dim: int = 134,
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
            "We": rng.normal(0.0, se, (obs_dim, latent_dim)).astype(np.float32),
            "be": np.zeros(latent_dim, dtype=np.float32),
            "Wd1": rng.normal(0.0, sd1, (latent_dim + act_dim, hidden_dim)).astype(np.float32),
            "bd1": np.zeros(hidden_dim, dtype=np.float32),
            "Wd2": rng.normal(0.0, sd2, (hidden_dim, latent_dim)).astype(np.float32) * 0.2,
            "bd2": np.zeros(latent_dim, dtype=np.float32),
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

                z = np.tanh(ob @ self.params["We"] + self.params["be"])
                z_tgt = np.tanh(nob @ self.params["We"] + self.params["be"])
                za = np.concatenate([z, ab], axis=1)

                hd = np.tanh(za @ self.params["Wd1"] + self.params["bd1"])
                z_lin = z + hd @ self.params["Wd2"] + self.params["bd2"]
                z_pred = np.tanh(z_lin)

                hr = np.tanh(za @ self.params["Wr1"] + self.params["br1"])
                r_pred = hr @ self.params["Wr2"] + self.params["br2"]

                diff_z = z_pred - z_tgt
                diff_r = r_pred - rb
                d_sum += float(np.mean(diff_z * diff_z))
                r_sum += float(np.mean(diff_r * diff_r))
                nb += 1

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
        z0 = self.wm.encode(obs[None, :])
        z = np.repeat(z0, self.num_samples, axis=0)

        noise = self.rng.normal(
            0.0, self.action_std, size=(self.num_samples, self.horizon, self.wm.act_dim)
        ).astype(np.float32)
        cands = np.clip(self.mean_plan[None, :, :] + noise, -1.0, 1.0)
        cands[0] = 0.0

        returns = np.zeros(self.num_samples, dtype=np.float32)
        gamma = 0.95
        for h in range(self.horizon):
            ah = cands[:, h, :]
            z, r_hat = self.wm.predict_next(z, ah)
            reg = self.action_penalty * np.sum(ah * ah, axis=1)
            returns += (gamma**h) * (r_hat - reg)

        adv = returns - np.max(returns)
        w = np.exp(self.temperature * adv)
        w /= float(np.sum(w)) + 1e-8

        new_plan = np.tensordot(w, cands, axes=([0], [0])).astype(np.float32)
        act0 = np.clip(new_plan[0], -1.0, 1.0)
        self.mean_plan[:-1] = new_plan[1:]
        self.mean_plan[-1] = 0.0
        return act0


# ======================================================================
# 2. Full PyTorch TD-MPC2 World Model (SimNorm + Two-Hot Q + Tactile Head)
# ======================================================================

if HAS_TORCH:

    def symlog(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def symexp(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * (torch.expm1(torch.abs(x)))

    class _SimNorm(nn.Module):
        """Simplicial Normalization (TD-MPC2): softmax over fixed-size latent groups."""

        def __init__(self, simnorm_dim: int = 8) -> None:
            super().__init__()
            self.simnorm_dim = int(simnorm_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            shp = x.shape
            x = x.view(*shp[:-1], -1, self.simnorm_dim)
            x = F.softmax(x, dim=-1)
            return x.view(*shp)

    def _mlp(in_dim: int, hidden_dim: int, out_dim: int, simnorm_dim: int = 0) -> nn.Sequential:
        layers: List[nn.Module] = [
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, out_dim),
        ]
        if simnorm_dim > 0:
            layers.append(_SimNorm(simnorm_dim))
        return nn.Sequential(*layers)

    class _TDMPC2Net(nn.Module):
        """Core PyTorch TD-MPC2 network with online tactile/proprioceptive System-ID context."""

        def __init__(
            self,
            obs_dim: int,
            act_dim: int,
            latent_dim: int = 128,
            hidden_dim: int = 256,
            tactile_dim: int = 10,
            context_dim: int = 16,
            phys_dim: int = 5,
            num_q: int = 5,
            num_bins: int = 51,
            vmin: float = -10.0,
            vmax: float = 10.0,
            simnorm_dim: int = 8,
        ) -> None:
            super().__init__()
            assert latent_dim % simnorm_dim == 0, "latent_dim must be divisible by simnorm_dim"
            self.obs_dim = int(obs_dim)
            self.act_dim = int(act_dim)
            self.latent_dim = int(latent_dim)
            self.hidden_dim = int(hidden_dim)
            self.tactile_dim = int(tactile_dim)
            self.context_dim = int(context_dim)
            self.phys_dim = int(phys_dim)
            self.num_q = int(num_q)
            self.num_bins = int(num_bins)
            self.vmin = float(vmin)
            self.vmax = float(vmax)
            self.bin_size = (self.vmax - self.vmin) / float(self.num_bins - 1)
            self.register_buffer(
                "bins", torch.linspace(self.vmin, self.vmax, self.num_bins, dtype=torch.float32)
            )

            self.encoder = _mlp(obs_dim, hidden_dim, latent_dim, simnorm_dim=simnorm_dim)

            # Permutation-invariant, PIECE-INVARIANT online physics context encoder over
            # non-tactile trailing lag/contact-error channels (last 14-D of 134-D obs) + act + symlog(r) + tactile
            # (eliminates duplicating the 10-D tactile slice already passed via `tactile`)
            self.ctx_obs_dim = 14 if int(obs_dim) >= 24 else min(14, int(obs_dim))
            ctx_in = self.ctx_obs_dim + act_dim + 1 + tactile_dim
            self.ctx_step_enc = nn.Sequential(
                nn.Linear(ctx_in, 128),
                nn.LayerNorm(128),
                nn.Mish(),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.Mish(),
            )
            self.ctx_proj = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.Mish(),
                nn.Linear(64, context_dim),
                nn.Tanh(),
            )
            # Auxiliary System-ID physics parameter decoder: [stiff-1, gain-1, rh_drift_cm, lh_drift_cm, damp-1]
            self.sysid_head = nn.Sequential(
                nn.Linear(context_dim, 64),
                nn.LayerNorm(64),
                nn.Mish(),
                nn.Linear(64, phys_dim),
            )

            zac_dim = latent_dim + act_dim + context_dim
            self.dynamics = _mlp(zac_dim, hidden_dim, latent_dim, simnorm_dim=simnorm_dim)
            # Two-Hot SymLog distributional reward head
            self.reward_head = _mlp(zac_dim, hidden_dim, num_bins)
            # Tactile force prediction head (10 fingertip contact sensors)
            self.tactile_head = _mlp(zac_dim, hidden_dim // 2, tactile_dim)
            # Distributional Q-value ensemble (E = num_q heads)
            self.q_heads = nn.ModuleList(
                [_mlp(zac_dim, hidden_dim, num_bins) for _ in range(num_q)]
            )
            # Context-conditioned prior policy head pi(z, c) -> (mean, log_std)
            self.policy_head = _mlp(latent_dim + context_dim, hidden_dim, 2 * act_dim)

            # Zero-init final reward/Q linear layers for calm initial value estimates
            nn.init.zeros_(self.reward_head[-1].weight)
            nn.init.zeros_(self.reward_head[-1].bias)
            for qh in self.q_heads:
                nn.init.zeros_(qh[-1].weight)
                nn.init.zeros_(qh[-1].bias)

        def _ensure_ctx(self, z: torch.Tensor, ctx: Optional[torch.Tensor]) -> torch.Tensor:
            if ctx is None:
                return torch.zeros(*z.shape[:-1], self.context_dim, device=z.device, dtype=z.dtype)
            if ctx.ndim == 1:
                return ctx.view(*([1] * (z.ndim - 1)), self.context_dim).expand(*z.shape[:-1], self.context_dim)
            if ctx.shape[0] == 1 and z.shape[0] > 1:
                return ctx.expand(z.shape[0], self.context_dim)
            return ctx

        def encode(self, obs: torch.Tensor) -> torch.Tensor:
            return self.encoder(obs)

        def encode_context(
            self,
            next_obs: torch.Tensor,
            act: torch.Tensor,
            reward: torch.Tensor,
            tactile: torch.Tensor,
        ) -> torch.Tensor:
            """Encode a window of transitions `(B, K, ...)` or `(K, ...)` into latent physics context `c`."""
            squeeze = next_obs.ndim == 2
            if squeeze:
                next_obs = next_obs.unsqueeze(0)
                act = act.unsqueeze(0)
                reward = reward.unsqueeze(0)
                tactile = tactile.unsqueeze(0)
            r_feat = symlog(reward).unsqueeze(-1)
            phys_obs = next_obs[..., -self.ctx_obs_dim :]
            x = torch.cat([phys_obs, act, r_feat, tactile], dim=-1)
            h = self.ctx_step_enc(x)  # (B, K, 64)
            h_mean = h.mean(dim=1)
            h_max = h.max(dim=1).values
            c = self.ctx_proj(torch.cat([h_mean, h_max], dim=-1))
            return c.squeeze(0) if squeeze else c

        def predict_sysid(self, ctx: torch.Tensor) -> torch.Tensor:
            return self.sysid_head(ctx)

        def next_latent(
            self, z: torch.Tensor, act: torch.Tensor, ctx: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            c = self._ensure_ctx(z, ctx)
            return self.dynamics(torch.cat([z, act, c], dim=-1))

        def two_hot(self, scalar: torch.Tensor) -> torch.Tensor:
            """Encode continuous scalar targets into two-hot SymLog distributions."""
            x = torch.clamp(symlog(scalar), self.vmin, self.vmax)
            bin_idx = torch.floor((x - self.vmin) / self.bin_size).long()
            bin_idx = torch.clamp(bin_idx, 0, self.num_bins - 2)
            bin_offset = (x - (self.vmin + bin_idx.float() * self.bin_size)) / self.bin_size
            bin_offset = torch.clamp(bin_offset, 0.0, 1.0)
            target = torch.zeros(*scalar.shape, self.num_bins, device=scalar.device, dtype=torch.float32)
            target.scatter_(-1, bin_idx.unsqueeze(-1), (1.0 - bin_offset).unsqueeze(-1))
            target.scatter_(-1, (bin_idx + 1).unsqueeze(-1), bin_offset.unsqueeze(-1))
            return target

        def two_hot_inv(self, logits: torch.Tensor) -> torch.Tensor:
            """Decode distributional logits back to continuous scalar expectation via symexp."""
            probs = F.softmax(logits, dim=-1)
            val = torch.sum(probs * self.bins, dim=-1)
            return symexp(val)

        def reward_logits(
            self, z: torch.Tensor, act: torch.Tensor, ctx: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            c = self._ensure_ctx(z, ctx)
            return self.reward_head(torch.cat([z, act, c], dim=-1))

        def predict_reward(
            self, z: torch.Tensor, act: torch.Tensor, ctx: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            return self.two_hot_inv(self.reward_logits(z, act, ctx))

        def predict_tactile(
            self, z: torch.Tensor, act: torch.Tensor, ctx: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            c = self._ensure_ctx(z, ctx)
            return F.softplus(self.tactile_head(torch.cat([z, act, c], dim=-1)))

        def q_logits(
            self, z: torch.Tensor, act: torch.Tensor, ctx: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            c = self._ensure_ctx(z, ctx)
            zac = torch.cat([z, act, c], dim=-1)
            return torch.stack([qh(zac) for qh in self.q_heads], dim=0)  # (E, B, num_bins)

        def q_values(
            self,
            z: torch.Tensor,
            act: torch.Tensor,
            reduce: str = "min2",
            ctx: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            logits = self.q_logits(z, act, ctx)
            qs = self.two_hot_inv(logits)  # (E, B)
            if reduce == "all":
                return qs
            if reduce == "mean":
                return qs.mean(dim=0)
            if reduce == "lcb":
                if qs.shape[0] >= 2:
                    return qs.mean(dim=0) - 0.5 * qs.std(dim=0)
                return qs[0]
            # Conservative TD-MPC2 subsample min of 2 heads (reduces overestimation bias)
            if qs.shape[0] >= 2:
                vals, _ = torch.topk(qs, k=2, dim=0, largest=False)
                return vals.mean(dim=0)
            return qs[0]

        def pi(
            self,
            z: torch.Tensor,
            deterministic: bool = False,
            ctx: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            c = self._ensure_ctx(z, ctx)
            out = self.policy_head(torch.cat([z, c], dim=-1))
            mu, log_std = out.chunk(2, dim=-1)
            log_std = torch.clamp(log_std, -4.0, 0.5)
            std = torch.exp(log_std)
            if deterministic:
                act = torch.tanh(mu)
                entropy = torch.zeros(z.shape[:-1], device=z.device)
            else:
                eps = torch.randn_like(mu)
                pre = mu + std * eps
                act = torch.tanh(pre)
                entropy = (0.5 + 0.5 * np.log(2.0 * np.pi) + log_std).sum(dim=-1)
            return act, entropy


class TDMPC2WorldModel:
    """Full PyTorch TD-MPC2 World Model (Distributional Q + Latent Dynamics + Tactile Force Head).

    Trained with:
      - Multi-step H-step latent consistency loss (`rho^h ||z_hat - sg(z_tgt)||^2`)
      - Two-Hot SymLog distributional reward cross-entropy loss
      - Two-Hot SymLog distributional TD-learning loss across a 5-head Q-ensemble + EMA target
      - 10-D fingertip tactile force prediction loss (`SmoothL1Loss`)
      - Prior policy gradient maximizing conservative ensemble Q + entropy bonus
    """

    def __init__(
        self,
        obs_dim: int = 134,
        act_dim: int = 16,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        tactile_dim: int = 10,
        context_dim: int = 16,
        phys_dim: int = 5,
        num_q: int = 5,
        num_bins: int = 51,
        gamma: float = 0.95,
        device: Optional[str] = None,
        seed: int = 7,
    ) -> None:
        if not HAS_TORCH:
            raise RuntimeError("TDMPC2WorldModel requires PyTorch (`pip install torch`).")
        torch.manual_seed(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.tactile_dim = int(tactile_dim)
        self.context_dim = int(context_dim)
        self.phys_dim = int(phys_dim)
        self.num_q = int(num_q)
        self.num_bins = int(num_bins)
        self.gamma = float(gamma)
        self.device = resolve_torch_device(device)

        self.net = _TDMPC2Net(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            tactile_dim=self.tactile_dim,
            context_dim=self.context_dim,
            phys_dim=self.phys_dim,
            num_q=self.num_q,
            num_bins=self.num_bins,
        ).to(self.device)
        self.target_net = copy.deepcopy(self.net).to(self.device)
        self.target_net.eval()

        self.obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        self.obs_std = np.ones(self.obs_dim, dtype=np.float32)
        self._norm_fitted = False

        wm_params = (
            list(self.net.encoder.parameters())
            + list(self.net.ctx_step_enc.parameters())
            + list(self.net.ctx_proj.parameters())
            + list(self.net.sysid_head.parameters())
            + list(self.net.dynamics.parameters())
            + list(self.net.reward_head.parameters())
            + list(self.net.tactile_head.parameters())
            + list(self.net.q_heads.parameters())
        )
        self._wm_opt = torch.optim.AdamW(wm_params, lr=1e-3, weight_decay=1e-4)
        self._pi_opt = torch.optim.AdamW(self.net.policy_head.parameters(), lr=5e-4, weight_decay=1e-4)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _norm_obs(self, obs: np.ndarray) -> torch.Tensor:
        arr = ((np.asarray(obs, dtype=np.float32) - self.obs_mean) / self.obs_std).astype(np.float32)
        return torch.from_numpy(arr).to(self.device)

    @_no_grad()
    def _update_target(self, tau: float = 0.02) -> None:
        for p_tgt, p in zip(self.target_net.parameters(), self.net.parameters()):
            p_tgt.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    @_no_grad()
    def encode(self, obs: np.ndarray) -> np.ndarray:
        self.net.eval()
        z = self.net.encode(self._norm_obs(obs))
        return z.cpu().numpy()

    @_no_grad()
    def predict_next(
        self, z: np.ndarray, act: np.ndarray, context: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        zt = torch.from_numpy(np.asarray(z, dtype=np.float32)).to(self.device)
        at = torch.from_numpy(np.asarray(act, dtype=np.float32)).to(self.device)
        ct = (
            torch.from_numpy(np.asarray(context, dtype=np.float32)).to(self.device)
            if context is not None
            else None
        )
        z_next = self.net.next_latent(zt, at, ct)
        r_pred = self.net.predict_reward(zt, at, ct)
        return z_next.cpu().numpy(), r_pred.cpu().numpy()

    @_no_grad()
    def predict_tactile(
        self, obs: np.ndarray, act: np.ndarray, context: Optional[np.ndarray] = None
    ) -> np.ndarray:
        self.net.eval()
        z = self.net.encode(self._norm_obs(obs))
        at = torch.from_numpy(np.asarray(act, dtype=np.float32)).to(self.device)
        ct = (
            torch.from_numpy(np.asarray(context, dtype=np.float32)).to(self.device)
            if context is not None
            else None
        )
        return self.net.predict_tactile(z, at, ct).cpu().numpy()

    @_no_grad()
    def infer_context(
        self,
        next_obs: np.ndarray,
        act: np.ndarray,
        reward: np.ndarray,
        tactile: np.ndarray,
    ) -> np.ndarray:
        """Infer latent physics/system-ID context `c` from online tactile & proprioceptive transitions."""
        if len(next_obs) == 0:
            return np.zeros(self.context_dim, dtype=np.float32)
        self.net.eval()
        no_t = self._norm_obs(next_obs)
        a_t = torch.from_numpy(np.asarray(act, dtype=np.float32)).to(self.device)
        r_t = torch.from_numpy(np.asarray(reward, dtype=np.float32).reshape(-1)).to(self.device)
        tac_t = torch.from_numpy(np.asarray(tactile, dtype=np.float32)).to(self.device)
        c = self.net.encode_context(no_t, a_t, r_t, tac_t)
        return c.cpu().numpy().astype(np.float32)

    @_no_grad()
    def predict_physics(self, context: np.ndarray) -> Dict[str, float]:
        """Decode latent context `c` into interpretable physical mismatch estimates."""
        self.net.eval()
        ct = torch.from_numpy(np.asarray(context, dtype=np.float32).reshape(1, -1)).to(self.device)
        p = self.net.predict_sysid(ct).squeeze(0).cpu().numpy()
        return {
            "key_stiff_scale": float(1.0 + p[0]),
            "act_gain_scale": float(1.0 + p[1]),
            "rh_drift_mm": float(p[2] * 10.0),
            "lh_drift_mm": float(p[3] * 10.0),
            "key_damp_scale": float(1.0 + p[4]),
        }

    def adapt_context(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        next_obs: np.ndarray,
        reward: np.ndarray,
        tactile: np.ndarray,
        init_context: Optional[np.ndarray] = None,
        steps: int = 25,
        lr: float = 0.05,
    ) -> np.ndarray:
        """Test-Time Latent Context Adaptation (TTCA): refine `c` on real target transitions."""
        if len(obs) == 0:
            return np.zeros(self.context_dim, dtype=np.float32)
        if init_context is None:
            init_context = self.infer_context(next_obs, act, reward, tactile)
        self.net.eval()
        obs_t = self._norm_obs(obs)
        next_t = self._norm_obs(next_obs)
        act_t = torch.from_numpy(np.asarray(act, dtype=np.float32)).to(self.device)
        rew_t = torch.from_numpy(np.asarray(reward, dtype=np.float32).reshape(-1)).to(self.device)
        tac_t = torch.from_numpy(np.asarray(tactile, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            z = self.net.encode(obs_t)
            z_next_tgt = self.net.encode(next_t)
            r_two_hot = self.net.two_hot(rew_t)
        c_raw = torch.atanh(
            torch.clamp(
                torch.from_numpy(np.asarray(init_context, dtype=np.float32)).to(self.device),
                -0.98,
                0.98,
            )
        ).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([c_raw], lr=lr)
        for _ in range(max(1, int(steps))):
            c = torch.tanh(c_raw)
            z_pred = self.net.next_latent(z, act_t, c)
            r_logits = self.net.reward_logits(z, act_t, c)
            tac_pred = self.net.predict_tactile(z, act_t, c)
            loss = (
                10.0 * F.mse_loss(z_pred, z_next_tgt)
                + 1.0 * (-(r_two_hot * F.log_softmax(r_logits, dim=-1)).sum(dim=-1).mean())
                + 2.0 * F.smooth_l1_loss(tac_pred, tac_t)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return torch.tanh(c_raw).detach().cpu().numpy().astype(np.float32)

    @_no_grad()
    def act_prior(
        self, obs: np.ndarray, context: Optional[np.ndarray] = None, deterministic: bool = True
    ) -> np.ndarray:
        """Query the context-conditioned prior policy `pi_theta(z, c)` directly."""
        self.net.eval()
        z = self.net.encode(self._norm_obs(obs[None, :]))
        ct = (
            torch.from_numpy(np.asarray(context, dtype=np.float32)).to(self.device)
            if context is not None
            else None
        )
        act, _ = self.net.pi(z, deterministic=deterministic, ctx=ct)
        return act.squeeze(0).cpu().numpy().astype(np.float32)

    def fit(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        next_obs: np.ndarray,
        reward: np.ndarray,
        tactile: Optional[np.ndarray] = None,
        done: Optional[np.ndarray] = None,
        episode_id: Optional[np.ndarray] = None,
        context_group_id: Optional[np.ndarray] = None,
        phys_params: Optional[np.ndarray] = None,
        context_window: int = 24,
        horizon: int = 3,
        epochs: int = 40,
        batch_size: int = 128,
        lr: float = 1e-3,
        rho: float = 0.65,
        update_norm: Optional[bool] = None,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Train encoder, online tactile context encoder, dynamics, distributional R/Q, tactile & prior."""
        torch.manual_seed(seed)
        rng_np = np.random.default_rng(seed)
        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.float32)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        reward = np.asarray(reward, dtype=np.float32).reshape(-1)
        n = len(obs)
        if tactile is None:
            tactile = np.zeros((n, self.tactile_dim), dtype=np.float32)
        else:
            tactile = np.asarray(tactile, dtype=np.float32).reshape(n, self.tactile_dim)
        if done is None:
            done_arr = np.zeros(n, dtype=np.float32)
        else:
            done_arr = np.asarray(done, dtype=np.float32).reshape(-1)
        if episode_id is None:
            ep_ids = np.zeros(n, dtype=np.int32)
        else:
            ep_ids = np.asarray(episode_id, dtype=np.int32).reshape(-1)
        has_phys = phys_params is not None
        if has_phys:
            phys_arr = np.asarray(phys_params, dtype=np.float32).reshape(n, self.phys_dim)
            phys_t = torch.from_numpy(phys_arr).to(self.device)
        else:
            phys_t = None

        # Precompute index tables per episode and per multi-probe physics context group
        ep_to_indices: Dict[int, np.ndarray] = {}
        for eid in np.unique(ep_ids):
            ep_to_indices[int(eid)] = np.where(ep_ids == eid)[0]
        if context_group_id is not None:
            cg_ids = np.asarray(context_group_id, dtype=np.int32).reshape(-1)
            cg_to_indices: Dict[int, np.ndarray] = {}
            for gid in np.unique(cg_ids):
                cg_to_indices[int(gid)] = np.where(cg_ids == gid)[0]
        else:
            cg_ids = ep_ids
            cg_to_indices = ep_to_indices
        # Compute per-episode total returns for episode-level advantage weighting of pi(z, c)
        ep_ret_map: Dict[int, float] = {
            eid: float(np.sum(reward[idxs])) for eid, idxs in ep_to_indices.items()
        }
        ep_returns = np.array([ep_ret_map[int(e)] for e in ep_ids], dtype=np.float32)
        ep_ret_t = torch.from_numpy(ep_returns).to(self.device)

        # Preserve pretrained feature scaling during online fine-tuning unless explicitly updated
        do_norm = (not self._norm_fitted) if update_norm is None else bool(update_norm)
        if do_norm:
            self.obs_mean = obs.mean(axis=0).astype(np.float32)
            self.obs_std = np.maximum(obs.std(axis=0), 1e-3).astype(np.float32)
            self._norm_fitted = True

        obs_t = self._norm_obs(obs)
        next_t = self._norm_obs(next_obs)
        act_t = torch.from_numpy(act).to(self.device)
        rew_t = torch.from_numpy(reward).to(self.device)
        tac_t = torch.from_numpy(tactile).to(self.device)
        done_t = torch.from_numpy(done_arr).to(self.device)

        # Build valid H-step sequence start indices within episode boundaries
        h_steps = max(1, min(int(horizon), max(1, n // 4)))
        valid_starts: List[int] = []
        for i in range(n - h_steps + 1):
            if ep_ids[i] == ep_ids[i + h_steps - 1]:
                valid_starts.append(i)
        if not valid_starts:
            h_steps = 1
            valid_starts = list(range(n))
        starts_np = np.asarray(valid_starts, dtype=np.int64)
        k_ctx = max(4, min(int(context_window), max(4, n)))

        for pg in self._wm_opt.param_groups:
            pg["lr"] = lr
        for pg in self._pi_opt.param_groups:
            pg["lr"] = lr * 0.5

        self.net.train()
        stats = {
            "dyn_mse": 0.0,
            "rew_ce": 0.0,
            "rew_mse": 0.0,
            "q_ce": 0.0,
            "tactile_loss": 0.0,
            "sysid_loss": 0.0,
            "pi_loss": 0.0,
        }

        for _ in range(epochs):
            perm_np = rng_np.permutation(starts_np)
            d_acc = rce_acc = rmse_acc = q_acc = t_acc = sid_acc = pi_acc = 0.0
            nb = 0
            for s in range(0, len(perm_np), batch_size):
                idx0_np = perm_np[s : s + batch_size]
                bs = len(idx0_np)
                # Sample K context transitions from multi-probe regime pool (70%) or single episode (30%).
                # Causal, like test time (context comes from earlier rollouts): other episodes of the
                # same physics group, plus only steps *before* i0 of the current episode, so the
                # context never contains the transitions being predicted.
                ctx_idx_np = np.empty((bs, k_ctx), dtype=np.int64)
                for bi, i0 in enumerate(idx0_np):
                    ep0 = int(ep_ids[i0])
                    g_pool = np.asarray(cg_to_indices[int(cg_ids[i0])])
                    e_pool = np.asarray(ep_to_indices[ep0])
                    g_pool = g_pool[(ep_ids[g_pool] != ep0) | (g_pool < i0)]
                    e_pool = e_pool[e_pool < i0]
                    pool = g_pool if (len(g_pool) > len(e_pool) and rng_np.random() < 0.70) else e_pool
                    if len(pool) == 0:
                        pool = g_pool
                    if len(pool) == 0:
                        # First step of a single-episode group: no past exists; use the episode's
                        # transitions outside the predicted window.
                        full = np.asarray(ep_to_indices[ep0])
                        pool = full[(full < i0) | (full >= i0 + h_steps)]
                        if len(pool) == 0:
                            pool = full
                    ctx_idx_np[bi] = rng_np.choice(pool, size=k_ctx, replace=(len(pool) < k_ctx))

                idx0 = torch.from_numpy(idx0_np).to(self.device)
                ctx_idx = torch.from_numpy(ctx_idx_np).to(self.device)

                c = self.net.encode_context(
                    next_t[ctx_idx], act_t[ctx_idx], rew_t[ctx_idx], tac_t[ctx_idx]
                )  # (B, context_dim)
                z = self.net.encode(obs_t[idx0])
                zs_for_pi: List[torch.Tensor] = [z.detach()]

                dyn_loss = torch.tensor(0.0, device=self.device)
                rew_loss = torch.tensor(0.0, device=self.device)
                rew_mse = torch.tensor(0.0, device=self.device)
                q_loss = torch.tensor(0.0, device=self.device)
                tac_loss = torch.tensor(0.0, device=self.device)

                for h in range(h_steps):
                    ih = idx0 + h
                    ah = act_t[ih]
                    rh = rew_t[ih]
                    dh = done_t[ih]
                    th = tac_t[ih]
                    w_h = rho**h

                    with torch.no_grad():
                        z_next_tgt = self.net.encode(next_t[ih])
                        c_det = c.detach()
                        a_next, _ = self.net.pi(z_next_tgt, deterministic=False, ctx=c_det)
                        q_next = self.target_net.q_values(z_next_tgt, a_next, reduce="min2", ctx=c_det)
                        td_target = rh + self.gamma * (1.0 - dh) * q_next
                        td_two_hot = self.net.two_hot(td_target)
                        r_two_hot = self.net.two_hot(rh)

                    z_next_pred = self.net.next_latent(z, ah, c)
                    r_logits = self.net.reward_logits(z, ah, c)
                    q_logits = self.net.q_logits(z, ah, c)  # (E, B, num_bins)
                    tac_pred = self.net.predict_tactile(z, ah, c)

                    dyn_loss = dyn_loss + w_h * F.mse_loss(z_next_pred, z_next_tgt)
                    rew_loss = rew_loss + w_h * (-(r_two_hot * F.log_softmax(r_logits, dim=-1)).sum(dim=-1).mean())
                    rew_mse = rew_mse + w_h * F.mse_loss(self.net.two_hot_inv(r_logits), rh)
                    q_ce_h = -(td_two_hot.unsqueeze(0) * F.log_softmax(q_logits, dim=-1)).sum(dim=-1).mean()
                    q_loss = q_loss + w_h * q_ce_h
                    tac_loss = tac_loss + w_h * F.smooth_l1_loss(tac_pred, th)

                    z = z_next_pred
                    zs_for_pi.append(z.detach())

                if phys_t is not None:
                    sysid_pred = self.net.predict_sysid(c)
                    sysid_loss = F.smooth_l1_loss(sysid_pred, phys_t[idx0])
                else:
                    sysid_loss = torch.tensor(0.0, device=self.device)

                # Conservative Q-Learning (CQL) OOD regularizer: prevents Q-heads from
                # hallucinating inflated values on unvisited boundary actions (e.g. dz=+1.0)
                a_ood = torch.empty_like(act_t[idx0]).uniform_(-1.0, 1.0)
                q_ood_all = self.net.q_values(zs_for_pi[0], a_ood, reduce="all", ctx=c.detach())
                q_in_all = self.net.q_values(zs_for_pi[0], act_t[idx0], reduce="all", ctx=c.detach())
                cql_loss = F.relu(q_ood_all - q_in_all.detach() + 0.25).mean()

                total_wm = (
                    10.0 * dyn_loss
                    + 1.0 * rew_loss
                    + 0.5 * q_loss
                    + 1.5 * tac_loss
                    + 4.0 * sysid_loss
                    + 0.15 * cql_loss
                )
                self._wm_opt.zero_grad(set_to_none=True)
                total_wm.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
                self._wm_opt.step()

                # Horizon-wide context-conditioned policy prior update (h = 0..H-1, rho^h weighted)
                c_det = c.detach()
                pi_loss = torch.tensor(0.0, device=self.device)
                w_sum = 0.0
                for h in range(h_steps):
                    ih = idx0 + h
                    zh_det = zs_for_pi[h]
                    wh = rho**h
                    a_pih, enth = self.net.pi(zh_det, deterministic=False, ctx=c_det)
                    q_pih = self.net.q_values(zh_det, a_pih, reduce="lcb", ctx=c_det)
                    with torch.no_grad():
                        q_data = self.net.q_values(zh_det, act_t[ih], reduce="mean", ctx=c_det)
                        r_ep_b = ep_ret_t[ih]
                        r_norm = (r_ep_b - r_ep_b.mean()) / (r_ep_b.std() + 1e-3)
                        adv = 0.4 * (q_data - q_data.mean()) + 1.0 * r_norm
                        w_awbc = torch.clamp(torch.exp(1.5 * adv), 0.02, 10.0)
                        w_awbc = w_awbc / (w_awbc.mean() + 1e-6)
                    bc_h = (w_awbc * ((a_pih - act_t[ih]) ** 2).mean(dim=-1)).mean()
                    pi_loss = pi_loss + wh * (-0.05 * q_pih.mean() + 4.0 * bc_h - 5e-4 * enth.mean())
                    w_sum += wh
                pi_loss = pi_loss / max(w_sum, 1e-6)
                self._pi_opt.zero_grad(set_to_none=True)
                pi_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.policy_head.parameters(), 5.0)
                self._pi_opt.step()

                self._update_target(tau=0.02)

                d_acc += float(dyn_loss.item())
                rce_acc += float(rew_loss.item())
                rmse_acc += float(rew_mse.item())
                q_acc += float(q_loss.item())
                t_acc += float(tac_loss.item())
                sid_acc += float(sysid_loss.item())
                pi_acc += float(pi_loss.item())
                nb += 1

            denom = max(1, nb)
            stats = {
                "dyn_mse": d_acc / denom,
                "rew_ce": rce_acc / denom,
                "rew_mse": rmse_acc / denom,
                "q_ce": q_acc / denom,
                "tactile_loss": t_acc / denom,
                "sysid_loss": sid_acc / denom,
                "pi_loss": pi_acc / denom,
            }

        self.net.eval()
        return stats

    def save(self, path: str) -> None:
        payload = {
            "arch": "TDMPC2WorldModel",
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "tactile_dim": self.tactile_dim,
            "context_dim": self.context_dim,
            "phys_dim": self.phys_dim,
            "num_q": self.num_q,
            "num_bins": self.num_bins,
            "gamma": self.gamma,
            "obs_mean": self.obs_mean,
            "obs_std": self.obs_std,
            "net_state": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "target_state": {k: v.cpu() for k, v in self.target_net.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "TDMPC2WorldModel":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load TDMPC2WorldModel checkpoints.")
        payload = safe_torch_load(path)
        wm = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            latent_dim=int(payload["latent_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
            tactile_dim=int(payload.get("tactile_dim", 10)),
            context_dim=int(payload.get("context_dim", 16)),
            phys_dim=int(payload.get("phys_dim", 5)),
            num_q=int(payload.get("num_q", 5)),
            num_bins=int(payload.get("num_bins", 51)),
            gamma=float(payload.get("gamma", 0.95)),
            device=device,
        )
        wm.obs_mean = np.asarray(payload["obs_mean"], dtype=np.float32)
        wm.obs_std = np.asarray(payload["obs_std"], dtype=np.float32)
        wm._norm_fitted = True
        wm.net.load_state_dict(payload["net_state"])
        wm.target_net.load_state_dict(payload["target_state"])
        wm.net.to(wm.device).eval()
        wm.target_net.to(wm.device).eval()
        return wm


class TDMPC2Planner:
    """TD-MPC2 Multi-Iteration MPPI Planner with Policy Prior & Terminal Distributional Q."""

    def __init__(
        self,
        world_model: TDMPC2WorldModel,
        horizon: int = 4,
        num_samples: int = 128,
        num_pi_trajs: int = 16,
        num_iters: int = 3,
        temperature: float = 2.5,
        action_std: float = 0.25,
        min_std: float = 0.05,
        action_penalty: float = 0.005,
        terminal_q_weight: float = 0.35,
        trust_radius: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.wm = world_model
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_pi_trajs = min(int(num_pi_trajs), self.num_samples - 2)
        self.num_iters = max(1, int(num_iters))
        self.temperature = float(temperature)
        self.action_std = float(action_std)
        self.min_std = float(min_std)
        self.action_penalty = float(action_penalty)
        self.terminal_q_weight = float(terminal_q_weight)
        self.trust_radius = float(trust_radius)
        self.seed = int(seed)
        self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.mean_plan = np.zeros((self.horizon, self.wm.act_dim), dtype=np.float32)
        self.anchor = np.zeros(self.wm.act_dim, dtype=np.float32)
        self.context = np.zeros(self.wm.context_dim, dtype=np.float32)
        self._ctx_buf: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
        self._ctx_window = 32

    def reset(self, keep_context: bool = True) -> None:
        self.mean_plan[:] = self.anchor[None, :]
        if not keep_context:
            self.context[:] = 0.0
            self.anchor[:] = 0.0
            self._ctx_buf.clear()

    def set_anchor(self, anchor: np.ndarray) -> None:
        """Set calibrated hardware equilibrium anchor so MPPI never collapses to uncalibrated 0 on rest frames."""
        self.anchor = np.clip(
            np.asarray(anchor, dtype=np.float32).reshape(self.wm.act_dim), -1.0, 1.0
        ).copy()
        self.mean_plan[:] = self.anchor[None, :]

    def set_context(self, context: np.ndarray) -> None:
        self.context = np.asarray(context, dtype=np.float32).reshape(self.wm.context_dim).copy()

    def observe_transition(
        self, next_obs: np.ndarray, act: np.ndarray, reward: float, tactile: np.ndarray, blend: float = 0.35
    ) -> np.ndarray:
        """Online mid-episode tactile context update from the latest transition."""
        self._ctx_buf.append(
            (
                np.asarray(next_obs, dtype=np.float32),
                np.asarray(act, dtype=np.float32),
                float(reward),
                np.asarray(tactile, dtype=np.float32),
            )
        )
        if len(self._ctx_buf) > self._ctx_window:
            self._ctx_buf.pop(0)
        if len(self._ctx_buf) >= 4:
            nos = np.stack([x[0] for x in self._ctx_buf])
            acts = np.stack([x[1] for x in self._ctx_buf])
            rews = np.array([x[2] for x in self._ctx_buf], dtype=np.float32)
            tacs = np.stack([x[3] for x in self._ctx_buf])
            c_new = self.wm.infer_context(nos, acts, rews, tacs)
            self.context = ((1.0 - blend) * self.context + blend * c_new).astype(np.float32)
        return self.context

    @_no_grad()
    def plan(self, obs: np.ndarray) -> np.ndarray:
        """Run context-conditioned multi-iteration TD-MPC2 MPPI in latent space."""
        dev = self.wm.device
        net = self.wm.net
        net.eval()

        z0 = net.encode(self.wm._norm_obs(obs[None, :]))  # (1, D)
        ctx_t = torch.from_numpy(self.context).to(dev)
        H = self.horizon
        A = self.wm.act_dim

        # 1) Roll out learned context-conditioned prior policy pi(z, c) trajectories
        pi_actions = torch.zeros((self.num_pi_trajs, H, A), device=dev, dtype=torch.float32)
        if self.num_pi_trajs > 0:
            z_pi = z0.repeat(self.num_pi_trajs, 1)
            for h in range(H):
                a_h, _ = net.pi(z_pi, deterministic=(h == 0), ctx=ctx_t)
                pi_actions[:, h, :] = a_h
                z_pi = net.next_latent(z_pi, a_h, ctx_t)

        mean = torch.from_numpy(self.mean_plan).to(dev)
        anchor_t = torch.from_numpy(self.anchor).to(dev)
        std = torch.full((H, A), self.action_std, device=dev, dtype=torch.float32)
        n_gauss = self.num_samples - self.num_pi_trajs
        lo_t = (
            torch.clamp(anchor_t - self.trust_radius, -1.0, 1.0)
            if self.trust_radius > 0.0
            else torch.full((A,), -1.0, device=dev, dtype=torch.float32)
        )
        hi_t = (
            torch.clamp(anchor_t + self.trust_radius, -1.0, 1.0)
            if self.trust_radius > 0.0
            else torch.full((A,), 1.0, device=dev, dtype=torch.float32)
        )
        if self.num_pi_trajs > 0 and self.trust_radius > 0.0:
            pi_actions = torch.clamp(pi_actions, lo_t, hi_t)

        for _ in range(self.num_iters):
            noise = torch.randn((n_gauss, H, A), generator=self._gen, device="cpu").to(dev) * std.unsqueeze(0)
            gauss_cands = torch.clamp(mean.unsqueeze(0) + noise, lo_t, hi_t)
            gauss_cands[0] = anchor_t.unsqueeze(0).expand(H, A)  # calibrated hardware equilibrium anchor
            if n_gauss > 1:
                gauss_cands[1] = torch.clamp(mean, lo_t, hi_t)  # preserve unperturbed warm-start trajectory
            cands = torch.cat([pi_actions, gauss_cands], dim=0) if self.num_pi_trajs > 0 else gauss_cands

            z = z0.repeat(cands.shape[0], 1)
            returns = torch.zeros(cands.shape[0], device=dev, dtype=torch.float32)
            discount = 1.0
            for h in range(H):
                ah = cands[:, h, :]
                r_hat = net.predict_reward(z, ah, ctx_t)
                diff = ah - anchor_t.unsqueeze(0)
                reg = self.action_penalty * (diff * diff).sum(dim=-1)
                returns = returns + discount * (r_hat - reg)
                z = net.next_latent(z, ah, ctx_t)
                discount *= self.wm.gamma

            # Pessimistic terminal Q-value bootstrap at z_H using prior policy pi(z_H, c)
            if self.terminal_q_weight > 0.0:
                a_term, _ = net.pi(z, deterministic=True, ctx=ctx_t)
                q_term = net.q_values(z, a_term, reduce="lcb", ctx=ctx_t)
                returns = returns + discount * self.terminal_q_weight * q_term

            # Top-k elite softmax MPPI update
            k_elite = max(8, cands.shape[0] // 4)
            top_vals, top_idx = torch.topk(returns, k=k_elite)
            elites = cands[top_idx]
            w = F.softmax(self.temperature * (top_vals - top_vals.max()), dim=0)
            mean = torch.sum(w.view(-1, 1, 1) * elites, dim=0)
            var = torch.sum(w.view(-1, 1, 1) * (elites - mean.unsqueeze(0)) ** 2, dim=0)
            std = torch.clamp(torch.sqrt(var + 1e-6), self.min_std, self.action_std)

        plan_np = torch.clamp(mean, -1.0, 1.0).cpu().numpy().astype(np.float32)
        self.mean_plan[:-1] = plan_np[1:]
        self.mean_plan[-1] = self.anchor
        return plan_np[0]
