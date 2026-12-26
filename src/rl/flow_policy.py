"""Conditional Flow Matching (OT-CFM) Generalist Policies (PyTorch & NumPy).

Provides two tiers of Optimal-Transport Conditional Flow Matching (Lipman et al.,
ICLR 2023; OmniPianist, Chen et al., 2025; Pi0 / ACT action chunking):

1. `ActionChunkFlowTransformer` (PyTorch, MPS/CUDA/CPU):
   - DiT-style AdaLN-Zero Transformer velocity network predicting coherent
     `H`-step bimanual action chunks `A_{t:t+H} ∈ R^{H × act_dim}` from
     translation-invariant hand-centric observations `o_t`.
   - Logit-normal flow-time sampling, near-horizon weighted OT-CFM objective,
     EMA weights, Midpoint RK2 ODE integration, and `ActionChunkController`
     with receding-horizon execution & ACT-style temporal ensembling to
     eliminate 1-step covariate shift.
2. `ConditionalFlowMatchingPolicy` (pure NumPy fallback):
   - Fast zero-dependency 3-layer residual MLP with analytical backprop + AdamW.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.checkpoint import safe_torch_load

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


def _no_grad():
    """Decorator equivalent to `@torch.no_grad()` that stays safe when PyTorch is absent."""
    if HAS_TORCH:
        return torch.no_grad()
    return lambda fn: fn


def resolve_torch_device(device: Optional[str] = None) -> "torch.device":
    """Pick the best available PyTorch compute device (CUDA -> MPS -> CPU)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed. Run `pip install torch`.")
    if device is not None and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _time_embed(tau: np.ndarray, dim: int = 16) -> np.ndarray:
    """Sinusoidal flow-time embedding for tau in [0, 1]."""
    half = dim // 2
    freqs = np.exp(np.linspace(0.0, np.log(50.0), half, dtype=np.float32))
    ang = tau[:, None] * freqs[None, :] * (2.0 * np.pi)
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def build_action_chunks(
    obs: np.ndarray,
    act: np.ndarray,
    piece_id: Optional[np.ndarray] = None,
    chunk_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble `(obs_t, act_{t:t+H})` training chunks without crossing piece boundaries."""
    obs = np.asarray(obs, dtype=np.float32)
    act = np.asarray(act, dtype=np.float32)
    n = len(obs)
    h = max(1, int(chunk_size))
    if h == 1:
        return obs, act[:, None, :]

    if piece_id is None:
        pids = np.zeros(n, dtype=np.int32)
    else:
        pids = np.asarray(piece_id, dtype=np.int32)

    obs_list: List[np.ndarray] = []
    chunk_list: List[np.ndarray] = []
    # For each contiguous piece segment, build chunks with edge padding at piece end
    # so final notes of every piece are still well-represented.
    start = 0
    while start < n:
        end = start + 1
        while end < n and pids[end] == pids[start]:
            end += 1
        seg_len = end - start
        if seg_len >= 1:
            seg_o = obs[start:end]
            seg_a = act[start:end]
            # Pad tail by repeating the final settled action
            pad_a = np.concatenate([seg_a, np.repeat(seg_a[-1:], h - 1, axis=0)], axis=0)
            idx = np.arange(seg_len)[:, None] + np.arange(h)[None, :]
            obs_list.append(seg_o)
            chunk_list.append(pad_a[idx])
        start = end

    return np.concatenate(obs_list, axis=0), np.concatenate(chunk_list, axis=0)


def build_anchored_chunks(
    obs: np.ndarray,
    act_world: np.ndarray,
    anchor_x: np.ndarray,
    mirror_sign: np.ndarray,
    stream_id: Optional[np.ndarray] = None,
    chunk_size: int = 12,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble anchor-consistent single-hand `(obs_t, act_chunk_{t:t+H})` pairs.

    Every step `h in [0..H-1]` inside a chunk expresses its lateral gantry X target
    relative to the SINGLE chunk-start anchor `anchor_x[t]`:
        `act_chunk[h, 0] = mirror_sign[t] * (act_world[t+h, 0] - anchor_x[t])`
    Eliminates mid-chunk anchor teleportation when notes release during the horizon.
    """
    obs = np.asarray(obs, dtype=np.float32)
    act_world = np.asarray(act_world, dtype=np.float32)
    anchor_x = np.asarray(anchor_x, dtype=np.float32).reshape(-1)
    mirror_sign = np.asarray(mirror_sign, dtype=np.float32).reshape(-1)
    n = len(obs)
    h = max(1, int(chunk_size))
    st = max(1, int(stride))
    sids = np.zeros(n, dtype=np.int32) if stream_id is None else np.asarray(stream_id, dtype=np.int32)

    obs_list: List[np.ndarray] = []
    chunk_list: List[np.ndarray] = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and sids[end] == sids[start]:
            end += 1
        seg_len = end - start
        if seg_len >= 1:
            seg_o = obs[start:end]
            seg_a = act_world[start:end]
            seg_anc = anchor_x[start:end]
            seg_sgn = mirror_sign[start:end]
            pad_a = np.concatenate([seg_a, np.repeat(seg_a[-1:], h - 1, axis=0)], axis=0)
            starts = np.arange(0, seg_len, st)
            idx = starts[:, None] + np.arange(h)[None, :]
            chunks = pad_a[idx].copy()  # (len(starts), H, 25)
            chunks[:, :, 0] = seg_sgn[starts, None] * (chunks[:, :, 0] - seg_anc[starts, None])
            obs_list.append(seg_o[starts])
            chunk_list.append(chunks)
        start = end

    return np.concatenate(obs_list, axis=0), np.concatenate(chunk_list, axis=0)


# ======================================================================
# 1. Pure-NumPy 1-Step OT-CFM Baseline (Zero-Dependency Fallback)
# ======================================================================


class ConditionalFlowMatchingPolicy:
    """3-layer residual tanh Conditional Flow Matching velocity network in NumPy."""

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
        rng: Optional[np.random.Generator] = None,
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


# ======================================================================
# 2. PyTorch Action-Chunking Flow Matching Transformer (DiT / AdaLN-Zero)
# ======================================================================

if HAS_TORCH:

    class _SinusoidalTimeEmbedding(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = int(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, tau: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            freqs = torch.exp(
                torch.linspace(0.0, math.log(100.0), half, device=tau.device, dtype=tau.dtype)
            )
            ang = tau[:, None] * freqs[None, :] * (2.0 * math.pi)
            emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
            if emb.shape[-1] < self.dim:
                emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
            return self.mlp(emb)

    class _AdaLNTransformerBlock(nn.Module):
        """Diffusion Transformer (DiT) block with AdaLN-Zero & Flash/MPS SDPA."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
            super().__init__()
            assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
            self.n_heads = int(n_heads)
            self.head_dim = int(d_model) // int(n_heads)
            self.attn_drop = float(dropout)
            self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.proj_drop = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )
            self.ada_ln = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, 6 * d_model),
            )
            # Zero-init final modulation layer (DiT AdaLN-Zero) for stable deep training
            nn.init.zeros_(self.ada_ln[1].weight)
            nn.init.zeros_(self.ada_ln[1].bias)

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            B, H, D = x.shape
            shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).chunk(6, dim=-1)
            h1 = self.norm1(x) * (1.0 + scale1[:, None, :]) + shift1[:, None, :]
            qkv = self.qkv(h1).view(B, H, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop if self.training else 0.0
            )
            attn_out = self.proj_drop(self.proj(attn_out.transpose(1, 2).reshape(B, H, D)))
            x = x + gate1[:, None, :] * attn_out

            h2 = self.norm2(x) * (1.0 + scale2[:, None, :]) + shift2[:, None, :]
            x = x + gate2[:, None, :] * self.ffn(h2)
            return x

    class _FlowTransformerNet(nn.Module):
        """Conditional Flow Matching Transformer predicting H-step action velocity chunks."""

        def __init__(
            self,
            obs_dim: int,
            act_dim: int,
            chunk_size: int = 8,
            d_model: int = 256,
            n_heads: int = 4,
            n_layers: int = 4,
            dropout: float = 0.05,
        ) -> None:
            super().__init__()
            self.obs_dim = int(obs_dim)
            self.act_dim = int(act_dim)
            self.chunk_size = int(chunk_size)
            self.d_model = int(d_model)

            self.obs_enc = nn.Sequential(
                nn.Linear(obs_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
            )
            self.time_emb = _SinusoidalTimeEmbedding(d_model)
            self.act_in = nn.Linear(act_dim, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

            self.blocks = nn.ModuleList(
                [_AdaLNTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
            )
            self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
            self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
            self.out_head = nn.Linear(d_model, act_dim)
            nn.init.zeros_(self.final_ada[1].weight)
            nn.init.zeros_(self.final_ada[1].bias)
            nn.init.zeros_(self.out_head.weight)
            nn.init.zeros_(self.out_head.bias)

        def forward(
            self,
            obs_norm: torch.Tensor,
            a_tau: torch.Tensor,
            tau: torch.Tensor,
        ) -> torch.Tensor:
            """Predict velocity field `v_theta(a_tau, tau, obs)` of shape `(B, H, act_dim)`."""
            cond = self.obs_enc(obs_norm) + self.time_emb(tau)
            h = a_tau.shape[1]
            x = self.act_in(a_tau) + self.pos_emb[:, :h, :]
            for blk in self.blocks:
                x = blk(x, cond)
            shift, scale = self.final_ada(cond).chunk(2, dim=-1)
            x = self.final_norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
            return self.out_head(x)


class ActionChunkFlowTransformer:
    """PyTorch Action-Chunking OT-CFM Transformer Generalist (MPS / CUDA / CPU).

    Trains a DiT-style Transformer velocity field over `H`-step bimanual action
    chunks with logit-normal flow-time sampling, horizon decay weighting, AdamW,
    cosine LR schedule, and EMA inference weights.
    """

    def __init__(
        self,
        obs_dim: int = 130,
        act_dim: int = 50,
        chunk_size: int = 8,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.05,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        if not HAS_TORCH:
            raise RuntimeError("ActionChunkFlowTransformer requires PyTorch (`pip install torch`).")
        torch.manual_seed(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.chunk_size = int(chunk_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.device = resolve_torch_device(device)

        self.net = _FlowTransformerNet(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            chunk_size=self.chunk_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)
        self.ema_net = copy.deepcopy(self.net).to(self.device)
        self.ema_net.eval()

        self.obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        self.obs_std = np.ones(self.obs_dim, dtype=np.float32)
        self.act_mean = np.zeros(self.act_dim, dtype=np.float32)
        self.act_std = np.ones(self.act_dim, dtype=np.float32)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def fit_normalizers(self, obs: np.ndarray, act: np.ndarray) -> None:
        self.obs_mean = obs.mean(axis=0).astype(np.float32)
        self.obs_std = np.maximum(obs.std(axis=0), 1e-3).astype(np.float32)
        flat_a = act.reshape(-1, self.act_dim)
        self.act_mean = flat_a.mean(axis=0).astype(np.float32)
        self.act_std = np.maximum(flat_a.std(axis=0), 1e-3).astype(np.float32)

    @_no_grad()
    def _update_ema(self, decay: float = 0.995) -> None:
        for p_ema, p in zip(self.ema_net.parameters(), self.net.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def train_cfm(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        piece_id: Optional[np.ndarray] = None,
        epochs: int = 120,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        ema_decay: float = 0.992,
        horizon_decay: float = 0.08,
        obs_noise_std: float = 0.03,
        gantry_loss_weight: float = 2.5,
        obs_val: Optional[np.ndarray] = None,
        act_val: Optional[np.ndarray] = None,
        resume: bool = False,
        streaming: Optional[bool] = None,
        max_device_chunks: int = 200_000,
        log_every: int = 0,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Train Action-Chunking Flow Transformer with OT-CFM on MPS/CUDA/CPU.

        Supports state-noise augmentation (`obs_noise_std`), gantry-weighted CFM loss,
        unseen-song validation tracking (restoring best-val EMA weights), `resume=True`
        for online DAgger fine-tuning, and automatic host-to-device mini-batch streaming
        (`streaming=True` or `N > max_device_chunks`) for GiantMIDI-scale datasets without GPU OOM.
        """
        torch.manual_seed(seed)
        if act.ndim == 2:
            obs_c, act_c = build_action_chunks(obs, act, piece_id=piece_id, chunk_size=self.chunk_size)
        else:
            obs_c = np.asarray(obs, dtype=np.float32)
            act_c = np.asarray(act, dtype=np.float32)

        if not resume:
            self.fit_normalizers(obs_c, act_c)

        n = len(obs_c)
        use_streaming = (n > int(max_device_chunks)) if streaming is None else bool(streaming)
        obs_mean_t = torch.from_numpy(self.obs_mean).to(self.device)
        obs_std_t = torch.from_numpy(self.obs_std).to(self.device)
        act_mean_t = torch.from_numpy(self.act_mean).to(self.device)
        act_std_t = torch.from_numpy(self.act_std).to(self.device)

        if use_streaming:
            obs_t = torch.from_numpy(obs_c)  # host CPU tensor (zero copy)
            act_t = torch.from_numpy(act_c)
        else:
            obs_t = torch.from_numpy(((obs_c - self.obs_mean) / self.obs_std).astype(np.float32)).to(self.device)
            act_t = torch.from_numpy(((act_c - self.act_mean) / self.act_std).astype(np.float32)).to(self.device)

        has_val = obs_val is not None and act_val is not None and len(obs_val) > 0
        if has_val:
            ov = np.asarray(obs_val, dtype=np.float32)
            av = np.asarray(act_val, dtype=np.float32)
            if use_streaming:
                obs_vt = torch.from_numpy(ov)
                act_vt = torch.from_numpy(av)
            else:
                obs_vt = torch.from_numpy(((ov - self.obs_mean) / self.obs_std).astype(np.float32)).to(self.device)
                act_vt = torch.from_numpy(((av - self.act_mean) / self.act_std).astype(np.float32)).to(self.device)

        # Near-horizon emphasis + higher precision weight on gantry (tx, ty, tz)
        h_weights = torch.exp(
            -horizon_decay * torch.arange(self.chunk_size, device=self.device, dtype=torch.float32)
        )
        h_weights = (h_weights / h_weights.mean()).view(1, self.chunk_size, 1)

        d_weights = torch.ones(self.act_dim, device=self.device, dtype=torch.float32)
        if self.act_dim >= 3:
            d_weights[:3] = float(gantry_loss_weight)
            if self.act_dim == 50:
                d_weights[25:28] = float(gantry_loss_weight)
        d_weights = (d_weights / d_weights.mean()).view(1, 1, self.act_dim)
        loss_weights = h_weights * d_weights

        optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

        first_loss = 0.0
        last_loss = 0.0
        best_val = float("inf")
        best_ema_state = None
        self.net.train()

        ema_step = 0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n) if use_streaming else torch.randperm(n).to(self.device)
            ep_loss_t = torch.tensor(0.0, device=self.device)
            n_batches = 0
            cur_ema = ema_decay if (ep > 5 or resume) else 0.90
            cur_ema4 = cur_ema ** 4
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                if use_streaming:
                    ob = (obs_t[idx].to(self.device, non_blocking=True) - obs_mean_t) / obs_std_t
                    a1 = (act_t[idx].to(self.device, non_blocking=True) - act_mean_t) / act_std_t
                else:
                    ob = obs_t[idx]
                    a1 = act_t[idx]
                if obs_noise_std > 0.0:
                    ob = ob + torch.randn_like(ob) * obs_noise_std
                bs = ob.shape[0]

                a0 = torch.randn_like(a1)
                tau = torch.sigmoid(torch.randn(bs, device=self.device) * 0.85)
                t_view = tau.view(bs, 1, 1)
                a_tau = (1.0 - t_view) * a0 + t_view * a1
                u_target = a1 - a0

                pred = self.net(ob, a_tau, tau)
                loss = torch.mean(loss_weights * (pred - u_target) ** 2)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
                optimizer.step()
                ema_step += 1
                if ema_step % 4 == 0:
                    self._update_ema(decay=cur_ema4)

                ep_loss_t = ep_loss_t + loss.detach()
                n_batches += 1

            self._update_ema(decay=cur_ema)
            scheduler.step()
            avg_loss = float(ep_loss_t.item()) / max(1, n_batches)
            if ep == 1:
                first_loss = avg_loss
            last_loss = avg_loss

            v_loss = None
            if has_val and (ep % 5 == 0 or ep == epochs):
                self.ema_net.eval()
                with torch.no_grad():
                    v_gen = torch.Generator(device="cpu").manual_seed(1234)
                    v_loss_t = torch.tensor(0.0, device=self.device)
                    v_nb = 0
                    for vs in range(0, len(obs_vt), batch_size):
                        if use_streaming:
                            vob = (obs_vt[vs : vs + batch_size].to(self.device, non_blocking=True) - obs_mean_t) / obs_std_t
                            va1 = (act_vt[vs : vs + batch_size].to(self.device, non_blocking=True) - act_mean_t) / act_std_t
                        else:
                            vob = obs_vt[vs : vs + batch_size]
                            va1 = act_vt[vs : vs + batch_size]
                        vbs = vob.shape[0]
                        va0 = torch.randn(va1.shape, generator=v_gen).to(self.device)
                        vtau = torch.sigmoid(torch.randn((vbs,), generator=v_gen) * 0.85).to(self.device)
                        vt_v = vtau.view(vbs, 1, 1)
                        va_t = (1.0 - vt_v) * va0 + vt_v * va1
                        vpred = self.ema_net(vob, va_t, vtau)
                        v_loss_t = v_loss_t + torch.mean(loss_weights * (vpred - (va1 - va0)) ** 2)
                        v_nb += 1
                    v_loss = float(v_loss_t.item()) / max(1, v_nb)
                    if v_loss < best_val:
                        best_val = v_loss
                        best_ema_state = {k: v.detach().cpu().clone() for k, v in self.ema_net.state_dict().items()}
                self.net.train()

            if log_every > 0 and (ep == 1 or ep % log_every == 0 or ep == epochs):
                v_str = f" val={v_loss:.4f} (best={best_val:.4f})" if v_loss is not None else ""
                print(f"  [ep {ep:3d}/{epochs}] train_cfm={avg_loss:.4f}{v_str}", flush=True)

        if best_ema_state is not None:
            dev_state = {k: v.to(self.device) for k, v in best_ema_state.items()}
            self.ema_net.load_state_dict(dev_state)
            self.net.load_state_dict(dev_state)

        self.net.eval()
        self.ema_net.eval()
        out_stats = {
            "first_loss": first_loss,
            "final_loss": last_loss,
            "epochs": float(epochs),
            "num_chunks": float(n),
            "num_params": float(self.num_parameters),
            "streaming": float(use_streaming),
        }
        if has_val:
            out_stats["best_val_loss"] = best_val
        return out_stats

    @_no_grad()
    def sample_chunk(
        self,
        obs: np.ndarray,
        num_steps: int = 8,
        deterministic: bool = True,
        use_ema: bool = True,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Integrate flow ODE from tau=0 -> 1 via Midpoint RK2; returns `(H, act_dim)` or `(B, H, act_dim)`."""
        single = obs.ndim == 1
        ob = obs[None, :] if single else obs
        ob_n = ((ob - self.obs_mean) / self.obs_std).astype(np.float32)
        ob_t = torch.from_numpy(ob_n).to(self.device)
        bs = ob_t.shape[0]

        if deterministic:
            a = torch.zeros((bs, self.chunk_size, self.act_dim), device=self.device, dtype=torch.float32)
        else:
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                a = torch.randn((bs, self.chunk_size, self.act_dim), generator=gen).to(self.device)
            else:
                a = torch.randn((bs, self.chunk_size, self.act_dim), device=self.device)

        model = self.ema_net if use_ema else self.net
        model.eval()
        dt = 1.0 / float(num_steps)
        for s in range(num_steps):
            t0 = torch.full((bs,), s * dt, device=self.device, dtype=torch.float32)
            t_mid = torch.full((bs,), (s + 0.5) * dt, device=self.device, dtype=torch.float32)
            v0 = model(ob_t, a, t0)
            a_mid = a + 0.5 * dt * v0
            v_mid = model(ob_t, a_mid, t_mid)
            a = a + dt * v_mid

        out = a.cpu().numpy() * self.act_std[None, None, :] + self.act_mean[None, None, :]
        return out[0] if single else out

    def sample_action(
        self,
        obs: np.ndarray,
        num_steps: int = 8,
        deterministic: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Compatibility API returning the first step of the sampled action chunk."""
        seed = int(rng.integers(0, 2**31 - 1)) if (not deterministic and rng is not None) else None
        chunk = self.sample_chunk(obs, num_steps=num_steps, deterministic=deterministic, seed=seed)
        return chunk[0] if obs.ndim == 1 else chunk[:, 0, :]

    def save(self, path: str, meta: Optional[Dict[str, object]] = None) -> None:
        payload = {
            "arch": "ActionChunkFlowTransformer",
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "chunk_size": self.chunk_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "dropout": self.dropout,
            "obs_mean": self.obs_mean,
            "obs_std": self.obs_std,
            "act_mean": self.act_mean,
            "act_std": self.act_std,
            "net_state": {k: v.cpu() for k, v in self.net.state_dict().items()},
            "ema_state": {k: v.cpu() for k, v in self.ema_net.state_dict().items()},
            "meta": dict(meta or getattr(self, "meta", {})),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "ActionChunkFlowTransformer":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load ActionChunkFlowTransformer checkpoints.")
        payload = safe_torch_load(path)
        pol = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            chunk_size=int(payload["chunk_size"]),
            d_model=int(payload["d_model"]),
            n_heads=int(payload["n_heads"]),
            n_layers=int(payload["n_layers"]),
            dropout=float(payload.get("dropout", 0.05)),
            device=device,
        )
        pol.obs_mean = np.asarray(payload["obs_mean"], dtype=np.float32)
        pol.obs_std = np.asarray(payload["obs_std"], dtype=np.float32)
        pol.act_mean = np.asarray(payload["act_mean"], dtype=np.float32)
        pol.act_std = np.asarray(payload["act_std"], dtype=np.float32)
        pol.net.load_state_dict(payload["net_state"])
        pol.ema_net.load_state_dict(payload["ema_state"])
        pol.net.to(pol.device).eval()
        pol.ema_net.to(pol.device).eval()
        pol.meta = dict(payload.get("meta") or {})
        return pol


class ActionChunkController:
    """Receding-horizon & ACT-style temporal-ensembling controller for `ActionChunkFlowTransformer`.

    Smoothly blends overlapping predicted action chunks (`exp(-k * age)`) or
    executes `exec_steps` open-loop steps per chunk to suppress 1-step covariate shift.
    """

    def __init__(
        self,
        policy: ActionChunkFlowTransformer,
        exec_steps: int = 2,
        ode_steps: int = 8,
        temporal_ensemble: bool = True,
        ensemble_k: float = 0.25,
    ) -> None:
        self.policy = policy
        self.exec_steps = max(1, min(int(exec_steps), policy.chunk_size))
        self.ode_steps = int(ode_steps)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_k = float(ensemble_k)
        self._step = 0
        self._active_chunk: Optional[np.ndarray] = None
        self._chunk_offset = 0
        # Ring buffer of (created_step, chunk) for ACT temporal ensembling
        self._history: List[Tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._step = 0
        self._active_chunk = None
        self._chunk_offset = 0
        self._history.clear()

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.temporal_ensemble:
            if self._step % self.exec_steps == 0 or not self._history:
                chunk = self.policy.sample_chunk(
                    obs, num_steps=self.ode_steps, deterministic=True
                )
                self._history.append((self._step, chunk))
                # Prune expired chunks
                h = self.policy.chunk_size
                self._history = [
                    (s0, c) for (s0, c) in self._history if (self._step - s0) < h
                ]
            preds = []
            weights = []
            for s0, c in self._history:
                age = self._step - s0
                if 0 <= age < len(c):
                    preds.append(c[age])
                    weights.append(math.exp(-self.ensemble_k * age))
            w = np.asarray(weights, dtype=np.float32)
            w /= float(np.sum(w)) + 1e-8
            action = np.tensordot(w, np.stack(preds, axis=0), axes=([0], [0])).astype(np.float32)
            self._step += 1
            return action

        if self._active_chunk is None or self._chunk_offset >= self.exec_steps:
            self._active_chunk = self.policy.sample_chunk(
                obs, num_steps=self.ode_steps, deterministic=True
            )
            self._chunk_offset = 0
        action = self._active_chunk[self._chunk_offset]
        self._chunk_offset += 1
        self._step += 1
        return action


class MirroredBimanualController:
    """Batched world-space ACT controller running ONE canonical Z2-equivariant policy on RH & LH.

    Decodes each predicted `(H, 25)` canonical chunk into world X coordinates
    (`anchor_x(t_0) + mirror_sign * pred_tx_rel`) BEFORE temporal ensembling so
    overlapping chunks never experience mid-chunk anchor jumps across note releases.
    """

    def __init__(
        self,
        policy: ActionChunkFlowTransformer,
        exec_steps: int = 2,
        ode_steps: int = 8,
        temporal_ensemble: bool = True,
        ensemble_k: float = 0.35,
    ) -> None:
        self.policy = policy
        self.exec_steps = max(1, min(int(exec_steps), policy.chunk_size))
        self.ode_steps = int(ode_steps)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_k = float(ensemble_k)
        self._step = 0
        self._histories: Dict[str, List[Tuple[int, np.ndarray]]] = {"rh": [], "lh": []}
        self._active_chunks: Dict[str, Optional[np.ndarray]] = {"rh": None, "lh": None}
        self._chunk_offset = 0

    def reset(self) -> None:
        self._step = 0
        self._histories = {"rh": [], "lh": []}
        self._active_chunks = {"rh": None, "lh": None}
        self._chunk_offset = 0

    def act_pair(
        self,
        obs_rh: Optional[np.ndarray],
        ax_rh: float,
        obs_lh: Optional[np.ndarray],
        ax_lh: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return `(world_act_rh_25, world_act_lh_25)` in a single batched GPU ODE call."""
        need_query = (
            (self._step % self.exec_steps == 0)
            or (obs_rh is not None and not self._histories["rh"] and self._active_chunks["rh"] is None)
            or (obs_lh is not None and not self._histories["lh"] and self._active_chunks["lh"] is None)
        )
        if need_query:
            batch_obs = []
            keys = []
            anchors = []
            signs = []
            if obs_rh is not None:
                batch_obs.append(obs_rh)
                keys.append("rh")
                anchors.append(float(ax_rh))
                signs.append(1.0)
            if obs_lh is not None:
                batch_obs.append(obs_lh)
                keys.append("lh")
                anchors.append(float(ax_lh))
                signs.append(-1.0)
            if batch_obs:
                chunks = self.policy.sample_chunk(
                    np.stack(batch_obs, axis=0),
                    num_steps=self.ode_steps,
                    deterministic=True,
                )
                h = self.policy.chunk_size
                for i, k in enumerate(keys):
                    w_chunk = chunks[i].copy()
                    # Decode canonical tx_rel -> world tx using chunk-start anchor_x(t_0)
                    w_chunk[:, 0] = anchors[i] + signs[i] * w_chunk[:, 0]
                    if self.temporal_ensemble:
                        self._histories[k].append((self._step, w_chunk))
                        self._histories[k] = [
                            (s0, c) for (s0, c) in self._histories[k] if (self._step - s0) < h
                        ]
                    else:
                        self._active_chunks[k] = w_chunk
                self._chunk_offset = 0

        out: Dict[str, Optional[np.ndarray]] = {"rh": None, "lh": None}
        for k, present in (("rh", obs_rh is not None), ("lh", obs_lh is not None)):
            if not present:
                continue
            if self.temporal_ensemble:
                preds = []
                weights = []
                for s0, c in self._histories[k]:
                    age = self._step - s0
                    if 0 <= age < len(c):
                        preds.append(c[age])
                        weights.append(math.exp(-self.ensemble_k * age))
                w = np.asarray(weights, dtype=np.float32)
                w /= float(np.sum(w)) + 1e-8
                out[k] = np.tensordot(w, np.stack(preds, axis=0), axes=([0], [0])).astype(np.float32)
            else:
                ch = self._active_chunks[k]
                idx = min(self._chunk_offset, len(ch) - 1)
                out[k] = ch[idx].astype(np.float32)

        self._chunk_offset += 1
        self._step += 1
        return out["rh"], out["lh"]
