"""Lightweight Z2-Canonical Neural Transition Scorer for Neuro-Symbolic DP Piano Fingering.

Combines hard Shadow Hand biomechanical feasibility (`BiomechanicalHand`) with a compact
(~22k-parameter) learned transition energy network `E_theta(prev_state, curr_state, dt)`:
  - Hand-canonicalized via Z2 keyboard mirror symmetry (`hand_sign = +1` RH, `-1` LH), so a
    single shared model trains on and scores both right-hand and left-hand human fingerings.
  - Trained via Margin-Augmented Candidate Cross-Entropy over all biomechanically legal
    `BiomechanicalHand` configurations on PIG `.txt` files, MusicXML `<fingering>` editions,
    and/or conservatory pedagogy suites.
  - Exports pure-NumPy weights for vectorized microsecond inference inside `DPSolver.solve()`,
    guaranteeing 100% physical Shadow Hand legality while capturing human pianist phrasing.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.checkpoint import safe_torch_load

from src.fingering.constraints import BiomechanicalHand, FingerState

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


BLACK_PCS = {1, 3, 6, 8, 10}
FEAT_DIM = 32


def _is_black(midi: int) -> bool:
    return (int(midi) % 12) in BLACK_PCS


def extract_transition_features(
    prev_state: FingerState,
    curr_state: FingerState,
    dt: float,
    hand: str = "right",
) -> np.ndarray:
    """Build 32-D Z2 hand-canonicalized transition feature vector for `(prev -> curr)`."""
    x = np.zeros(FEAT_DIM, dtype=np.float32)
    if not curr_state.pitches or not curr_state.fingers:
        return x

    sign = 1.0 if hand == "right" else -1.0
    pf = prev_state.fingers
    pp = prev_state.pitches
    cf = curr_state.fingers
    cp = curr_state.pitches

    # [0:5] prev finger multi-hot, [5:10] curr finger multi-hot
    for f in pf:
        if 1 <= f <= 5:
            x[f - 1] = 1.0
    for f in cf:
        if 1 <= f <= 5:
            x[5 + (f - 1)] = 1.0

    c_mean_f = float(np.mean(cf))
    c_mean_p = float(np.mean(cp))
    p_mean_f = float(np.mean(pf)) if pf else c_mean_f
    p_mean_p = float(np.mean(pp)) if pp else c_mean_p

    # [10:15] finger anchor, delta finger, canonical pitch intervals
    x[10] = (p_mean_f - 3.0) / 2.0
    x[11] = (c_mean_f - 3.0) / 2.0
    df = c_mean_f - p_mean_f
    x[12] = float(np.clip(df / 4.0, -1.5, 1.5))
    dp_canon = sign * (c_mean_p - p_mean_p)
    x[13] = float(np.clip(dp_canon / 12.0, -2.5, 2.5))
    x[14] = float(min(abs(dp_canon) / 12.0, 2.5))

    # [15:17] thumb-side and pinky-side canonical pitch intervals
    if pp:
        p_thumb_p = min(pp) if hand == "right" else max(pp)
        p_pinky_p = max(pp) if hand == "right" else min(pp)
    else:
        p_thumb_p = min(cp) if hand == "right" else max(cp)
        p_pinky_p = max(cp) if hand == "right" else min(cp)
    c_thumb_p = min(cp) if hand == "right" else max(cp)
    c_pinky_p = max(cp) if hand == "right" else min(cp)
    x[15] = float(np.clip(sign * (c_thumb_p - p_thumb_p) / 12.0, -2.5, 2.5))
    x[16] = float(np.clip(sign * (c_pinky_p - p_pinky_p) / 12.0, -2.5, 2.5))

    # [17:21] crossing & repetition mechanics
    if abs(dp_canon) > 0.25 and abs(df) > 0.25:
        x[17] = 1.0 if (dp_canon * df < 0.0) else -1.0
    same_p = bool(pp and set(pp) == set(cp))
    same_f = bool(pf and set(pf) == set(cf))
    x[18] = 1.0 if same_p else 0.0
    x[19] = 1.0 if same_f else 0.0
    x[20] = 1.0 if (same_f and not same_p) else 0.0

    # [21:25] black-key topology
    x[21] = float(np.mean([1.0 if _is_black(p) else 0.0 for p in pp])) if pp else 0.0
    x[22] = float(np.mean([1.0 if _is_black(p) else 0.0 for p in cp]))
    x[23] = 1.0 if any(f == 1 and _is_black(p) for p, f in zip(cp, cf)) else 0.0
    x[24] = 1.0 if any(f == 5 and _is_black(p) for p, f in zip(cp, cf)) else 0.0

    # [25:29] chord span, stretch ratio, cardinalities
    span = float(max(cp) - min(cp)) if len(cp) > 1 else 0.0
    f_span = float(max(cf) - min(cf)) if len(cf) > 1 else 1.0
    x[25] = span / 12.0
    x[26] = float(min((span / max(1.0, f_span)) / 4.0, 2.5))
    x[27] = len(pp) / 5.0
    x[28] = len(cp) / 5.0

    # [29:32] tempo & classic thumb-under / finger-over idioms
    x[29] = float(np.clip(dt, 0.0, 1.0))
    x[30] = 1.0 if dt < 0.16 else 0.0
    thumb_under = bool(
        len(pf) == 1
        and len(cf) == 1
        and (
            (dp_canon > 0 and pf[0] in (3, 4) and cf[0] == 1)
            or (dp_canon < 0 and pf[0] == 1 and cf[0] in (3, 4))
        )
    )
    x[31] = 1.0 if thumb_under else 0.0
    return x


if HAS_TORCH:

    class _TransitionEnergyMLP(nn.Module):
        def __init__(
            self,
            in_dim: int = FEAT_DIM,
            hidden1: int = 96,
            hidden2: int = 64,
            dropout: float = 0.25,
            energy_scale: float = 1.5,
        ) -> None:
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden1)
            self.ln1 = nn.LayerNorm(hidden1)
            self.drop1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden1, hidden2)
            self.ln2 = nn.LayerNorm(hidden2)
            self.drop2 = nn.Dropout(dropout)
            self.fc3 = nn.Linear(hidden2, 1)
            self.energy_scale = float(energy_scale)
            nn.init.zeros_(self.fc3.weight)
            nn.init.zeros_(self.fc3.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.drop1(F.silu(self.ln1(self.fc1(x))))
            h = self.drop2(F.silu(self.ln2(self.fc2(h))))
            out = self.fc3(h).squeeze(-1)
            if self.energy_scale > 0.0:
                out = self.energy_scale * torch.tanh(out / self.energy_scale)
            return out


class NeuralTransitionScorer:
    """Z2-canonical neural transition energy scorer pluggable into `DPSolver`.

    Scores transitions with low energy (low cost) for human-like fingerings and high energy
    for awkward transitions. Uses PyTorch for training and cached NumPy weights for
    microsecond vectorized Viterbi scoring.
    """

    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        hidden1: int = 96,
        hidden2: int = 64,
        dropout: float = 0.25,
        energy_scale: float = 1.5,
        seed: int = 7,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.dropout = float(dropout)
        self.energy_scale = float(energy_scale)
        self.feat_mean = np.zeros(self.in_dim, dtype=np.float32)
        self.feat_std = np.ones(self.in_dim, dtype=np.float32)
        self._np_weights: Dict[str, np.ndarray] = {}
        self.net = None
        if HAS_TORCH:
            torch.manual_seed(seed)
            self.net = _TransitionEnergyMLP(
                self.in_dim,
                self.hidden1,
                self.hidden2,
                dropout=self.dropout,
                energy_scale=self.energy_scale,
            )
            self._sync_np_weights()

    @property
    def num_parameters(self) -> int:
        if self.net is not None:
            return sum(p.numel() for p in self.net.parameters())
        return sum(int(v.size) for v in self._np_weights.values())

    def _sync_np_weights(self) -> None:
        if self.net is None:
            return
        sd = self.net.state_dict()
        self._np_weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}

    def _forward_np(self, feats: np.ndarray) -> np.ndarray:
        if not self._np_weights:
            return np.zeros(len(feats), dtype=np.float32)
        w = self._np_weights
        x = (feats - self.feat_mean) / self.feat_std
        h1 = x @ w["fc1.weight"].T + w["fc1.bias"]
        m1 = h1.mean(axis=-1, keepdims=True)
        v1 = h1.var(axis=-1, keepdims=True)
        h1 = ((h1 - m1) / np.sqrt(v1 + 1e-5)) * w["ln1.weight"] + w["ln1.bias"]
        h1 = h1 / (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))  # SiLU

        h2 = h1 @ w["fc2.weight"].T + w["fc2.bias"]
        m2 = h2.mean(axis=-1, keepdims=True)
        v2 = h2.var(axis=-1, keepdims=True)
        h2 = ((h2 - m2) / np.sqrt(v2 + 1e-5)) * w["ln2.weight"] + w["ln2.bias"]
        h2 = h2 / (1.0 + np.exp(-np.clip(h2, -20.0, 20.0)))  # SiLU

        out = (h2 @ w["fc3.weight"].T + w["fc3.bias"]).squeeze(-1)
        if self.energy_scale > 0.0:
            out = self.energy_scale * np.tanh(out / self.energy_scale)
        return out.astype(np.float32)

    def score_layer(
        self,
        prev_states: Sequence[FingerState],
        curr_states: Sequence[FingerState],
        dt: float,
        hand: str = "right",
    ) -> np.ndarray:
        """Vectorized `(len(prev_states), len(curr_states))` neural transition cost matrix."""
        np_n = len(prev_states)
        nc_n = len(curr_states)
        if np_n == 0 or nc_n == 0:
            return np.zeros((np_n, nc_n), dtype=np.float32)
        feats = np.empty((np_n * nc_n, self.in_dim), dtype=np.float32)
        k = 0
        for ps in prev_states:
            for cs in curr_states:
                feats[k] = extract_transition_features(ps, cs, dt, hand=hand)
                k += 1
        energies = self._forward_np(feats)
        return energies.reshape(np_n, nc_n)

    def fit_sequences(
        self,
        sequences: Sequence[Tuple[str, List[Dict[str, Any]]]],
        epochs: int = 35,
        lr: float = 2e-3,
        weight_decay: float = 3e-2,
        bio_prior_weight: float = 0.25,
        margin: float = 0.25,
        val_frac: float = 0.15,
        val_split: str = "chrono",
        seed: int = 7,
    ) -> Dict[str, float]:
        """Train transition energy MLP via margin-augmented structured candidate cross-entropy.

        Args:
            sequences: List of `(hand, ref_events)` where each event has `pitches`, `onset_sec`,
                and `fingering` (possibly partial with `None` for unannotated notes).
        """
        if not HAS_TORCH or self.net is None:
            raise RuntimeError("PyTorch is required to train NeuralTransitionScorer.")
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        bio_map = {
            "right": BiomechanicalHand(hand="right"),
            "left": BiomechanicalHand(hand="left"),
        }

        # Build candidate-set training examples: each item = (cand_feats (C, D), bio_costs (C,), hamming (C,), gt_idx)
        examples: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        example_seq: List[int] = []
        all_feats: List[np.ndarray] = []

        for seq_i, (hand, ref_events) in enumerate(sequences):
            bio = bio_map[hand]
            prev_state = FingerState(tuple(), tuple())
            prev_t = float(ref_events[0].get("onset_sec", 0.0)) if ref_events else 0.0
            for idx, ev in enumerate(ref_events):
                pitches = [int(p) for p in (ev.get("pitches") or [])]
                gt_fg = ev.get("fingering") or []
                t_now = float(ev.get("onset_sec", 0.0))
                dt = max(0.0, t_now - prev_t) if idx > 0 else 0.30
                prev_t = t_now

                if not pitches or len(gt_fg) != len(pitches):
                    prev_state = FingerState(tuple(), tuple())
                    continue

                # Sort pitches + ground-truth fingers together ascending
                paired = sorted(zip(pitches, gt_fg), key=lambda x: x[0])
                p_sorted = [p for p, _ in paired]
                f_sorted = [f for _, f in paired]

                # Require at least one annotated finger and <= 5 notes
                if len(p_sorted) > 5 or all(f is None for f in f_sorted):
                    prev_state = FingerState(tuple(), tuple())
                    continue

                cands = bio.get_valid_configurations(p_sorted)
                if len(cands) < 2:
                    if cands:
                        prev_state = cands[0]
                    continue

                # Find best-matching valid candidate to ground-truth annotation
                gt_idx = -1
                best_match = -1
                annot_positions = [i for i, f in enumerate(f_sorted) if f is not None]
                for ci, cs in enumerate(cands):
                    if len(cs.fingers) != len(f_sorted):
                        continue
                    matches = sum(1 for i in annot_positions if int(cs.fingers[i]) == int(f_sorted[i]))
                    if matches == len(annot_positions):
                        gt_idx = ci
                        best_match = matches
                        break
                    if matches > best_match:
                        best_match = matches

                if gt_idx < 0:
                    # Ground-truth violated strict Shadow Hand constraint; skip training step
                    if all(f is not None for f in f_sorted):
                        prev_state = FingerState(tuple(p_sorted), tuple(int(f) for f in f_sorted))
                    continue

                cf = np.stack(
                    [extract_transition_features(prev_state, cs, dt, hand=hand) for cs in cands]
                )
                bc = np.array(
                    [
                        bio.static_cost(cs) + (bio.transition_cost(prev_state, cs, dt) if prev_state.pitches else 0.0)
                        for cs in cands
                    ],
                    dtype=np.float32,
                )
                bc = np.clip(bc, -5.0, 20.0)
                gt_state = cands[gt_idx]
                ham = np.array(
                    [
                        sum(
                            1.0
                            for i in annot_positions
                            if i < len(cs.fingers) and int(cs.fingers[i]) != int(gt_state.fingers[i])
                        )
                        / max(1, len(annot_positions))
                        for cs in cands
                    ],
                    dtype=np.float32,
                )
                examples.append((cf, bc, ham, gt_idx))
                example_seq.append(seq_i)
                all_feats.append(cf)
                prev_state = gt_state

        if not examples:
            return {"num_examples": 0, "loss": 0.0, "train_top1": 0.0}

        cat = np.concatenate(all_feats, axis=0)
        self.feat_mean = cat.mean(axis=0).astype(np.float32)
        self.feat_std = np.maximum(cat.std(axis=0), 1e-2).astype(np.float32)

        # Pre-normalize & convert candidate groups to tensors on CPU (tiny MLP -> super fast on CPU!)
        t_examples = [
            (
                torch.from_numpy(((cf - self.feat_mean) / self.feat_std).astype(np.float32)),
                torch.from_numpy(bc),
                torch.from_numpy(ham),
                int(gt_i),
            )
            for cf, bc, ham, gt_i in examples
        ]

        # Internal validation split for early-stopping checkpoint selection (prevents small-N overfitting).
        # "chrono" (default): hold out the chronological tail `val_frac` of every sequence with enough
        # examples. Adjacent transitions within a piece are strongly correlated, so a random
        # transition-level split leaks near-duplicates into validation and under-reports overfitting;
        # the per-sequence tail mirrors the downstream train-prefix / unseen-suffix evaluation.
        n_tot = len(t_examples)
        val_list: List[int] = []
        if val_frac > 0.0 and n_tot >= 40:
            if val_split == "random":
                all_perm = rng.permutation(n_tot)
                val_list = sorted(int(i) for i in all_perm[: int(round(n_tot * val_frac))])
            else:
                by_seq: Dict[int, List[int]] = {}
                for ei, si in enumerate(example_seq):
                    by_seq.setdefault(si, []).append(ei)
                for idxs in by_seq.values():
                    if len(idxs) >= 10:
                        n_v = max(1, int(round(len(idxs) * val_frac)))
                        val_list.extend(idxs[-n_v:])
        val_set = set(val_list)
        val_indices = np.array(sorted(val_set), dtype=np.int64)
        trn_indices = np.array([i for i in range(n_tot) if i not in val_set], dtype=np.int64)
        n_val = int(len(val_indices))

        def _val_loss() -> float:
            self.net.eval()
            with torch.no_grad():
                v = 0.0
                for vi in val_indices:
                    cf_v, bc_v, _, gt_v = t_examples[int(vi)]
                    te = self.net(cf_v) + bio_prior_weight * bc_v
                    tgt = torch.tensor(gt_v, dtype=torch.long)
                    v += float(F.cross_entropy((-te).unsqueeze(0), tgt.unsqueeze(0)).item())
            return v / float(max(1, n_val))

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        last_loss = 0.0
        last_acc = 0.0
        best_val_loss = float("inf")
        best_epoch = -1
        best_state: Optional[Dict[str, torch.Tensor]] = None
        if n_val > 0:
            # Epoch 0 = zero-initialized output head = pure biomechanical prior. If no trained epoch
            # beats it on validation, the scorer falls back to (near-)zero energies.
            best_val_loss = _val_loss()
            best_epoch = 0
            best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        batch_groups = 32
        for epoch in range(1, epochs + 1):
            self.net.train()
            perm = rng.permutation(trn_indices)
            loss_sum = 0.0
            correct = 0
            for s in range(0, len(perm), batch_groups):
                b_idx = perm[s : s + batch_groups]
                opt.zero_grad(set_to_none=True)
                b_loss = torch.tensor(0.0)
                for idx in b_idx:
                    cf_t, bc_t, ham_t, gt_i = t_examples[int(idx)]
                    e_neural = self.net(cf_t)
                    total_e = e_neural + bio_prior_weight * bc_t
                    logits = -(total_e - margin * ham_t)
                    target = torch.tensor(gt_i, dtype=torch.long)
                    b_loss = b_loss + F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
                    if int(torch.argmin(total_e).item()) == gt_i:
                        correct += 1
                b_loss = b_loss / float(len(b_idx))
                b_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
                opt.step()
                loss_sum += float(b_loss.item()) * len(b_idx)
            sched.step()
            last_loss = loss_sum / max(1, len(trn_indices))
            last_acc = 100.0 * correct / max(1, len(trn_indices))

            if n_val > 0:
                v_loss = _val_loss()
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self._sync_np_weights()
        return {
            "num_examples": len(t_examples),
            "loss": round(last_loss, 4),
            "num_val": n_val,
            "val_loss": round(best_val_loss, 4) if n_val > 0 else round(last_loss, 4),
            "best_epoch": best_epoch if n_val > 0 else epochs,
            "train_top1": round(last_acc, 2),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._sync_np_weights()
        payload = {
            "arch": "NeuralTransitionScorer",
            "in_dim": self.in_dim,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "energy_scale": self.energy_scale,
            "feat_mean": self.feat_mean,
            "feat_std": self.feat_std,
            "np_weights": self._np_weights,
        }
        if HAS_TORCH and path.endswith(".pt"):
            torch.save(payload, path)
        else:
            if not path.endswith(".npz"):
                path = path + ".npz"  # np.savez appends it anyway; load() resolves the same name
            np.savez(
                path,
                meta=np.array([self.in_dim, self.hidden1, self.hidden2], dtype=np.int32),
                energy_scale=np.array([self.energy_scale], dtype=np.float32),
                feat_mean=self.feat_mean,
                feat_std=self.feat_std,
                **self._np_weights,
            )

    @classmethod
    def load(cls, path: str) -> "NeuralTransitionScorer":
        if path.endswith(".pt"):
            if not HAS_TORCH:
                raise RuntimeError("PyTorch is required to load .pt NeuralTransitionScorer checkpoints.")
            payload = safe_torch_load(path)
            obj = cls(
                in_dim=int(payload["in_dim"]),
                hidden1=int(payload["hidden1"]),
                hidden2=int(payload["hidden2"]),
                energy_scale=float(payload.get("energy_scale", 0.0)),
            )
            obj.feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
            obj.feat_std = np.asarray(payload["feat_std"], dtype=np.float32)
            obj._np_weights = {k: np.asarray(v, dtype=np.float32) for k, v in payload["np_weights"].items()}
            if obj.net is not None:
                obj.net.load_state_dict({k: torch.from_numpy(v) for k, v in obj._np_weights.items()})
                obj.net.eval()
            return obj

        if not os.path.exists(path) and os.path.exists(path + ".npz"):
            path = path + ".npz"
        data = np.load(path)
        meta = data["meta"]
        e_scale = float(data["energy_scale"][0]) if "energy_scale" in data.files else 0.0
        obj = cls(in_dim=int(meta[0]), hidden1=int(meta[1]), hidden2=int(meta[2]), energy_scale=e_scale)
        obj.feat_mean = data["feat_mean"].astype(np.float32)
        obj.feat_std = data["feat_std"].astype(np.float32)
        obj._np_weights = {
            k: data[k].astype(np.float32)
            for k in data.files
            if k not in ("meta", "energy_scale", "feat_mean", "feat_std")
        }
        return obj
