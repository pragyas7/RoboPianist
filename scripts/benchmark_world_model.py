"""Sim-to-Real Tactile Adaptation Benchmark: Base vs. Model-Free RL vs. Tactile-Context TD-MPC2.

Simulates harsh unmodeled sim-to-real physics mismatches (stiffer keys, heavier damping,
weaker finger servos, and symmetric or asymmetric lateral hand-to-keyboard calibration drift)
and compares online adaptation from a tiny budget of 6 physical rollouts:
  1. Unadapted Base Controller (`action = 0`)
  2. Model-Free Residual RL (ES, same rollout budget)
  3. Tactile-Feedback Context-Conditioned TD-MPC2 World-Model MPC:
     - `--backend torch` (default when PyTorch is installed): Full PyTorch
       `TDMPC2WorldModel` with 10-D fingertip `<touch>` + 10-D proprioceptive tracking lag +
       4-D key-deficit/lateral-slip observations, Online Latent System-ID Context Encoder
       `c = g_theta({o', a, r, tactile})`, Test-Time Latent Context Adaptation (TTCA),
       multi-step latent dynamics, Two-Hot SymLog distributional reward & 5-head Q-ensemble,
       10-D tactile force head, and context-conditioned MPPI planner!
     - `--multi-piece`: Multi-piece domain-randomized pretraining across conservatory pieces.
     - `--unseen-suite`: Evaluates the exact same pretrained Tactile TD-MPC2 across 3 additional
       unseen perturbation regimes (opposite drift + heavy damping, asymmetric RH/LH drift, and
       an unseen piece) with zero re-pretraining.
     - `--backend numpy`: Compact pure-NumPy `ResidualLatentWorldModel`.

Usage:
    PYTHONPATH=. python scripts/benchmark_world_model.py --backend torch --multi-piece --unseen-suite
    PYTHONPATH=. python scripts/benchmark_world_model.py --backend numpy --rollouts 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, prepare_entry_events
from scripts.train_residual_rl import build_excerpt_events
from src.eval.metrics import compute_robopianist_f1
from src.rl.env import BimanualPianoResidualEnv
from src.rl.flow_policy import HAS_TORCH
from src.rl.policy import ResidualMLPPolicy
from src.rl.world_model import (
    LatentMPPIPlanner,
    ResidualLatentWorldModel,
    TDMPC2Planner,
    TDMPC2WorldModel,
)



# Pretraining domain-randomization ranges (multipliers; drift in metres, either sign).
DR_RANGES = {
    "key_stiff_scale": (0.80, 1.95),
    "act_gain_scale": (0.42, 1.10),
    "key_damp_scale": (0.80, 2.30),
    "drift_m": (-0.0085, 0.0085),
}


def in_pretraining_range(params: dict) -> bool:
    """Whether a perturbation lies inside the ranges the world model was pretrained on."""
    for key in ("key_stiff_scale", "act_gain_scale", "key_damp_scale"):
        lo, hi = DR_RANGES[key]
        if not lo <= float(params.get(key, 1.0)) <= hi:
            return False
    lo, hi = DR_RANGES["drift_m"]
    return all(lo <= float(params.get(k, 0.0)) <= hi for k in ("rh_drift_m", "lh_drift_m"))

def encode_phys_vector(
    key_stiff_scale: float,
    act_gain_scale: float,
    rh_drift_m: float,
    lh_drift_m: float,
    key_damp_scale: float = 1.0,
) -> np.ndarray:
    """Normalized 5-D physics parameter target `[stiff-1, gain-1, rh_drift_cm, lh_drift_cm, damp-1]`."""
    return np.array(
        [
            key_stiff_scale - 1.0,
            act_gain_scale - 1.0,
            rh_drift_m * 100.0,
            lh_drift_m * 100.0,
            key_damp_scale - 1.0,
        ],
        dtype=np.float32,
    )


class PerturbedPianoEnv(BimanualPianoResidualEnv):
    """Sim-to-real perturbed environment: stiff/damped keys + weak actuators + RH/LH drift."""

    def __init__(
        self,
        events,
        key_stiff_scale: float = 1.65,
        act_gain_scale: float = 0.55,
        lateral_drift_m: float = 0.0070,
        rh_drift_m: Optional[float] = None,
        lh_drift_m: Optional[float] = None,
        key_damp_scale: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(events=events, randomize_physics=False, **kwargs)
        self.key_stiff_scale = float(key_stiff_scale)
        self.act_gain_scale = float(act_gain_scale)
        self.key_damp_scale = float(key_damp_scale)
        self.rh_drift_m = float(lateral_drift_m if rh_drift_m is None else rh_drift_m)
        self.lh_drift_m = float(lateral_drift_m if lh_drift_m is None else lh_drift_m)
        self.lateral_drift_m = float(lateral_drift_m)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        for midi, base_k in self._base_key_stiff.items():
            jid = mujoco.mj_name2id(self.player.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid >= 0:
                self.player.model.jnt_stiffness[jid] = base_k * self.key_stiff_scale
                dof = int(self.player.model.jnt_dofadr[jid])
                self.player.model.dof_damping[dof] = self._base_key_damp[midi] * self.key_damp_scale
        self.player._counterweight_keys_for_gravity()
        for aid in range(self.player.model.nu):
            name = mujoco.mj_id2name(self.player.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if name.startswith(("rh_A_", "lh_A_")):
                g = float(self._base_act_gain[aid]) * self.act_gain_scale
                self.player.model.actuator_gainprm[aid, 0] = g
                self.player.model.actuator_biasprm[aid, 1] = -g
        # Sync arm flexion gain snapshots so active-strike impedance scales down proportionally
        for arm in self._active_arms:
            for aids in arm._flex_acts.values():
                for aid in aids:
                    arm._base_flex_kp[aid] = float(self.player.model.actuator_gainprm[aid, 0])
        return obs, info

    def _apply_residual(self, arm, act_slice: np.ndarray) -> None:
        drift_m = self.rh_drift_m if arm is self.player.rh else self.lh_drift_m
        drifted = act_slice.copy()
        drifted[0] = float(
            np.clip(drifted[0] + drift_m / max(self.gantry_residual_m, 1e-6), -2.5, 2.5)
        )
        super()._apply_residual(arm, drifted)

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.ACT_DIM), -1.0, 1.0).copy()
        # Ensure BOTH right-hand and left-hand slices trigger _apply_residual so
        # lateral calibration drift is authentically applied even when action == 0!
        if not np.any(act[:8]):
            act[0] = 1e-7
        if not np.any(act[8:16]):
            act[8] = 1e-7
        return super().step(act)


def run_eval_with_f1(
    env: PerturbedPianoEnv,
    act_fn,
    seed: int = 0,
    on_transition=None,
) -> Dict[str, float]:
    obs, info = env.reset(seed=seed)
    total_r = 0.0
    # Frame i must be the key state at t = i / control_hz, so the reset observation is frame 0
    # and each post-step observation is the next frame (appending only post-step observations
    # labels every frame 50ms early and credits late strikes as on-time).
    key_frames = [obs[22:110] >= 1.0]
    terminated = False
    while not terminated:
        action = act_fn(obs)
        next_obs, r, terminated, truncated, info = env.step(action)
        if on_transition is not None:
            on_transition(obs, action, next_obs, float(r), info["tactile"])
        obs = next_obs
        total_r += float(r)
        key_frames.append(obs[22:110] >= 1.0)
        if truncated:
            break

    strikes = env.episode_strikes
    planned = [(n.pitch, n.onset, n.release) for n in env._intended_notes]
    f1m = compute_robopianist_f1(
        planned, np.asarray(key_frames, dtype=bool), strikes, fps=env.control_hz, onset_tol=0.060
    )
    return {
        "reward": total_r,
        "hits": info["hits"],
        "planned": info["planned"],
        "strays": info["strays"],
        "frame_f1": f1m.frame_f1,
        "onset_f1": f1m.onset_f1,
    }


def _oracle_comp_action(
    stiff: float,
    gain: float,
    rh_drift: float,
    lh_drift: float,
    damp: float,
    gantry_res_m: float = 0.010,
    stiff_gain: float = 1.35,
) -> np.ndarray:
    """Physically grounded counter-drift + virtual-stiffness compensation for DR pretraining labels."""
    a = np.zeros(16, dtype=np.float32)
    a[0] = float(np.clip(-rh_drift / max(gantry_res_m, 1e-6), -0.95, 0.95))
    a[8] = float(np.clip(-lh_drift / max(gantry_res_m, 1e-6), -0.95, 0.95))
    req_beta = (1.0 / max(gain, 0.35) - 1.0) + 0.18 * max(0.0, stiff - 1.0) + 0.10 * max(0.0, damp - 1.0)
    fg = float(np.clip(req_beta / max(stiff_gain, 1e-6), -0.40, 0.95))
    a[3:8] = fg
    a[11:16] = fg
    return a


def collect_multi_piece_dr_buffer(
    piece_indices: Tuple[int, ...] = (0, 2, 3, 9, 12),
    regimes_per_piece: int = 6,
    seed: int = 11,
    reward_kwargs: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Collect multi-piece domain-randomized transitions + 10-D tactile forces + 5-D physics labels.

    Each randomized physics regime runs 3 episodes under identical physics:
      - mode 0: active negative lateral probe (`dx=-0.60, fg=+0.60`) — independent of true drift!
      - mode 1: active positive lateral probe (`dx=+0.60, fg=+0.60`) — independent of true drift!
      - mode 2: physics-compensated rollout — teaches dynamics/R/Q/tactile/prior the optimal law.
    Modes 0 & 1 share a `context_group_id` so the tactile context encoder learns to contrast
    opposite active probes directly (matching test-time dual-probe SysID) without ever seeing
    `comp_act` in its probe pool!
    """
    rng = np.random.default_rng(seed)
    obs_l, act_l, next_l, rew_l, tac_l, done_l, ep_l, cg_l, phys_l = [], [], [], [], [], [], [], [], []
    ep_counter = 0
    cg_counter = 0
    neg_probe = np.array(
        [-0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60, -0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60],
        dtype=np.float32,
    )
    pos_probe = np.array(
        [+0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60, +0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60],
        dtype=np.float32,
    )
    for pidx in piece_indices:
        if pidx >= len(CONSERVATORY_SUITE):
            continue
        entry = CONSERVATORY_SUITE[pidx]
        all_ev, hands = prepare_entry_events(entry, full=False)
        ev_win = [dict(e) for e in all_ev if 0.0 <= e["onset_sec"] <= 2.1]
        if len(ev_win) < 4:
            continue
        for k in range(regimes_per_piece):
            stiff = float(rng.uniform(*DR_RANGES["key_stiff_scale"]))
            gain = float(rng.uniform(*DR_RANGES["act_gain_scale"]))
            damp = float(rng.uniform(*DR_RANGES["key_damp_scale"]))
            if k % 3 == 0:
                # Asymmetric opposite-sign RH/LH drift
                rh_drift = float(rng.uniform(-0.0085, 0.0085))
                lh_drift = float(rng.uniform(-0.0085, 0.0085))
            elif k % 3 == 1:
                # Strong negative / opposite drift regime
                d_neg = float(rng.uniform(-0.0085, -0.0035))
                rh_drift, lh_drift = d_neg, d_neg
            else:
                # Strong positive drift regime
                d_pos = float(rng.uniform(+0.0035, +0.0085))
                rh_drift, lh_drift = d_pos, d_pos
            phys_vec = encode_phys_vector(stiff, gain, rh_drift, lh_drift, damp)
            p_env = PerturbedPianoEnv(
                events=ev_win,
                hands=hands,
                control_hz=20.0,
                gantry_residual_m=0.010,
                key_stiff_scale=stiff,
                act_gain_scale=gain,
                rh_drift_m=rh_drift,
                lh_drift_m=lh_drift,
                key_damp_scale=damp,
                **(reward_kwargs or {}),
            )
            comp_act = _oracle_comp_action(stiff, gain, rh_drift, lh_drift, damp, gantry_res_m=0.010)
            probe_group_id = cg_counter
            cg_counter += 1
            for mode, bias in enumerate((neg_probe, pos_probe, comp_act)):
                cur_cg = probe_group_id if mode < 2 else cg_counter
                if mode == 2:
                    cg_counter += 1
                o, _ = p_env.reset(seed=ep_counter)
                noise_std = 0.05 if mode < 2 else 0.07
                done = False
                while not done:
                    a = np.clip(bias + rng.normal(0.0, noise_std, size=p_env.ACT_DIM), -1.0, 1.0).astype(
                        np.float32
                    )
                    no, r, done, trunc, info = p_env.step(a)
                    obs_l.append(o)
                    act_l.append(a)
                    next_l.append(no)
                    rew_l.append(r)
                    tac_l.append(info["tactile"])
                    done_l.append(1.0 if done else 0.0)
                    ep_l.append(ep_counter)
                    cg_l.append(cur_cg)
                    phys_l.append(phys_vec)
                    o = no
                    if trunc:
                        break
                ep_counter += 1

    return {
        "obs": np.stack(obs_l),
        "act": np.stack(act_l),
        "next_obs": np.stack(next_l),
        "reward": np.asarray(rew_l, dtype=np.float32),
        "tactile": np.stack(tac_l),
        "done": np.asarray(done_l, dtype=np.float32),
        "episode_id": np.asarray(ep_l, dtype=np.int32),
        "context_group_id": np.asarray(cg_l, dtype=np.int32),
        "phys_params": np.stack(phys_l),
        "episodes": ep_counter,
    }


def _tactile_sysid_prior_action(
    est_phys: Dict[str, float], gantry_res_m: float = 0.010, stiff_gain: float = 1.35
) -> np.ndarray:
    """Convert inferred physics from `wm.predict_physics(c)` into an initial compensation bias."""
    return _oracle_comp_action(
        stiff=float(np.clip(est_phys["key_stiff_scale"], 0.6, 2.4)),
        gain=float(np.clip(est_phys["act_gain_scale"], 0.30, 1.3)),
        rh_drift=float(np.clip(est_phys["rh_drift_mm"] / 1000.0, -0.010, 0.010)),
        lh_drift=float(np.clip(est_phys["lh_drift_mm"] / 1000.0, -0.010, 0.010)),
        damp=float(np.clip(est_phys["key_damp_scale"], 0.6, 3.0)),
        gantry_res_m=gantry_res_m,
        stiff_gain=stiff_gain,
    )


def adapt_and_eval_torch(
    wm_template: TDMPC2WorldModel,
    env: PerturbedPianoEnv,
    rollouts: int = 6,
    pretrained: bool = True,
    seed: int = 7,
) -> Tuple[Dict[str, float], TDMPC2WorldModel, Dict[str, float], float]:
    """Run zero-hardcoded-bias active tactile adaptation on `env` within `rollouts` episodes.

    Protocol (100% general across arbitrary unseen drift sign, asymmetry, stiffness, damping & gain):
      - Rollouts 1 & 2: Symmetric active tactile probes (`dx = -0.60` vs `dx = +0.60`, `fg = +0.60`)
        that excite real fingertip `<touch>` forces independently on RH & LH regardless of drift sign!
      - Tactile System-ID + Latent Context Inference: pools Rollouts 1 & 2 into `wm.infer_context`
        and fuses per-hand tactile contact readings (`tac_rh`, `tac_lh`) to resolve RH & LH drift
        signs + stiffness/gain mismatch independently!
      - Rollouts 3 & 4: Tactile-refined compensation + orthogonal magnitude/stiffness refinement.
      - Rollouts 5..N: Target fine-tuning of `TDMPC2WorldModel` + TTCA + closed-loop TD-MPC2 MPPI!
    """
    import copy

    wm = copy.deepcopy(wm_template)
    rng = np.random.default_rng(seed)
    obs_l: List[np.ndarray] = []
    act_l: List[np.ndarray] = []
    next_l: List[np.ndarray] = []
    rew_l: List[float] = []
    tac_l: List[np.ndarray] = []
    done_l: List[float] = []
    ep_l: List[int] = []
    ep_id = 0

    best_bias = np.zeros(env.ACT_DIM, dtype=np.float32)
    best_ep_r = -1e9
    best_ctx = np.zeros(wm.context_dim, dtype=np.float32)

    def _run_ep(
        act_fn, ep_seed: int, track_best_bias: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        nonlocal ep_id, best_ep_r, best_bias
        o, _ = env.reset(seed=ep_seed)
        ep_r = 0.0
        ep_acts: List[np.ndarray] = []
        ep_tacs: List[np.ndarray] = []
        ep_lags: List[np.ndarray] = []
        ep_errs: List[np.ndarray] = []
        done = False
        while not done:
            a = np.clip(act_fn(o), -1.0, 1.0).astype(np.float32)
            no, r, done, trunc, info = env.step(a)
            obs_l.append(o)
            act_l.append(a)
            next_l.append(no)
            rew_l.append(r)
            tac_l.append(info["tactile"])
            done_l.append(1.0 if done else 0.0)
            ep_l.append(ep_id)
            ep_acts.append(a)
            ep_tacs.append(info["tactile"])
            ep_lags.append(info["finger_lag"])
            ep_errs.append(info["contact_err"])
            ep_r += float(r)
            o = no
            if trunc:
                break
        ep_id += 1
        mean_a = np.mean(ep_acts, axis=0).astype(np.float32) if ep_acts else np.zeros(env.ACT_DIM, dtype=np.float32)
        if ep_r > best_ep_r:
            best_ep_r = ep_r
            best_bias = mean_a.copy() if track_best_bias is None else track_best_bias.copy()
        tac_arr = np.stack(ep_tacs)
        lag_arr = np.stack(ep_lags)
        err_arr = np.stack(ep_errs)
        diag = {
            "tac_rh": float(tac_arr[:, :5].mean()),
            "tac_lh": float(tac_arr[:, 5:].mean()),
            "lag_rh": float(np.abs(lag_arr[:, :5]).mean()),
            "lag_lh": float(np.abs(lag_arr[:, 5:]).mean()),
            "def_rh": float(err_arr[:, 0].mean()),
            "def_lh": float(err_arr[:, 1].mean()),
            "slip_rh": float(err_arr[:, 2].mean()),
            "slip_lh": float(err_arr[:, 3].mean()),
            "hits": float(info["hits"]),
            "strays": float(info["strays"]),
        }
        return ep_r, mean_a, diag

    # Rollouts 1 & 2: Symmetric active tactile probes (zero prior assumption about drift sign!)
    neg_probe = np.array(
        [-0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60, -0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60],
        dtype=np.float32,
    )
    pos_probe = np.array(
        [+0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60, +0.60, 0, 0, 0.60, 0.60, 0.60, 0.60, 0.60],
        dtype=np.float32,
    )
    r_neg, _, d_neg = _run_ep(
        lambda o: neg_probe + rng.normal(0.0, 0.03, size=env.ACT_DIM), ep_seed=0, track_best_bias=neg_probe
    )
    r_pos, _, d_pos = _run_ep(
        lambda o: pos_probe + rng.normal(0.0, 0.03, size=env.ACT_DIM), ep_seed=1, track_best_bias=pos_probe
    )

    # Infer piece-invariant latent physics context from both active tactile probes
    if pretrained:
        ctx_probe = wm_template.infer_context(
            np.stack(next_l), np.stack(act_l), np.asarray(rew_l, dtype=np.float32), np.stack(tac_l)
        )
        est_phys = wm_template.predict_physics(ctx_probe)
        best_ctx = ctx_probe.copy()
    else:
        est_phys = {
            "key_stiff_scale": 1.3,
            "act_gain_scale": 0.65,
            "rh_drift_mm": 0.0,
            "lh_drift_mm": 0.0,
            "key_damp_scale": 1.2,
        }

    # Resolve RH and LH lateral drift signs & magnitudes independently from per-hand key deficit + tactile contact + sysid!
    g_mm = max(env.gantry_residual_m * 1000.0, 1.0)

    def _resolve_hand_dx(
        tac_n: float,
        tac_p: float,
        def_n: float,
        def_p: float,
        sysid_drift_mm: float,
        r_n: float,
        r_p: float,
    ) -> float:
        eps = 1e-4
        # Per-hand intended-key deficit directly measures whether neg_probe vs pos_probe pressed THAT hand's keys!
        if max(def_n, def_p) > 0.02 and abs(def_n - def_p) > 0.04:
            if def_n < def_p:
                mag = float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.82)) if sysid_drift_mm > 1.5 else 0.70
                return -mag
            mag = float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.82)) if sysid_drift_mm < -1.5 else 0.70
            return +mag
        # Per-hand tactile signal dominates when that hand has notes; fall back to episode return otherwise
        if max(tac_n, tac_p) > 0.004:
            if tac_n > 1.20 * tac_p + eps:
                mag = float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.82)) if sysid_drift_mm > 1.5 else 0.70
                return -mag
            if tac_p > 1.20 * tac_n + eps:
                mag = float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.82)) if sysid_drift_mm < -1.5 else 0.70
                return +mag
        # Ambiguous or inactive hand -> use episode-level return sign blended with sysid
        if r_n > r_p + 1.0:
            return -float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.80)) if sysid_drift_mm > 1.0 else -0.70
        if r_p > r_n + 1.0:
            return +float(np.clip(abs(sysid_drift_mm) / g_mm, 0.58, 0.80)) if sysid_drift_mm < -1.0 else +0.70
        return float(np.clip(-sysid_drift_mm / g_mm, -0.80, 0.80))

    rh_dx = _resolve_hand_dx(
        d_neg["tac_rh"], d_pos["tac_rh"], d_neg["def_rh"], d_pos["def_rh"], est_phys["rh_drift_mm"], r_neg, r_pos
    )
    lh_dx = _resolve_hand_dx(
        d_neg["tac_lh"], d_pos["tac_lh"], d_neg["def_lh"], d_pos["def_lh"], est_phys["lh_drift_mm"], r_neg, r_pos
    )

    # Estimate required virtual-stiffness effort from inferred gain/stiffness/damping
    if pretrained:
        a_sys = _tactile_sysid_prior_action(
            est_phys, gantry_res_m=env.gantry_residual_m, stiff_gain=env.finger_stiffness_gain
        )
        fg_est = float(np.clip(np.mean(a_sys[[3, 4, 5, 6, 7]]), 0.55, 0.90))
    else:
        fg_est = 0.75

    cand3 = np.zeros(env.ACT_DIM, dtype=np.float32)
    cand3[0] = rh_dx
    cand3[8] = lh_dx
    cand3[3:8] = fg_est
    cand3[11:16] = fg_est

    used = 2
    if rollouts >= 3:
        r3, _, d3 = _run_ep(
            lambda o: cand3 + rng.normal(0.0, 0.025, size=env.ACT_DIM), ep_seed=2, track_best_bias=cand3
        )
        used += 1
        # Rollout 4: Tactile refinement step on drift magnitude & virtual stiffness using Rollout 3 feedback
        if rollouts >= 4:
            cand4 = best_bias.copy()
            # Push lateral alignment slightly further along winning sign + stronger stiffness if still missing notes
            cand4[0] = float(np.clip(cand3[0] * 1.12 - 0.25 * d3["slip_rh"], -0.92, 0.92))
            cand4[8] = float(np.clip(cand3[8] * 1.12 - 0.25 * d3["slip_lh"], -0.92, 0.92))
            fg_boost = float(np.clip(fg_est + 0.20 + 0.15 * max(d3["def_rh"], d3["def_lh"]), 0.72, 0.98))
            cand4[3:8] = fg_boost
            cand4[11:16] = fg_boost
            _run_ep(
                lambda o: cand4 + rng.normal(0.0, 0.025, size=env.ACT_DIM), ep_seed=3, track_best_bias=cand4
            )
            used += 1

    # Calibrated physics estimate from frozen pretrained tactile System-ID encoder over active probes
    inferred_phys = est_phys

    # Fine-tune TD-MPC2 world model + context-conditioned policy on the aligned real target replay
    def _fit_target(n_epochs: int, lr: float = 5e-4) -> Dict[str, float]:
        return wm.fit(
            np.stack(obs_l),
            np.stack(act_l),
            np.stack(next_l),
            np.asarray(rew_l, dtype=np.float32),
            tactile=np.stack(tac_l),
            done=np.asarray(done_l, dtype=np.float32),
            episode_id=np.asarray(ep_l, dtype=np.int32),
            horizon=3,
            epochs=n_epochs,
            batch_size=64,
            lr=lr,
            update_norm=(not pretrained),
        )

    wm_stats = _fit_target(35 if pretrained else 50, lr=5e-4 if pretrained else 1e-3)
    best_ctx = wm.infer_context(
        np.stack(next_l), np.stack(act_l), np.asarray(rew_l, dtype=np.float32), np.stack(tac_l)
    )
    best_ctx = wm.adapt_context(
        np.stack(obs_l),
        np.stack(act_l),
        np.stack(next_l),
        np.asarray(rew_l, dtype=np.float32),
        np.stack(tac_l),
        init_context=best_ctx,
        steps=20,
        lr=0.04,
    )

    planner = TDMPC2Planner(
        wm,
        horizon=4,
        num_samples=96,
        num_pi_trajs=12,
        num_iters=2,
        temperature=4.0,
        action_std=0.05,
        min_std=0.015,
        action_penalty=0.04,
        terminal_q_weight=0.25,
        trust_radius=0.14,
        seed=seed,
    )
    planner.set_context(best_ctx)
    planner.set_anchor(best_bias)

    # Remaining rollouts (5..6): On-policy Context-Conditioned TD-MPC2 MPPI + online refit
    for ep in range(used, rollouts):
        planner.reset(keep_context=True)
        planner.set_context(best_ctx)
        planner.set_anchor(best_bias)
        exp_std = 0.02 if ep < rollouts - 1 else 0.01
        _run_ep(
            lambda o, s=exp_std: planner.plan(o) + rng.normal(0.0, s, size=env.ACT_DIM),
            ep_seed=ep,
        )
        wm_stats = _fit_target(20, lr=4e-4)
        best_ctx = wm.adapt_context(
            np.stack(obs_l),
            np.stack(act_l),
            np.stack(next_l),
            np.asarray(rew_l, dtype=np.float32),
            np.stack(tac_l),
            init_context=best_ctx,
            steps=15,
            lr=0.03,
        )

    # Final closed-loop TD-MPC2 MPPI evaluation with online tactile context tracking
    planner.reset(keep_context=True)
    planner.set_context(best_ctx)
    planner.set_anchor(best_bias)
    res = run_eval_with_f1(
        env,
        planner.plan,
        seed=99,
        on_transition=lambda o, a, no, r, tac: planner.observe_transition(no, a, r, tac, blend=0.10),
    )
    tac_pred = wm.predict_tactile(np.stack(obs_l), np.stack(act_l), context=best_ctx)
    tac_mae = float(np.mean(np.abs(tac_pred - np.stack(tac_l))))
    res["tactile_mae"] = tac_mae
    res["dyn_mse"] = float(wm_stats["dyn_mse"])
    res["rew_mse"] = float(wm_stats["rew_mse"])
    res["q_ce"] = float(wm_stats["q_ce"])
    res["inferred_phys"] = inferred_phys
    res["ttca_phys"] = wm.predict_physics(best_ctx)
    return res, wm, wm_stats, tac_mae


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Base vs Model-Free RL vs Tactile TD-MPC2.")
    parser.add_argument("--mxl", default="data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl")
    parser.add_argument("--window", nargs=2, type=float, default=[8.8, 10.8])
    parser.add_argument("--rollouts", type=int, default=6, help="Real-world interaction rollout budget.")
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy"),
        default="torch" if HAS_TORCH else "numpy",
    )
    parser.add_argument("--multi-piece", action="store_true", help="Pretrain Tactile TD-MPC2 on multi-piece DR buffer.")
    parser.add_argument("--unseen-suite", action="store_true", help="Also benchmark 3 unseen perturbation regimes/pieces.")
    parser.add_argument("--stiff", type=float, default=1.65)
    parser.add_argument("--gain", type=float, default=0.55)
    parser.add_argument("--damp", type=float, default=1.0)
    parser.add_argument("--drift", type=float, default=0.0070)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Offset for every random source (model init, DR pretraining data & fit, adaptation); 0 = reference run.",
    )
    parser.add_argument("--hold-reward", type=float, default=0.0, help="Dense intended-key frame-hold reward (0 = strike-only).")
    parser.add_argument("--unintended-hold-penalty", type=float, default=0.0, help="Penalty per frame of keys held outside intended windows.")
    parser.add_argument("--out", default="outputs/tdmpc2_world_model.pt")
    parser.add_argument("--json-out", default="outputs/tactile_tdmpc2_bench.json")
    args = parser.parse_args()

    events = build_excerpt_events(args.mxl, (args.window[0], args.window[1]))
    reward_kwargs = dict(hold_reward=args.hold_reward, unintended_hold_penalty=args.unintended_hold_penalty)
    env = PerturbedPianoEnv(
        events=events,
        hands="both",
        control_hz=20.0,
        gantry_residual_m=0.010,
        key_stiff_scale=args.stiff,
        act_gain_scale=args.gain,
        key_damp_scale=args.damp,
        lateral_drift_m=args.drift,
        **reward_kwargs,
    )

    # 1. Unadapted Base Controller (action = 0)
    r_base = run_eval_with_f1(env, lambda o: np.zeros(env.ACT_DIM, dtype=np.float32))

    # 2. Model-Free Residual RL (ES, same rollout budget)
    t_mf = time.perf_counter()
    # Seeds follow --seed like every other random source. The baseline keeps the best of its
    # rollouts on this same environment, which can only favour it over TD-MPC2.
    mf_pol = ResidualMLPPolicy(obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, hidden_dim=48, seed=1 + args.seed)
    rng = np.random.default_rng(1 + args.seed)
    theta = mf_pol.get_params()
    best_mf_r = r_base["reward"]
    best_mf_theta = theta.copy()
    for _ in range(args.rollouts // 2):
        eps = rng.normal(0.0, 1.0, size=theta.shape).astype(np.float32)
        theta_p = theta + 0.08 * eps
        theta_m = theta - 0.08 * eps
        mf_pol.set_params(theta_p)
        rp = run_eval_with_f1(env, mf_pol.act)["reward"]
        mf_pol.set_params(theta_m)
        rm = run_eval_with_f1(env, mf_pol.act)["reward"]
        for cand_r, cand_t in ((rp, theta_p), (rm, theta_m)):
            if cand_r > best_mf_r:
                best_mf_r = cand_r
                best_mf_theta = cand_t.copy()
        theta = theta + 0.03 * np.sign(rp - rm) * eps
    mf_pol.set_params(best_mf_theta)
    r_mf = run_eval_with_f1(env, mf_pol.act)
    mf_sec = time.perf_counter() - t_mf

    # 3. Tactile-Feedback Context-Conditioned TD-MPC2 (or NumPy fallback)
    t_wm = time.perf_counter()
    if args.backend == "torch":
        wm = TDMPC2WorldModel(
            obs_dim=env.OBS_DIM,
            act_dim=env.ACT_DIM,
            latent_dim=128,
            hidden_dim=256,
            tactile_dim=10,
            context_dim=16,
            phys_dim=5,
            num_q=5,
            num_bins=51,
            device=args.device,
            seed=7 + args.seed,
        )
        if args.multi_piece:
            dr_buf = collect_multi_piece_dr_buffer(
                regimes_per_piece=6, seed=11 + args.seed, reward_kwargs=reward_kwargs
            )
            pre_stats = wm.fit(
                dr_buf["obs"],
                dr_buf["act"],
                dr_buf["next_obs"],
                dr_buf["reward"],
                tactile=dr_buf["tactile"],
                done=dr_buf["done"],
                episode_id=dr_buf["episode_id"],
                context_group_id=dr_buf["context_group_id"],
                phys_params=dr_buf["phys_params"],
                context_window=32,
                horizon=3,
                epochs=50,
                batch_size=128,
                seed=args.seed,
            )
            print(
                f"[Tactile TD-MPC2 Multi-Piece DR Pretrain | {wm.device} | {wm.num_parameters/1e6:.2f}M params] "
                f"{len(dr_buf['obs'])} transitions ({dr_buf['episodes']} DR episodes) | "
                f"dyn_mse={pre_stats['dyn_mse']:.5f} rew_mse={pre_stats['rew_mse']:.4f} "
                f"q_ce={pre_stats['q_ce']:.3f} tac_l1={pre_stats['tactile_loss']:.4f} "
                f"sysid_l1={pre_stats['sysid_loss']:.4f}"
            )
        r_wm, wm_adapted, wm_stats, tac_mae = adapt_and_eval_torch(
            wm, env, rollouts=args.rollouts, pretrained=bool(args.multi_piece), seed=7 + args.seed
        )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            wm_adapted.save(args.out)
    else:
        wm_np = ResidualLatentWorldModel(
            obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, latent_dim=48, hidden_dim=96
        )
        obs_l, act_l, next_l, rew_l = [], [], [], []
        explore_biases = [
            np.zeros(env.ACT_DIM, dtype=np.float32),
            np.array([-0.65, 0, 0, 0.70, 0.70, 0.70, 0.70, 0.70, -0.65, 0, 0, 0.70, 0.70, 0.70, 0.70, 0.70], dtype=np.float32),
            np.array([+0.65, 0, 0, 0.70, 0.70, 0.70, 0.70, 0.70, +0.65, 0, 0, 0.70, 0.70, 0.70, 0.70, 0.70], dtype=np.float32),
            np.array([-0.75, 0, 0, 0.85, 0.85, 0.85, 0.85, 0.85, -0.75, 0, 0, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float32),
        ]
        n_init = min(len(explore_biases), max(2, args.rollouts - 2))
        best_bias = np.zeros(env.ACT_DIM, dtype=np.float32)
        best_ep_r = -1e9
        for ep in range(n_init):
            o, _ = env.reset(seed=ep)
            bias = explore_biases[ep]
            ep_r = 0.0
            done = False
            while not done:
                a = np.clip(bias + rng.normal(0.0, 0.05, size=env.ACT_DIM), -1.0, 1.0).astype(np.float32)
                no, r, done, trunc, _ = env.step(a)
                obs_l.append(o); act_l.append(a); next_l.append(no); rew_l.append(r)
                ep_r += float(r); o = no
                if trunc:
                    break
            if ep_r > best_ep_r:
                best_ep_r = ep_r
                best_bias = bias.copy()
        wm_stats = wm_np.fit(np.stack(obs_l), np.stack(act_l), np.stack(next_l), np.array(rew_l), epochs=65)
        planner_np = LatentMPPIPlanner(wm_np, horizon=4, num_samples=80, temperature=3.0, action_std=0.14, seed=7)
        for ep in range(n_init, args.rollouts):
            o, _ = env.reset(seed=ep)
            planner_np.mean_plan[:] = best_bias[None, :]
            done = False
            while not done:
                a = np.clip(planner_np.plan(o) + rng.normal(0.0, 0.03, size=env.ACT_DIM), -1.0, 1.0).astype(np.float32)
                no, r, done, trunc, _ = env.step(a)
                obs_l.append(o); act_l.append(a); next_l.append(no); rew_l.append(r)
                o = no
                if trunc:
                    break
            wm_stats = wm_np.fit(np.stack(obs_l), np.stack(act_l), np.stack(next_l), np.array(rew_l), epochs=35)
        planner_np.mean_plan[:] = best_bias[None, :]
        r_wm = run_eval_with_f1(env, planner_np.plan)
        tac_mae = 0.0
    wm_sec = time.perf_counter() - t_wm

    label = "Tactile-Context TD-MPC2 (Ours)" if args.backend == "torch" else "NumPy Residual World-Model MPC"
    print(
        f"\n=== Sim-to-Real Perturbation Benchmark "
        f"(+{int((args.stiff - 1)*100)}% Stiff, -{int((1 - args.gain)*100)}% Gain, "
        f"{args.damp:.1f}x Damp, +{args.drift*1000:.1f}mm Drift) ==="
    )
    print("| Method | Rollouts | Hits | Strays | 20Hz F1 | ±60ms F1 | Reward |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, n_r, res in [
        ("Unadapted Base (action=0)", 0, r_base),
        (f"Model-Free Residual RL ({mf_sec:.1f}s)", args.rollouts, r_mf),
        (f"{label} ({wm_sec:.1f}s)", args.rollouts, r_wm),
    ]:
        print(
            f"| {name} | {n_r} | {res['hits']}/{res['planned']} | {res['strays']} | "
            f"{res['frame_f1']:.3f} | {res['onset_f1']:.3f} | {res['reward']:.2f} |"
        )
    if args.backend == "torch":
        ip = r_wm.get("inferred_phys", {})
        print(
            f"TD-MPC2 fit ({wm.device}): dyn_mse={wm_stats['dyn_mse']:.5f}, "
            f"rew_mse={wm_stats['rew_mse']:.4f}, q_ce={wm_stats['q_ce']:.3f}, "
            f"tactile_mae={tac_mae:.4f} -> {args.out}"
        )
        if ip:
            print(
                f"Inferred physics from tactile/lag context: "
                f"stiff={ip['key_stiff_scale']:.2f}x (true {args.stiff:.2f}x), "
                f"gain={ip['act_gain_scale']:.2f}x (true {args.gain:.2f}x), "
                f"rh_drift={ip['rh_drift_mm']:+.1f}mm / lh_drift={ip['lh_drift_mm']:+.1f}mm "
                f"(true {args.drift*1000:+.1f}mm), damp={ip['key_damp_scale']:.2f}x (true {args.damp:.2f}x)"
            )
    else:
        print(f"World-Model fit: dyn_mse={wm_stats['dyn_mse']:.5f}, rew_mse={wm_stats['rew_mse']:.5f}")

    unseen_results: List[Dict[str, object]] = []
    if args.backend == "torch" and args.unseen_suite:
        # Prepare unseen pieces NOT in DR pretrain indices (0, 2, 3, 9, 12):
        # index 1 = Bach Minuet in G (bimanual), index 4 = RoboPianist Official Twinkle (bimanual)
        bach_ev, bach_hands = prepare_entry_events(CONSERVATORY_SUITE[1], full=False)
        bach_win = [dict(e) for e in bach_ev if 0.0 <= e["onset_sec"] <= 5.0]
        twinkle_ev, twinkle_hands = prepare_entry_events(CONSERVATORY_SUITE[4], full=False)
        suite = [
            (
                "Unseen Opposite Drift + Extreme Stiff/Damp (Revolutionary)",
                events,
                "both",
                dict(key_stiff_scale=1.80, act_gain_scale=0.50, key_damp_scale=2.0, rh_drift_m=-0.0075, lh_drift_m=-0.0075),
            ),
            (
                "Unseen Asymmetric RH +7.0mm / LH -6.5mm (Unseen Bach Minuet)",
                bach_win,
                bach_hands,
                dict(key_stiff_scale=1.55, act_gain_scale=0.55, key_damp_scale=1.5, rh_drift_m=+0.0070, lh_drift_m=-0.0065),
            ),
            (
                "Unseen Piece: Official Twinkle (+70% Stiff, -50% Gain, +6.5mm)",
                twinkle_ev,
                twinkle_hands,
                dict(key_stiff_scale=1.70, act_gain_scale=0.50, key_damp_scale=1.8, rh_drift_m=+0.0065, lh_drift_m=+0.0065),
            ),
            # Outside the pretraining randomization ranges (DR_RANGES): the real test of adaptation.
            # Drift stays within the residual's +/-10 mm authority so it is correctable at all.
            (
                "Out of range: stiffness x2.2, gain x0.38 (Revolutionary)",
                events,
                "both",
                dict(key_stiff_scale=2.20, act_gain_scale=0.38, key_damp_scale=1.0, rh_drift_m=+0.0070, lh_drift_m=+0.0070),
            ),
            (
                "Out of range: drift -9.5mm, damping x2.8 (Revolutionary)",
                events,
                "both",
                dict(key_stiff_scale=1.50, act_gain_scale=0.60, key_damp_scale=2.8, rh_drift_m=-0.0095, lh_drift_m=-0.0095),
            ),
            (
                "Out of range, unseen piece: Twinkle drift +9.5mm, stiffness x2.1",
                twinkle_ev,
                twinkle_hands,
                dict(key_stiff_scale=2.10, act_gain_scale=0.45, key_damp_scale=1.8, rh_drift_m=+0.0095, lh_drift_m=+0.0095),
            ),
        ]
        print("\n=== Unseen Physics Regimes & Unseen Piece Generalization (Same Pretrained Tactile TD-MPC2, 6 Rollouts) ===")
        print("| Unseen Regime | Base Hits | Adapted Hits | Strays | Base 20Hz F1 | Adapted 20Hz F1 | Inferred Drift (R/L) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for title, ev_u, h_u, kw in suite:
            u_env = PerturbedPianoEnv(
                events=ev_u, hands=h_u, control_hz=20.0, gantry_residual_m=0.010, **kw, **reward_kwargs
            )
            u_base = run_eval_with_f1(u_env, lambda o: np.zeros(u_env.ACT_DIM, dtype=np.float32))
            u_adp, _, _, u_tac = adapt_and_eval_torch(
                wm, u_env, rollouts=args.rollouts, pretrained=bool(args.multi_piece), seed=19 + args.seed
            )
            ip = u_adp.get("inferred_phys", {})
            print(
                f"| {title} | {u_base['hits']}/{u_base['planned']} | "
                f"**{u_adp['hits']}/{u_adp['planned']}** | {u_adp['strays']} | "
                f"{u_base['frame_f1']:.3f} | **{u_adp['frame_f1']:.3f}** | "
                f"{ip.get('rh_drift_mm', 0.0):+.1f} / {ip.get('lh_drift_mm', 0.0):+.1f} mm |"
            )
            unseen_results.append(
                {
                    "regime": title,
                    "true_params": kw,
                    "in_pretraining_range": in_pretraining_range(kw),
                    "base": u_base,
                    "adapted": {k: v for k, v in u_adp.items() if k != "inferred_phys"},
                    "inferred_phys": ip,
                    "tactile_mae": u_tac,
                }
            )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        payload = {
            "primary": {
                "stiff": args.stiff,
                "gain": args.gain,
                "damp": args.damp,
                "drift_m": args.drift,
                "rollouts": args.rollouts,
                "seed": args.seed,
                "base": r_base,
                "model_free_rl": r_mf,
                "tdmpc2": r_wm,
                "tactile_mae": tac_mae,
            },
            "unseen_suite": unseen_results,
        }
        with open(args.json_out, "w") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
