"""Fast Zero-Shot Kinematic Teacher -> Multi-Song Trajectory Dataset Engine.

Unlike RP1M/OmniPianist (which required >2,000 per-song RL training runs to
build expert demonstrations), RoboPianist's kinematics-grounded DP + analytical/QP
controller synthesizes high-F1 bimanual Shadow Hand trajectories zero-shot in
seconds per piece.

Records synchronized 20 Hz `(obs, action, next_obs, tactile, piece_id)`
transitions directly from MuJoCo under full Earth gravity (-9.81 m/s^2) for:
  1. Distilling a PyTorch Action-Chunking Flow Matching Transformer (`train_flow_generalist.py`).
  2. Training a PyTorch TD-MPC2 Contact-Aware Latent World Model (`world_model.py`).

Supports all 22 built-in Conservatory + Legacy scores, full-length `--full`
recording, and arbitrary `--extra-dir` score folders (e.g., 50-150+ GiantMIDI
`.mid` / `.mxl` files).

Usage:
    PYTHONPATH=. python scripts/generate_dataset.py --max-pieces 16 --out outputs/kinematic_teacher_dataset.npz
    PYTHONPATH=. python scripts/generate_dataset.py --all-builtin --full --out outputs/full_conservatory_dataset.npz
    PYTHONPATH=. python scripts/generate_dataset.py --extra-dir data/giantmidi --max-pieces 100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LEGACY_SUITE, LadderEntry, prepare_entry_events
from src.paths import resolve_repo_path
from src.control.player import KEY_DOWN, TY_NOMINAL, TZ_PRESS, HandPlayer, schedule_notes

# Compact 50-DOF key-anchored bimanual actuated target layout:
# RH: [tx - anchor_x, ty, tz, 22 finger joints] (25) + LH: [tx - anchor_x, ty, tz, 22 finger joints] (25)
FINGER_JOINT_SUFFIXES = [
    "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
    "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1",
    "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
]
ACT_DIM_SINGLE = 3 + len(FINGER_JOINT_SUFFIXES)  # 25
ACT_DIM_FULL = 2 * ACT_DIM_SINGLE  # 50
# Legacy bimanual observation (202-D):
LOOKAHEAD_NOTES = 4
LOOKAHEAD_FEATS = 6  # [dx_to_cur_tx, dx_to_anchor0, is_black, finger_norm, dt_onset, dt_release]
OBS_DIM_TEACHER = 12 + 2 * len(FINGER_JOINT_SUFFIXES) + 10 + 2 * LOOKAHEAD_NOTES * LOOKAHEAD_FEATS + 88  # 202

# Z2 Mirror-Equivariant Single-Hand Canonical Observation (167-D, zero absolute-key shortcut!):
#   gantry_rel(6) + finger_qpos(22) + finger_qvel(22) + tactile(5) + bimanual_ctx(3)
#   + finger_next_is_black(5) + 8-note lookahead(8*13=104) = 167
MIRROR_LOOKAHEAD_NOTES = 8
MIRROR_LOOKAHEAD_FEATS = 13  # [dx_cur, dx_anc, is_black, finger_oh(5), dt_on, dt_rel, is_active, key_depth, vel]
OBS_DIM_MIRROR = 6 + 2 * len(FINGER_JOINT_SUFFIXES) + 5 + 3 + 5 + MIRROR_LOOKAHEAD_NOTES * MIRROR_LOOKAHEAD_FEATS  # 167
# Z2 Mirror-Equivariant v2 Finger-Aligned + Leap-Aware Canonical Observation (120-D):
#   tactile(5) + bimanual_ctx(3) + 5 finger-aligned slots (5*18=90) + cluster transport/leap context (22) = 120
#   Zero self-qpos/qvel causal confusion, O(1) per-finger geometry, explicit leap origin & phase.
OBS_DIM_MIRROR_V2 = 8 + 5 * 18 + 22  # 120
ACT_DIM_MIRROR = ACT_DIM_SINGLE  # 25


def strip_proprio_mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Remove self-qpos/qvel/cur_tx causal-confusion shortcuts from 167-D (or 162-D) mirror obs.

    Keeps the 109-D purely score-conditioned + contact-feedback features:
      - tactile (5) + bimanual partner context (3) + pure-score finger_next_is_black (5) = 13
      - 8-note lookahead without `dx_cur` (8 x 12 = 96):
        `[dx_anc, is_black, finger_oh(5), dt_onset, dt_release, is_active, key_depth, vel]`
    Eliminates copy-current-state freezing (de Haan et al., NeurIPS 2019) completely.
    """
    arr = np.asarray(obs, dtype=np.float32)
    single = arr.ndim == 1
    x = arr[None, :] if single else arr
    has_regime = x.shape[1] == OBS_DIM_MIRROR
    base = 63 if has_regime else 58
    parts = [x[:, 50:base]]
    for i in range(MIRROR_LOOKAHEAD_NOTES):
        off = base + i * MIRROR_LOOKAHEAD_FEATS
        # Skip off+0 (dx_cur depends on cur_tx); keep off+1..off+13 (12 features)
        parts.append(x[:, off + 1 : off + MIRROR_LOOKAHEAD_FEATS])
    out = np.concatenate(parts, axis=1).astype(np.float32)
    return out[0] if single else out


def _anchor_key_x(player: HandPlayer, notes, t: float, fallback_x: float) -> float:
    upcoming = [n for n in notes if n.release >= t - 0.01]
    if not upcoming:
        return fallback_x
    # If a chord/cluster is active (or imminent within 30ms), anchor to the mean X of
    # the LATEST active cluster so sustained bass notes never pin anchor_x behind a leap.
    active = [n for n in upcoming if n.onset <= t + 0.03]
    ref_onset = active[-1].onset if active else upcoming[0].onset
    cluster_xs = [
        float(player._key_box[n.pitch][0])
        for n in upcoming
        if abs(n.onset - ref_onset) <= 0.03 and n.pitch in player._key_box
    ]
    if cluster_xs:
        return float(np.mean(cluster_xs))
    if upcoming[0].pitch in player._key_box:
        return float(player._key_box[upcoming[0].pitch][0])
    return fallback_x


def extract_tactile_forces(player: HandPlayer) -> np.ndarray:
    """Read raw 10-D fingertip MuJoCo touch sensor forces `[rh_1..5, lh_1..5]` (Newtons)."""
    forces = np.zeros(10, dtype=np.float32)
    d = player.data
    for idx, (side, f) in enumerate([(s, f) for s in ("rh", "lh") for f in range(1, 6)]):
        sadr = player._touch_sensors.get(f"{side}_touch_{f}")
        if sadr is not None:
            forces[idx] = float(d.sensordata[sadr])
    return forces


def extract_teacher_obs(
    player: HandPlayer,
    t: float,
    rh_notes,
    lh_notes,
) -> np.ndarray:
    """Build 202-dim translation-invariant hand-centric state vector:
      - gantry_rel (12): [tx - anchor_x, ty, tz, vx*0.2, vy*0.2, vz*0.2] for RH & LH
      - finger_qpos (44): current RH (22) + LH (22) finger joint positions
      - tactile (10): tanh-normalized 10-fingertip touch forces
      - score lookahead (48): next 4 RH + 4 LH notes (6 hand-centric features each)
      - keys (88): normalized piano key depressions
    """
    obs = np.zeros(OBS_DIM_TEACHER, dtype=np.float32)
    d = player.data
    rh = player.rh
    rh_tx = float(d.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    rh_ax = _anchor_key_x(player, rh_notes, t, rh_tx)
    obs[0] = float(np.clip((rh_tx - rh_ax) * 5.0, -3.0, 3.0))
    obs[1] = float(d.qpos[rh._joint_q[rh._gantry_map["ty"]]])
    obs[2] = float(d.qpos[rh._joint_q[rh._gantry_map["tz"]]])
    for i, ax in enumerate(("tx", "ty", "tz")):
        obs[3 + i] = float(d.qvel[rh._joint_dof[rh._gantry_map[ax]]]) * 0.2

    lh_tx = rh_tx
    lh_ax = rh_ax
    if player.lh is not None:
        lh = player.lh
        lh_tx = float(d.qpos[lh._joint_q[lh._gantry_map["tx"]]])
        lh_ax = _anchor_key_x(player, lh_notes, t, lh_tx)
        obs[6] = float(np.clip((lh_tx - lh_ax) * 5.0, -3.0, 3.0))
        obs[7] = float(d.qpos[lh._joint_q[lh._gantry_map["ty"]]])
        obs[8] = float(d.qpos[lh._joint_q[lh._gantry_map["tz"]]])
        for i, ax in enumerate(("tx", "ty", "tz")):
            obs[9 + i] = float(d.qvel[lh._joint_dof[lh._gantry_map[ax]]]) * 0.2

    # 44 current finger joint positions (RH 22 + LH 22)
    cursor = 12
    for arm in (player.rh, player.lh):
        if arm is not None:
            for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
                jn = f"{arm.prefix}_{suf}"
                if jn in arm._joint_q:
                    obs[cursor + j_i] = float(d.qpos[arm._joint_q[jn]])
        cursor += len(FINGER_JOINT_SUFFIXES)

    # 10 fingertip tactile forces (scaled)
    forces = extract_tactile_forces(player)
    obs[cursor : cursor + 10] = np.tanh(forces * 0.2)
    cursor += 10

    # Translation-invariant 4-note lookahead for RH & LH (spans >= 400ms action chunk)
    def _fill_lookahead(notes, base_idx: int, cur_tx: float, anchor_x: float) -> None:
        upcoming = [n for n in notes if n.release >= t - 0.01][:LOOKAHEAD_NOTES]
        for i, n in enumerate(upcoming):
            kx = float(player._key_box[n.pitch][0]) if n.pitch in player._key_box else cur_tx
            is_b = 1.0 if player._key_black.get(n.pitch, False) else 0.0
            dt_on = float(np.clip(n.onset - t, -0.30, 1.0))
            dt_rel = float(np.clip(n.release - t, -0.10, 1.5))
            off = base_idx + LOOKAHEAD_FEATS * i
            obs[off + 0] = float(np.clip((kx - cur_tx) * 5.0, -2.5, 2.5))
            obs[off + 1] = float(np.clip((kx - anchor_x) * 5.0, -2.5, 2.5))
            obs[off + 2] = is_b
            obs[off + 3] = (float(n.finger) - 3.0) / 2.0
            obs[off + 4] = dt_on
            obs[off + 5] = dt_rel

    _fill_lookahead(rh_notes, cursor, rh_tx, rh_ax)
    cursor += LOOKAHEAD_NOTES * LOOKAHEAD_FEATS
    _fill_lookahead(lh_notes, cursor, lh_tx, lh_ax)
    cursor += LOOKAHEAD_NOTES * LOOKAHEAD_FEATS

    # 88 normalized piano key depressions
    for midi, qadr in player._key_q.items():
        scale = player._key_scale.get(midi, 1.0)
        obs[cursor + (midi - 21)] = float(np.clip(float(d.qpos[qadr]) * scale / KEY_DOWN, 0.0, 1.5))
    return obs


def extract_teacher_action(
    player: HandPlayer,
    t: float = 0.0,
    rh_notes=None,
    lh_notes=None,
) -> np.ndarray:
    """Extract 50-dim key-anchored translation-invariant bimanual action:
    (gantry_x - anchor_key_x, gantry_y, gantry_z) + 22 finger joint targets per hand."""
    act = np.zeros(ACT_DIM_FULL, dtype=np.float32)
    half = 3 + len(FINGER_JOINT_SUFFIXES)
    notes_pair = (rh_notes or [], lh_notes or [])
    for arm_idx, arm in enumerate((player.rh, player.lh)):
        if arm is None:
            continue
        off = arm_idx * half
        ax = _anchor_key_x(player, notes_pair[arm_idx], t, float(arm._gantry[0]))
        act[off + 0] = float(arm._gantry[0] - ax)
        act[off + 1] = float(arm._gantry[1])
        act[off + 2] = float(arm._gantry[2])
        for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
            jn = f"{arm.prefix}_{suf}"
            act[off + 3 + j_i] = float(arm._joints.get(jn, 0.0))
    return act


def apply_teacher_action(
    player: HandPlayer,
    action: np.ndarray,
    t: float = 0.0,
    rh_notes=None,
    lh_notes=None,
) -> None:
    """Apply a 50-dim key-anchored bimanual action directly to MuJoCo actuators."""
    act = np.asarray(action, dtype=float).reshape(ACT_DIM_FULL)
    half = 3 + len(FINGER_JOINT_SUFFIXES)
    notes_pair = (rh_notes or [], lh_notes or [])
    for arm_idx, arm in enumerate((player.rh, player.lh)):
        if arm is None:
            continue
        off = arm_idx * half
        ax = _anchor_key_x(player, notes_pair[arm_idx], t, float(arm._gantry[0]))
        gantry = np.array([ax + act[off + 0], act[off + 1], act[off + 2]], dtype=float)
        for ax_i, axis_n in enumerate(("tx", "ty", "tz")):
            lo, hi = arm._joint_range[arm._gantry_map[axis_n]]
            gantry[ax_i] = float(np.clip(gantry[ax_i], lo, hi))
        joints = dict(arm._joints)
        for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
            jn = f"{arm.prefix}_{suf}"
            if jn in joints:
                joints[jn] = float(act[off + 3 + j_i])
        arm._gantry = gantry.copy()
        arm._joints = joints
        arm._command(gantry, joints)


def extract_hand_mirror_obs(
    player: HandPlayer,
    arm,
    hand_notes,
    other_arm,
    t: float,
) -> Tuple[np.ndarray, float, float]:
    """Build 162-D Z2 mirror-equivariant canonical single-hand observation.

    Exploits exact RH<->LH X-mirror equivariance (`s = +1` RH, `s = -1` LH)
    so a single policy controls both hands with zero absolute-key memorization.
    Returns `(obs_162, anchor_x, mirror_sign)`.
    """
    s = 1.0 if arm.hand == "right" else -1.0
    d = player.data
    obs = np.zeros(OBS_DIM_MIRROR, dtype=np.float32)

    cur_tx = float(d.qpos[arm._joint_q[arm._gantry_map["tx"]]])
    cur_ty = float(d.qpos[arm._joint_q[arm._gantry_map["ty"]]])
    cur_tz = float(d.qpos[arm._joint_q[arm._gantry_map["tz"]]])
    cur_vx = float(d.qvel[arm._joint_dof[arm._gantry_map["tx"]]])
    cur_vy = float(d.qvel[arm._joint_dof[arm._gantry_map["ty"]]])
    cur_vz = float(d.qvel[arm._joint_dof[arm._gantry_map["tz"]]])
    ax = _anchor_key_x(player, hand_notes, t, cur_tx)

    # 1) Canonical gantry state relative to anchor_x (6)
    obs[0] = float(np.clip(s * (cur_tx - ax) * 5.0, -3.0, 3.0))
    obs[1] = float(np.clip((cur_ty - TY_NOMINAL) * 10.0, -3.0, 3.0))
    obs[2] = float(np.clip((cur_tz - TZ_PRESS) * 20.0, -3.0, 3.0))
    obs[3] = float(np.clip(s * cur_vx * 0.2, -3.0, 3.0))
    obs[4] = float(np.clip(cur_vy * 0.2, -3.0, 3.0))
    obs[5] = float(np.clip(cur_vz * 0.2, -3.0, 3.0))

    # 2) Finger joint positions (22) & velocities (22) — identical across RH/LH under Z2 mirror!
    c = 6
    for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
        jn = f"{arm.prefix}_{suf}"
        if jn in arm._joint_q:
            obs[c + j_i] = float(d.qpos[arm._joint_q[jn]])
            obs[c + 22 + j_i] = float(np.clip(d.qvel[arm._joint_dof[jn]] * 0.05, -3.0, 3.0))
    c += 44

    # 3) Fingertip tactile forces for this hand (5)
    for f in range(1, 6):
        sadr = player._touch_sensors.get(f"{arm.prefix}_touch_{f}")
        if sadr is not None:
            obs[c + (f - 1)] = float(np.tanh(float(d.sensordata[sadr]) * 0.2))
    c += 5

    # 4) Bimanual partner separation context (3)
    if other_arm is not None:
        o_tx = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tx"]]])
        o_tz = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tz"]]])
        # Always positive when RH is to the right of LH: s * (cur_tx - o_tx) == (rh_tx - lh_tx)
        sep_x = s * (cur_tx - o_tx)
        obs[c + 0] = float(np.clip(sep_x * 2.0, -1.0, 3.0))
        obs[c + 1] = float(np.clip((o_tz - cur_tz) * 10.0, -2.0, 2.0))
        o_active = any(
            float(d.sensordata[player._touch_sensors[f"{other_arm.prefix}_touch_{f}"]]) > 0.1
            for f in range(1, 6)
            if f"{other_arm.prefix}_touch_{f}" in player._touch_sensors
        )
        obs[c + 2] = 1.0 if o_active else 0.0
    else:
        obs[c + 0] = 2.0
    c += 3

    # 4b) Pure-score per-finger upcoming regime (5): 1.0 if finger's next note is black or unused
    future_all = [n for n in hand_notes if n.release >= t - 0.01]
    for f in range(1, 6):
        nxt_f = next((n for n in future_all if int(n.finger) == f), None)
        obs[c + (f - 1)] = 1.0 if (nxt_f is None or player._key_black.get(nxt_f.pitch, False)) else 0.0
    c += 5

    # 5) 8-note canonical score lookahead (8 x 13 = 104)
    upcoming = future_all[:MIRROR_LOOKAHEAD_NOTES]
    for i in range(MIRROR_LOOKAHEAD_NOTES):
        off = c + i * MIRROR_LOOKAHEAD_FEATS
        if i >= len(upcoming):
            # Clean sentinel padding for inactive slots
            obs[off + 8] = 1.0   # dt_onset far future
            obs[off + 9] = 1.5   # dt_release far future
            continue
        n = upcoming[i]
        kx = float(player._key_box[n.pitch][0]) if n.pitch in player._key_box else cur_tx
        is_b = 1.0 if player._key_black.get(n.pitch, False) else 0.0
        dt_on = float(np.clip(n.onset - t, -0.35, 1.0))
        dt_rel = float(np.clip(n.release - t, -0.10, 1.5))
        is_act = 1.0 if (n.onset - 0.035 <= t <= n.release) else 0.0
        qadr = player._key_q.get(n.pitch)
        kdepth = (
            float(np.clip(float(d.qpos[qadr]) * player._key_scale.get(n.pitch, 1.0) / KEY_DOWN, 0.0, 1.5))
            if qadr is not None
            else 0.0
        )
        obs[off + 0] = float(np.clip(s * (kx - cur_tx) * 5.0, -3.0, 3.0))
        obs[off + 1] = float(np.clip(s * (kx - ax) * 5.0, -3.0, 3.0))
        obs[off + 2] = is_b
        if 1 <= int(n.finger) <= 5:
            obs[off + 3 + (int(n.finger) - 1)] = 1.0
        obs[off + 8] = dt_on
        obs[off + 9] = dt_rel
        obs[off + 10] = is_act
        obs[off + 11] = kdepth
        obs[off + 12] = float(np.clip(n.velocity / 127.0, 0.1, 1.0))

    return obs, ax, s


def extract_hand_mirror_v2_obs(
    player: HandPlayer,
    arm,
    hand_notes,
    other_arm,
    t: float,
) -> Tuple[np.ndarray, float, float]:
    """Build 120-D Z2 Mirror-Equivariant Finger-Aligned + Leap-Aware canonical observation.

    Purely score-conditioned + live physical contact/key-depth feedback (zero self-qpos
    causal-confusion shortcut):
      - [0:8]    tactile(5) + bimanual partner separation/z/activity(3)
      - [8:98]   5 fixed per-finger slots (f=1..5, 18 features each):
                 curr(11): [has, dx_anc, is_black, dt_on, dt_on_fast, dt_rel, dt_rel_fast,
                            is_active, is_striking, key_depth, vel]
                 next(4):  [has, dx_anc, is_black, dt_on]
                 prev(3):  [has, dx_anc, dt_since_prev_rel]
      - [98:120] hand-level cluster transport & leap-phase context (22):
                 curr_cl(8) + prev_cl(7, incl. leap_progress) + next_cl(7)
    """
    s = 1.0 if arm.hand == "right" else -1.0
    d = player.data
    obs = np.zeros(OBS_DIM_MIRROR_V2, dtype=np.float32)

    cur_tx = float(d.qpos[arm._joint_q[arm._gantry_map["tx"]]])
    cur_tz = float(d.qpos[arm._joint_q[arm._gantry_map["tz"]]])
    ax = _anchor_key_x(player, hand_notes, t, cur_tx)

    # 1) Tactile forces (5) + bimanual partner context (3)
    for f in range(1, 6):
        sadr = player._touch_sensors.get(f"{arm.prefix}_touch_{f}")
        if sadr is not None:
            obs[f - 1] = float(np.tanh(float(d.sensordata[sadr]) * 0.2))

    if other_arm is not None:
        o_tx = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tx"]]])
        o_tz = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tz"]]])
        obs[5] = float(np.clip(s * (cur_tx - o_tx) * 2.0, -1.0, 3.0))
        obs[6] = float(np.clip((o_tz - cur_tz) * 10.0, -2.0, 2.0))
        o_active = any(
            float(d.sensordata[player._touch_sensors[f"{other_arm.prefix}_touch_{f}"]]) > 0.1
            for f in range(1, 6)
            if f"{other_arm.prefix}_touch_{f}" in player._touch_sensors
        )
        obs[7] = 1.0 if o_active else 0.0
    else:
        obs[5] = 2.0

    # Partition notes once into past (released) vs future/active
    past = [n for n in hand_notes if n.release < t - 0.01]
    future = [n for n in hand_notes if n.release >= t - 0.01]

    # 2) Fixed per-finger aligned slots: f = 1..5 (5 x 18 = 90)
    fut_by_f: Dict[int, list] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for n in future:
        fi = int(n.finger)
        if 1 <= fi <= 5 and len(fut_by_f[fi]) < 2:
            fut_by_f[fi].append(n)
    prev_by_f: Dict[int, object] = {}
    for n in reversed(past):
        fi = int(n.finger)
        if 1 <= fi <= 5 and fi not in prev_by_f:
            prev_by_f[fi] = n
            if len(prev_by_f) == 5:
                break

    for f in range(1, 6):
        off = 8 + (f - 1) * 18
        fl = fut_by_f[f]
        if fl:
            cn = fl[0]
            kx = float(player._key_box[cn.pitch][0]) if cn.pitch in player._key_box else ax
            qadr = player._key_q.get(cn.pitch)
            kdepth = (
                float(np.clip(float(d.qpos[qadr]) * player._key_scale.get(cn.pitch, 1.0) / KEY_DOWN, 0.0, 1.5))
                if qadr is not None
                else 0.0
            )
            dt_on = float(cn.onset - t)
            dt_rel = float(cn.release - t)
            obs[off + 0] = 1.0
            obs[off + 1] = float(np.clip(s * (kx - ax) * 5.0, -3.5, 3.5))
            obs[off + 2] = 1.0 if player._key_black.get(cn.pitch, False) else 0.0
            obs[off + 3] = float(np.clip(dt_on, -0.5, 1.5))
            obs[off + 4] = float(np.clip(dt_on * 5.0, -1.5, 2.0))
            obs[off + 5] = float(np.clip(dt_rel, -0.15, 2.0))
            obs[off + 6] = float(np.clip(dt_rel * 5.0, -1.0, 2.0))
            obs[off + 7] = 1.0 if (cn.onset - 0.04 <= t <= cn.release) else 0.0
            obs[off + 8] = 1.0 if (-0.045 <= (t - cn.onset) <= 0.065) else 0.0
            obs[off + 9] = kdepth
            obs[off + 10] = float(np.clip(cn.velocity / 127.0, 0.1, 1.0))
        else:
            obs[off + 3] = 1.5
            obs[off + 4] = 2.0
            obs[off + 5] = 2.0
            obs[off + 6] = 2.0

        if len(fl) > 1:
            nn = fl[1]
            nkx = float(player._key_box[nn.pitch][0]) if nn.pitch in player._key_box else ax
            obs[off + 11] = 1.0
            obs[off + 12] = float(np.clip(s * (nkx - ax) * 5.0, -3.5, 3.5))
            obs[off + 13] = 1.0 if player._key_black.get(nn.pitch, False) else 0.0
            obs[off + 14] = float(np.clip(nn.onset - t, 0.0, 2.0))
        else:
            obs[off + 14] = 2.0

        pn = prev_by_f.get(f)
        if pn is not None:
            pkx = float(player._key_box[pn.pitch][0]) if pn.pitch in player._key_box else ax
            obs[off + 15] = 1.0
            obs[off + 16] = float(np.clip(s * (pkx - ax) * 5.0, -3.5, 3.5))
            obs[off + 17] = float(np.clip(t - pn.release, 0.0, 1.5))
        else:
            obs[off + 17] = 1.5

    # 3) Hand-level cluster transport & leap-phase context (22: [98:120])
    def _cl_stats(cl):
        xs = [float(player._key_box[n.pitch][0]) for n in cl if n.pitch in player._key_box]
        cx = float(np.mean(xs)) if xs else ax
        dxs = [s * (x - ax) * 5.0 for x in xs] or [0.0]
        fgs = [float(n.finger) for n in cl if 1 <= int(n.finger) <= 5] or [3.0]
        bfrac = sum(1 for n in cl if player._key_black.get(n.pitch, False)) / float(max(1, len(cl)))
        return (
            float(np.clip(s * (cx - ax) * 5.0, -3.5, 3.5)),
            float(np.clip(min(dxs), -3.5, 3.5)),
            float(np.clip(max(dxs), -3.5, 3.5)),
            float((np.mean(fgs) - 3.0) * 0.5),
            float(bfrac),
        )

    c0 = 98
    curr_on = t + 1.5
    if future:
        active = [n for n in future if n.onset <= t + 0.03]
        ref_on = active[-1].onset if active else future[0].onset
        curr_cl = [n for n in future if abs(n.onset - ref_on) <= 0.03]
        curr_on = float(curr_cl[0].onset)
        _, mn_dx, mx_dx, mf_n, bf = _cl_stats(curr_cl)
        obs[c0 + 0] = mn_dx
        obs[c0 + 1] = mx_dx
        obs[c0 + 2] = float(np.clip(mx_dx - mn_dx, 0.0, 3.0))
        obs[c0 + 3] = mf_n
        obs[c0 + 4] = bf
        obs[c0 + 5] = float(len(curr_cl)) / 5.0
        obs[c0 + 6] = float(np.clip((curr_on - t) * 5.0, -1.5, 2.0))
        obs[c0 + 7] = float(np.clip(max(n.release for n in curr_cl) - t, -0.1, 2.0))

        # Next distinct onset cluster after curr_cl
        later = [n for n in future if n.onset > ref_on + 0.03]
        if later:
            nxt_on = later[0].onset
            nxt_cl = [n for n in later if abs(n.onset - nxt_on) <= 0.03]
            ncx, nmn, _, nmf, nbf = _cl_stats(nxt_cl)
            obs[c0 + 15] = 1.0
            obs[c0 + 16] = ncx
            obs[c0 + 17] = nmf
            obs[c0 + 18] = nmn
            obs[c0 + 19] = nbf
            obs[c0 + 20] = float(np.clip(nxt_on - t, 0.0, 2.0))
            obs[c0 + 21] = float(np.clip((nxt_on - t) * 5.0, -1.5, 2.0))
        else:
            obs[c0 + 20] = 2.0
            obs[c0 + 21] = 2.0
    else:
        obs[c0 + 6] = 2.0
        obs[c0 + 7] = 2.0
        obs[c0 + 20] = 2.0
        obs[c0 + 21] = 2.0

    # Previous (just-released) cluster -> leap origin & smooth transport progress
    if past:
        p_ref = past[-1].onset
        prev_cl = [n for n in past[-8:] if abs(n.onset - p_ref) <= 0.03]
        pcx, pmn, _, pmf, pbf = _cl_stats(prev_cl)
        p_rel = max(n.release for n in prev_cl)
        dt_since = max(0.0, float(t - p_rel))
        dt_rem = max(0.0, float(curr_on - t))
        leap_prog = dt_since / max(0.02, dt_since + dt_rem)
        obs[c0 + 8] = 1.0
        obs[c0 + 9] = pcx
        obs[c0 + 10] = pmf
        obs[c0 + 11] = pmn
        obs[c0 + 12] = pbf
        obs[c0 + 13] = float(np.clip(dt_since, 0.0, 1.5))
        obs[c0 + 14] = float(np.clip(leap_prog, 0.0, 1.0))
    else:
        obs[c0 + 13] = 1.5
        obs[c0 + 14] = 1.0

    return obs, ax, s


def extract_hand_world_action(arm) -> np.ndarray:
    """Extract 25-D world-space target `[tx_world, ty, tz, 22 finger joints]` for one arm."""
    act = np.zeros(ACT_DIM_MIRROR, dtype=np.float32)
    act[0] = float(arm._gantry[0])
    act[1] = float(arm._gantry[1])
    act[2] = float(arm._gantry[2])
    for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
        jn = f"{arm.prefix}_{suf}"
        act[3 + j_i] = float(arm._joints.get(jn, 0.0))
    return act


def apply_hand_world_action(arm, act_world: np.ndarray) -> None:
    """Apply a 25-D world-space target `[tx_world, ty, tz, 22 finger joints]` to one arm."""
    a = np.asarray(act_world, dtype=float).reshape(ACT_DIM_MIRROR)
    gantry = a[:3].copy()
    for ax_i, axis_n in enumerate(("tx", "ty", "tz")):
        lo, hi = arm._joint_range[arm._gantry_map[axis_n]]
        gantry[ax_i] = float(np.clip(gantry[ax_i], lo, hi))
    joints = dict(arm._joints)
    for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
        jn = f"{arm.prefix}_{suf}"
        if jn in joints:
            lo, hi = arm._joint_range[jn]
            joints[jn] = float(np.clip(a[3 + j_i], lo, hi))
    arm._gantry = gantry
    arm._joints = joints
    arm._command(gantry, joints)


def collect_music21_corpus_entries(
    max_corpus: int = 36,
    window: Optional[tuple] = (0.0, 24.0),
) -> List[LadderEntry]:
    """Curate diverse classical multi-part scores from built-in `music21.corpus` (zero downloads)."""
    import music21 as m21

    picks: List[Tuple[str, str]] = []
    # Mix diverse Romantic/Classical composers + Bach chorales/inventions
    for comp, limit in (
        ("chopin", 4),
        ("schumann", 6),
        ("schubert", 4),
        ("handel", 4),
        ("mozart", 8),
        ("beethoven", 8),
        ("haydn", 6),
        ("bach", max(10, max_corpus)),
    ):
        paths = [
            str(p)
            for p in m21.corpus.getComposer(comp)
            if str(p).endswith((".mxl", ".xml", ".krn", ".mid"))
        ]
        # Deterministic even spread across composer catalog
        if len(paths) > limit:
            idxs = np.linspace(0, len(paths) - 1, limit, dtype=int)
            paths = [paths[i] for i in idxs]
        for p in paths:
            low = p.lower()
            # Never overlap held-out test pieces
            if any(k in low for k in ("twinkle", "nocturne", "op9")):
                continue
            picks.append((comp.title(), p))

    out: List[LadderEntry] = []
    seen = set()
    for comp, sp in picks:
        if sp in seen or not os.path.exists(sp):
            continue
        seen.add(sp)
        base = os.path.splitext(os.path.basename(sp))[0]
        out.append(LadderEntry("Corpus", f"M21:{comp}:{base}", sp, "both", window))
        if len(out) >= max_corpus:
            break
    return out


def collect_score_entries(
    max_pieces: int = 16,
    all_builtin: bool = False,
    extra_dir: Optional[str] = None,
    music21_corpus: int = 0,
    window: Optional[tuple] = (0.0, 22.0),
) -> List[LadderEntry]:
    """Assemble unique score entries from Conservatory + Legacy + music21.corpus + optional GiantMIDI.

    `max_pieces` (0 = no cap) bounds the built-in pieces plus `extra_dir` pieces together. With
    `all_builtin` every built-in piece is kept and the cap only limits `extra_dir` pieces.
    music21 corpus pieces are bounded by `music21_corpus` alone, so asking for them is never
    silently undone by the cap.
    """
    entries: List[LadderEntry] = []
    seen_paths = set()

    pool: List[LadderEntry] = list(CONSERVATORY_SUITE)
    if all_builtin or max_pieces > len(CONSERVATORY_SUITE):
        for e in LEGACY_SUITE:
            if e.score_path not in {x.score_path for x in pool}:
                pool.append(e)

    for e in pool:
        if os.path.exists(resolve_repo_path(e.score_path)) and e.score_path not in seen_paths:
            seen_paths.add(e.score_path)
            entries.append(e)
    if max_pieces > 0 and not all_builtin:
        entries = entries[:max_pieces]

    if music21_corpus > 0:
        for e in collect_music21_corpus_entries(max_corpus=music21_corpus, window=window):
            if e.score_path not in seen_paths:
                seen_paths.add(e.score_path)
                entries.append(e)

    if extra_dir and os.path.isdir(extra_dir):
        patterns = ("**/*.mid", "**/*.midi", "**/*.mxl", "**/*.musicxml")
        found: List[str] = []
        for pat in patterns:
            found.extend(sorted(glob.glob(os.path.join(extra_dir, pat), recursive=True)))
        n_capped = sum(1 for e in entries if e.tier != "Corpus")  # built-ins count toward the cap
        for sp in found:
            if sp in seen_paths:
                continue
            if max_pieces > 0 and n_capped >= max_pieces:
                break
            n_capped += 1
            seen_paths.add(sp)
            title = os.path.splitext(os.path.basename(sp))[0]
            entries.append(LadderEntry("Extra", title, sp, "both", window))

    return entries


def record_entry_trajectory(
    entry: LadderEntry,
    piece_idx: int,
    sample_hz: float = 20.0,
    full: bool = False,
) -> Dict[str, np.ndarray]:
    """Run zero-shot HandPlayer on `entry` and record 20 Hz expert transitions + tactile forces."""
    all_ev, hands = prepare_entry_events(entry, full=full)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)

    player = HandPlayer()
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(1.0 / (sample_hz * dt))))

    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []
    tac_buf: List[np.ndarray] = []

    def _on_step(step_idx: int, t: float, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if step_idx % stride != 0:
            return
        obs_buf.append(extract_teacher_obs(player, t, rh_notes, lh_notes))
        act_buf.append(extract_teacher_action(player, t, rh_notes, lh_notes))
        tac_buf.append(extract_tactile_forces(player))

    res = player.play(all_ev, viewer=False, hands=hands, on_step=_on_step)
    if len(obs_buf) < 2:
        return {}

    obs_arr = np.stack(obs_buf[:-1], axis=0)
    next_obs_arr = np.stack(obs_buf[1:], axis=0)
    act_arr = np.stack(act_buf[:-1], axis=0)
    tac_arr = np.stack(tac_buf[1:], axis=0)
    piece_arr = np.full(len(obs_arr), piece_idx, dtype=np.int32)
    return {
        "obs": obs_arr,
        "action": act_arr,
        "next_obs": next_obs_arr,
        "tactile": tac_arr,
        "piece_id": piece_arr,
        "duration": np.array(res.duration, dtype=np.float32),
        "num_strikes": np.array(len(res.strikes), dtype=np.int32),
    }


def record_mirror_trajectory(
    entry: LadderEntry,
    piece_idx: int,
    sample_hz: float = 40.0,
    full: bool = False,
    max_sec: Optional[float] = None,
    obs_version: str = "v2",
) -> Dict[str, np.ndarray]:
    """Run zero-shot HandPlayer and record Z2 mirror-equivariant single-hand streams.

    Stores world-space 25-D targets + per-step `anchor_x` and `mirror_sign` so
    `build_anchored_chunks()` can rebase every H-step action chunk to a single
    constant `anchor_x(t_0)` with zero mid-chunk anchor jumps.
    """
    try:
        eff_entry = entry
        if max_sec is not None and full:
            eff_entry = LadderEntry(entry.tier, entry.title, entry.score_path, entry.hands, (0.0, float(max_sec)))
            all_ev, hands = prepare_entry_events(eff_entry, full=False)
        else:
            all_ev, hands = prepare_entry_events(entry, full=full)
            if max_sec is not None:
                all_ev = [e for e in all_ev if e["onset_sec"] <= float(max_sec)]
    except Exception:
        return {}
    if len(all_ev) < 4:
        return {}

    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)
    if not rh_notes and not lh_notes:
        return {}
    if hands == "both" and not lh_notes:
        hands = "right"
    elif hands == "both" and not rh_notes:
        hands = "left"

    obs_fn = extract_hand_mirror_v2_obs if obs_version == "v2" else extract_hand_mirror_obs

    player = HandPlayer()
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(1.0 / (sample_hz * dt))))

    rh_obs, rh_act, rh_anc = [], [], []
    lh_obs, lh_act, lh_anc = [], [], []
    use_rh = bool(rh_notes) and hands in ("right", "both")
    use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
    sched_cache: Dict[str, list] = {}

    def _on_step(step_idx: int, t: float, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if step_idx % stride != 0:
            return
        if not sched_cache:
            sched_cache["rh"] = (
                [n for cl, _, _ in player.rh._fitted for n in cl]
                if (use_rh and hasattr(player.rh, "_fitted"))
                else rh_notes
            )
            sched_cache["lh"] = (
                [n for cl, _, _ in player.lh._fitted for n in cl]
                if (use_lh and player.lh is not None and hasattr(player.lh, "_fitted"))
                else lh_notes
            )
        if use_rh:
            o_r, ax_r, _ = obs_fn(player, player.rh, sched_cache["rh"], player.lh, t)
            rh_obs.append(o_r)
            rh_act.append(extract_hand_world_action(player.rh))
            rh_anc.append(ax_r)
        if use_lh:
            o_l, ax_l, _ = obs_fn(player, player.lh, sched_cache["lh"], player.rh, t)
            lh_obs.append(o_l)
            lh_act.append(extract_hand_world_action(player.lh))
            lh_anc.append(ax_l)

    try:
        res = player.play(all_ev, viewer=False, hands=hands, on_step=_on_step)
    except Exception:
        return {}

    obs_parts, act_parts, anc_parts, sign_parts, stream_parts, pid_parts = [], [], [], [], [], []
    if len(rh_obs) >= 2:
        n_r = len(rh_obs)
        obs_parts.append(np.stack(rh_obs, axis=0))
        act_parts.append(np.stack(rh_act, axis=0))
        anc_parts.append(np.asarray(rh_anc, dtype=np.float32))
        sign_parts.append(np.ones(n_r, dtype=np.float32))
        stream_parts.append(np.full(n_r, piece_idx * 2, dtype=np.int32))
        pid_parts.append(np.full(n_r, piece_idx, dtype=np.int32))
    if len(lh_obs) >= 2:
        n_l = len(lh_obs)
        obs_parts.append(np.stack(lh_obs, axis=0))
        act_parts.append(np.stack(lh_act, axis=0))
        anc_parts.append(np.asarray(lh_anc, dtype=np.float32))
        sign_parts.append(np.full(n_l, -1.0, dtype=np.float32))
        stream_parts.append(np.full(n_l, piece_idx * 2 + 1, dtype=np.int32))
        pid_parts.append(np.full(n_l, piece_idx, dtype=np.int32))

    if not obs_parts:
        return {}
    return {
        "obs": np.concatenate(obs_parts, axis=0),
        "action": np.concatenate(act_parts, axis=0),
        "anchor_x": np.concatenate(anc_parts, axis=0),
        "mirror_sign": np.concatenate(sign_parts, axis=0),
        "stream_id": np.concatenate(stream_parts, axis=0),
        "piece_id": np.concatenate(pid_parts, axis=0),
        "duration": np.array(res.duration, dtype=np.float32),
        "num_strikes": np.array(len(res.strikes), dtype=np.int32),
        "title": entry.title,
        "score_path": entry.score_path,
    }


def _record_mirror_worker(args_tuple):
    entry, piece_idx, sample_hz, full, max_sec, obs_version = args_tuple
    return piece_idx, record_mirror_trajectory(
        entry,
        piece_idx=piece_idx,
        sample_hz=sample_hz,
        full=full,
        max_sec=max_sec,
        obs_version=obs_version,
    )


def generate_mirror_dataset(
    entries: Sequence[LadderEntry],
    out_path: str = "outputs/mirror_teacher_dataset.npz",
    sample_hz: float = 40.0,
    full: bool = False,
    max_sec: Optional[float] = 60.0,
    workers: int = 1,
    obs_version: str = "v2",
) -> dict:
    """Generate large-scale Z2 mirror-equivariant single-hand dataset (optionally parallelized)."""
    t0 = time.perf_counter()
    valid_entries = [e for e in entries if os.path.exists(resolve_repo_path(e.score_path))]
    tasks = [(e, idx, sample_hz, full, max_sec, obs_version) for idx, e in enumerate(valid_entries)]

    trajs: Dict[int, dict] = {}
    if workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for pidx, tr in ex.map(_record_mirror_worker, tasks):
                if tr:
                    trajs[pidx] = tr
                    print(
                        f"[dataset-mirror] ({pidx + 1:2d}/{len(valid_entries)}) {tr['title']:40s} "
                        f"hand_steps={len(tr['obs']):5d} strikes={int(tr['num_strikes']):4d} "
                        f"dur={float(tr['duration']):5.1f}s",
                        flush=True,
                    )
    else:
        for t_arg in tasks:
            pidx, tr = _record_mirror_worker(t_arg)
            if tr:
                trajs[pidx] = tr
                print(
                    f"[dataset-mirror] ({pidx + 1:2d}/{len(valid_entries)}) {tr['title']:40s} "
                    f"hand_steps={len(tr['obs']):5d} strikes={int(tr['num_strikes']):4d} "
                    f"dur={float(tr['duration']):5.1f}s",
                    flush=True,
                )

    ordered_keys = sorted(trajs.keys())
    all_obs, all_act, all_anc, all_sgn, all_stm, all_pid = [], [], [], [], [], []
    names, score_paths = [], []
    total_sim_sec = 0.0
    for new_pid, old_k in enumerate(ordered_keys):
        tr = trajs[old_k]
        all_obs.append(tr["obs"])
        all_act.append(tr["action"])
        all_anc.append(tr["anchor_x"])
        all_sgn.append(tr["mirror_sign"])
        # Re-index streams cleanly 2*new_pid (+0 RH, +1 LH)
        is_lh = (tr["mirror_sign"] < 0).astype(np.int32)
        all_stm.append(np.full(len(tr["obs"]), new_pid * 2, dtype=np.int32) + is_lh)
        all_pid.append(np.full(len(tr["obs"]), new_pid, dtype=np.int32))
        names.append(tr["title"])
        score_paths.append(tr["score_path"])
        total_sim_sec += float(tr["duration"])

    obs = np.concatenate(all_obs, axis=0)
    act = np.concatenate(all_act, axis=0)
    anc = np.concatenate(all_anc, axis=0)
    sgn = np.concatenate(all_sgn, axis=0)
    stm = np.concatenate(all_stm, axis=0)
    pid = np.concatenate(all_pid, axis=0)
    wall = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        mode=np.array("mirror"),
        obs_version=np.array(obs_version),
        obs=obs,
        action=act,
        anchor_x=anc,
        mirror_sign=sgn,
        stream_id=stm,
        piece_id=pid,
        piece_names=np.array(names),
        score_paths=np.array(score_paths),
        sample_hz=np.array(sample_hz, dtype=np.float32),
        full_length=np.array(bool(full)),
        record_max_sec=np.array(-1.0 if max_sec is None else float(max_sec), dtype=np.float32),
    )
    print(
        f"[dataset-mirror] Saved {len(obs)} canonical single-hand frames ({total_sim_sec:.1f}s bimanual, "
        f"{sample_hz:.0f} Hz) across {len(names)} pieces in {wall:.1f}s ({len(obs)/max(wall,1e-3):.0f} frames/s) -> {out_path}"
    )
    return {"transitions": len(obs), "pieces": len(names), "wall_sec": wall, "path": out_path}


def generate_dataset(
    entries: Sequence[LadderEntry],
    out_path: str = "outputs/kinematic_teacher_dataset.npz",
    sample_hz: float = 20.0,
    full: bool = False,
) -> dict:
    t0 = time.perf_counter()
    all_obs, all_act, all_next, all_tac, all_pid = [], [], [], [], []
    names: List[str] = []
    score_paths: List[str] = []
    total_sim_sec = 0.0

    for idx, entry in enumerate(entries):
        if not os.path.exists(resolve_repo_path(entry.score_path)):
            continue
        traj = record_entry_trajectory(entry, len(names), sample_hz=sample_hz, full=full)
        if not traj:
            continue
        all_obs.append(traj["obs"])
        all_act.append(traj["action"])
        all_next.append(traj["next_obs"])
        all_tac.append(traj["tactile"])
        all_pid.append(traj["piece_id"])
        names.append(entry.title)
        score_paths.append(entry.score_path)
        total_sim_sec += float(traj["duration"])
        print(
            f"[dataset] ({idx + 1:2d}/{len(entries)}) {entry.title:40s} "
            f"steps={len(traj['obs']):4d} strikes={int(traj['num_strikes']):4d}",
            flush=True,
        )

    obs = np.concatenate(all_obs, axis=0)
    act = np.concatenate(all_act, axis=0)
    next_obs = np.concatenate(all_next, axis=0)
    tactile = np.concatenate(all_tac, axis=0)
    piece_id = np.concatenate(all_pid, axis=0)
    wall = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=obs,
        action=act,
        next_obs=next_obs,
        tactile=tactile,
        piece_id=piece_id,
        piece_names=np.array(names),
        score_paths=np.array(score_paths),
        sample_hz=np.array(sample_hz, dtype=np.float32),
        full_length=np.array(bool(full)),
    )
    print(
        f"[dataset] Saved {len(obs)} transitions ({total_sim_sec:.1f}s of bimanual piano) "
        f"across {len(names)} pieces in {wall:.1f}s ({len(obs) / max(wall, 1e-3):.0f} trans/s) -> {out_path}"
    )
    return {"transitions": len(obs), "pieces": len(names), "wall_sec": wall, "path": out_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RP1M-style bimanual dataset via zero-shot kinematic teacher.")
    parser.add_argument("--out", default=None)
    parser.add_argument("--mode", choices=("mirror", "bimanual"), default="bimanual")
    parser.add_argument("--max-pieces", type=int, default=16, help="Max pieces to record (0 = all).")
    parser.add_argument("--all-builtin", action="store_true", help="Include all 22 unique Conservatory + Legacy scores.")
    parser.add_argument("--full", action="store_true", help="Record full-length pieces instead of excerpts.")
    parser.add_argument("--max-sec", type=float, default=None, help="Optional cap in seconds per piece (mirror mode).")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (mirror mode).")
    parser.add_argument("--extra-dir", default=None, help="Optional folder of extra .mid/.mxl scores (e.g. GiantMIDI).")
    parser.add_argument("--music21-corpus", type=int, default=0, help="Include up to N classical scores from music21.corpus.")
    parser.add_argument("--obs-version", choices=("v1", "v2"), default="v2", help="Mirror obs layout (v2=120-D finger-aligned+leap).")
    parser.add_argument("--hz", type=float, default=None)
    args = parser.parse_args()
    entries = collect_score_entries(
        max_pieces=args.max_pieces,
        all_builtin=args.all_builtin,
        extra_dir=args.extra_dir,
        music21_corpus=args.music21_corpus,
    )
    if args.mode == "mirror":
        out = args.out or "outputs/mirror_teacher_dataset.npz"
        hz = args.hz if args.hz is not None else 40.0
        generate_mirror_dataset(
            entries,
            out_path=out,
            sample_hz=hz,
            full=args.full,
            max_sec=args.max_sec,
            workers=args.workers,
            obs_version=args.obs_version,
        )
    else:
        out = args.out or "outputs/kinematic_teacher_dataset.npz"
        hz = args.hz if args.hz is not None else 20.0
        generate_dataset(entries, out_path=out, sample_hz=hz, full=args.full)


if __name__ == "__main__":
    main()
