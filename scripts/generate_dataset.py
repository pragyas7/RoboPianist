"""Fast Zero-Shot Kinematic Teacher -> Multi-Song Trajectory Dataset Engine.

Unlike RP1M/OmniPianist (which required >2,000 per-song RL training runs to
build expert demonstrations), RoboPianist's kinematics-grounded DP + analytical/QP
controller synthesizes high-F1 bimanual Shadow Hand trajectories zero-shot in
seconds per piece.

Records synchronized 20 Hz `(obs, action, next_obs, key_roll, tactile, piece_id)`
transitions directly from MuJoCo under full Earth gravity (-9.81 m/s^2) for:
  1. Distilling a generalist Conditional Flow Matching policy (`train_flow_generalist.py`).
  2. Training a contact-aware Residual Latent World Model (`world_model.py`).

Usage:
    PYTHONPATH=. python scripts/generate_dataset.py --out outputs/kinematic_teacher_dataset.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LadderEntry, prepare_entry_events
from src.control.player import KEY_DOWN, HandPlayer, schedule_notes

# Compact 46-DOF bimanual actuated target layout:
# RH: [tx, ty, tz, 20 finger joints] (23) + LH: [tx, ty, tz, 20 finger joints] (23)
FINGER_JOINT_SUFFIXES = [
    "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
    "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1",
    "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
]
ACT_DIM_FULL = 2 * (3 + len(FINGER_JOINT_SUFFIXES))  # 50
OBS_DIM_TEACHER = 12 + 10 + 20 + 88  # 130


def extract_teacher_obs(
    player: HandPlayer,
    t: float,
    rh_notes,
    lh_notes,
) -> np.ndarray:
    """Build 130-dim translation-invariant hand-centric state vector:
    gantry(12) + tactile(10) + hand-centric lookahead(20: next 2 RH & 2 LH notes
    with [dx_to_key, is_black, finger_norm, dt_onset, is_active]) + keys(88)."""
    obs = np.zeros(OBS_DIM_TEACHER, dtype=np.float32)
    d = player.data
    rh = player.rh
    rh_tx = float(d.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    for i, ax in enumerate(("tx", "ty", "tz")):
        obs[i] = float(d.qpos[rh._joint_q[rh._gantry_map[ax]]])
        obs[3 + i] = float(d.qvel[rh._joint_dof[rh._gantry_map[ax]]]) * 0.2
    lh_tx = rh_tx
    if player.lh is not None:
        lh = player.lh
        lh_tx = float(d.qpos[lh._joint_q[lh._gantry_map["tx"]]])
        for i, ax in enumerate(("tx", "ty", "tz")):
            obs[6 + i] = float(d.qpos[lh._joint_q[lh._gantry_map[ax]]])
            obs[9 + i] = float(d.qvel[lh._joint_dof[lh._gantry_map[ax]]]) * 0.2

    # 10 fingertip tactile forces (scaled)
    for idx, (side, f) in enumerate(
        [(s, f) for s in ("rh", "lh") for f in range(1, 6)]
    ):
        sadr = player._touch_sensors.get(f"{side}_touch_{f}")
        if sadr is not None:
            obs[12 + idx] = float(np.tanh(float(d.sensordata[sadr]) * 0.2))

    # Translation-invariant hand-centric lookahead (next 2 RH + next 2 LH notes, 5 feats each)
    def _fill_lookahead(notes, base_idx: int, cur_tx: float) -> None:
        upcoming = [n for n in notes if n.release >= t - 0.01][:2]
        for i, n in enumerate(upcoming):
            kx = float(player._key_box[n.pitch][0]) if n.pitch in player._key_box else cur_tx
            is_b = 1.0 if player._key_black.get(n.pitch, False) else 0.0
            dt_on = float(np.clip(n.onset - t, -0.25, 1.0))
            active = 1.0 if (n.onset - 0.03 <= t <= n.release) else 0.0
            off = base_idx + 5 * i
            obs[off + 0] = float(np.clip((kx - cur_tx) * 5.0, -2.0, 2.0))
            obs[off + 1] = is_b
            obs[off + 2] = (float(n.finger) - 3.0) / 2.0
            obs[off + 3] = dt_on
            obs[off + 4] = active

    _fill_lookahead(rh_notes, 22, rh_tx)
    _fill_lookahead(lh_notes, 32, lh_tx)

    # 88 normalized piano key depressions
    for midi, qadr in player._key_q.items():
        scale = player._key_scale.get(midi, 1.0)
        obs[42 + (midi - 21)] = float(np.clip(float(d.qpos[qadr]) * scale / KEY_DOWN, 0.0, 1.5))
    return obs


def _anchor_key_x(player: HandPlayer, notes, t: float, fallback_x: float) -> float:
    upcoming = [n for n in notes if n.release >= t - 0.01]
    if upcoming and upcoming[0].pitch in player._key_box:
        return float(player._key_box[upcoming[0].pitch][0])
    return fallback_x


def extract_teacher_action(
    player: HandPlayer,
    t: float = 0.0,
    rh_notes=None,
    lh_notes=None,
) -> np.ndarray:
    """Extract 50-dim key-anchored translation-invariant bimanual action:
    (gantry_x - anchor_key_x, gantry_y, gantry_z) + finger joint targets."""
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


def record_entry_trajectory(
    entry: LadderEntry,
    piece_idx: int,
    sample_hz: float = 20.0,
) -> Dict[str, np.ndarray]:
    """Run zero-shot HandPlayer on `entry` and record 20 Hz expert transitions."""
    all_ev, hands = prepare_entry_events(entry, full=False)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)

    player = HandPlayer()
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(1.0 / (sample_hz * dt))))

    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []

    def _on_step(step_idx: int, t: float, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if step_idx % stride != 0:
            return
        obs_buf.append(extract_teacher_obs(player, t, rh_notes, lh_notes))
        act_buf.append(extract_teacher_action(player, t, rh_notes, lh_notes))

    res = player.play(all_ev, viewer=False, hands=hands, on_step=_on_step)
    if len(obs_buf) < 2:
        return {}

    obs_arr = np.stack(obs_buf[:-1], axis=0)
    next_obs_arr = np.stack(obs_buf[1:], axis=0)
    act_arr = np.stack(act_buf[:-1], axis=0)
    piece_arr = np.full(len(obs_arr), piece_idx, dtype=np.int32)
    return {
        "obs": obs_arr,
        "action": act_arr,
        "next_obs": next_obs_arr,
        "piece_id": piece_arr,
        "duration": np.array(res.duration, dtype=np.float32),
        "num_strikes": np.array(len(res.strikes), dtype=np.int32),
    }


def generate_dataset(
    entries: List[LadderEntry],
    out_path: str = "outputs/kinematic_teacher_dataset.npz",
    sample_hz: float = 20.0,
) -> dict:
    t0 = time.perf_counter()
    all_obs, all_act, all_next, all_pid, names = [], [], [], [], []
    total_sim_sec = 0.0

    for idx, entry in enumerate(entries):
        if not os.path.exists(entry.score_path):
            continue
        traj = record_entry_trajectory(entry, idx, sample_hz=sample_hz)
        if not traj:
            continue
        all_obs.append(traj["obs"])
        all_act.append(traj["action"])
        all_next.append(traj["next_obs"])
        all_pid.append(traj["piece_id"])
        names.append(entry.title)
        total_sim_sec += float(traj["duration"])
        print(
            f"[dataset] ({idx + 1:2d}/{len(entries)}) {entry.title:40s} "
            f"steps={len(traj['obs']):4d} strikes={int(traj['num_strikes']):3d}",
            flush=True,
        )

    obs = np.concatenate(all_obs, axis=0)
    act = np.concatenate(all_act, axis=0)
    next_obs = np.concatenate(all_next, axis=0)
    piece_id = np.concatenate(all_pid, axis=0)
    wall = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=obs,
        action=act,
        next_obs=next_obs,
        piece_id=piece_id,
        piece_names=np.array(names),
        sample_hz=np.array(sample_hz, dtype=np.float32),
    )
    print(
        f"[dataset] Saved {len(obs)} transitions ({total_sim_sec:.1f}s of bimanual piano) "
        f"across {len(names)} pieces in {wall:.1f}s ({len(obs) / max(wall, 1e-3):.0f} trans/s) -> {out_path}"
    )
    return {"transitions": len(obs), "pieces": len(names), "wall_sec": wall, "path": out_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RP1M-style bimanual dataset via zero-shot kinematic teacher.")
    parser.add_argument("--out", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument("--max-pieces", type=int, default=12, help="Number of conservatory pieces to record.")
    parser.add_argument("--hz", type=float, default=20.0)
    args = parser.parse_args()
    generate_dataset(CONSERVATORY_SUITE[: args.max_pieces], out_path=args.out, sample_hz=args.hz)


if __name__ == "__main__":
    main()
