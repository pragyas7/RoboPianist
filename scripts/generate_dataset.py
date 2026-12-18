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
import glob
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LEGACY_SUITE, LadderEntry, prepare_entry_events
from src.control.player import KEY_DOWN, HandPlayer, schedule_notes

# Compact 50-DOF key-anchored bimanual actuated target layout:
# RH: [tx - anchor_x, ty, tz, 22 finger joints] (25) + LH: [tx - anchor_x, ty, tz, 22 finger joints] (25)
FINGER_JOINT_SUFFIXES = [
    "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
    "FFJ4", "FFJ3", "FFJ2", "FFJ1",
    "MFJ4", "MFJ3", "MFJ2", "MFJ1",
    "RFJ4", "RFJ3", "RFJ2", "RFJ1",
    "LFJ5", "LFJ4", "LFJ3", "LFJ2", "LFJ1",
]
ACT_DIM_FULL = 2 * (3 + len(FINGER_JOINT_SUFFIXES))  # 50
# Translation-invariant observation:
#   gantry_rel(12) + finger_qpos(44) + tactile(10) + 4-note RH/LH lookahead(48) + keys(88) = 202
LOOKAHEAD_NOTES = 4
LOOKAHEAD_FEATS = 6  # [dx_to_cur_tx, dx_to_anchor0, is_black, finger_norm, dt_onset, dt_release]
OBS_DIM_TEACHER = 12 + 2 * len(FINGER_JOINT_SUFFIXES) + 10 + 2 * LOOKAHEAD_NOTES * LOOKAHEAD_FEATS + 88  # 202


def _anchor_key_x(player: HandPlayer, notes, t: float, fallback_x: float) -> float:
    upcoming = [n for n in notes if n.release >= t - 0.01]
    if upcoming and upcoming[0].pitch in player._key_box:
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


def collect_score_entries(
    max_pieces: int = 16,
    all_builtin: bool = False,
    extra_dir: Optional[str] = None,
    window: Optional[tuple] = (0.0, 22.0),
) -> List[LadderEntry]:
    """Assemble unique score entries from Conservatory + Legacy + optional GiantMIDI/extra folder."""
    entries: List[LadderEntry] = []
    seen_paths = set()

    pool: List[LadderEntry] = list(CONSERVATORY_SUITE)
    if all_builtin or max_pieces > len(CONSERVATORY_SUITE):
        for e in LEGACY_SUITE:
            if e.score_path not in {x.score_path for x in pool}:
                pool.append(e)

    for e in pool:
        if os.path.exists(e.score_path) and e.score_path not in seen_paths:
            seen_paths.add(e.score_path)
            entries.append(e)

    if extra_dir and os.path.isdir(extra_dir):
        patterns = ("**/*.mid", "**/*.midi", "**/*.mxl", "**/*.musicxml")
        found: List[str] = []
        for pat in patterns:
            found.extend(sorted(glob.glob(os.path.join(extra_dir, pat), recursive=True)))
        for sp in found:
            if sp in seen_paths:
                continue
            seen_paths.add(sp)
            title = os.path.splitext(os.path.basename(sp))[0]
            entries.append(LadderEntry("Extra", title, sp, "both", window))

    if max_pieces > 0:
        return entries[:max_pieces]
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
        if not os.path.exists(entry.score_path):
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
    parser.add_argument("--out", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument("--max-pieces", type=int, default=16, help="Max pieces to record (0 = all).")
    parser.add_argument("--all-builtin", action="store_true", help="Include all 22 unique Conservatory + Legacy scores.")
    parser.add_argument("--full", action="store_true", help="Record full-length pieces instead of excerpts.")
    parser.add_argument("--extra-dir", default=None, help="Optional folder of extra .mid/.mxl scores (e.g. GiantMIDI).")
    parser.add_argument("--hz", type=float, default=20.0)
    args = parser.parse_args()
    entries = collect_score_entries(
        max_pieces=args.max_pieces,
        all_builtin=args.all_builtin,
        extra_dir=args.extra_dir,
    )
    generate_dataset(entries, out_path=args.out, sample_hz=args.hz, full=args.full)


if __name__ == "__main__":
    main()
