"""Train and evaluate a zero-shot multi-song Flow Matching Generalist distilled from
our kinematics-grounded bimanual teacher.

Supports two data/policy architectures (auto-detected from the `.npz` dataset):
  1. `mode="mirror"` (Z2 Mirror-Equivariant Single-Hand Action-Chunking Transformer):
     - Exploits exact RH<->LH X-mirror equivariance (`0.0000` joint difference across
       all 22 Shadow Hand DOFs) so ONE canonical 25-DOF Flow Matching Transformer
       controls both hands in a single batched MPS/CUDA GPU forward pass.
     - Zero absolute 88-key memorization shortcut (162-D purely hand-centric state
       with 8-note lookahead, 5-D finger one-hot, per-note key depth, tactile force,
       and bimanual separation context).
     - Anchor-consistent world-space chunk decoding (`build_anchored_chunks` +
       `MirroredBimanualController`) eliminates mid-chunk anchor jumps across note
       releases.
     - Supports online MuJoCo DAgger (`--dagger-rounds`) querying the exact 1 kHz
       kinematic teacher at neural-visited states to crush covariate shift.
  2. `mode="bimanual"` (legacy 202-D -> 50-D bimanual policy, PyTorch or pure-NumPy).

Usage:
    PYTHONPATH=. python scripts/train_flow_generalist.py \
        --dataset outputs/mirror_teacher_dataset.npz \
        --backend torch --chunk-size 12 --exec-steps 2 \
        --epochs 120 --dagger-rounds 2 --out outputs/flow_mirror_transformer.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LEGACY_SUITE, LadderEntry, prepare_entry_events
from scripts.confirm_play import _planned_notes
from scripts.generate_dataset import (
    ACT_DIM_MIRROR,
    _anchor_key_x,
    FINGER_JOINT_SUFFIXES,
    OBS_DIM_MIRROR_V2,
    apply_teacher_action,
    extract_hand_mirror_obs,
    extract_hand_mirror_v2_obs,
    extract_hand_world_action,
    extract_teacher_action,
    extract_teacher_obs,
    strip_proprio_mirror_obs,
)
from src.control.dual_arm_ik import DualArmConcertPlayer
from src.control.gantry_planner import estimate_sustain_pedal, plan_sustain_pedal_schedule
from src.control.ik import TY_NOMINAL, TZ_HOVER
from src.control.player import KEY_DOWN, HandPlayer, PlayResult, calibrate_physical_velocity, schedule_notes
from src.eval.metrics import compute_robopianist_f1
from src.rl.flow_policy import (
    HAS_TORCH,
    ActionChunkController,
    ActionChunkFlowTransformer,
    ConditionalFlowMatchingPolicy,
    MirroredBimanualController,
    build_anchored_chunks,
)


def _command_world_action_direct(arm, act_world: np.ndarray) -> None:
    """Write a 25-D world-space target directly to MuJoCo actuators without mutating teacher state."""
    a = np.asarray(act_world, dtype=float).reshape(ACT_DIM_MIRROR)
    gantry = a[:3].copy()
    for ax_i, axis_n in enumerate(("tx", "ty", "tz")):
        lo, hi = arm._joint_range[arm._gantry_map[axis_n]]
        gantry[ax_i] = float(np.clip(gantry[ax_i], lo, hi))
    joints: Dict[str, float] = {}
    for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
        jn = f"{arm.prefix}_{suf}"
        if jn in arm._joint_range:
            lo, hi = arm._joint_range[jn]
            joints[jn] = float(np.clip(a[3 + j_i], lo, hi))
    arm._command(gantry, joints)


# ---------------------------------------------------------------------------
# Fingering-free (v3) score-only utilities
# ---------------------------------------------------------------------------
# 128-D Z2-mirror canonical observation built from RAW score pitches/timings only (no DP
# fingering, no gantry planner): tactile(5) + partner(3) + 5 pitch-ordered held/current note
# slots (5*11) + next-cluster slots (5*4) + prev-cluster slots (5*3) + finger-free cluster
# transport/leap context (22) + 2nd-next cluster lookahead (8).
OBS_DIM_MIRROR_V3 = 8 + 5 * 11 + 5 * 4 + 5 * 3 + 22 + 8  # 128
V3_DEFAULT_CHECKPOINT = "outputs/flow_mirror_v3_nofinger.pt"
V3_DEFAULT_DATASET = "outputs/mirror_v3_nofinger_dataset.npz"


class _DPFingeringCalled(RuntimeError):
    pass


class no_dp_fingering:
    """Context manager that makes ANY `DPSolver.solve` call raise (proves fingering-free code paths)."""

    def __enter__(self):
        from src.fingering import dp_solver as _dps

        self._cls = _dps.DPSolver
        self._orig = self._cls.solve

        def _forbidden(*_a, **_k):
            raise _DPFingeringCalled("DPSolver.solve() was invoked inside a fingering-free (v3) code path")

        self._cls.solve = _forbidden
        return self

    def __exit__(self, *exc):
        self._cls.solve = self._orig
        return False


def prepare_score_only_events(entry: LadderEntry, full: bool = False) -> Tuple[List[dict], str]:
    """`prepare_entry_events` WITHOUT the DP fingering solver: raw pitch/onset/duration events only.

    Same parse -> window -> two-staff chord redistribution -> rolled-chord expansion pipeline, so
    pitches/onsets are identical to the DP path, but every event carries NO `fingering`.
    """
    from src.fingering.dp_solver import expand_rolled_chords, redistribute_two_staff_chords
    from src.ingest.parse_musicxml import extract_note_table, notes_to_events, parse_score

    score = parse_score(entry.score_path)
    events = [vars(e) for e in notes_to_events(extract_note_table(score))]
    if not full and entry.window is not None:
        t_lo, t_hi = entry.window
        events = [e for e in events if t_lo <= e["onset_sec"] <= t_hi]
        if events:
            t0 = min(e["onset_sec"] for e in events)
            for e in events:
                e["onset_sec"] = e["onset_sec"] - t0 + 0.35
    rh = [dict(e) for e in events if e["staff"] == 1]
    lh = [dict(e) for e in events if e["staff"] == 2]
    rh, lh, _ = redistribute_two_staff_chords(rh, lh)
    if entry.roll_chords:
        rh = expand_rolled_chords(rh, "right")
        lh = expand_rolled_chords(lh, "left")
    all_ev = sorted(rh + lh, key=lambda x: (x["onset_sec"], x["staff"]))
    for e in all_ev:
        e.pop("fingering", None)
        e.pop("contacts", None)
    hands = entry.hands
    if hands == "both" and not lh:
        hands = "right"
    elif hands == "both" and not rh:
        hands = "left"
    return all_ev, hands


def _event_pitch_durations(event: dict) -> Dict[int, float]:
    durs: Dict[int, float] = {}
    for note in event.get("notes") or []:
        if "pitch_midi" in note:
            durs[int(note["pitch_midi"])] = float(note.get("duration_sec", note.get("duration", 0.25)))
    return durs


def score_only_hand_notes(events: Sequence[dict], staff: int) -> List:
    """Finger-agnostic note schedule for one hand straight from raw score events.

    Ignores any `fingering` field (all notes get `finger=0`). Release capping mirrors
    `schedule_notes` minus its finger-dependent rule: cut early only for same-pitch reuse or a
    distant (>12 semitone) departure.
    """
    from src.control.gantry_planner import CHORD_WINDOW, MIN_HOLD, ScheduledNote

    raw = []
    for event in events:
        if int(event.get("staff", 1)) != staff:
            continue
        durs = _event_pitch_durations(event)
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        for p in event.get("pitches") or []:
            pitch = int(p)
            dur = max(0.04, durs.get(pitch, 0.20))
            raw.append(ScheduledNote(pitch, 0, onset, onset + dur, staff=staff, velocity=80))
    raw.sort(key=lambda n: (n.onset, n.pitch))
    for i, note in enumerate(raw):
        cap = note.release
        for other in raw[i + 1 :]:
            if abs(other.onset - note.onset) <= CHORD_WINDOW:
                continue
            gap = other.onset - note.onset
            if other.onset > cap + 0.08:
                break
            if other.pitch == note.pitch or abs(other.pitch - note.pitch) > 12:
                cap = min(cap, other.onset - min(0.045, max(0.022, gap * 0.25)))
                break
        if i == len(raw) - 1:
            cap = max(cap, note.onset + MIN_HOLD)
        note.release = max(note.onset + 0.025, cap)
    return raw


def score_reference_notes(events: Sequence[dict], hands: str) -> List[Tuple[int, float, float]]:
    """Ground-truth `(pitch, onset, release)` for F1 from raw score events (no fingering needed)."""
    staves = {1} if hands == "right" else ({2} if hands == "left" else {1, 2})
    out = []
    for event in events:
        if int(event.get("staff", 1)) not in staves:
            continue
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        durs = _event_pitch_durations(event)
        for p in event.get("pitches") or []:
            out.append((int(p), onset, onset + durs.get(int(p), 0.25)))
    out.sort(key=lambda x: (x[1], x[0]))
    return out


def init_arm_from_score(arm, notes: Sequence) -> float:
    """Initial gantry pose + episode duration straight from raw score notes (no `init_run`).

    Gantry `tx` centres the middle finger's rest offset over the first onset cluster's mean key
    X; `ty` nominal; `tz` = TZ_HOVER with idle finger joints (starting at TZ_PRESS with idle
    joints lets fingertips graze keys at t=0: +12 stray strikes on Twinkle). Duration = last
    release + 0.28s (same tail as `init_run`).
    """
    first_on = float(notes[0].onset)
    cl = [n for n in notes if abs(float(n.onset) - first_on) <= 0.03]
    xs = [float(arm._key_box[n.pitch][0]) for n in cl if n.pitch in arm._key_box]
    lo, hi = arm._joint_range[arm._gantry_map["tx"]]
    tx = float(np.clip((float(np.mean(xs)) if xs else 0.5 * (lo + hi)) - arm._x_rest(3), lo, hi))
    arm._gantry = np.array([tx, TY_NOMINAL, TZ_HOVER], dtype=float)
    arm._joints = arm._idle_joints()
    return float(max(float(n.release) for n in notes)) + 0.28


def _init_hands_from_score(player, rh_notes, lh_notes) -> Tuple[list, List[float]]:
    """Write score-derived initial states for active hands (parking idle ones). Returns (arms, durations)."""
    active_arms, durs = [], []
    if rh_notes:
        durs.append(init_arm_from_score(player.rh, rh_notes))
        player.rh.write_initial_state()
        active_arms.append(player.rh)
    elif player.lh is not None:
        park_tx = float(player.rh._joint_range[player.rh._gantry_map["tx"]][1])
        player.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
        player.rh._joints = player.rh._idle_joints()
        player.rh.write_initial_state()
    if player.lh is not None:
        if lh_notes:
            durs.append(init_arm_from_score(player.lh, lh_notes))
            player.lh.write_initial_state()
            active_arms.append(player.lh)
        else:
            park_tx = float(player.lh._joint_range[player.lh._gantry_map["tx"]][0])
            player.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            player.lh._joints = player.lh._idle_joints()
            player.lh.write_initial_state()
    return active_arms, durs


def _mirror_obs_fn(obs_version: str):
    if obs_version == "v3":
        return extract_hand_mirror_v3_obs
    return extract_hand_mirror_v2_obs if obs_version == "v2" else extract_hand_mirror_obs


def _policy_hand_notes(events: Sequence[dict], staff: int, fingering_free: bool, arm=None) -> List:
    """Note stream a mirror policy observes.

    - v3 (fingering-free): raw score notes only (no DP fingering, no planner).
    - v1/v2: the DP-fingered notes after the gantry planner's IK feasibility fit (`plan_clusters`:
      drops/rolls unreachable chord notes), i.e. exactly the note stream v2 was trained on.
      Feeding unfitted notes to v2 is an obs-distribution shift (Nocturne Op.9/2 onset F1
      0.396 -> 0.224), so this is part of v2's input contract. No `init_run` / teacher FSM state.
    """
    if fingering_free:
        return score_only_hand_notes(events, staff)
    notes = schedule_notes(events, staff=staff)
    if notes and arm is not None:
        from src.control.gantry_planner import plan_clusters

        notes = [n for cl, _, _ in plan_clusters(arm, notes) for n in cl]
    return notes


def build_mirror_v3_obs(
    key_x: Dict[int, float],
    key_black: Dict[int, bool],
    notes: Sequence,
    t: float,
    s: float,
    ax: float,
    base8: np.ndarray,
    depth_fn,
) -> np.ndarray:
    """Pure (sim-free) 128-D fingering-free canonical observation core.

    `notes` must be sorted by `(onset, pitch)`; `n.finger` is NEVER read. Slots are ordered by
    mirrored key position `s * x` (thumb->pinky side for both hands).
    """
    obs = np.zeros(OBS_DIM_MIRROR_V3, dtype=np.float32)
    obs[0:8] = base8

    def _kx(n) -> float:
        return float(key_x.get(n.pitch, ax))

    def _dx(n) -> float:
        return float(np.clip(s * (_kx(n) - ax) * 5.0, -3.5, 3.5))

    def _blk(n) -> float:
        return 1.0 if key_black.get(n.pitch, False) else 0.0

    def _cl_stats(cl):
        xs = [_kx(n) for n in cl]
        cx = float(np.mean(xs)) if xs else ax
        dxs = [s * (x - ax) * 5.0 for x in xs] or [0.0]
        bfrac = sum(_blk(n) for n in cl) / float(max(1, len(cl)))
        return (
            float(np.clip(s * (cx - ax) * 5.0, -3.5, 3.5)),
            float(np.clip(min(dxs), -3.5, 3.5)),
            float(np.clip(max(dxs), -3.5, 3.5)),
            float(len(cl)) / 5.0,
            float(bfrac),
        )

    def _canon(cl):
        return sorted(cl, key=lambda n: (s * _kx(n), n.onset))[:5]

    future = [n for n in notes if n.release >= t - 0.01]
    past = [n for n in notes if n.release < t - 0.01]

    curr_on = t + 1.5
    curr_cl: list = []
    held: list = []
    nxt_cl: list = []
    nxt2_cl: list = []
    if future:
        active = [n for n in future if n.onset <= t + 0.03]
        ref_on = active[-1].onset if active else future[0].onset
        curr_cl = [n for n in future if abs(n.onset - ref_on) <= 0.03]
        curr_on = float(curr_cl[0].onset)
        held = [n for n in future if n.onset <= ref_on + 0.03]
        if len(held) > 5:
            held = held[-5:]  # most recent onsets win
        later = [n for n in future if n.onset > ref_on + 0.03]
        if later:
            n_on = later[0].onset
            nxt_cl = [n for n in later if abs(n.onset - n_on) <= 0.03]
            later2 = [n for n in later if n.onset > n_on + 0.03]
            if later2:
                n2_on = later2[0].onset
                nxt2_cl = [n for n in later2 if abs(n.onset - n2_on) <= 0.03]

    # [8:63] held / current notes (5 x 11)
    held_c = _canon(held)
    for i in range(5):
        off = 8 + i * 11
        if i < len(held_c):
            cn = held_c[i]
            dt_on = float(cn.onset - t)
            dt_rel = float(cn.release - t)
            obs[off + 0] = 1.0
            obs[off + 1] = _dx(cn)
            obs[off + 2] = _blk(cn)
            obs[off + 3] = float(np.clip(dt_on, -0.5, 1.5))
            obs[off + 4] = float(np.clip(dt_on * 5.0, -1.5, 2.0))
            obs[off + 5] = float(np.clip(dt_rel, -0.15, 2.0))
            obs[off + 6] = float(np.clip(dt_rel * 5.0, -1.0, 2.0))
            obs[off + 7] = 1.0 if (cn.onset - 0.04 <= t <= cn.release) else 0.0
            obs[off + 8] = 1.0 if (-0.045 <= (t - cn.onset) <= 0.065) else 0.0
            obs[off + 9] = float(depth_fn(cn.pitch))
            obs[off + 10] = float(np.clip(cn.velocity / 127.0, 0.1, 1.0))
        else:
            obs[off + 3] = 1.5
            obs[off + 4] = 2.0
            obs[off + 5] = 2.0
            obs[off + 6] = 2.0

    # [63:83] next cluster (5 x 4)
    nxt_c = _canon(nxt_cl)
    for i in range(5):
        off = 63 + i * 4
        if i < len(nxt_c):
            nn = nxt_c[i]
            obs[off + 0] = 1.0
            obs[off + 1] = _dx(nn)
            obs[off + 2] = _blk(nn)
            obs[off + 3] = float(np.clip(nn.onset - t, 0.0, 2.0))
        else:
            obs[off + 3] = 2.0

    # [83:98] previous (released) cluster (5 x 3)
    prev_cl: list = []
    if past:
        p_ref = past[-1].onset
        prev_cl = [n for n in past[-8:] if abs(n.onset - p_ref) <= 0.03]
    prev_c = _canon(prev_cl)
    for i in range(5):
        off = 83 + i * 3
        if i < len(prev_c):
            pn = prev_c[i]
            obs[off + 0] = 1.0
            obs[off + 1] = _dx(pn)
            obs[off + 2] = float(np.clip(t - pn.release, 0.0, 1.5))
        else:
            obs[off + 2] = 1.5

    # [98:120] cluster transport & leap-phase context (finger means replaced by sizes)
    c0 = 98
    if curr_cl:
        _, mn_dx, mx_dx, sz, bf = _cl_stats(curr_cl)
        obs[c0 + 0] = mn_dx
        obs[c0 + 1] = mx_dx
        obs[c0 + 2] = float(np.clip(mx_dx - mn_dx, 0.0, 3.0))
        obs[c0 + 3] = float(max(0, len(held) - len(curr_cl))) / 5.0
        obs[c0 + 4] = bf
        obs[c0 + 5] = sz
        obs[c0 + 6] = float(np.clip((curr_on - t) * 5.0, -1.5, 2.0))
        obs[c0 + 7] = float(np.clip(max(n.release for n in curr_cl) - t, -0.1, 2.0))
        if nxt_cl:
            ncx, nmn, _, nsz, nbf = _cl_stats(nxt_cl)
            nxt_on = float(nxt_cl[0].onset)
            obs[c0 + 15] = 1.0
            obs[c0 + 16] = ncx
            obs[c0 + 17] = nsz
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
    if prev_cl:
        pcx, pmn, _, psz, pbf = _cl_stats(prev_cl)
        p_rel = max(n.release for n in prev_cl)
        dt_since = max(0.0, float(t - p_rel))
        dt_rem = max(0.0, float(curr_on - t))
        obs[c0 + 8] = 1.0
        obs[c0 + 9] = pcx
        obs[c0 + 10] = psz
        obs[c0 + 11] = pmn
        obs[c0 + 12] = pbf
        obs[c0 + 13] = float(np.clip(dt_since, 0.0, 1.5))
        obs[c0 + 14] = float(np.clip(dt_since / max(0.02, dt_since + dt_rem), 0.0, 1.0))
    else:
        obs[c0 + 13] = 1.5
        obs[c0 + 14] = 1.0

    # [120:128] 2nd-next cluster lookahead
    c1 = 120
    if nxt2_cl:
        cx2, mn2, mx2, sz2, bf2 = _cl_stats(nxt2_cl)
        on2 = float(nxt2_cl[0].onset)
        obs[c1 : c1 + 8] = [
            1.0, cx2, mn2, mx2, bf2, sz2,
            float(np.clip(on2 - t, 0.0, 2.0)),
            float(np.clip((on2 - t) * 5.0, -1.5, 2.0)),
        ]
    else:
        obs[c1 + 6] = 2.0
        obs[c1 + 7] = 2.0
    return obs


def extract_hand_mirror_v3_obs(player, arm, hand_notes, other_arm, t: float) -> Tuple[np.ndarray, float, float]:
    """Live-MuJoCo wrapper for the 128-D fingering-free obs (score notes must carry no fingering)."""
    s = 1.0 if arm.hand == "right" else -1.0
    d = player.data
    cur_tx = float(d.qpos[arm._joint_q[arm._gantry_map["tx"]]])
    cur_tz = float(d.qpos[arm._joint_q[arm._gantry_map["tz"]]])
    ax = _anchor_key_x(player, hand_notes, t, cur_tx)
    base8 = np.zeros(8, dtype=np.float32)
    for f in range(1, 6):
        sadr = player._touch_sensors.get(f"{arm.prefix}_touch_{f}")
        if sadr is not None:
            base8[f - 1] = float(np.tanh(float(d.sensordata[sadr]) * 0.2))
    if other_arm is not None:
        o_tx = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tx"]]])
        o_tz = float(d.qpos[other_arm._joint_q[other_arm._gantry_map["tz"]]])
        base8[5] = float(np.clip(s * (cur_tx - o_tx) * 2.0, -1.0, 3.0))
        base8[6] = float(np.clip((o_tz - cur_tz) * 10.0, -2.0, 2.0))
        base8[7] = 1.0 if any(
            float(d.sensordata[player._touch_sensors[f"{other_arm.prefix}_touch_{f}"]]) > 0.1
            for f in range(1, 6)
            if f"{other_arm.prefix}_touch_{f}" in player._touch_sensors
        ) else 0.0
    else:
        base8[5] = 2.0

    def _depth(pitch: int) -> float:
        qadr = player._key_q.get(pitch)
        if qadr is None:
            return 0.0
        return float(np.clip(float(d.qpos[qadr]) * player._key_scale.get(pitch, 1.0) / KEY_DOWN, 0.0, 1.5))

    key_x = {p: float(b[0]) for p, b in player._key_box.items()}
    obs = build_mirror_v3_obs(key_x, player._key_black, hand_notes, t, s, ax, base8, _depth)
    return obs, ax, s


def _convert_v2_piece_to_v3(task):
    """Worker: re-derive fingering-free v3 obs/anchors for one piece of the v2 dataset (sim-free)."""
    (entry, full, max_sec, obs_v2, act, anc_v2, sgn, stm, sample_hz, key_x, key_black) = task
    from src.control.gantry_planner import ScheduledNote  # noqa: F401  (pickle safety)

    # Rebuild events exactly as `record_mirror_trajectory(full=..., max_sec=...)` did
    if max_sec is not None and full:
        eff = LadderEntry(entry.tier, entry.title, entry.score_path, entry.hands, (0.0, float(max_sec)))
        events, _ = prepare_score_only_events(eff, full=False)
    else:
        events, _ = prepare_score_only_events(entry, full=full)
        if max_sec is not None:
            events = [e for e in events if e["onset_sec"] <= float(max_sec)]
    obs_v3 = np.zeros((len(obs_v2), OBS_DIM_MIRROR_V3), dtype=np.float32)
    anc_v3 = np.zeros(len(obs_v2), dtype=np.float32)
    n_anchor_match = 0
    n_timing_match = 0

    class _Geo:
        pass

    geo = _Geo()
    geo._key_box = {p: (x, 0.0, 0.0) for p, x in key_x.items()}
    for sid in np.unique(stm):
        idx = np.where(stm == sid)[0]
        s = float(sgn[idx[0]])
        notes = score_only_hand_notes(events, 1 if s > 0 else 2)
        for k, i in enumerate(idx):
            t = k / float(sample_hz)
            o2 = obs_v2[i]
            ax2 = float(anc_v2[i])
            slots = []
            for f in range(5):
                off = 8 + f * 18
                if o2[off] > 0.5 and abs(o2[off + 1]) < 3.49:
                    slots.append((ax2 + float(o2[off + 1]) / (5.0 * s), o2[off + 2] > 0.5, float(o2[off + 9])))

            def _depth(pitch: int, _slots=slots) -> float:
                kxp = key_x.get(pitch)
                if kxp is None:
                    return 0.0
                bp = bool(key_black.get(pitch, False))
                for sx, sb, dep in _slots:
                    if sb == bp and abs(sx - kxp) < 0.003:
                        return dep
                return 0.0

            ax3 = _anchor_key_x(geo, notes, t, float(act[i, 0]))
            o3 = build_mirror_v3_obs(key_x, key_black, notes, t, s, ax3, o2[:8], _depth)
            obs_v3[i] = o3
            anc_v3[i] = ax3
            n_anchor_match += int(abs(ax3 - ax2) < 1e-4)
            n_timing_match += int(abs(float(o3[98 + 6]) - float(o2[98 + 6])) < 1e-4)
    return obs_v3, anc_v3, n_anchor_match, n_timing_match


V3_MIN_ALIGNMENT = 0.90


def _v3_cache_is_current(cache_path: str, v2_path: str) -> bool:
    """True when the cached v3 dataset was converted from this exact (unmodified) v2 dataset."""
    if not os.path.exists(cache_path):
        return False
    try:
        c = np.load(cache_path, allow_pickle=False)
        src = str(c["source_dataset"]) if "source_dataset" in c.files else ""
        mtime = float(c["source_mtime"]) if "source_mtime" in c.files else -1.0
    except Exception:
        return False
    current = src == os.path.abspath(v2_path) and abs(mtime - os.path.getmtime(v2_path)) < 1e-3
    if not current:
        print(f"[v3 dataset] {cache_path} is stale for {v2_path}; rebuilding.", flush=True)
    return current


def build_v3_dataset_from_v2(v2_path: str, out_path: str, max_sec: float = 75.0, workers: int = 8) -> str:
    """Drop ALL fingering information from the v2 dataset: keep the exact same 316k teacher frames
    and 25-D world-space action targets, but replace the finger-aligned 120-D obs (and anchors) by
    the 128-D score-only obs recomputed from raw score pitches + the logged contact/key-depth state.
    """
    import concurrent.futures

    t0 = time.perf_counter()
    data = np.load(v2_path)
    obs = data["obs"].astype(np.float32)
    act = data["action"].astype(np.float32)
    anc = data["anchor_x"].astype(np.float32)
    sgn = data["mirror_sign"].astype(np.float32)
    stm = data["stream_id"].astype(np.int32)
    pid = data["piece_id"].astype(np.int32)
    sample_hz = float(data["sample_hz"])
    hp = HandPlayer()
    key_x = {int(p): float(b[0]) for p, b in hp._key_box.items()}
    key_black = {int(p): bool(v) for p, v in hp._key_black.items()}
    del hp

    rec_full = bool(data["full_length"]) if "full_length" in data.files else True
    if "record_max_sec" in data.files:
        rec_max = float(data["record_max_sec"])
        rec_max_sec: Optional[float] = None if rec_max < 0 else rec_max
    else:
        rec_max_sec = float(max_sec)
        print(
            f"[v3 dataset] WARNING: {v2_path} does not record its max_sec; assuming --v3-max-sec={max_sec} "
            f"(full_length={rec_full}). Conversion aborts if the result does not align with v2.",
            flush=True,
        )

    tasks, order = [], []
    for p in sorted(int(x) for x in np.unique(pid)):
        ent = _resolve_entry_for_pid(data, p)
        if ent is None:
            raise RuntimeError(f"Cannot resolve score for piece_id={p}")
        m = np.where(pid == p)[0]
        order.append(m)
        tasks.append((ent, rec_full, rec_max_sec, obs[m], act[m], anc[m], sgn[m], stm[m], sample_hz, key_x, key_black))

    obs3 = np.zeros((len(obs), OBS_DIM_MIRROR_V3), dtype=np.float32)
    anc3 = np.zeros(len(obs), dtype=np.float32)
    a_match = t_match = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for m, (o3, a3, am, tm) in zip(order, ex.map(_convert_v2_piece_to_v3, tasks)):
            obs3[m] = o3
            anc3[m] = a3
            a_match += am
            t_match += tm
    if a_match / max(1, len(obs3)) < V3_MIN_ALIGNMENT:
        raise RuntimeError(
            f"v3 conversion of {v2_path} is misaligned with the v2 recording (anchor_x matches on only "
            f"{a_match / max(1, len(obs3)):.1%} of frames, need >= {V3_MIN_ALIGNMENT:.0%}); check that "
            "--v3-max-sec / --full match how the v2 dataset was recorded."
        )
    np.savez_compressed(
        out_path,
        mode=np.array("mirror"),
        obs_version=np.array("v3"),
        fingering_free=np.array(True),
        source_dataset=np.array(os.path.abspath(v2_path)),
        source_mtime=np.array(os.path.getmtime(v2_path)),
        obs=obs3,
        action=act,
        anchor_x=anc3,
        mirror_sign=sgn,
        stream_id=stm,
        piece_id=pid,
        piece_names=data["piece_names"],
        score_paths=data["score_paths"],
        sample_hz=data["sample_hz"],
        full_length=np.asarray(rec_full),
    )
    print(
        f"[v3 dataset] {len(obs3)} frames -> {out_path} in {time.perf_counter() - t0:.1f}s | "
        f"alignment check vs v2: anchor_x identical on {a_match / len(obs3):.1%} of frames, "
        f"current-cluster onset timing identical on {t_match / len(obs3):.1%} "
        f"(residual = IK-dropped/rolled notes in the teacher's fitted plan)",
        flush=True,
    )
    return out_path


def play_with_flow_policy(
    events: Sequence[dict],
    policy_or_path: Union[ActionChunkFlowTransformer, str],
    hands: str = "both",
    dual_arm: bool = False,
    hinged: bool = False,
    viewer: bool = False,
    sample_hz: float = 40.0,
    ode_steps: int = 8,
    exec_steps: int = 1,
    temporal_ensemble: bool = True,
    ensemble_k: float = 1.2,
    on_step=None,
    pedal_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    device: Optional[str] = None,
) -> PlayResult:
    """Execute any score end-to-end with a Z2 Mirror Flow Transformer on gantry or 62-DOF dual-arm."""
    policy = (
        ActionChunkFlowTransformer.load(policy_or_path, device=device)
        if isinstance(policy_or_path, str)
        else policy_or_path
    )
    meta = getattr(policy, "meta", {}) or {}
    obs_version = str(meta.get("obs_version", "v2" if policy.obs_dim == OBS_DIM_MIRROR_V2 else "v1"))
    drop_proprio = bool(meta.get("drop_proprio", obs_version == "v1" and policy.obs_dim < 160))
    sample_hz = float(meta.get("sample_hz", sample_hz))

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    da_player: Optional[DualArmConcertPlayer] = None
    if dual_arm:
        da_player = DualArmConcertPlayer(hinged=hinged)
        player = da_player.ref_player
        sim_model = da_player.model
        sim_data = da_player.data
        key_q = da_player._key_q
        key_dof = da_player._key_dof
        key_scale = da_player._key_scale
        sustain_qadr = da_player._sustain_qadr
        sustain_aid = da_player._sustain_aid
        rh_palm_gid = da_player._rh_palm_gid
        lh_palm_gid = da_player._lh_palm_gid
        arm_dofs = da_player.arm_ctrl.robot_dofs
    else:
        mpath = os.path.join(repo_root, "assets", "scene_shadow_hinged.xml") if hinged else None
        player = HandPlayer(model_path=mpath)
        sim_model = player.model
        sim_data = player.data
        key_q = player._key_q
        key_dof = player._key_dof
        key_scale = player._key_scale
        sustain_qadr = player._sustain_qadr
        sustain_aid = player._sustain_act_id
        rh_palm_gid = player._rh_palm_gid
        lh_palm_gid = player._lh_palm_gid
        arm_dofs = player._arm_dofs

    # Score -> per-hand note streams. v3 (fingering-free) never reads `fingering`; v2 uses the
    # DP fingering already present in `events`. No teacher `init_run`/gantry planner either way.
    fingering_free = obs_version == "v3"
    rh_notes = _policy_hand_notes(events, 1, fingering_free, player.rh)
    lh_notes = _policy_hand_notes(events, 2, fingering_free, player.lh)
    use_rh = bool(rh_notes) and hands in ("right", "both")
    use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
    if not use_rh and not use_lh:
        raise RuntimeError(f"No notes to play for hands={hands!r}")

    mujoco.mj_resetData(player.model, player.data)
    if da_player is not None:
        da_player.arm_ctrl.reset()

    active_arms, durs = _init_hands_from_score(player, rh_notes if use_rh else None, lh_notes if use_lh else None)
    intended_flat = (list(rh_notes) if use_rh else []) + (list(lh_notes) if use_lh else [])
    mujoco.mj_forward(player.model, player.data)

    for arm in active_arms:
        for aids in arm._flex_acts.values():
            for aid in aids:
                kp = arm._base_flex_kp[aid] * 1.95
                kv = arm._base_flex_kv[aid] * 1.25
                player.model.actuator_gainprm[aid, 0] = kp
                player.model.actuator_biasprm[aid, 1] = -kp
                player.model.actuator_biasprm[aid, 2] = -kv

    prev_rh_w = np.zeros(3, dtype=float)
    prev_lh_w = np.zeros(3, dtype=float)
    if da_player is not None:
        rh_w0 = player.rh._gantry + da_player.RH_GANTRY_TO_WRIST
        lh_w0 = (
            player.lh._gantry + da_player.LH_GANTRY_TO_WRIST
            if player.lh is not None
            else np.array([0.25, TY_NOMINAL + 0.213, TZ_HOVER], dtype=float)
        )
        da_player.arm_ctrl.warm_start_pose(rh_w0, lh_w0, track_orientation=True, iters=100)
        for real_q, ref_q in da_player._hand_q_map:
            sim_data.qpos[real_q] = player.data.qpos[ref_q]
        da_player._sync_hand_gains_and_ctrl()
        mujoco.mj_forward(sim_model, sim_data)
        prev_rh_w = rh_w0.copy()
        prev_lh_w = lh_w0.copy()

    duration = max(durs) if durs else 1.0
    dt = float(sim_model.opt.timestep)
    ctrl_stride = max(1, int(round(1.0 / (sample_hz * dt))))
    eval_stride = max(1, int(round(0.05 / dt)))
    has_gravity = abs(float(sim_model.opt.gravity[2])) > 1e-6

    used_events = [
        e
        for e in events
        if (use_rh and int(e.get("staff", 1)) == 1) or (use_lh and int(e.get("staff", 1)) == 2)
    ]
    pedal_schedule = plan_sustain_pedal_schedule(
        used_events, intended_flat, duration, explicit_pedal=pedal_intervals
    )
    ped_lead = 0.020

    ctrl = MirroredBimanualController(
        policy,
        exec_steps=exec_steps,
        ode_steps=ode_steps,
        temporal_ensemble=temporal_ensemble,
        ensemble_k=ensemble_k,
    )

    prev_rh = extract_hand_world_action(player.rh) if use_rh else None
    curr_rh = prev_rh.copy() if prev_rh is not None else None
    prev_lh = extract_hand_world_action(player.lh) if (use_lh and player.lh is not None) else None
    curr_lh = prev_lh.copy() if prev_lh is not None else None

    peaks = {midi: 0.0 for midi in key_q}
    held_down = set()
    sustain_latched = set()
    strikes: List[Tuple[float, int]] = []
    open_presses: Dict[int, Tuple[float, int, int]] = {}
    strike_events: List[Tuple[float, int, int, float]] = []
    phys_strike_events: List[Tuple[float, int, int, float]] = []
    phys_pedal_intervals: List[Tuple[float, float]] = []
    phys_ped_open: Optional[float] = None
    key_roll_frames: List[np.ndarray] = []
    sounding_roll_frames: List[np.ndarray] = []
    pedal_roll_frames: List[bool] = []
    hand_collisions = 0

    obs_fn = _mirror_obs_fn(obs_version)
    ctx_viewer = (
        player._open_viewer(viewer) if (viewer and da_player is None) else player._open_viewer(False)
    )
    step = 0
    t = 0.0
    with ctx_viewer as view:
        while t <= duration and (view is None or view.is_running()):
            if da_player is not None:
                da_player._sync_real_state_to_ref()
            sub = step % ctrl_stride
            if sub == 0:
                obs_rh, ax_rh = (None, 0.0)
                obs_lh, ax_lh = (None, 0.0)
                if use_rh:
                    obs_rh, ax_rh, _ = obs_fn(player, player.rh, rh_notes, player.lh, t)
                    if obs_version == "v1" and drop_proprio:
                        obs_rh = strip_proprio_mirror_obs(obs_rh)
                if use_lh and player.lh is not None:
                    obs_lh, ax_lh, _ = obs_fn(player, player.lh, lh_notes, player.rh, t)
                    if obs_version == "v1" and drop_proprio:
                        obs_lh = strip_proprio_mirror_obs(obs_lh)
                act_rh, act_lh = ctrl.act_pair(obs_rh, ax_rh, obs_lh, ax_lh)
                if act_rh is not None:
                    prev_rh = curr_rh
                    curr_rh = act_rh
                if act_lh is not None:
                    prev_lh = curr_lh
                    curr_lh = act_lh

            alpha = min(1.0, (sub + 1) / float(max(1, ctrl_stride // 2)))
            cmd_rh = (1.0 - alpha) * prev_rh + alpha * curr_rh if (use_rh and prev_rh is not None and curr_rh is not None) else None
            cmd_lh = (1.0 - alpha) * prev_lh + alpha * curr_lh if (use_lh and player.lh is not None and prev_lh is not None and curr_lh is not None) else None

            # Bimanual Layer A anti-collision safety shield for neural rollouts
            if cmd_rh is not None and cmd_lh is not None:
                min_sep = 0.088
                if abs(float(cmd_rh[2]) - float(cmd_lh[2])) < 0.025 and (float(cmd_rh[0]) - float(cmd_lh[0])) < min_sep:
                    cmd_rh = cmd_rh.copy()
                    cmd_lh = cmd_lh.copy()
                    mid_x = 0.5 * (float(cmd_rh[0]) + float(cmd_lh[0]))
                    cmd_rh[0] = mid_x + 0.5 * min_sep
                    cmd_lh[0] = mid_x - 0.5 * min_sep

            if cmd_rh is not None:
                _command_world_action_direct(player.rh, cmd_rh)
            elif not use_rh:
                player.rh._command(player.rh._gantry, player.rh._joints)
            if cmd_lh is not None and player.lh is not None:
                _command_world_action_direct(player.lh, cmd_lh)
            elif player.lh is not None and not use_lh:
                player.lh._command(player.lh._gantry, player.lh._joints)

            if da_player is not None:
                rh_g = cmd_rh[:3] if cmd_rh is not None else player.rh._gantry
                lh_g = cmd_lh[:3] if cmd_lh is not None else (player.lh._gantry if player.lh is not None else np.array([0.25, TY_NOMINAL, TZ_HOVER]))
                rh_w_des = np.asarray(rh_g, dtype=float) + da_player.RH_GANTRY_TO_WRIST
                lh_w_des = np.asarray(lh_g, dtype=float) + da_player.LH_GANTRY_TO_WRIST
                vr_ff = np.clip((rh_w_des - prev_rh_w) / dt, -12.0, 12.0)
                vl_ff = np.clip((lh_w_des - prev_lh_w) / dt, -12.0, 12.0)
                prev_rh_w = rh_w_des.copy()
                prev_lh_w = lh_w_des.copy()
                qd_arm = da_player.arm_ctrl.solve_ik_step(
                    rh_w_des,
                    lh_w_des,
                    dt=dt,
                    kp_pos=180.0,
                    kp_rot=105.0,
                    track_orientation=True,
                    min_sep_x=0.058,
                    min_elbow_sep_x=0.10,
                    max_qdot=28.0,
                    rh_vel_ff=vr_ff,
                    lh_vel_ff=vl_ff,
                )
                q_cur_arm = np.array([float(sim_data.qpos[qa]) for qa in da_player.arm_ctrl.q_adrs])
                q_arm_cmd = np.clip(q_cur_arm + qd_arm * (dt * 2.5), da_player.arm_ctrl.q_min, da_player.arm_ctrl.q_max)
                for idx, aid in enumerate(da_player.arm_ctrl.act_ids):
                    sim_data.ctrl[aid] = q_arm_cmd[idx]
                da_player._sync_hand_gains_and_ctrl()

            if sustain_aid >= 0:
                ped_cmd = 1.0 if any((a - ped_lead) <= t < (b - ped_lead) for a, b in pedal_schedule) else 0.0
                sim_data.ctrl[sustain_aid] = ped_cmd

            if has_gravity:
                sim_data.qfrc_applied[:] = 0.0
                sim_data.qfrc_applied[arm_dofs] = sim_data.qfrc_bias[arm_dofs]
            mujoco.mj_step(sim_model, sim_data)

            if rh_palm_gid >= 0 and lh_palm_gid >= 0 and sim_data.ncon > 0:
                for ci in range(sim_data.ncon):
                    c = sim_data.contact[ci]
                    if (c.geom1 == rh_palm_gid and c.geom2 == lh_palm_gid) or (
                        c.geom1 == lh_palm_gid and c.geom2 == rh_palm_gid
                    ):
                        hand_collisions += 1
                        break

            pedal_down = bool(sustain_qadr >= 0 and float(sim_data.qpos[sustain_qadr]) >= 0.5)
            if pedal_down and phys_ped_open is None:
                phys_ped_open = round(t, 4)
            elif not pedal_down and phys_ped_open is not None:
                if t - phys_ped_open >= 0.04:
                    phys_pedal_intervals.append((phys_ped_open, round(t, 4)))
                phys_ped_open = None
            if not pedal_down:
                sustain_latched.clear()

            for midi, qadr in key_q.items():
                scale = key_scale.get(midi, 1.0)
                depth = float(sim_data.qpos[qadr]) * scale
                peaks[midi] = max(peaks[midi], depth)
                if depth >= KEY_DOWN:
                    if pedal_down:
                        sustain_latched.add(midi)
                    if midi not in held_down:
                        held_down.add(midi)
                        st = round(t, 4)
                        strikes.append((st, midi))
                        kv_phys = abs(float(sim_data.qvel[key_dof[midi]])) * scale
                        pvel = calibrate_physical_velocity(kv_phys, player._key_black.get(midi, False))
                        open_presses[midi] = (st, pvel, pvel)
                elif depth < 0.0045 and midi in held_down:
                    held_down.discard(midi)
                    prev_p = open_presses.pop(midi, None)
                    if prev_p is not None:
                        strike_events.append((prev_p[0], midi, prev_p[1], round(t, 4)))
                        phys_strike_events.append((prev_p[0], midi, prev_p[2], round(t, 4)))

            if step % eval_stride == 0:
                row = np.zeros(88, dtype=bool)
                srow = np.zeros(88, dtype=bool)
                for midi, qadr in key_q.items():
                    if float(sim_data.qpos[qadr]) * key_scale.get(midi, 1.0) >= KEY_DOWN:
                        row[midi - 21] = True
                        srow[midi - 21] = True
                    elif midi in sustain_latched:
                        srow[midi - 21] = True
                key_roll_frames.append(row)
                sounding_roll_frames.append(srow)
                pedal_roll_frames.append(pedal_down)

            if on_step is not None:
                on_step(step, t, sim_model, sim_data)
            if view is not None and step % 16 == 0:
                view.sync()

            step += 1
            t += dt

    for midi, (st, vel_out, pvel) in list(open_presses.items()):
        strike_events.append((st, midi, vel_out, round(duration, 4)))
        phys_strike_events.append((st, midi, pvel, round(duration, 4)))
    strike_events.sort(key=lambda x: (x[0], x[1]))
    phys_strike_events.sort(key=lambda x: (x[0], x[1]))
    if phys_ped_open is not None and duration - phys_ped_open >= 0.04:
        phys_pedal_intervals.append((phys_ped_open, round(duration, 4)))
    intended_flat.sort(key=lambda n: (n.onset, n.pitch))

    return PlayResult(
        peaks={m: d for m, d in peaks.items() if d > 1e-5},
        intended=intended_flat,
        duration=duration,
        strikes=strikes,
        strike_events=strike_events,
        phys_strike_events=phys_strike_events,
        pedal_intervals=phys_pedal_intervals if sustain_qadr >= 0 else estimate_sustain_pedal(used_events),
        hand_collisions=hand_collisions,
        key_roll_20hz=np.asarray(key_roll_frames, dtype=bool) if key_roll_frames else None,
        sounding_roll_20hz=np.asarray(sounding_roll_frames, dtype=bool) if sounding_roll_frames else None,
        pedal_roll_20hz=np.asarray(pedal_roll_frames, dtype=bool) if pedal_roll_frames else None,
    )


def rollout_mirror_policy_in_mujoco(
    policy: ActionChunkFlowTransformer,
    entry: LadderEntry,
    sample_hz: float = 40.0,
    ode_steps: int = 8,
    exec_steps: int = 2,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.35,
    collect_dagger: bool = False,
    dagger_stream_base: int = 0,
    max_sec: Optional[float] = None,
    drop_proprio: bool = True,
    obs_version: str = "v1",
    hinged: bool = False,
    dual_arm: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Closed-loop MuJoCo evaluation (and optional online DAgger collection) for Z2 mirror policy.

    Evaluation never touches the kinematic teacher (`init_run`/gantry planner): initial gantry pose
    and duration come from raw score notes. For `obs_version="v3"` (fingering-free) evaluation the
    score is loaded WITHOUT the DP fingering solver, under a `no_dp_fingering()` guard that raises
    if `DPSolver.solve` is reached. DAgger collection still runs the fingered teacher (training only).
    """
    fingering_free = obs_version == "v3"
    if fingering_free and not collect_dagger:
        with no_dp_fingering():
            return _rollout_mirror_impl(
                policy, entry, sample_hz, ode_steps, exec_steps, temporal_ensemble, ensemble_k,
                collect_dagger, dagger_stream_base, max_sec, drop_proprio, obs_version, hinged, dual_arm,
            )
    return _rollout_mirror_impl(
        policy, entry, sample_hz, ode_steps, exec_steps, temporal_ensemble, ensemble_k,
        collect_dagger, dagger_stream_base, max_sec, drop_proprio, obs_version, hinged, dual_arm,
    )


def _rollout_mirror_impl(
    policy, entry, sample_hz, ode_steps, exec_steps, temporal_ensemble, ensemble_k,
    collect_dagger, dagger_stream_base, max_sec, drop_proprio, obs_version, hinged, dual_arm,
):
    fingering_free = obs_version == "v3"
    eff_entry = entry
    if max_sec is not None:
        eff_entry = LadderEntry(entry.tier, entry.title, entry.score_path, entry.hands, (0.0, float(max_sec)))
    if fingering_free and not collect_dagger:
        all_ev, hands = prepare_score_only_events(eff_entry, full=False)
        assert not any(e.get("fingering") for e in all_ev), "v3 eval events must carry no fingering"
        planned_ref = score_reference_notes(all_ev, hands)
    else:
        # v1/v2 policies consume DP fingering; DAgger's shadow teacher needs it too.
        all_ev, hands = prepare_entry_events(eff_entry, full=False)
        planned, _ = _planned_notes(all_ev, hands=hands)
        planned_ref = [(n.pitch, n.onset, n.release) for n in planned]

    def _summ(f1m, n_strikes: int, collisions: int) -> Dict[str, float]:
        hits = int(round(f1m.onset_recall * len(planned_ref)))
        return {
            "title": entry.title,
            "frame_f1": f1m.frame_f1,
            "onset_f1": f1m.onset_f1,
            "strikes": n_strikes,
            "planned": len(planned_ref),
            "hits": hits,
            "strays": max(0, n_strikes - hits),
            "hand_collisions": collisions,
        }

    if not collect_dagger and (hinged or dual_arm):
        res = play_with_flow_policy(
            all_ev,
            policy,
            hands=hands,
            dual_arm=dual_arm,
            hinged=hinged,
            sample_hz=sample_hz,
            ode_steps=ode_steps,
            exec_steps=exec_steps,
            temporal_ensemble=temporal_ensemble,
            ensemble_k=ensemble_k,
        )
        f1m = compute_robopianist_f1(planned_ref, res.key_roll_20hz, res.strikes, fps=20.0, onset_tol=0.050)
        return _summ(f1m, len(res.strikes), res.hand_collisions), None

    player = HandPlayer()
    mujoco.mj_resetData(player.model, player.data)
    if collect_dagger:
        # Training-only: shadow kinematic teacher (DP fingering + gantry planner) labels visited states.
        rh_notes = schedule_notes(all_ev, staff=1)
        lh_notes = schedule_notes(all_ev, staff=2)
        use_rh = bool(rh_notes) and hands in ("right", "both")
        use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
        durs = []
        active_arms = []
        if use_rh:
            fitted_rh, dr = player.rh.init_run(rh_notes)
            rh_notes = [n for cl, _, _ in fitted_rh for n in cl]
            player.rh.write_initial_state()
            durs.append(dr)
            active_arms.append(player.rh)
        elif player.lh is not None:
            park_tx = float(player.rh._joint_range[player.rh._gantry_map["tx"]][1])
            player.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            player.rh._joints = player.rh._idle_joints()
            player.rh.write_initial_state()
        if use_lh and player.lh is not None:
            fitted_lh, dl = player.lh.init_run(lh_notes)
            lh_notes = [n for cl, _, _ in fitted_lh for n in cl]
            player.lh.write_initial_state()
            durs.append(dl)
            active_arms.append(player.lh)
        elif player.lh is not None:
            park_tx = float(player.lh._joint_range[player.lh._gantry_map["tx"]][0])
            player.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            player.lh._joints = player.lh._idle_joints()
            player.lh.write_initial_state()
        if fingering_free:
            # Student observes raw score notes only (teacher keeps its fitted, fingered plan).
            rh_notes = score_only_hand_notes(all_ev, 1)
            lh_notes = score_only_hand_notes(all_ev, 2)
    else:
        rh_notes = _policy_hand_notes(all_ev, 1, fingering_free, player.rh)
        lh_notes = _policy_hand_notes(all_ev, 2, fingering_free, player.lh)
        use_rh = bool(rh_notes) and hands in ("right", "both")
        use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
        active_arms, durs = _init_hands_from_score(
            player, rh_notes if use_rh else None, lh_notes if use_lh else None
        )
    mujoco.mj_forward(player.model, player.data)

    # Crisp flexion tracking impedance matching teacher's strike/hold stiffness
    if not collect_dagger:
        for arm in active_arms:
            for aids in arm._flex_acts.values():
                for aid in aids:
                    kp = arm._base_flex_kp[aid] * 1.95
                    kv = arm._base_flex_kv[aid] * 1.25
                    player.model.actuator_gainprm[aid, 0] = kp
                    player.model.actuator_biasprm[aid, 1] = -kp
                    player.model.actuator_biasprm[aid, 2] = -kv

    duration = max(durs) if durs else 1.0
    dt = float(player.model.opt.timestep)
    ctrl_stride = max(1, int(round(1.0 / (sample_hz * dt))))
    eval_stride = max(1, int(round(0.05 / dt)))  # official 20 Hz RoboPianist evaluation grid
    has_gravity = abs(float(player.model.opt.gravity[2])) > 1e-6

    ctrl = MirroredBimanualController(
        policy,
        exec_steps=exec_steps,
        ode_steps=ode_steps,
        temporal_ensemble=temporal_ensemble,
        ensemble_k=ensemble_k,
    )

    prev_rh = extract_hand_world_action(player.rh) if use_rh else None
    curr_rh = prev_rh.copy() if prev_rh is not None else None
    prev_lh = extract_hand_world_action(player.lh) if (use_lh and player.lh is not None) else None
    curr_lh = prev_lh.copy() if prev_lh is not None else None

    held_down = set()
    strikes = []
    key_roll = []
    hand_collisions = 0
    rh_palm_gid = player._rh_palm_gid
    lh_palm_gid = player._lh_palm_gid

    dag_rh_o, dag_rh_a, dag_rh_ax = [], [], []
    dag_lh_o, dag_lh_a, dag_lh_ax = [], [], []

    step = 0
    t = 0.0
    while t <= duration:
        sub = step % ctrl_stride

        # During DAgger, run the shadow kinematic teacher on the neural-visited MuJoCo state
        # BEFORE overwriting actuators with the neural policy's command.
        if collect_dagger:
            for arm in active_arms:
                arm.step_control(t, dt)
            # Re-assert crisp tracking impedance for neural rollout execution
            for arm in active_arms:
                for aids in arm._flex_acts.values():
                    for aid in aids:
                        kp = arm._base_flex_kp[aid] * 1.95
                        kv = arm._base_flex_kv[aid] * 1.25
                        player.model.actuator_gainprm[aid, 0] = kp
                        player.model.actuator_biasprm[aid, 1] = -kp
                        player.model.actuator_biasprm[aid, 2] = -kv

        if sub == 0:
            obs_rh, ax_rh = (None, 0.0)
            obs_lh, ax_lh = (None, 0.0)
            obs_fn = _mirror_obs_fn(obs_version)
            if use_rh:
                obs_rh, ax_rh, _ = obs_fn(player, player.rh, rh_notes, player.lh, t)
                if obs_version == "v1" and drop_proprio:
                    obs_rh = strip_proprio_mirror_obs(obs_rh)
                if collect_dagger:
                    dag_rh_o.append(obs_rh)
                    dag_rh_a.append(extract_hand_world_action(player.rh))
                    dag_rh_ax.append(ax_rh)
            if use_lh and player.lh is not None:
                obs_lh, ax_lh, _ = obs_fn(player, player.lh, lh_notes, player.rh, t)
                if obs_version == "v1" and drop_proprio:
                    obs_lh = strip_proprio_mirror_obs(obs_lh)
                if collect_dagger:
                    dag_lh_o.append(obs_lh)
                    dag_lh_a.append(extract_hand_world_action(player.lh))
                    dag_lh_ax.append(ax_lh)

            act_rh, act_lh = ctrl.act_pair(obs_rh, ax_rh, obs_lh, ax_lh)
            if act_rh is not None:
                prev_rh = curr_rh
                curr_rh = act_rh
            if act_lh is not None:
                prev_lh = curr_lh
                curr_lh = act_lh

        alpha = min(1.0, (sub + 1) / float(max(1, ctrl_stride // 2)))
        if use_rh and prev_rh is not None and curr_rh is not None:
            _command_world_action_direct(player.rh, (1.0 - alpha) * prev_rh + alpha * curr_rh)
        if use_lh and player.lh is not None and prev_lh is not None and curr_lh is not None:
            _command_world_action_direct(player.lh, (1.0 - alpha) * prev_lh + alpha * curr_lh)
        if player.lh is not None and not use_lh:
            player.lh._command(player.lh._gantry, player.lh._joints)
        if not use_rh:
            player.rh._command(player.rh._gantry, player.rh._joints)

        if has_gravity:
            player.data.qfrc_applied[:] = 0.0
            player.data.qfrc_applied[player._arm_dofs] = player.data.qfrc_bias[player._arm_dofs]
        mujoco.mj_step(player.model, player.data)

        if rh_palm_gid >= 0 and lh_palm_gid >= 0 and player.data.ncon > 0:
            for ci in range(player.data.ncon):
                c = player.data.contact[ci]
                if (c.geom1 == rh_palm_gid and c.geom2 == lh_palm_gid) or (
                    c.geom1 == lh_palm_gid and c.geom2 == rh_palm_gid
                ):
                    hand_collisions += 1
                    break

        for midi, qadr in player._key_q.items():
            depth = float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0)
            if depth >= KEY_DOWN:
                if midi not in held_down:
                    held_down.add(midi)
                    strikes.append((round(t, 4), midi))
            elif depth < 0.0045:
                held_down.discard(midi)

        if step % eval_stride == 0:
            row = np.zeros(88, dtype=bool)
            for midi, qadr in player._key_q.items():
                if float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0) >= KEY_DOWN:
                    row[midi - 21] = True
            key_roll.append(row)

        step += 1
        t += dt

    f1m = compute_robopianist_f1(
        planned_ref,
        np.asarray(key_roll, dtype=bool),
        strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    metrics = _summ(f1m, len(strikes), hand_collisions)

    dag_buf = None
    if collect_dagger:
        o_p, a_p, ax_p, s_p, stm_p = [], [], [], [], []
        if len(dag_rh_o) >= 2:
            n_r = len(dag_rh_o)
            o_p.append(np.stack(dag_rh_o, axis=0))
            a_p.append(np.stack(dag_rh_a, axis=0))
            ax_p.append(np.asarray(dag_rh_ax, dtype=np.float32))
            s_p.append(np.ones(n_r, dtype=np.float32))
            stm_p.append(np.full(n_r, dagger_stream_base, dtype=np.int32))
        if len(dag_lh_o) >= 2:
            n_l = len(dag_lh_o)
            o_p.append(np.stack(dag_lh_o, axis=0))
            a_p.append(np.stack(dag_lh_a, axis=0))
            ax_p.append(np.asarray(dag_lh_ax, dtype=np.float32))
            s_p.append(np.full(n_l, -1.0, dtype=np.float32))
            stm_p.append(np.full(n_l, dagger_stream_base + 1, dtype=np.int32))
        if o_p:
            dag_buf = {
                "obs": np.concatenate(o_p, axis=0),
                "action": np.concatenate(a_p, axis=0),
                "anchor_x": np.concatenate(ax_p, axis=0),
                "mirror_sign": np.concatenate(s_p, axis=0),
                "stream_id": np.concatenate(stm_p, axis=0),
            }
    return metrics, dag_buf


def rollout_flow_policy_in_mujoco(
    policy: Union[ActionChunkFlowTransformer, ConditionalFlowMatchingPolicy],
    entry: LadderEntry,
    ode_steps: int = 8,
    exec_steps: int = 2,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.25,
) -> Dict[str, float]:
    """Closed-loop MuJoCo evaluation of the legacy bimanual Flow Matching Generalist."""
    all_ev, hands = prepare_entry_events(entry, full=False)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)
    planned, _ = _planned_notes(all_ev, hands=hands)

    player = HandPlayer()
    mujoco.mj_resetData(player.model, player.data)
    durs = []
    active_arms = []
    if rh_notes:
        _, dr = player.rh.init_run(rh_notes)
        player.rh.write_initial_state()
        durs.append(dr)
        active_arms.append(player.rh)
    if lh_notes and player.lh is not None:
        _, dl = player.lh.init_run(lh_notes)
        player.lh.write_initial_state()
        durs.append(dl)
        active_arms.append(player.lh)
    mujoco.mj_forward(player.model, player.data)

    for arm in active_arms:
        for aids in arm._flex_acts.values():
            for aid in aids:
                kp = arm._base_flex_kp[aid] * 1.80
                kv = arm._base_flex_kv[aid] * 1.25
                player.model.actuator_gainprm[aid, 0] = kp
                player.model.actuator_biasprm[aid, 1] = -kp
                player.model.actuator_biasprm[aid, 2] = -kv

    duration = max(durs) if durs else 1.0
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(0.05 / dt)))
    has_gravity = abs(float(player.model.opt.gravity[2])) > 1e-6

    controller: Optional[ActionChunkController] = None
    if isinstance(policy, ActionChunkFlowTransformer):
        controller = ActionChunkController(
            policy,
            exec_steps=exec_steps,
            ode_steps=ode_steps,
            temporal_ensemble=temporal_ensemble,
            ensemble_k=ensemble_k,
        )

    held_down = set()
    strikes = []
    key_roll = []
    prev_act = extract_teacher_action(player, 0.0, rh_notes, lh_notes)
    curr_act = prev_act.copy()

    step = 0
    t = 0.0
    while t <= duration:
        sub = step % stride
        if sub == 0:
            obs = extract_teacher_obs(player, t, rh_notes, lh_notes)
            prev_act = curr_act
            if controller is not None:
                curr_act = controller.act(obs)
            else:
                curr_act = policy.sample_action(obs, num_steps=ode_steps, deterministic=True)

        alpha = min(1.0, (sub + 1) / float(max(1, stride // 2)))
        interp_act = (1.0 - alpha) * prev_act + alpha * curr_act
        apply_teacher_action(player, interp_act, t=t, rh_notes=rh_notes, lh_notes=lh_notes)

        if has_gravity:
            player.data.qfrc_applied[:] = 0.0
            player.data.qfrc_applied[player._arm_dofs] = player.data.qfrc_bias[player._arm_dofs]
        mujoco.mj_step(player.model, player.data)

        for midi, qadr in player._key_q.items():
            depth = float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0)
            if depth >= KEY_DOWN:
                if midi not in held_down:
                    held_down.add(midi)
                    strikes.append((round(t, 4), midi))
            elif depth < 0.0045:
                held_down.discard(midi)

        if sub == 0:
            row = np.zeros(88, dtype=bool)
            for midi, qadr in player._key_q.items():
                if float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0) >= KEY_DOWN:
                    row[midi - 21] = True
            key_roll.append(row)

        step += 1
        t += dt

    f1m = compute_robopianist_f1(
        [(n.pitch, n.onset, n.release) for n in planned],
        np.asarray(key_roll, dtype=bool),
        strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    return {
        "title": entry.title,
        "frame_f1": f1m.frame_f1,
        "onset_f1": f1m.onset_f1,
        "strikes": len(strikes),
        "planned": len(planned),
    }


def _resolve_entry_for_pid(data, pid: int) -> Optional[LadderEntry]:
    by_path = {e.score_path: e for e in (CONSERVATORY_SUITE + LEGACY_SUITE)}
    if "score_paths" in data and 0 <= pid < len(data["score_paths"]):
        sp = str(data["score_paths"][pid])
        if sp in by_path:
            return by_path[sp]
        title = str(data["piece_names"][pid]) if "piece_names" in data else os.path.basename(sp)
        return LadderEntry("Extra", title, sp, "both", (0.0, 22.0))
    if 0 <= pid < len(CONSERVATORY_SUITE):
        return CONSERVATORY_SUITE[pid]
    return None


def _checkpoint_unseen_entries(
    meta: dict, dataset_path: Optional[str], obs_dim: Optional[int] = None
) -> Optional[List[LadderEntry]]:
    """The zero-shot test pieces a checkpoint was trained without, from its own metadata.

    Uses `test_score_paths` when saved. Older checkpoints only store `test_pids`, which are
    mapped through `dataset_path` if that dataset's observation width matches the checkpoint
    (piece ids differ between datasets). Returns None when the pieces cannot be determined.
    """
    by_path = {e.score_path: e for e in (CONSERVATORY_SUITE + LEGACY_SUITE)}
    paths = list(meta.get("test_score_paths") or [])
    if not paths and meta.get("test_pids") and dataset_path and os.path.exists(dataset_path):
        data = np.load(dataset_path, mmap_mode="r")
        width_ok = obs_dim is None or ("obs" in data.files and int(data["obs"].shape[1]) == int(obs_dim))
        if width_ok and "score_paths" in data.files:
            paths = [str(data["score_paths"][p]) for p in meta["test_pids"] if 0 <= p < len(data["score_paths"])]
    if not paths:
        return None
    return [by_path.get(sp) or LadderEntry("Extra", os.path.basename(sp), sp, "both", (0.0, 22.0)) for sp in paths]


def _select_holdout_pids(data, unique_pids: Sequence[int], holdout_arg: Optional[str]) -> List[int]:
    if holdout_arg:
        return [int(x) for x in holdout_arg.split(",") if x.strip()]
    if len(unique_pids) <= 1:
        return []
    # Prefer holding out Official RoboPianist pieces + Nocturne C# minor for rigorous zero-shot reporting
    names = [str(x) for x in data["piece_names"]] if "piece_names" in data else []
    preferred_substrings = ("Twinkle", "Nocturne Op.9/2", "Nocturne in C# minor")
    picked = [
        pid for pid in unique_pids
        if 0 <= pid < len(names) and any(sub in names[pid] for sub in preferred_substrings)
    ]
    if picked and len(picked) < len(unique_pids):
        return picked
    return [unique_pids[-1]]


# Pieces the `--eval-only` table reports as "In-Dist" (CONSERVATORY_SUITE[0], [1]). They are kept
# in the training split so that label stays truthful, and are never drawn as validation pieces.
IN_DIST_EVAL_SCORE_PATHS = tuple(e.score_path for e in CONSERVATORY_SUITE[:2])
VAL_HOLDOUT_LEGACY = ("test", "legacy")


def _select_val_pids(
    data,
    unique_pids: Sequence[int],
    test_pids: Sequence[int],
    val_arg: str,
    count: int,
    seed: int,
) -> List[int]:
    """Choose validation pieces used ONLY for best-checkpoint selection / early stopping.

    Clean protocol (`val_arg="auto"`, the default): draw `count` piece_ids uniformly at random with
    `np.random.default_rng(seed)` from the training pool, i.e. all pieces minus the zero-shot TEST
    pieces and minus the two "In-Dist" eval pieces. The draw depends only on (dataset piece list,
    test set, seed), never on any evaluation result. Validation pieces are then excluded from
    training and from DAgger rollouts, and the test pieces are never seen by selection at all.

    `val_arg` may also be an explicit comma-separated pid list, `"none"` (no validation: keep the
    final EMA weights), or `"test"`/`"legacy"` to reproduce the old leaky protocol in which the
    test pieces doubled as the validation set (only for reproducing historical numbers).
    """
    test_set = set(int(p) for p in test_pids)
    key = (val_arg or "auto").strip().lower()
    if key == "none":
        return []
    if key in VAL_HOLDOUT_LEGACY:
        return sorted(test_set)
    if key != "auto":
        picked = [int(x) for x in val_arg.split(",") if x.strip()]
        bad = sorted(set(picked) & test_set)
        if bad:
            raise SystemExit(f"--val-holdout pieces {bad} overlap the zero-shot test pieces {sorted(test_set)}.")
        missing = sorted(set(picked) - set(int(p) for p in unique_pids))
        if missing:
            raise SystemExit(f"--val-holdout pieces {missing} are not in the dataset.")
        return sorted(picked)
    paths = [str(x) for x in data["score_paths"]] if "score_paths" in data else []
    protected = {
        p for p in unique_pids if 0 <= p < len(paths) and paths[p] in IN_DIST_EVAL_SCORE_PATHS
    }
    pool = [int(p) for p in unique_pids if int(p) not in test_set and int(p) not in protected]
    k = max(0, min(int(count), len(pool) - 1))
    if k == 0:
        return []
    rng = np.random.default_rng(int(seed))
    return sorted(int(x) for x in rng.choice(pool, size=k, replace=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OT-CFM Flow Matching generalist policy.")
    parser.add_argument("--dataset", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy"),
        default="torch" if HAS_TORCH else "numpy",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--chunk-stride", type=int, default=2)
    parser.add_argument("--exec-steps", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--obs-noise", type=float, default=0.02)
    parser.add_argument("--hidden", type=int, default=192, help="Hidden dim for NumPy backend.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--dagger-rounds", type=int, default=1, help="Online MuJoCo DAgger rounds (mirror mode).")
    parser.add_argument("--dagger-pieces", type=int, default=6, help="Training pieces rolled out per DAgger round.")
    parser.add_argument("--dagger-epochs", type=int, default=12, help="Fine-tuning epochs per DAgger round.")
    parser.add_argument("--holdout", default=None, help="Comma-separated held-out piece_ids for unseen zero-shot test.")
    parser.add_argument(
        "--val-holdout",
        default="auto",
        help=(
            "Validation pieces for best-checkpoint selection (initial training + DAgger). 'auto' (default): "
            "--val-count training-distribution pieces drawn with --val-seed, disjoint from the test pieces; "
            "or a comma-separated pid list; 'none' (keep final EMA weights); 'test' = old leaky protocol "
            "that selects checkpoints on the test pieces (reproduction only)."
        ),
    )
    parser.add_argument("--val-count", type=int, default=4, help="Number of validation pieces for --val-holdout auto.")
    parser.add_argument("--val-seed", type=int, default=0, help="RNG seed for --val-holdout auto.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow --out to replace an existing checkpoint (refused by default, e.g. outputs/flow_mirror_v2.pt).",
    )
    parser.add_argument("--keep-proprio", action="store_true", help="Keep raw self-qpos/qvel in mirror obs (disabled by default to prevent causal confusion).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ensemble-k", type=float, default=1.2)
    parser.add_argument("--gantry-weight", type=float, default=3.5)
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument("--streaming", action="store_true", help="Stream mini-batches from CPU RAM to GPU/MPS (for GiantMIDI-scale datasets).")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate a saved Flow Transformer checkpoint without training.")
    parser.add_argument("--checkpoint", default=None, help="Path to saved `.pt` checkpoint for `--eval-only`.")
    parser.add_argument("--hinged", action="store_true", help="Evaluate closed-loop rollouts on hinged piano keys.")
    parser.add_argument("--dual-arm", action="store_true", help="Evaluate closed-loop rollouts on the 62-DOF dual-arm robot.")
    parser.add_argument(
        "--fingering-free",
        "--v3",
        dest="fingering_free",
        action="store_true",
        help=(
            "Flow v3: train/eval a score-only policy with NO DP fingering input. Training converts a v2 "
            "mirror dataset into 128-D fingering-free obs (cached at --v3-dataset); eval never calls DPSolver."
        ),
    )
    parser.add_argument("--v3-dataset", default=V3_DEFAULT_DATASET, help="Cache path for the converted fingering-free dataset.")
    parser.add_argument("--v3-max-sec", type=float, default=75.0, help="Per-piece window the v2 dataset was recorded with (--max-sec).")
    parser.add_argument("--workers", type=int, default=8, help="Worker processes for v2->v3 dataset conversion.")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0, help="Offset for model-init, training and DAgger seeds.")
    parser.add_argument("--json-out", default=None, help="With --eval-only: save the results table as JSON.")
    args = parser.parse_args()

    if args.eval_only:
        ckpt = args.checkpoint or args.out or (V3_DEFAULT_CHECKPOINT if args.fingering_free else "outputs/flow_mirror_v2.pt")
        pol = ActionChunkFlowTransformer.load(ckpt, device=args.device)
        meta = getattr(pol, "meta", {}) or {}
        obs_ver = str(
            meta.get(
                "obs_version",
                "v3" if pol.obs_dim == OBS_DIM_MIRROR_V3 else ("v2" if pol.obs_dim == OBS_DIM_MIRROR_V2 else "v1"),
            )
        )
        if args.fingering_free and obs_ver != "v3":
            raise SystemExit(f"--fingering-free requires a v3 checkpoint, got obs_version={obs_ver} ({ckpt})")
        drop_p = bool(meta.get("drop_proprio", obs_ver == "v1" and pol.obs_dim < 160))
        s_hz = float(meta.get("sample_hz", 40.0))
        default_unseen = [CONSERVATORY_SUITE[4], CONSERVATORY_SUITE[5], LEGACY_SUITE[6]]
        unseen_entries = _checkpoint_unseen_entries(meta, args.dataset, obs_dim=pol.obs_dim)
        if unseen_entries is None:
            print(
                f"WARNING: {ckpt} does not record its held-out pieces; the 'Unseen' rows below are the "
                "default test pieces, which this checkpoint may have trained on."
            )
            unseen_entries = default_unseen
        else:
            print(f"Held-out (unseen) pieces recorded by {ckpt}: {[e.title for e in unseen_entries]}")
        eval_entries = [("In-Dist", CONSERVATORY_SUITE[1]), ("In-Dist", CONSERVATORY_SUITE[0])]
        eval_entries += [("Unseen Zero-Shot", e) for e in unseen_entries]
        tag = ("62-DOF Dual-Arm " if args.dual_arm else "Gantry ") + ("Hinged" if args.hinged else "Prismatic")
        print(f"\n=== Flow Transformer Eval-Only ({ckpt} | {tag} | obs={obs_ver}) ===")
        print("| Split | Piece | 20Hz F1 | ±50ms Onset F1 | Hits/Planned | Strays | Palm Collisions |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        u_f1s, u_of1s = [], []
        eval_rows: List[Dict[str, object]] = []
        for split, ent in eval_entries:
            rm, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=s_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_p,
                obs_version=obs_ver,
                hinged=args.hinged,
                dual_arm=args.dual_arm,
            )
            if "Unseen" in split:
                u_f1s.append(rm["frame_f1"])
                u_of1s.append(rm["onset_f1"])
            eval_rows.append({"split": split, **{k: rm[k] for k in ("title", "frame_f1", "onset_f1", "hits", "planned", "strays", "hand_collisions")}})
            print(
                f"| {split} | {rm['title']} | {rm['frame_f1']:.3f} | {rm['onset_f1']:.3f} | "
                f"{rm['hits']}/{rm['planned']} | {rm['strays']} | {rm['hand_collisions']} |",
                flush=True,
            )
        if u_f1s:
            print(
                f"\nMean Unseen Zero-Shot ({len(u_f1s)} pieces, {tag}): "
                f"20Hz Frame F1 = {float(np.mean(u_f1s)):.3f}, ±50ms Onset F1 = {float(np.mean(u_of1s)):.3f}"
            )
        if args.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({
                    "checkpoint": ckpt, "embodiment": tag, "obs_version": obs_ver,
                    "mean_unseen_frame_f1": float(np.mean(u_f1s)) if u_f1s else None,
                    "mean_unseen_onset_f1": float(np.mean(u_of1s)) if u_of1s else None,
                    "pieces": eval_rows,
                }, f, indent=2)
            print(f"Saved {args.json_out}")
        return

    if args.fingering_free:
        src = np.load(args.dataset)
        src_ver = str(src["obs_version"]) if "obs_version" in src else "v1"
        if src_ver == "v2":
            if not _v3_cache_is_current(args.v3_dataset, args.dataset):
                build_v3_dataset_from_v2(args.dataset, args.v3_dataset, max_sec=args.v3_max_sec, workers=args.workers)
            args.dataset = args.v3_dataset
        elif src_ver != "v3":
            raise SystemExit(f"--fingering-free needs a v2 (or converted v3) mirror dataset, got obs_version={src_ver}")
        if args.out is None:
            args.out = V3_DEFAULT_CHECKPOINT
        if os.path.abspath(args.out) == os.path.abspath("outputs/flow_mirror_v2.pt"):
            raise SystemExit("Refusing to overwrite the v2 checkpoint with a fingering-free model.")

    data = np.load(args.dataset)
    mode = str(data["mode"]) if "mode" in data else "bimanual"
    sample_hz = float(data["sample_hz"]) if "sample_hz" in data else (40.0 if mode == "mirror" else 20.0)
    if args.out is None:
        if mode == "mirror":
            args.out = "outputs/flow_mirror_transformer.pt"
        else:
            args.out = "outputs/flow_transformer.pt" if args.backend == "torch" else "outputs/flow_generalist.npz"
    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing checkpoint {args.out!r} (pass --out <new path>, or --overwrite)."
        )

    obs = data["obs"].astype(np.float32)
    act = data["action"].astype(np.float32)
    pid = data["piece_id"].astype(np.int32)
    unique_pids = sorted(int(x) for x in np.unique(pid))
    # TEST pieces: excluded from training, validation/checkpoint selection and DAgger; only evaluated.
    held_out_pids = _select_holdout_pids(data, unique_pids, args.holdout)
    # VALIDATION pieces: excluded from training and DAgger; used only for best-checkpoint selection.
    val_pids = _select_val_pids(data, unique_pids, held_out_pids, args.val_holdout, args.val_count, args.val_seed)
    leaky_val = bool(held_out_pids) and set(val_pids) == set(held_out_pids)
    train_pids = [p for p in unique_pids if p not in held_out_pids and p not in val_pids]
    if not train_pids:
        raise SystemExit(
            "No training pieces left after removing test (--holdout) and validation (--val-holdout) pieces."
        )
    unknown = sorted(set(held_out_pids) - set(unique_pids))
    if unknown:
        raise SystemExit(f"--holdout piece ids {unknown} are not in {args.dataset} (ids: {unique_pids}).")
    train_mask = np.isin(pid, train_pids)
    val_mask = np.isin(pid, val_pids) if val_pids else np.zeros(len(pid), dtype=bool)
    _pname = (lambda p: str(data["piece_names"][p])) if "piece_names" in data else (lambda p: str(p))
    print(f"[Split] TEST (zero-shot, never used for training/selection): {[(p, _pname(p)) for p in held_out_pids]}")
    print(
        f"[Split] VAL (checkpoint selection only, {args.val_holdout!r} seed={args.val_seed}): "
        f"{[(p, _pname(p)) for p in val_pids]}"
    )
    print(f"[Split] TRAIN: {len(train_pids)} pieces, {int(train_mask.sum())} frames", flush=True)
    if leaky_val:
        print(
            "WARNING: --val-holdout test selects checkpoints on the zero-shot TEST pieces; "
            "the resulting 'unseen' scores are NOT clean held-out numbers.",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()

    if mode == "mirror":
        if args.backend != "torch":
            raise SystemExit(
                "Z2 mirror-equivariant Flow Transformer requires `--backend torch` (PyTorch). "
                "Use a `bimanual` dataset for `--backend numpy`."
            )
        obs_version = str(data["obs_version"]) if "obs_version" in data else ("v2" if obs.shape[1] == OBS_DIM_MIRROR_V2 else "v1")
        drop_proprio = (not args.keep_proprio) and (obs_version == "v1")
        if drop_proprio and obs.shape[1] >= 162:
            obs = strip_proprio_mirror_obs(obs)
        anc = data["anchor_x"].astype(np.float32)
        sgn = data["mirror_sign"].astype(np.float32)
        stm = data["stream_id"].astype(np.int32)

        obs_tr_c, act_tr_c = build_anchored_chunks(
            obs[train_mask],
            act[train_mask],
            anc[train_mask],
            sgn[train_mask],
            stm[train_mask],
            chunk_size=args.chunk_size,
            stride=args.chunk_stride,
        )
        obs_va_c, act_va_c = (
            build_anchored_chunks(
                obs[val_mask],
                act[val_mask],
                anc[val_mask],
                sgn[val_mask],
                stm[val_mask],
                chunk_size=args.chunk_size,
                stride=args.chunk_stride,
            )
            if np.any(val_mask)
            else (None, None)
        )

        pol = ActionChunkFlowTransformer(
            obs_dim=obs.shape[1],
            act_dim=act.shape[1],
            chunk_size=args.chunk_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            dropout=args.dropout,
            device=args.device,
            seed=42 + args.seed,
        )
        stats = pol.train_cfm(
            obs_tr_c,
            act_tr_c,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            obs_noise_std=args.obs_noise,
            gantry_loss_weight=args.gantry_weight,
            obs_val=obs_va_c,
            act_val=act_va_c,
            streaming=True if args.streaming else None,
            log_every=5,
            seed=42 + args.seed,
        )
        wall = time.perf_counter() - t0
        pol_meta = {
            "mode": "mirror",
            "fingering_free": obs_version == "v3",
            "obs_version": obs_version,
            "sample_hz": sample_hz,
            "drop_proprio": drop_proprio,
            "test_pids": [int(p) for p in held_out_pids],
            "val_pids": [int(p) for p in val_pids],
            "val_protocol": "test-leaky" if leaky_val else f"{args.val_holdout}:seed={args.val_seed}",
            "train_seed": int(args.seed),
            # Dataset-independent record of the zero-shot pieces, checked by --eval-only
            "test_score_paths": [
                str(data["score_paths"][p]) for p in held_out_pids
                if "score_paths" in data and 0 <= p < len(data["score_paths"])
            ],
        }
        pol.save(args.out, meta=pol_meta)

        tr_pred = pol.sample_action(obs_tr_c[:512], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act_tr_c[:512, 0, :]) ** 2))
        va_mse = (
            float(np.mean((pol.sample_action(obs_va_c[:512], num_steps=8, deterministic=True) - act_va_c[:512, 0, :]) ** 2))
            if obs_va_c is not None and len(obs_va_c) > 0
            else 0.0
        )
        print(
            f"[OT-CFM Z2-Mirror Transformer | {pol.device} | {pol.num_parameters/1e6:.2f}M params | "
            f"H={args.chunk_size} @ {sample_hz:.0f}Hz] "
            f"Trained on {len(obs_tr_c)} chunks ({len(train_pids)} songs, val {len(val_pids)}, test {len(held_out_pids)}) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} "
            f"(best_val={stats.get('best_val_loss', 0.0):.4f}) | "
            f"train_mse={tr_mse:.5f} val_mse={va_mse:.5f} -> {args.out}",
            flush=True,
        )

        # Online DAgger rounds on TRAINING pieces only (train_pids excludes val + test pieces);
        # best-val selection inside train_cfm uses the validation pieces, never the test pieces.
        next_stream = int(stm.max()) + 10
        dag_obs_chunks = [obs_tr_c]
        dag_act_chunks = [act_tr_c]
        for rnd in range(1, args.dagger_rounds + 1):
            t_d = time.perf_counter()
            pick_pids = train_pids[: min(args.dagger_pieces, len(train_pids))]
            # Spread picks across Tier 1/2/3 if many pieces exist
            if len(train_pids) > args.dagger_pieces:
                idxs = np.linspace(0, len(train_pids) - 1, args.dagger_pieces, dtype=int)
                pick_pids = [train_pids[i] for i in idxs]
            assert not (set(pick_pids) & (set(held_out_pids) | set(val_pids))), "DAgger must not roll out val/test pieces"
            new_frames = 0
            for dpid in pick_pids:
                ent = _resolve_entry_for_pid(data, dpid)
                if ent is None:
                    continue
                _, dbuf = rollout_mirror_policy_in_mujoco(
                    pol,
                    ent,
                    sample_hz=sample_hz,
                    exec_steps=args.exec_steps,
                    temporal_ensemble=not args.no_ensemble,
                    ensemble_k=args.ensemble_k,
                    collect_dagger=True,
                    dagger_stream_base=next_stream,
                    drop_proprio=drop_proprio,
                    obs_version=obs_version,
                )
                next_stream += 4
                if dbuf is not None:
                    do_c, da_c = build_anchored_chunks(
                        dbuf["obs"],
                        dbuf["action"],
                        dbuf["anchor_x"],
                        dbuf["mirror_sign"],
                        dbuf["stream_id"],
                        chunk_size=args.chunk_size,
                    )
                    dag_obs_chunks.append(do_c)
                    dag_act_chunks.append(da_c)
                    new_frames += len(do_c)
            all_o = np.concatenate(dag_obs_chunks, axis=0)
            all_a = np.concatenate(dag_act_chunks, axis=0)
            d_stats = pol.train_cfm(
                all_o,
                all_a,
                epochs=args.dagger_epochs,
                batch_size=args.batch_size,
                lr=args.lr * 0.4,
                obs_noise_std=args.obs_noise * 0.5,
                gantry_loss_weight=args.gantry_weight,
                obs_val=obs_va_c,
                act_val=act_va_c,
                resume=True,
                streaming=True if args.streaming else None,
                log_every=5,
                seed=42 + rnd + 1000 * args.seed,
            )
            pol.save(args.out, meta=pol_meta)
            print(
                f"[DAgger Round {rnd}/{args.dagger_rounds}] +{new_frames} corrective chunks "
                f"(total={len(all_o)}) | loss={d_stats['final_loss']:.4f} "
                f"best_val={d_stats.get('best_val_loss', 0.0):.4f} ({time.perf_counter() - t_d:.1f}s)",
                flush=True,
            )

        # Evaluate closed-loop MuJoCo performance on In-Dist + ALL Held-Out Unseen pieces
        print("\n=== Zero-Shot Closed-Loop MuJoCo Evaluation (No Teacher FSM at Test Time) ===")
        print("| Split | Piece | 20Hz F1 | ±50ms Onset F1 | Hits/Planned | Strays |")
        print("| --- | --- | ---: | ---: | ---: | ---: |")
        for in_pid in train_pids[:2]:
            ent = _resolve_entry_for_pid(data, in_pid)
            if ent is None:
                continue
            r_in, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=sample_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_proprio,
                obs_version=obs_version,
            )
            print(
                f"| In-Dist | {r_in['title']} | {r_in['frame_f1']:.3f} | {r_in['onset_f1']:.3f} | "
                f"{r_in['hits']}/{r_in['planned']} | {r_in['strays']} |",
                flush=True,
            )
        unseen_f1s, unseen_of1s = [], []
        for u_pid in held_out_pids:
            ent = _resolve_entry_for_pid(data, u_pid)
            if ent is None:
                continue
            r_un, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=sample_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_proprio,
                obs_version=obs_version,
            )
            unseen_f1s.append(r_un["frame_f1"])
            unseen_of1s.append(r_un["onset_f1"])
            print(
                f"| **Unseen Zero-Shot** | {r_un['title']} | **{r_un['frame_f1']:.3f}** | "
                f"**{r_un['onset_f1']:.3f}** | {r_un['hits']}/{r_un['planned']} | {r_un['strays']} |",
                flush=True,
            )
        if unseen_f1s:
            print(
                f"\nMean Unseen Zero-Shot ({len(unseen_f1s)} pieces): "
                f"20Hz Frame F1 = {float(np.mean(unseen_f1s)):.3f}, "
                f"±50ms Onset F1 = {float(np.mean(unseen_of1s)):.3f}"
            )
        return

    # Legacy bimanual 202-D -> 50-D pipeline
    if args.backend == "torch":
        pol = ActionChunkFlowTransformer(
            obs_dim=obs.shape[1],
            act_dim=act.shape[1],
            chunk_size=args.chunk_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            dropout=args.dropout,
            device=args.device,
        )
        stats = pol.train_cfm(
            obs[train_mask],
            act[train_mask],
            piece_id=pid[train_mask],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            streaming=True if args.streaming else None,
        )
        wall = time.perf_counter() - t0
        pol_meta = {
            "mode": "bimanual",
            "sample_hz": sample_hz,
        }
        pol.save(args.out, meta=pol_meta)

        tr_pred = pol.sample_action(obs[train_mask][:256], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act[train_mask][:256]) ** 2))
        va_mse = (
            float(np.mean((pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True) - act[val_mask][:256]) ** 2))
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM Transformer | {pol.device} | {pol.num_parameters/1e6:.2f}M params | H={args.chunk_size}] "
            f"Trained on {int(train_mask.sum())} transitions ({len(train_pids)} songs) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
            f"train_act_mse={tr_mse:.4f} val_act_mse={va_mse:.4f} -> {args.out}"
        )
    else:
        pol = ConditionalFlowMatchingPolicy(
            obs_dim=obs.shape[1], act_dim=act.shape[1], hidden_dim=args.hidden
        )
        stats = pol.train_cfm(obs[train_mask], act[train_mask], epochs=args.epochs)
        wall = time.perf_counter() - t0
        pol.save(args.out)

        tr_pred = pol.sample_action(obs[train_mask][:256], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act[train_mask][:256]) ** 2))
        va_mse = (
            float(np.mean((pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True) - act[val_mask][:256]) ** 2))
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM NumPy] Trained on {int(train_mask.sum())} transitions ({len(train_pids)} songs) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
            f"train_act_mse={tr_mse:.4f} val_act_mse={va_mse:.4f} -> {args.out}"
        )

    in_entry = _resolve_entry_for_pid(data, train_pids[0] if train_pids else unique_pids[0])
    if in_entry is not None:
        r_in = rollout_flow_policy_in_mujoco(
            pol, in_entry, exec_steps=args.exec_steps, temporal_ensemble=not args.no_ensemble
        )
        print(
            f"[OT-CFM Closed-Loop In-Dist] {r_in['title']}: "
            f"20Hz F1={r_in['frame_f1']:.3f}, ±50ms Onset F1={r_in['onset_f1']:.3f} "
            f"(strikes={r_in['strikes']}/{r_in['planned']})"
        )
    for u_pid in held_out_pids[:1]:
        un_entry = _resolve_entry_for_pid(data, u_pid)
        if un_entry is not None:
            r_un = rollout_flow_policy_in_mujoco(
                pol, un_entry, exec_steps=args.exec_steps, temporal_ensemble=not args.no_ensemble
            )
            print(
                f"[OT-CFM Closed-Loop Unseen ] {r_un['title']}: "
                f"20Hz F1={r_un['frame_f1']:.3f}, ±50ms Onset F1={r_un['onset_f1']:.3f} "
                f"(strikes={r_un['strikes']}/{r_un['planned']})"
            )


if __name__ == "__main__":
    main()
