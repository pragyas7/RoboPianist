"""Note scheduling, sustain-pedal estimation, and lookahead gantry trajectory planning.

Extracted from `src/control/player.py` so score-to-cluster scheduling,
Gauss-Seidel lookahead smoothing, polyphonic held-voice frame-locking, and
physics-aware release capping are cleanly modularized.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.control.ik import ClusterPose

MIN_HOLD = 0.16
CHORD_WINDOW = 0.03



# Max lateral offset (m) of the hand from a single white-key note's ideal pose that motion
# smoothing may use in fast passages (finger abduction must cover it without nearing the key edge)
SINGLE_FINGER_TX_SLACK_FAST = 0.008

@dataclass
class ScheduledNote:
    pitch: int
    finger: int
    onset: float
    release: float
    staff: int = 1
    velocity: int = 80


def load_events(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        events = payload.get("events", [])
    else:
        events = payload
    if not events:
        raise RuntimeError(f"No events in {path}")
    return events


def group_clusters(notes: Sequence[ScheduledNote]) -> List[List[ScheduledNote]]:
    clusters: List[List[ScheduledNote]] = []
    for note in notes:
        if clusters and abs(note.onset - clusters[-1][0].onset) <= CHORD_WINDOW:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    return clusters


PIANO_MIDI_MIN = 21
PIANO_MIDI_MAX = 108


def schedule_notes(events: Sequence[dict], staff: int = 1) -> List[ScheduledNote]:
    """Schedule notes for one hand (`staff=1` right, `staff=2` left).

    Preserves musical durations so independent fingers can sustain polyphonic
    notes, capping release early only when the same finger/pitch is reused or
    the hand must depart to a distant pitch (>12 semitones).
    """
    valid_fingers = {1, 2, 3, 4, 5}
    raw: List[ScheduledNote] = []
    for event in events:
        if int(event.get("staff", 1)) != staff:
            continue

        durations: Dict[int, float] = {}
        velocities: Dict[int, int] = {}
        for note in event.get("notes") or []:
            if "pitch_midi" in note:
                pm = int(note["pitch_midi"])
                durations[pm] = float(note.get("duration_sec", note.get("duration", 0.25)))
                if "velocity" in note and note["velocity"] is not None:
                    velocities[pm] = int(note["velocity"])

        contacts = event.get("contacts") or []
        event_onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        if contacts:
            for contact in contacts:
                if int(contact.get("staff", staff)) != staff:
                    continue
                finger = contact.get("finger")
                if finger is None:
                    continue
                finger = int(finger)
                pitch = int(contact["pitch"])
                if finger not in valid_fingers:
                    continue
                onset = float(contact.get("strike_time_sec", contact.get("onset_sec", event_onset)))
                if pitch in durations:
                    release = onset + max(0.04, durations[pitch])
                else:
                    release = float(contact.get("hold_end_sec", onset + MIN_HOLD))
                vel = int(contact.get("velocity", velocities.get(pitch, 80)))
                raw.append(
                    ScheduledNote(pitch, finger, onset, max(release, onset + 0.04), staff=staff, velocity=vel)
                )
            continue

        pitches = [int(p) for p in event.get("pitches") or []]
        fingers = list(event.get("fingering") or [])
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        for pitch, finger in zip(pitches, fingers):
            if finger is None:
                continue
            finger = int(finger)
            if finger not in valid_fingers:
                continue
            dur = max(0.04, durations.get(pitch, 0.20))
            vel = velocities.get(pitch, 80)
            raw.append(ScheduledNote(pitch, finger, onset, onset + dur, staff=staff, velocity=vel))

    # Notes outside the 88-key range (A0..C8) have no key to strike; drop them rather than
    # failing later on a key-geometry lookup.
    raw = [n for n in raw if PIANO_MIDI_MIN <= n.pitch <= PIANO_MIDI_MAX]
    raw.sort(key=lambda n: (n.onset, n.pitch))

    for i, note in enumerate(raw):
        cap = note.release
        for other in raw[i + 1 :]:
            if abs(other.onset - note.onset) <= CHORD_WINDOW:
                continue
            gap = other.onset - note.onset
            if other.onset > cap + 0.08:
                break
            same_fp = other.finger == note.finger or other.pitch == note.pitch
            far_pitch = abs(other.pitch - note.pitch) > 12
            if same_fp or far_pitch:
                margin = min(0.045, max(0.022, gap * 0.25))
                cap = min(cap, other.onset - margin)
                break
        if i == len(raw) - 1:
            cap = max(cap, note.onset + MIN_HOLD)
        note.release = max(note.onset + 0.025, cap)
    return raw


def estimate_sustain_pedal(events: Sequence[dict]) -> List[Tuple[float, float]]:
    """Estimate musical damper-pedal intervals `(down_sec, up_sec)` from harmony/bass changes."""
    timed: List[Tuple[float, int, float]] = []
    for e in events:
        pitches = [int(p) for p in (e.get("pitches") or [])]
        if not pitches:
            continue
        onset = float(e.get("onset_sec", e.get("onset", 0.0)))
        dur = max(
            (float(n.get("duration_sec", n.get("duration", 0.25))) for n in (e.get("notes") or [])),
            default=0.25,
        )
        timed.append((onset, min(pitches), onset + dur))
    if len(timed) < 2:
        return []
    timed.sort(key=lambda x: x[0])

    intervals: List[Tuple[float, float]] = []
    ped_start = timed[0][0]
    bass_ref = timed[0][1]
    last_end = timed[0][2]

    for onset, low_p, end_t in timed[1:]:
        span = onset - ped_start
        bass_change = low_p < 60 and abs(low_p - bass_ref) >= 1 and span >= 0.35
        long_span = span >= 1.6
        if bass_change or long_span:
            if onset - ped_start >= 0.15:
                intervals.append((round(ped_start, 4), round(max(ped_start + 0.1, onset - 0.025), 4)))
            ped_start = onset
            bass_ref = low_p
        else:
            bass_ref = min(bass_ref, low_p)
        last_end = max(last_end, end_t)

    if last_end - ped_start >= 0.15:
        intervals.append((round(ped_start, 4), round(last_end + 0.25, 4)))
    return intervals


def plan_sustain_pedal_schedule(
    events: Sequence[dict],
    planned_notes: Sequence[ScheduledNote],
    duration: float,
    fps: float = 20.0,
    explicit_pedal: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Plan physically authentic CC64 damper-lift intervals `(down_sec, up_sec)` for a 1-DOF pedal.

    1. Honors explicit MusicXML `<pedal type='start|stop|change'/>` annotations (via `explicit_pedal`
       or per-event `e['pedal']`) when present.
    2. Otherwise compares each note's written score duration against its physically planned finger
       hold duration (`planned_notes`): depresses the single global sustain pedal only during
       frames where sustaining uncut written harmonies yields net positive acoustic fidelity
       (`sustained_notes_needed > would_blur_released_notes`), lifting cleanly at harmony/bass
       changes (`40ms` damper clear) so dry Baroque/Classical passages remain unblurred.
    """
    if explicit_pedal:
        raw_p = sorted(
            (max(0.0, float(a)), min(float(duration), float(b)))
            for a, b in explicit_pedal
            if min(float(duration), float(b)) - max(0.0, float(a)) >= 0.04
        )
        cleaned: List[Tuple[float, float]] = []
        for idx, (a, b) in enumerate(raw_p):
            # Insert a brief 45ms damper-clear lift before an immediately adjacent pedal change
            if idx + 1 < len(raw_p) and (raw_p[idx + 1][0] - b) < 0.045:
                b = max(a + 0.04, raw_p[idx + 1][0] - 0.045)
            if b - a >= 0.04:
                cleaned.append((round(a, 4), round(b, 4)))
        if cleaned:
            return cleaned

    # 1) Check for explicit MusicXML pedal markings embedded on events
    explicit: List[Tuple[float, float]] = []
    ped_open: Optional[float] = None
    for e in sorted(events, key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0)))):
        p_ev = e.get("pedal")
        if not p_ev:
            continue
        t_ev = float(e.get("onset_sec", e.get("onset", 0.0)))
        if p_ev in ("start", "down"):
            if ped_open is None:
                ped_open = t_ev
        elif p_ev == "change":
            if ped_open is not None and t_ev - ped_open >= 0.08:
                explicit.append((round(ped_open, 4), round(max(ped_open + 0.05, t_ev - 0.035), 4)))
            ped_open = t_ev
        elif p_ev in ("stop", "up"):
            if ped_open is not None and t_ev - ped_open >= 0.08:
                explicit.append((round(ped_open, 4), round(t_ev, 4)))
            ped_open = None
    if ped_open is not None and duration - ped_open >= 0.08:
        explicit.append((round(ped_open, 4), round(duration, 4)))
    if explicit:
        return explicit

    # 2) Build map of raw written (onset, written_release, pitch) vs physically finger-held release
    raw_notes: List[Tuple[int, float, float]] = []
    for e in events:
        onset = float(e.get("onset_sec", e.get("onset", 0.0)))
        notes_list = e.get("notes") or []
        if notes_list:
            for nt in notes_list:
                if "pitch_midi" not in nt:
                    continue
                p = int(nt["pitch_midi"])
                dur = max(0.04, float(nt.get("duration_sec", nt.get("duration", 0.25))))
                raw_notes.append((p, onset, onset + dur))
        else:
            for p in e.get("pitches") or []:
                raw_notes.append((int(p), onset, onset + 0.25))
    if not raw_notes or duration <= 0.0:
        return []

    # Map (pitch, rounded_onset) -> physical finger release from planned_notes
    phys_rel: Dict[Tuple[int, int], float] = {}
    for pn in planned_notes:
        key = (int(pn.pitch), int(round(pn.onset * 50.0)))
        phys_rel[key] = max(phys_rel.get(key, pn.onset), float(pn.release))

    # Identify harmony/bass change boundaries where a pianist refreshes the damper pedal
    bass_events = sorted((o, p) for p, o, _ in raw_notes if p < 60)
    change_times: List[float] = []
    if bass_events:
        last_t, last_b = bass_events[0]
        for o, p in bass_events[1:]:
            if abs(p - last_b) >= 1 and (o - last_t) >= 0.45:
                change_times.append(o)
                last_t, last_b = o, p

    # Vectorized O(N_notes + N_frames) 20 Hz grid construction (instant even on 5,000-note marathons)
    n_frames = max(1, int(np.ceil(duration * fps)))
    raw_ref = np.zeros((n_frames, 88), dtype=bool)
    finger_sim = np.zeros((n_frames, 88), dtype=bool)
    need_mask = np.zeros((n_frames, 88), dtype=bool)
    strong_need_mask = np.zeros((n_frames, 88), dtype=bool)
    earliest_need_fi = np.full(n_frames, n_frames, dtype=np.int32)

    for p, o, w_rel in raw_notes:
        if not (21 <= p <= 108):
            continue
        col = p - 21
        i0 = max(0, int(round(o * fps)))
        i1 = min(n_frames, max(i0 + 1, int(round(w_rel * fps))))
        raw_ref[i0:i1, col] = True
        f_rel = phys_rel.get((p, int(round(o * 50.0))), o + 0.10)
        fi1 = min(n_frames, max(i0 + 1, int(round(f_rel * fps))))
        finger_sim[i0:fi1, col] = True
        uncut = w_rel - f_rel
        if uncut >= 0.12 and fi1 < i1:
            n_start = max(i0, fi1 - 1)
            need_mask[n_start:i1, col] = True
            if uncut >= 0.35:
                strong_need_mask[n_start:i1, col] = True
                earliest_need_fi[n_start:i1] = np.minimum(earliest_need_fi[n_start:i1], i0)

    change_mask = np.zeros(n_frames, dtype=bool)
    for ct in change_times:
        ci = int(round(ct * fps))
        if 0 <= ci < n_frames:
            change_mask[ci] = True

    want_pedal = np.zeros(n_frames, dtype=bool)
    latched = np.zeros(88, dtype=bool)
    pedal_active = False

    for fi in range(n_frames):
        if change_mask[fi]:
            pedal_active = False
            latched[:] = False
            continue
        need_count = int(need_mask[fi].sum())
        blur_count = int((latched & (~raw_ref[fi])).sum()) if pedal_active else 0

        if pedal_active:
            if need_count >= 1 and need_count > blur_count:
                want_pedal[fi] = True
                latched |= raw_ref[fi]
            else:
                pedal_active = False
                latched[:] = False
        else:
            s_need = int(strong_need_mask[fi].sum())
            if s_need >= 1:
                pedal_active = True
                want_pedal[fi] = True
                eo_fi = int(earliest_need_fi[fi])
                back_fi = max(0, max(eo_fi, fi - int(round(0.35 * fps))))
                # Do not back-fill across a bass change
                if back_fi < fi:
                    ch_idxs = np.where(change_mask[back_fi : fi + 1])[0]
                    if len(ch_idxs) > 0:
                        back_fi = back_fi + int(ch_idxs[-1]) + 1
                want_pedal[back_fi : fi + 1] = True
                latched = raw_ref[back_fi : fi + 1].any(axis=0)

    # Filter each candidate pedal interval by exact simulated global-damper acoustic net gain
    cands: List[Tuple[int, int]] = []
    in_seg = False
    seg_start_i = 0
    for fi in range(n_frames):
        if want_pedal[fi] and not in_seg:
            in_seg = True
            seg_start_i = fi
        elif not want_pedal[fi] and in_seg:
            in_seg = False
            if (fi - seg_start_i) >= 2:
                cands.append((seg_start_i, fi))
    if in_seg and (n_frames - seg_start_i) >= 2:
        cands.append((seg_start_i, n_frames))

    intervals: List[Tuple[float, float]] = []
    for i_start, i_end in cands:
        lat = np.zeros(88, dtype=bool)
        tp_gain = 0
        fp_blur = 0
        best_score = 0.0
        best_end = i_start
        for fi in range(i_start, i_end):
            lat |= finger_sim[fi]
            added = lat & (~finger_sim[fi])
            tp_gain += int(np.sum(added & raw_ref[fi]))
            fp_blur += int(np.sum(added & (~raw_ref[fi])))
            score = float(tp_gain) - 1.15 * float(fp_blur)
            if score > best_score:
                best_score = score
                best_end = fi + 1
        if best_score >= 2.0 and (best_end - i_start) >= 2:
            intervals.append((round(i_start / fps, 4), round(best_end / fps, 4)))
    return intervals


def fit_cluster(
    arm, cluster: Sequence[ScheduledNote]
) -> Tuple[List[ScheduledNote], List[ScheduledNote]]:
    """Keep every note the articulated Shadow Hand can hold simultaneously."""
    kept: List[ScheduledNote] = []
    dropped: List[ScheduledNote] = []
    ordered = sorted(
        cluster,
        key=lambda n: (-n.pitch if arm.hand == "right" else n.pitch),
    )
    for note in ordered:
        if any(k.finger == note.finger or k.pitch == note.pitch for k in kept):
            dropped.append(note)
            continue
        trial = kept + [note]
        if len(trial) == 1 or arm._compute_cluster_pose(trial).ok:
            kept.append(note)
        else:
            dropped.append(note)
    return kept, dropped


def plan_clusters(
    arm, notes: Sequence[ScheduledNote]
) -> List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]]:
    """Fit clusters, smooth lookahead gantry `(tx, ty)`, frame-lock polyphony, and refine holds."""
    raw_clusters = group_clusters(notes)
    fitted: List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]] = []
    for r_idx, raw_cl in enumerate(raw_clusters):
        kept, dropped = fit_cluster(arm, raw_cl)
        base_pose = arm._compute_cluster_pose(kept)
        # Auto-roll IK-overflow chord notes into a follow-up sub-cluster instead of dropping them
        # when there is enough time before the next cluster (e.g. wide chords in Pas de Deux).
        next_t = (
            raw_clusters[r_idx + 1][0].onset
            if r_idx + 1 < len(raw_clusters)
            else raw_cl[0].release + 0.25
        )
        roll_dt = 0.045
        if dropped and (next_t - raw_cl[0].onset) >= 0.095:
            rolled_notes: List[ScheduledNote] = []
            still_dropped: List[ScheduledNote] = []
            for dn in dropped:
                rn = ScheduledNote(
                    pitch=dn.pitch,
                    finger=dn.finger,
                    onset=dn.onset + roll_dt,
                    release=max(dn.onset + roll_dt + 0.04, dn.release),
                    staff=dn.staff,
                    velocity=dn.velocity,
                )
                rolled_notes.append(rn)
            r_kept, r_drop = fit_cluster(arm, rolled_notes)
            r_pose = arm._compute_cluster_pose(r_kept) if r_kept else None
            if r_kept and r_pose is not None and r_pose.ok:
                fitted.append((kept, r_drop + still_dropped, base_pose))
                fitted.append((r_kept, [], r_pose))
                continue
        fitted.append((kept, dropped, base_pose))

    n = len(fitted)
    if n == 0:
        return fitted

    # 1) Lookahead gantry smoothing via projected Gauss-Seidel over feasible [tx_lo, tx_hi]
    txs = np.array([p.tx for _, _, p in fitted], dtype=float)
    tx_ideals = txs.copy()
    tx_los = np.array([p.tx_lo for _, _, p in fitted], dtype=float)
    tx_his = np.array([p.tx_hi for _, _, p in fitted], dtype=float)
    onsets = np.array([cl[0].onset for cl, _, _ in fitted], dtype=float)

    for i, (kept, _, _) in enumerate(fitted):
        local_dt = min(
            (float(onsets[i] - onsets[i - 1]) if i > 0 else 1.0),
            (float(onsets[i + 1] - onsets[i]) if i + 1 < n else 1.0),
        )
        if len(kept) == 1 and not arm._key_black[kept[0].pitch]:
            if kept[0].finger == 5:
                half_w = 0.009 if local_dt < 0.12 else (0.0055 if local_dt < 0.18 else 0.0035)
                tx_los[i] = max(tx_los[i], tx_ideals[i] - half_w)
                tx_his[i] = min(tx_his[i], tx_ideals[i] + half_w)
            elif kept[0].finger != 1:
                half_w = SINGLE_FINGER_TX_SLACK_FAST if local_dt < 0.18 else 0.007
                tx_los[i] = max(tx_los[i], tx_ideals[i] - half_w)
                tx_his[i] = min(tx_his[i], tx_ideals[i] + half_w)
            else:
                kx = arm._key_box[kept[0].pitch][0]
                if arm.hand == "right":
                    tx_los[i] = max(tx_los[i], kx + 0.096)
                else:
                    tx_his[i] = min(tx_his[i], kx - 0.096)
            if tx_los[i] <= tx_his[i]:
                txs[i] = float(np.clip(txs[i], tx_los[i], tx_his[i]))
        else:
            width = tx_his[i] - tx_los[i]
            if width > 0.010:
                margin = min(0.003, 0.15 * width)
                tx_los[i] += margin
                tx_his[i] -= margin
                txs[i] = float(np.clip(txs[i], tx_los[i], tx_his[i]))

    w_links = np.zeros(max(0, n - 1), dtype=float)
    for i in range(n - 1):
        dt_gap = max(0.05, float(onsets[i + 1] - onsets[i]))
        jump = abs(float(tx_ideals[i + 1] - tx_ideals[i]))
        if jump > 0.08:
            w_links[i] = 0.0
        elif dt_gap < 0.18:
            w_links[i] = 0.50 / (dt_gap * dt_gap)
        else:
            w_links[i] = 0.08 / (dt_gap * dt_gap)

    w_rest = 1.5
    for _ in range(35):
        for i in range(n):
            num = w_rest * tx_ideals[i]
            den = w_rest
            if i > 0:
                w = w_links[i - 1]
                num += w * txs[i - 1]
                den += w
            if i + 1 < n:
                w = w_links[i]
                num += w * txs[i + 1]
                den += w
            txs[i] = float(np.clip(num / den, tx_los[i], tx_his[i]))

    smoothed: List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]] = []
    for i, (kept, dropped, base_pose) in enumerate(fitted):
        if abs(txs[i] - base_pose.tx) > 1e-4:
            trial_pose = arm._compute_cluster_pose(kept, tx_override=float(txs[i]))
            if trial_pose.ok:
                smoothed.append((kept, dropped, trial_pose))
            else:
                smoothed.append((kept, dropped, base_pose))
        else:
            smoothed.append((kept, dropped, base_pose))

    # 1b) Polyphonic held-voice frame-locking
    p_pref = arm.prefix
    for j in range(1, n):
        cl_j, drop_j, pose_j = smoothed[j]
        onset_j = cl_j[0].onset
        anchor_idx: Optional[int] = None
        anchor_tx: Optional[float] = None
        anchor_ty: float = pose_j.ty
        held_notes: List[ScheduledNote] = []
        for i in range(j - 1, max(-1, j - 24), -1):
            cl_i, _, pose_i = smoothed[i]
            ov = [
                nt
                for nt in cl_i
                if nt.release > onset_j + 0.04
                and all(o.finger != nt.finger and o.pitch != nt.pitch for o in cl_j)
            ]
            if not ov:
                continue
            if anchor_tx is None:
                anchor_idx = i
                anchor_tx = pose_i.tx
                anchor_ty = pose_i.ty
                held_notes.extend(ov)
            elif abs(pose_i.tx - anchor_tx) <= 0.002 and abs(pose_i.ty - anchor_ty) <= 0.002:
                for nt in ov:
                    if all(h.finger != nt.finger and h.pitch != nt.pitch for h in held_notes):
                        held_notes.append(nt)
            else:
                break
        if anchor_tx is None or anchor_idx is None:
            continue
        if abs(pose_j.tx - anchor_tx) <= 0.0015 and abs(pose_j.ty - anchor_ty) <= 0.0015:
            continue
        if abs(pose_j.tx - anchor_tx) > 0.045:
            continue

        def _j4_safe(cl_check: Sequence[ScheduledNote], pose_check: ClusterPose) -> bool:
            for o in cl_check:
                if o.finger != 1 and not arm._key_black[o.pitch]:
                    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[o.finger]
                    lim = 0.17 if o.finger == 5 else 0.28
                    if abs(pose_check.press_joints.get(f"{p_pref}_{fp}J4", 0.0)) > lim:
                        return False
            return True

        locked = False
        tucked = any(
            o.finger == 1 and abs(arm._key_box[o.pitch][0] - anchor_tx) < 0.092
            for o in cl_j
        )
        if not tucked and abs(pose_j.tx - anchor_tx) <= 0.042:
            trial_joint = arm._compute_cluster_pose(held_notes + cl_j, tx_override=anchor_tx)
            if trial_joint.ok and abs(trial_joint.ty - anchor_ty) <= 0.002 and _j4_safe(cl_j, trial_joint):
                # Extract cl_j's exact press joints from the joint multi-voice pose so mixed
                # black/white polyphonic arpeggios stay locked at (anchor_tx, anchor_ty)!
                cl_j_joints = {}
                for n_j in cl_j:
                    for jn in arm._finger_joint_names[n_j.finger]:
                        if jn in trial_joint.press_joints:
                            cl_j_joints[jn] = trial_joint.press_joints[jn]
                locked_pose = replace(
                    trial_joint,
                    press_joints=cl_j_joints,
                    has_black=any(arm._key_black[o.pitch] for o in cl_j),
                    has_black_thumb=any(o.finger == 1 and arm._key_black[o.pitch] for o in cl_j),
                    tx_lo=pose_j.tx_lo,
                    tx_hi=pose_j.tx_hi,
                    ok=True,
                )
                smoothed[j] = (cl_j, drop_j, locked_pose)
                locked = True

        if not locked and anchor_idx == j - 1:
            cl_a, drop_a, pose_a = smoothed[anchor_idx]
            if len(cl_a) == 1 and cl_a[0].finger != 1 and all(o.finger != 1 for o in cl_j):
                sh_lo = max(pose_a.tx_lo, pose_j.tx_lo)
                sh_hi = min(pose_a.tx_hi, pose_j.tx_hi)
                if sh_lo <= sh_hi:
                    tx_sh = float(np.clip(0.5 * (pose_a.tx + pose_j.tx), sh_lo, sh_hi))
                    if abs(tx_sh - pose_a.tx) <= 0.014 and abs(tx_sh - pose_j.tx) <= 0.020:
                        tj = arm._compute_cluster_pose(held_notes + cl_j, tx_override=tx_sh)
                        if tj.ok:
                            pa_sh = arm._compute_cluster_pose(cl_a, tx_override=tx_sh)
                            pj_sh = arm._compute_cluster_pose(cl_j, tx_override=tx_sh)
                            if (
                                pa_sh.ok
                                and pj_sh.ok
                                and abs(pa_sh.ty - pj_sh.ty) <= 0.002
                                and _j4_safe(cl_a, pa_sh)
                                and _j4_safe(cl_j, pj_sh)
                            ):
                                smoothed[anchor_idx] = (cl_a, drop_a, pa_sh)
                                smoothed[j] = (cl_j, drop_j, pj_sh)

    # 2) Precompute thumb-hover requirement
    cluster_needs_hover: List[bool] = []
    for cl, _, pose_c in smoothed:
        needs_h = pose_c.has_black_thumb or any(
            o.finger == 1 and abs(arm._key_box[o.pitch][0] - pose_c.tx) < 0.088
            for o in cl
        )
        cluster_needs_hover.append(needs_h)

    # 3) Refine per-note release times using actual smoothed gantry motion
    for i, (cl, _, pose_i) in enumerate(smoothed):
        onset_i = cl[0].onset
        for note in cl:
            cap = note.release
            for j in range(i + 1, n):
                cl_j, _, pose_j = smoothed[j]
                onset_j = cl_j[0].onset
                if onset_j > cap + 0.11:
                    break
                gap = onset_j - onset_i
                same_fp = any(o.finger == note.finger or o.pitch == note.pitch for o in cl_j)
                same_finger_flip = any(
                    o.finger == note.finger
                    and arm._key_black[o.pitch] != arm._key_black[note.pitch]
                    for o in cl_j
                )
                arm_moves = (
                    abs(pose_j.tx - pose_i.tx) > 0.002
                    or abs(pose_j.ty - pose_i.ty) > 0.002
                )
                need_hover = cluster_needs_hover[j]
                if same_fp or arm_moves or need_hover:
                    jump_x = abs(pose_j.tx - pose_i.tx)
                    if jump_x > 0.025:
                        travel_need = jump_x / 6.5 + 0.032
                    elif jump_x > 0.002:
                        travel_need = jump_x / 4.5 + 0.024
                    else:
                        travel_need = 0.0
                    if need_hover:
                        margin = min(0.088, max(0.068, travel_need))
                    elif same_finger_flip:
                        margin = min(0.068, max(0.048, travel_need))
                    elif same_fp:
                        margin = min(gap * 0.50, max(0.036, travel_need + 0.008))
                    else:
                        black_extra = 0.012 if pose_j.has_black else 0.007
                        margin = min(gap * 0.50, max(0.028, travel_need + black_extra))
                    cap = min(cap, onset_j - margin)
                    break
            if i == n - 1:
                cap = max(cap, onset_i + MIN_HOLD)
            note.release = max(onset_i + 0.010, cap)

    return smoothed
