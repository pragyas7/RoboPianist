"""Per-finger strike/hold/release finite-state machine & online Layer B timing adaptation.

Extracted from `src/control/player.py` so real-time 1 kHz finger control,
in-place curled-knuckle white<->black regime transitions, active-strike/firm-hold
flexion impedance, and online strike-lead adaptation live in a dedicated module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.control.gantry_planner import ScheduledNote
from src.control.ik import (
    KEY_DOWN,
    TZ_HOVER,
    TZ_PRESS,
    WHITE_RETRACT_J3,
)

APPROACH = 0.35
STRIKE_LEAD = 0.024
MIN_STRIKE_LEAD = 0.014
MAX_STRIKE_LEAD = 0.052
MAX_GANTRY_SPEED = 14.0
MAX_JOINT_SPEED = 148.0
ALIGN_TOL = 0.0065
SPEED_GATE = 0.45
# Release slew (x MAX_JOINT_SPEED; gentler outside fast passages to soften fingertip sweeps into
# neighbouring keys) and retract flexion-stiffness multiplier for releasing fingers
RELEASE_SPEED_SCALE = 1.10
RELEASE_SPEED_SCALE_FAST = 1.65
RETRACT_KP_MULT = 2.10
# Online per-finger strike-velocity calibration from physical key-velocity feedback
ADAPTIVE_VELOCITY = True
# Predictive strike trigger in fast passages: commit while the gantry is still converging when its
# estimated time-to-alignment fits within the slowest finger's time-to-key-contact, and delay each
# finger by (time-to-alignment - its own time-to-contact). The safety factor is the measured p95
# ratio of actual to constant-velocity arrival time for the decelerating gantry (median 1.35).
PREDICTIVE_TRIGGER = True
PREDICT_ETA_SAFETY = 1.65
FINGER_CONTACT_S = {1: 0.030, 2: 0.010, 3: 0.010, 4: 0.012, 5: 0.010}
PREDICT_TRIGGER_X_CAP_M = 0.015
PREDICT_TRIGGER_Y_CAP_M = 0.020
PREDICT_TRIGGER_SPEED_MULT = 2.5
PREDICT_CONTACT_TOL_M = 0.0025
PREDICT_MAX_DEFER_S = 0.080
# White<->black regime flip: joint slew (x MAX_JOINT_SPEED) and the J1+J2 curl reached before lifting
FLIP_SPEED_SCALE = 1.90
FLIP_CURL_J0 = 2.05
# Thumb strike-stiffness multiplier in fast passages (other fingers use 2.10)
THUMB_FAST_STRIKE_KP_MULT = 3.5


@dataclass
class ActiveFingerNote:
    cluster_idx: int
    note: ScheduledNote
    is_black: bool
    press_joints: Dict[str, float]
    pose_tx: float
    pose_ty: float
    deadline: float
    min_dwell: float
    down_at: Optional[float] = None
    press_at: float = 0.0
    is_fast: bool = False
    # Predictive trigger: descent is held until the gantry's live time-to-alignment fits the
    # finger's time-to-contact (re-checked every tick, then committed)
    predictive: bool = False
    align_tol: float = ALIGN_TOL
    predict_until: float = 0.0


class AdaptiveLeadController:
    """Layer B online timing adaptation tracking key-down residuals `r = t_key_down - onset`."""

    def __init__(self, base_lead: float = STRIKE_LEAD, window: int = 10):
        self.lead = float(base_lead)
        self.base_lead = float(base_lead)
        self.window = int(window)
        self.residuals: List[float] = []

    def record(self, onset: float, key_down_time: float) -> None:
        r = float(key_down_time - onset)
        if abs(r) > 0.055:
            return
        self.residuals.append(r)
        recent = self.residuals[-self.window :]
        r_bar = float(np.mean(recent))
        err = r_bar - (-0.004)
        if err > 0.004:
            self.lead = float(np.clip(self.lead + 0.16 * err, MIN_STRIKE_LEAD, MAX_STRIKE_LEAD))
        elif err < -0.004:
            self.lead = float(np.clip(self.lead + 0.25 * err, MIN_STRIKE_LEAD, MAX_STRIKE_LEAD))
        else:
            self.lead = float(self.lead + 0.05 * (self.base_lead - self.lead))

    def effective_lead(self, gap: float, extra: float = 0.0) -> float:
        cap = max(MIN_STRIKE_LEAD, gap * 0.65) if gap < 0.14 else max(MIN_STRIKE_LEAD + extra, gap * 0.58)
        return float(min(self.lead + extra, cap))


class AdaptiveVelocityController:
    """Layer B online strike-velocity calibration from pure-physical key-velocity feedback.

    Keeps one multiplicative strike-stiffness correction per `(finger, is_black)` and nudges it
    after every strike by the score-vs-physical MIDI velocity error, so systematic per-finger
    biases (e.g. weak 5th-finger or over-driven thumb strikes) are removed during play.
    Saturated readings (physical 127 / 20 at the matching extreme) carry no error direction and
    are skipped.
    """

    def __init__(self, rate: float = 0.30, lo: float = 0.90, hi: float = 1.45):
        self.rate = float(rate)
        self.lo = float(lo)
        self.hi = float(hi)
        self.gain: Dict[Tuple[int, bool], float] = {}

    def multiplier(self, finger: int, is_black: bool) -> float:
        return self.gain.get((int(finger), bool(is_black)), 1.0)

    def record(self, finger: int, is_black: bool, score_vel: int, phys_vel: int) -> None:
        if (phys_vel >= 127 and score_vel >= 120) or (phys_vel <= 20 and score_vel <= 28):
            return
        key = (int(finger), bool(is_black))
        err = (float(score_vel) - float(phys_vel)) / 100.0
        g = self.gain.get(key, 1.0) * float(np.exp(self.rate * err))
        self.gain[key] = float(np.clip(g, self.lo, self.hi))


def _align_eta(err: float, vel: float, tol: float, safety: float = PREDICT_ETA_SAFETY) -> float:
    """Conservative time until a converging gantry axis error `err` falls within `tol`."""
    if abs(err) <= tol:
        return 0.0
    if err * vel >= 0.0 or abs(vel) < 1e-3:
        return float("inf")
    return safety * (abs(err) - tol) / abs(vel)


def slew(current: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    delta = target - current
    dist = float(np.linalg.norm(delta))
    if dist <= max_step or dist < 1e-9:
        return target.copy()
    return current + delta * (max_step / dist)


def slew_joints(
    current: Dict[str, float], target: Dict[str, float], max_step: float
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, goal in target.items():
        cur = current.get(k, goal)
        diff = goal - cur
        if abs(diff) <= max_step:
            out[k] = goal
        else:
            out[k] = cur + (max_step if diff > 0.0 else -max_step)
    return out


def slew_joints_per_key(
    current: Dict[str, float],
    target: Dict[str, float],
    steps: Dict[str, float],
    default_step: float,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, goal in target.items():
        cur = current.get(k, goal)
        ms = steps.get(k, default_step)
        diff = goal - cur
        if abs(diff) <= ms:
            out[k] = goal
        else:
            out[k] = cur + (ms if diff > 0.0 else -ms)
    return out


def select_next_cluster(arm, t: float) -> Optional[int]:
    if arm._n_clusters == 0:
        return None
    first_onset = arm._fitted[0][0][0].onset
    if t < first_onset - APPROACH:
        return 0

    for idx in range(arm._n_clusters):
        if idx in arm._triggered_clusters:
            continue
        cl, cl_skipped, _ = arm._fitted[idx]
        onset = cl[0].onset
        release = max(n.release for n in cl)
        next_onset = (
            arm._fitted[idx + 1][0][0].onset
            if idx + 1 < arm._n_clusters
            else release + 0.25
        )
        deadline = min(release + 0.08, next_onset - 0.012)
        if t > deadline:
            if idx not in arm._seen_clusters:
                arm._seen_clusters.add(idx)
                arm._intended.extend(cl)
                arm._skipped.extend(cl_skipped)
            arm._triggered_clusters.add(idx)
            continue
        if t >= onset - APPROACH:
            return idx
        return idx if idx == 0 else None
    return None


def step_arm_control(
    arm,
    t: float,
    dt: float,
    tx_clamp: Optional[Tuple[float, float]] = None,
    prefer_hover: bool = False,
) -> None:
    """Compute one 1 kHz control tick for one articulated Shadow Hand arm."""
    cur_tx = float(arm.data.qpos[arm._joint_q[arm._gantry_map["tx"]]])
    cur_ty = float(arm.data.qpos[arm._joint_q[arm._gantry_map["ty"]]])
    cur_tz = float(arm.data.qpos[arm._joint_q[arm._gantry_map["tz"]]])
    gantry_vx_signed = (cur_tx - arm._prev_tx) / dt if (arm._prev_tx is not None and dt > 0.0) else 0.0
    gantry_vx = abs(gantry_vx_signed)
    prev_ty = getattr(arm, "_prev_ty", None)
    gantry_vy_signed = (cur_ty - prev_ty) / dt if (prev_ty is not None and dt > 0.0) else 0.0
    arm._prev_tx = cur_tx
    arm._prev_ty = cur_ty
    # Per-arm predictive-trigger tuning (e.g. speed-limited 7-DOF arms decelerate differently)
    eta_safety = getattr(arm, "predict_eta_safety", None) or PREDICT_ETA_SAFETY
    contact_tol = getattr(arm, "predict_contact_tol", None) or PREDICT_CONTACT_TOL_M

    p = arm.prefix

    # 1) Update currently active (striking / holding) fingers
    for f in range(1, 6):
        act = arm._active[f]
        if act is None:
            continue
        key_depth = float(arm.data.qpos[arm._key_q[act.note.pitch]]) * arm._key_scale.get(act.note.pitch, 1.0)
        if key_depth >= KEY_DOWN and act.down_at is None:
            act.down_at = t
            arm._lead_ctrl.record(act.note.onset, t)

        done = False
        if act.down_at is not None:
            rel_lead = 0.014 if (act.note.release - act.note.onset) >= 0.045 else 0.0
            if (t - act.down_at) >= act.min_dwell and t >= (act.note.release - rel_lead):
                done = True
        elif t > act.deadline:
            done = True

        if done:
            arm._release_lift[f] = False
            if f == 1:
                arm._release_thumb_press = dict(act.press_joints)
            else:
                fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                j4_n = f"{p}_{fp}J4"
                j4_p = act.press_joints.get(j4_n, 0.0)
                if f == 5:
                    arm._release_lfj5 = act.press_joints.get(f"{p}_LFJ5", 0.0)
                if not act.is_black and abs(j4_p) > 0.15:
                    arm._release_lift[f] = True
                arm._release_j4[f] = j4_p * (1.60 if not act.is_black else 1.0)
            arm._release_fast[f] = act.is_fast
            arm._active[f] = None
            arm._releasing[f] = True

    for f in range(1, 6):
        if arm._releasing[f] and arm._finger_clear_of_keybed(f):
            arm._releasing[f] = False
            arm._release_lift[f] = False

    # 2) Select next cluster to prepare / trigger
    c_idx = arm._select_next_cluster(t)
    any_active = any(arm._active[f] is not None for f in range(1, 6))

    min_c_look = c_idx if c_idx is not None else arm._n_clusters
    if arm._regime[1] == "black" and arm._active[1] is None and not arm._releasing[1]:
        nxt1 = arm._next_future_for_finger(1, min_c_look)
        if nxt1 is not None and not nxt1[2]:
            tip1 = arm.data.site_xpos[arm._tip_site[1]]
            if float(tip1[1]) < arm._keybed_y[0] or float(tip1[2]) >= 0.042 or cur_tz >= 0.105:
                arm._regime[1] = "white"

    for f in range(2, 6):
        if arm._active[f] is not None or arm._releasing[f]:
            continue
        nxt = arm._next_future_for_finger(f, min_c_look)
        if nxt is None:
            continue
        want = "black" if nxt[2] else "white"
        if arm._regime[f] != want and arm._flip_stage[f] is None:
            if arm._regime[f] == "white" and want == "black":
                arm._flip_stage[f] = "w2b_curl"
            elif arm._regime[f] == "black" and want == "white":
                arm._flip_stage[f] = "b2w_curl"

    goal_tx = arm._rest_pose.tx
    goal_ty = arm._rest_pose.ty
    goal_tz = TZ_PRESS
    prepose_thumb_for_hover: Optional[Dict[str, float]] = None

    if c_idx is not None:
        cl, cl_skipped, pose = arm._fitted[c_idx]
        onset = cl[0].onset
        release = max(n.release for n in cl)
        next_onset = (
            arm._fitted[c_idx + 1][0][0].onset
            if c_idx + 1 < arm._n_clusters
            else release + 0.25
        )
        gap = next_onset - onset
        prev_onset = arm._fitted[c_idx - 1][0][0].onset if c_idx > 0 else onset - 0.5
        is_fast = gap < 0.12
        tucked_thumb = any(
            n.finger == 1 and abs(arm._key_box[n.pitch][0] - pose.tx) < 0.088
            for n in cl
        )
        regime_switches = [
            n for n in cl if arm._finger_needs_regime_switch(n.finger, arm._key_black[n.pitch])
        ]
        thumb_regime_switch = any(n.finger == 1 for n in regime_switches)
        vertical_thumb = pose.has_black_thumb or tucked_thumb or thumb_regime_switch

        note_extras: Dict[int, float] = {}
        for n in cl:
            ex = 0.0
            if n.finger == 1:
                if vertical_thumb:
                    ex = 0.022
                elif len(cl) == 1:
                    ex = 0.008 if is_fast else 0.014
                else:
                    ex = 0.005
            elif arm._key_black[n.pitch]:
                ex = 0.006 if is_fast else 0.009
            elif n.finger == 5:
                ex = 0.002
            if not is_fast and n.velocity < 75:
                ex += ((75.0 - max(20.0, float(n.velocity))) / 55.0) * 0.008
            note_extras[n.finger] = ex
        cluster_extra = max(note_extras.values()) if note_extras else 0.0

        lead = arm._lead_ctrl.effective_lead(
            min(gap, max(0.05, onset - prev_onset)), extra=cluster_extra
        )
        deadline = min(release + 0.08, next_onset - 0.010)

        if c_idx not in arm._seen_clusters and t >= onset - lead - 1e-9:
            arm._seen_clusters.add(c_idx)
            arm._intended.extend(cl)
            arm._skipped.extend(cl_skipped)

        arm._rest_pose = pose
        goal_tx = pose.tx
        goal_ty = pose.ty

        not_settled = [
            n
            for n in cl
            if not arm._finger_in_regime(n.finger, "black" if arm._key_black[n.pitch] else "white")
        ]
        dx_rem = abs(pose.tx - cur_tx)
        dy_rem = abs(pose.ty - cur_ty)

        need_hover = (
            (vertical_thumb and cur_tz < 0.111 and not any_active)
            or (dy_rem > 0.025 and not any_active)
        )

        if need_hover:
            goal_tz = TZ_HOVER
            arm._switching_hover = True
        elif vertical_thumb and not any_active:
            arm._switching_hover = False
            goal_tz = TZ_HOVER
            for n in cl:
                if n.finger == 1:
                    arm._regime[1] = "black" if arm._key_black[n.pitch] else "white"
                    prepose_thumb_for_hover = {
                        jn: pose.press_joints[jn]
                        for jn in arm._finger_joint_names[1]
                        if jn in pose.press_joints
                    }
        else:
            arm._switching_hover = False
            goal_tz = TZ_PRESS

        any_rel = any(arm._releasing.values())
        if any_active:
            active_notes = [arm._active[f] for f in range(1, 6) if arm._active[f] is not None]
            if any(
                abs(goal_tx - a.pose_tx) > 0.002 or abs(goal_ty - a.pose_ty) > 0.002
                for a in active_notes
            ):
                goal_tx = active_notes[-1].pose_tx
                goal_ty = active_notes[-1].pose_ty
        else:
            small_lim = 0.002 if any_rel else 0.004
            small_move = dx_rem <= small_lim and dy_rem <= small_lim
            if not small_move and arm._any_tip_blocking_xy():
                goal_tx = cur_tx
                goal_ty = cur_ty

        in_window = (onset - lead) <= t <= deadline
        active_hold_ok = True
        if any_active:
            active_notes = [arm._active[f] for f in range(1, 6) if arm._active[f] is not None]
            if any(
                abs(pose.tx - a.pose_tx) > 0.002 or abs(pose.ty - a.pose_ty) > 0.002
                for a in active_notes
            ):
                active_hold_ok = False
        release_clear = active_hold_ok and not any(arm._release_lift.values()) and (
            (dx_rem <= 0.002 and dy_rem <= 0.002) or not any(arm._releasing.values())
        )
        fingers_free = release_clear and all(
            arm._active[n.finger] is None
            and not arm._releasing[n.finger]
            and arm._flip_stage[n.finger] is None
            for n in cl
        )
        regimes_ready = (not regime_switches) and (not not_settled)
        if in_window and fingers_free and regimes_ready and not arm._switching_hover:
            has_thumb = any(n.finger == 1 for n in cl)
            align_tol = (0.0040 if is_fast else 0.0034) if pose.has_black else (0.0048 if has_thumb else ALIGN_TOL)
            speed_gate = (
                (0.45 if is_fast else 0.36)
                if pose.has_black
                else ((0.58 if is_fast else 0.44) if has_thumb else (0.80 if is_fast else 0.62))
            )
            xy_ok = abs(cur_tx - pose.tx) <= align_tol and abs(cur_ty - pose.ty) <= 0.006
            speed_ok = gantry_vx <= speed_gate
            eta = 0.0
            if is_fast and not (xy_ok and speed_ok) and PREDICTIVE_TRIGGER:
                # Predictive trigger: in fast passages, commit to the strike while the gantry is still
                # converging, then schedule each finger so it reaches the key only once the hand is
                # aligned (slow thumb strikes start immediately, quick fingers wait).
                ex = cur_tx - pose.tx
                ey = cur_ty - pose.ty
                eta = max(
                    _align_eta(ex, gantry_vx_signed, align_tol, eta_safety),
                    _align_eta(ey, gantry_vy_signed, 0.006, eta_safety),
                )
                max_travel = max(FINGER_CONTACT_S[n.finger] for n in cl)
                if (
                    eta <= max_travel
                    and abs(ex) <= align_tol + PREDICT_TRIGGER_X_CAP_M
                    and abs(ey) <= 0.006 + PREDICT_TRIGGER_Y_CAP_M
                ):
                    xy_ok = True
                    speed_ok = gantry_vx <= speed_gate * PREDICT_TRIGGER_SPEED_MULT
                else:
                    eta = 0.0
            j4_ok = True
            for n in cl:
                if n.finger != 1:
                    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[n.finger]
                    j4_name = f"{p}_{fp}J4"
                    cur_j4 = float(arm.data.qpos[arm._joint_q[j4_name]])
                    j4_tol = (0.055 if is_fast else 0.045) if arm._key_black[n.pitch] else 0.085
                    if abs(cur_j4 - pose.press_joints[j4_name]) > j4_tol:
                        j4_ok = False
                        break
            if vertical_thumb and has_thumb:
                th4_err = abs(
                    float(arm.data.qpos[arm._joint_q[f"{p}_THJ4"]])
                    - pose.press_joints.get(f"{p}_THJ4", 0.0)
                )
                th5_err = abs(
                    float(arm.data.qpos[arm._joint_q[f"{p}_THJ5"]])
                    - pose.press_joints.get(f"{p}_THJ5", 0.0)
                )
                if th4_err > 0.12 or th5_err > 0.15:
                    j4_ok = False
            z_ready = (cur_tz <= TZ_PRESS + 0.014) or vertical_thumb
            if xy_ok and speed_ok and j4_ok and z_ready:
                min_dwell = 0.012 if gap < 0.12 else (0.016 if gap < 0.16 else (0.020 if gap < 0.25 else 0.028))
                base_pad = 0.048 if (has_thumb or pose.has_black) else 0.036
                strike_deadline = max(deadline, t + base_pad)
                for n in cl:
                    f_joints = {
                        jn: pose.press_joints[jn]
                        for jn in arm._finger_joint_names[n.finger]
                        if jn in pose.press_joints
                    }
                    n_extra = note_extras.get(n.finger, 0.0)
                    stagger = cluster_extra - n_extra
                    if len(cl) > 1 and not vertical_thumb and stagger >= 0.012:
                        n_lead = max(0.024, lead - stagger)
                        press_at = max(t, onset - n_lead)
                    else:
                        press_at = t
                    arm._active[n.finger] = ActiveFingerNote(
                        cluster_idx=c_idx,
                        note=n,
                        is_black=arm._key_black[n.pitch],
                        press_joints=f_joints,
                        pose_tx=pose.tx,
                        pose_ty=pose.ty,
                        deadline=max(strike_deadline, press_at + 0.042),
                        min_dwell=min_dwell,
                        press_at=press_at,
                        is_fast=is_fast,
                        predictive=eta > 0.0,
                        predict_until=press_at + PREDICT_MAX_DEFER_S,
                        align_tol=align_tol,
                    )
                arm._triggered_clusters.add(c_idx)
                goal_tz = TZ_PRESS
    else:
        if not any_active and not any(arm._releasing.values()):
            goal_tz = TZ_PRESS

    if any(arm._active[f] is not None for f in range(1, 6)):
        goal_tz = TZ_PRESS
    elif any(arm._release_lift.values()):
        goal_tz = max(goal_tz, TZ_PRESS + 0.020)
    elif prefer_hover:
        goal_tz = TZ_HOVER

    # 3) Build independent per-finger joint goals
    min_c = c_idx if c_idx is not None else arm._n_clusters
    goal_joints = dict(arm._joints)
    for f in range(1, 6):
        act = arm._active[f]
        if act is not None:
            if act.predictive and act.down_at is None and t >= act.press_at:
                # A still-moving hand must be closer than the static alignment tolerance at contact
                eta_now = max(
                    _align_eta(cur_tx - act.pose_tx, gantry_vx_signed, min(act.align_tol, contact_tol), eta_safety),
                    _align_eta(cur_ty - act.pose_ty, gantry_vy_signed, 0.006, eta_safety),
                )
                # Commit once the live estimate fits this finger's contact time, once the hand has
                # settled within the static tolerance, or after a bounded deferral, so a hand that
                # stops slightly off target can never hold the strike (and the whole arm) forever.
                settled = abs(cur_tx - act.pose_tx) <= act.align_tol and abs(cur_ty - act.pose_ty) <= 0.006
                if eta_now > FINGER_CONTACT_S[f] and not (settled and gantry_vx <= 0.05) and t < act.predict_until:
                    act.press_at = t + dt
                    act.deadline = max(act.deadline, act.press_at + 0.042)
                else:
                    act.predictive = False
            if t >= act.press_at:
                goal_joints.update(act.press_joints)
            else:
                pre_j4 = 0.0
                if f != 1:
                    fp_s = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                    pre_j4 = act.press_joints.get(f"{p}_{fp_s}J4", 0.0)
                th_p = act.press_joints if f == 1 else None
                goal_joints.update(
                    arm._retract_finger_joints(f, arm._regime[f], pre_j4=pre_j4, next_thumb_press=th_p)
                )
            continue

        if f == 1 and prepose_thumb_for_hover is not None and cur_tz >= 0.111:
            goal_joints.update(prepose_thumb_for_hover)
            continue

        if arm._releasing[f]:
            if arm._release_lift[f] and not any_active:
                continue
            pre_j4 = 0.0 if f == 1 else arm._release_j4[f]
            th_p = arm._release_thumb_press if f == 1 else None
            lf5 = arm._release_lfj5 if f == 5 else 0.0
            goal_joints.update(
                arm._retract_finger_joints(
                    f, arm._regime[f], pre_j4=pre_j4, next_thumb_press=th_p, lfj5=lf5
                )
            )
            continue

        nxt = arm._next_future_for_finger(f, min_c)
        pre_j4 = nxt[3] if nxt is not None else 0.0
        th_p = nxt[4] if (f == 1 and nxt is not None) else None

        stage = arm._flip_stage[f]
        if f != 1 and stage is not None:
            fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
            j4_n = f"{p}_{fp}J4"
            j3_n = f"{p}_{fp}J3"
            j2_n = f"{p}_{fp}J2"
            j1_n = f"{p}_{fp}J1"
            cur_j3 = float(arm.data.qpos[arm._joint_q[j3_n]])
            cur_j0 = (
                float(arm.data.qpos[arm._joint_q[j2_n]])
                + float(arm.data.qpos[arm._joint_q[j1_n]])
            )
            lo_j4, hi_j4 = arm._joint_range[j4_n]
            j4_clamped = float(np.clip(pre_j4, lo_j4, hi_j4))
            if f == 5:
                goal_joints[f"{p}_LFJ5"] = 0.0
            goal_joints[j4_n] = j4_clamped

            if stage == "w2b_curl":
                goal_joints[j3_n] = WHITE_RETRACT_J3[f]
                goal_joints[j2_n] = 1.25
                goal_joints[j1_n] = 1.25
                if cur_j0 >= FLIP_CURL_J0:
                    arm._flip_stage[f] = "w2b_lift"
            elif stage == "w2b_lift":
                goal_joints[j3_n] = -0.24
                goal_joints[j2_n] = 1.25
                goal_joints[j1_n] = 1.25
                if cur_j3 <= -0.10:
                    arm._flip_stage[f] = "w2b_uncurl"
            elif stage == "w2b_uncurl":
                goal_joints[j3_n] = -0.24
                goal_joints[j2_n] = 0.0
                goal_joints[j1_n] = 0.0
                if cur_j0 <= 0.50:
                    arm._regime[f] = "black"
                    arm._flip_stage[f] = None
            elif stage == "b2w_curl":
                goal_joints[j3_n] = -0.24
                goal_joints[j2_n] = 1.25
                goal_joints[j1_n] = 1.25
                if cur_j0 >= FLIP_CURL_J0 and cur_j3 <= -0.08:
                    arm._flip_stage[f] = "b2w_lower"
            elif stage == "b2w_lower":
                goal_joints[j3_n] = WHITE_RETRACT_J3[f]
                goal_joints[j2_n] = 1.25
                goal_joints[j1_n] = 1.25
                if cur_j3 >= 1.20:
                    arm._regime[f] = "white"
                    arm._flip_stage[f] = None
            continue

        retract = arm._retract_finger_joints(
            f, arm._regime[f], pre_j4=pre_j4, next_thumb_press=th_p
        )
        goal_joints.update(retract)

    # 4) Clip gantry goals & slew commands
    tx_lo_lim, tx_hi_lim = arm._joint_range[arm._gantry_map["tx"]]
    if tx_clamp is not None:
        tx_lo_lim = max(float(tx_lo_lim), tx_clamp[0])
        tx_hi_lim = min(float(tx_hi_lim), tx_clamp[1])
    goal_gantry = np.array(
        [
            float(np.clip(goal_tx, tx_lo_lim, tx_hi_lim)),
            float(np.clip(goal_ty, *arm._joint_range[arm._gantry_map["ty"]])),
            float(np.clip(goal_tz, *arm._joint_range[arm._gantry_map["tz"]])),
        ],
        dtype=float,
    )

    arm._gantry = slew(arm._gantry, goal_gantry, MAX_GANTRY_SPEED * dt)
    joint_steps: Dict[str, float] = {}
    for f in range(1, 6):
        act = arm._active[f]
        if act is not None and act.down_at is None and t >= act.press_at and not act.is_fast:
            v_norm = float(np.clip((act.note.velocity - 20.0) / 107.0, 0.0, 1.0))
            scale = (0.36 + 0.68 * v_norm) if act.is_black else (0.34 + 0.58 * v_norm)
            step_f = MAX_JOINT_SPEED * scale * dt
        elif act is not None and act.down_at is None and t >= act.press_at:
            v_norm = float(np.clip((act.note.velocity - 20.0) / 107.0, 0.0, 1.0))
            step_f = MAX_JOINT_SPEED * (0.48 + 0.66 * v_norm) * dt
        elif arm._releasing[f]:
            # Fast passages keep the quick release so the next strike is not delayed
            rel_scale = RELEASE_SPEED_SCALE_FAST if arm._release_fast[f] else RELEASE_SPEED_SCALE
            step_f = MAX_JOINT_SPEED * rel_scale * dt
        elif arm._flip_stage[f] is not None:
            step_f = MAX_JOINT_SPEED * FLIP_SPEED_SCALE * dt
        else:
            step_f = MAX_JOINT_SPEED * dt
        for jn in arm._finger_joint_names[f]:
            joint_steps[jn] = step_f

    for f in range(1, 6):
        act = arm._active[f]
        striking = act is not None and act.down_at is None and t >= act.press_at
        holding = act is not None and act.down_at is not None
        retracting = (
            (f != 1)
            and arm._releasing[f]
            and not arm._release_lift[f]
            and abs(arm._release_j4[f]) <= 0.14
        )
        v_gain = 1.0
        if striking and act is not None:
            v_norm = float(np.clip((act.note.velocity - 20.0) / 107.0, 0.0, 1.0))
            if act.is_fast:
                v_gain = 0.72 + 0.56 * v_norm
            else:
                v_gain = 0.72 + 0.52 * v_norm
            vel_ctrl = getattr(arm, "_vel_ctrl", None)
            if vel_ctrl is not None and not act.is_fast:
                # Fast passages keep their nominal strike stiffness: weakening them costs timing
                v_gain *= vel_ctrl.multiplier(f, act.is_black)
        for aid in arm._flex_acts[f]:
            base_kp = arm._base_flex_kp[aid]
            base_kv = arm._base_flex_kv[aid]
            if striking or retracting:
                base_mult = THUMB_FAST_STRIKE_KP_MULT if (f == 1 and act is not None and act.is_fast) else 2.10
                kp_f = base_kp * (base_mult * v_gain if striking else RETRACT_KP_MULT)
                kv_f = base_kv * (1.15 if f == 1 else 1.00)
            elif holding:
                kp_f = base_kp * 1.85
                kv_f = base_kv * 1.35
            else:
                kp_f = base_kp
                kv_f = base_kv
            arm.model.actuator_gainprm[aid, 0] = kp_f
            arm.model.actuator_biasprm[aid, 1] = -kp_f
            arm.model.actuator_biasprm[aid, 2] = -kv_f

    arm._joints = slew_joints_per_key(arm._joints, goal_joints, joint_steps, MAX_JOINT_SPEED * dt)
    arm._command(arm._gantry, arm._joints)
