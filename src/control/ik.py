"""Shadow Hand kinematics, damped-least-squares finger IK, and cluster pose solving.

Extracted from `src/control/player.py` so inverse kinematics, retract poses, and
gantry workspace bounds live in a clean, independently testable module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from src.fingering.constraints import (
    BLACK_KEY_Y_SAFE,
    FINGER_X_BOUNDS_BLACK,
    FINGER_X_BOUNDS_WHITE,
    FINGER_X_REST,
    FINGER_Y_BLACK,
    FINGER_Y_WHITE,
    WHITE_KEY_Y_SAFE,
)

TIP_RADIUS = 0.006
# Key travel is 12mm (range 0..0.012). Commanding past first contact
# compensates for finger-servo compliance under the 2.4N key spring so
# both white and black keys cleanly reach 11-12mm (well past KEY_DOWN = 9mm).
PRESS_DEPTH = 0.0124
PRESS_DEPTH_BLACK = 0.0165
KEY_DOWN = 0.009
STRAY_DEPTH = 0.004

TY_NOMINAL = -0.508
TZ_PRESS = 0.085
TZ_HOVER = 0.117
HOVER_Z_OFFSET = 0.015
BLACK_FRONT_Y = -0.106
IDLE_CLEAR_Z = 0.030 + TIP_RADIUS + 0.008  # 44mm, clear above black keys

IDLE_THUMB_Q = np.array([-1.00, 1.12, 0.18, -0.62, 1.22], dtype=float)
WHITE_RETRACT_THUMB_Q = np.array([-1.04, 0.0, -0.21, 0.10, 1.45], dtype=float)
IDLE_FINGER_J3 = 0.22
IDLE_FINGER_J12 = 0.0
WHITE_RETRACT_J3 = {2: 1.48, 3: 1.48, 4: 1.48, 5: 1.50}
WHITE_RETRACT_J12 = {2: 0.92, 3: 0.92, 4: 0.92, 5: 0.95}

GANTRY_JOINTS = ("tx", "ty", "tz", "rx", "ry", "rz")


def finger_actuators(prefix: str) -> Dict[int, List[Tuple[str, object]]]:
    p = prefix  # "rh" or "lh"
    return {
        1: [
            (f"{p}_A_THJ5", f"{p}_THJ5"),
            (f"{p}_A_THJ4", f"{p}_THJ4"),
            (f"{p}_A_THJ3", f"{p}_THJ3"),
            (f"{p}_A_THJ2", f"{p}_THJ2"),
            (f"{p}_A_THJ1", f"{p}_THJ1"),
        ],
        2: [
            (f"{p}_A_FFJ4", f"{p}_FFJ4"),
            (f"{p}_A_FFJ3", f"{p}_FFJ3"),
            (f"{p}_A_FFJ0", (f"{p}_FFJ2", f"{p}_FFJ1")),
        ],
        3: [
            (f"{p}_A_MFJ4", f"{p}_MFJ4"),
            (f"{p}_A_MFJ3", f"{p}_MFJ3"),
            (f"{p}_A_MFJ0", (f"{p}_MFJ2", f"{p}_MFJ1")),
        ],
        4: [
            (f"{p}_A_RFJ4", f"{p}_RFJ4"),
            (f"{p}_A_RFJ3", f"{p}_RFJ3"),
            (f"{p}_A_RFJ0", (f"{p}_RFJ2", f"{p}_RFJ1")),
        ],
        5: [
            (f"{p}_A_LFJ5", f"{p}_LFJ5"),
            (f"{p}_A_LFJ4", f"{p}_LFJ4"),
            (f"{p}_A_LFJ3", f"{p}_LFJ3"),
            (f"{p}_A_LFJ0", (f"{p}_LFJ2", f"{p}_LFJ1")),
        ],
    }


def as_joints(spec) -> Iterable[str]:
    if isinstance(spec, tuple):
        return spec
    return (spec,)


@dataclass
class ClusterPose:
    """Precomputed gantry + per-finger joint targets for one chord/note."""

    tx: float
    ty: float
    tx_lo: float
    tx_hi: float
    ty_lo: float
    ty_hi: float
    press_joints: Dict[str, float]
    hover_joints: Dict[str, float]
    cruise_joints: Dict[str, float]
    has_black: bool
    has_black_thumb: bool
    ok: bool


def x_bounds_for_hand(hand: str, finger: int, is_black: bool) -> Tuple[float, float]:
    lo, hi = (FINGER_X_BOUNDS_BLACK if is_black else FINGER_X_BOUNDS_WHITE)[finger]
    return (lo, hi) if hand == "right" else (-hi, -lo)


def x_rest_for_hand(hand: str, finger: int) -> float:
    x = -0.102 if finger == 1 else FINGER_X_REST[finger]
    return x if hand == "right" else -x


def idle_joints_for_prefix(prefix: str) -> Dict[str, float]:
    p = prefix
    q: Dict[str, float] = {}
    th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
    for j, val in zip(th_names, IDLE_THUMB_Q):
        q[j] = float(val)
    for fp in ("FF", "MF", "RF", "LF"):
        if fp == "LF":
            q[f"{p}_LFJ5"] = 0.0
        q[f"{p}_{fp}J4"] = 0.0
        q[f"{p}_{fp}J3"] = IDLE_FINGER_J3
        q[f"{p}_{fp}J2"] = IDLE_FINGER_J12
        q[f"{p}_{fp}J1"] = IDLE_FINGER_J12
    return q


def retract_finger_joints(
    arm,
    finger: int,
    regime: str,
    pre_j4: float = 0.0,
    next_thumb_press: Optional[Dict[str, float]] = None,
    lfj5: float = 0.0,
) -> Dict[str, float]:
    """Compute retracted joint pose for one finger at TZ_PRESS in white or black regime."""
    p = arm.prefix
    if finger == 1:
        th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
        if regime == "white":
            if next_thumb_press is not None:
                out = {j: float(next_thumb_press[j]) for j in th_names if j in next_thumb_press}
                if len(out) == 5:
                    out[f"{p}_THJ5"] = -1.04
                    out[f"{p}_THJ4"] = min(out[f"{p}_THJ4"], 0.06)
                    return out
            return {j: float(v) for j, v in zip(th_names, WHITE_RETRACT_THUMB_Q)}
        return {j: float(v) for j, v in zip(th_names, IDLE_THUMB_Q)}

    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[finger]
    j4_name = f"{p}_{fp}J4"
    lo_j4, hi_j4 = arm._joint_range[j4_name]
    j4_clamped = float(np.clip(pre_j4, lo_j4, hi_j4))
    if regime == "white":
        out = {
            j4_name: j4_clamped,
            f"{p}_{fp}J3": WHITE_RETRACT_J3[finger],
            f"{p}_{fp}J2": WHITE_RETRACT_J12[finger],
            f"{p}_{fp}J1": WHITE_RETRACT_J12[finger],
        }
    else:
        out = {
            j4_name: j4_clamped,
            f"{p}_{fp}J3": IDLE_FINGER_J3,
            f"{p}_{fp}J2": IDLE_FINGER_J12,
            f"{p}_{fp}J1": IDLE_FINGER_J12,
        }
    if finger == 5:
        out[f"{p}_LFJ5"] = float(lfj5)
    return out


def solve_finger_ik(
    arm,
    finger: int,
    target_x: float,
    target_z: float,
    y_lo: float,
    y_hi: float,
    is_black: bool,
    allow_lfj5: bool = False,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    """Solve gantry-local joint angles for one finger to reach (target_x, target_z)
    with tip Y inside [y_lo, y_hi]. Returns `(joint_dict, achieved_pos, err)`."""
    sid = arm._tip_site[finger]
    p = arm.prefix

    if finger == 1:
        th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
        qadrs = [arm._joint_q[j] for j in th_names]
        dofs = [arm._joint_dof[j] for j in th_names]
        lo = np.array([arm._joint_range[j][0] for j in th_names])
        hi = np.array([arm._joint_range[j][1] for j in th_names])

        seeds = [
            np.array([-0.55, 0.25, -0.10, -0.15, 0.65]),
            np.array([-0.68, 0.75, 0.05, 0.45, 0.85]),
            np.array([-0.48, 0.90, 0.18, 0.65, 1.10]),
            np.array([-0.80, 0.10, -0.20, -0.45, 1.15]),
        ]
        best = None
        for seed in seeds:
            arm._kin.qpos[:] = 0.0
            q = np.clip(seed.copy(), lo, hi)
            for _ in range(35):
                for adr, val in zip(qadrs, q):
                    arm._kin.qpos[adr] = val
                mujoco.mj_kinematics(arm.model, arm._kin)
                mujoco.mj_comPos(arm.model, arm._kin)
                pos = arm._kin.site_xpos[sid]
                ex = target_x - float(pos[0])
                ez = target_z - float(pos[2])
                if pos[1] < y_lo:
                    ey = y_lo - float(pos[1])
                    wy = 1.2
                elif pos[1] > y_hi:
                    ey = y_hi - float(pos[1])
                    wy = 1.2
                else:
                    ey = 0.5 * (y_lo + y_hi) - float(pos[1])
                    wy = 0.005
                if np.hypot(ex, ez) < 2e-4 and wy < 0.5:
                    break
                mujoco.mj_jacSite(arm.model, arm._kin, arm._jacp, arm._jacr, sid)
                J = arm._jacp[:, dofs]
                W = np.diag([1.0, wy, 1.0])
                H = J.T @ W @ J + 2e-4 * np.eye(5)
                dq = np.linalg.solve(H, J.T @ W @ np.array([ex, ey, ez]))
                q = np.clip(q + 0.75 * dq, lo, hi)

            for adr, val in zip(qadrs, q):
                arm._kin.qpos[adr] = val
            mujoco.mj_kinematics(arm.model, arm._kin)
            pos = arm._kin.site_xpos[sid].copy()
            y_viol = max(0.0, y_lo - float(pos[1])) + max(0.0, float(pos[1]) - y_hi)
            err = float(np.hypot(pos[0] - target_x, pos[2] - target_z) + y_viol)
            if best is None or err < best[0]:
                best = (err, q.copy(), pos)
            if err < 4e-4:
                break

        err, q_best, pos_best = best
        return {j: float(v) for j, v in zip(th_names, q_best)}, pos_best, err

    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[finger]
    j4_name = f"{p}_{fp}J4"
    j3_name = f"{p}_{fp}J3"
    j2_name = f"{p}_{fp}J2"
    j1_name = f"{p}_{fp}J1"

    q_j4 = arm._joint_q[j4_name]
    q_j3 = arm._joint_q[j3_name]
    q_j2 = arm._joint_q[j2_name]
    q_j1 = arm._joint_q[j1_name]
    d_j4 = arm._joint_dof[j4_name]
    d_j3 = arm._joint_dof[j3_name]
    d_j2 = arm._joint_dof[j2_name]
    d_j1 = arm._joint_dof[j1_name]

    use_lfj5 = finger == 5 and not is_black and allow_lfj5
    if use_lfj5:
        lf5_name = f"{p}_LFJ5"
        q_lf5 = arm._joint_q[lf5_name]
        d_lf5 = arm._joint_dof[lf5_name]
        lo = np.array([arm._joint_range[j4_name][0], arm._joint_range[j3_name][0], 0.0, 0.0])
        hi = np.array([
            arm._joint_range[j4_name][1],
            arm._joint_range[j3_name][1],
            0.60,
            min(0.32, float(arm._joint_range[lf5_name][1])),
        ])
    else:
        lo = np.array([arm._joint_range[j4_name][0], arm._joint_range[j3_name][0], 0.0])
        hi = np.array([arm._joint_range[j4_name][1], arm._joint_range[j3_name][1], 0.60])

    j3_init = 0.65 if is_black else 1.12
    j12_init = 0.12 if is_black else 0.24
    if target_z > -0.055:
        j3_init = 0.45
        j12_init = 0.08

    u = np.array([0.0, j3_init, j12_init, 0.0] if use_lfj5 else [0.0, j3_init, j12_init], dtype=float)
    u = np.clip(u, lo, hi)

    arm._kin.qpos[:] = 0.0
    for _ in range(30):
        arm._kin.qpos[q_j4] = u[0]
        arm._kin.qpos[q_j3] = u[1]
        arm._kin.qpos[q_j2] = u[2]
        arm._kin.qpos[q_j1] = u[2]
        if use_lfj5:
            arm._kin.qpos[q_lf5] = u[3]
        mujoco.mj_kinematics(arm.model, arm._kin)
        mujoco.mj_comPos(arm.model, arm._kin)
        pos = arm._kin.site_xpos[sid]

        ex = target_x - float(pos[0])
        ez = target_z - float(pos[2])
        if pos[1] < y_lo:
            ey = y_lo - float(pos[1])
            wy = 1.0
        elif pos[1] > y_hi:
            ey = y_hi - float(pos[1])
            wy = 1.0
        else:
            ey = 0.5 * (y_lo + y_hi) - float(pos[1])
            wy = 0.01

        if np.hypot(ex, ez) < 2e-4 and wy < 0.5:
            break

        mujoco.mj_jacSite(arm.model, arm._kin, arm._jacp, arm._jacr, sid)
        cols = [
            arm._jacp[:, d_j4],
            arm._jacp[:, d_j3],
            arm._jacp[:, d_j2] + arm._jacp[:, d_j1],
        ]
        if use_lfj5:
            cols.append(arm._jacp[:, d_lf5])
            reg = np.diag([1e-4, 2e-4, 1.5e-3, 3.5e-3])
            prior = np.array([0.0, 0.0, 1.5e-3 * (j12_init - u[2]), -3.5e-3 * u[3]])
        else:
            reg = np.diag([1e-4, 2e-4, 1.5e-3])
            prior = np.array([0.0, 0.0, 1.5e-3 * (j12_init - u[2])])
        J = np.column_stack(cols)
        W = np.diag([1.0, wy, 1.0])
        H = J.T @ W @ J + reg
        g = J.T @ W @ np.array([ex, ey, ez]) + prior
        du = np.linalg.solve(H, g)
        u = np.clip(u + 0.75 * du, lo, hi)

    arm._kin.qpos[q_j4] = u[0]
    arm._kin.qpos[q_j3] = u[1]
    arm._kin.qpos[q_j2] = u[2]
    arm._kin.qpos[q_j1] = u[2]
    if use_lfj5:
        arm._kin.qpos[q_lf5] = u[3]
    mujoco.mj_kinematics(arm.model, arm._kin)
    pos = arm._kin.site_xpos[sid].copy()
    y_viol = max(0.0, y_lo - float(pos[1])) + max(0.0, float(pos[1]) - y_hi)
    err = float(np.hypot(pos[0] - target_x, pos[2] - target_z) + y_viol)

    out = {
        j4_name: float(u[0]),
        j3_name: float(u[1]),
        j2_name: float(u[2]),
        j1_name: float(u[2]),
    }
    if finger == 5:
        out[f"{p}_LFJ5"] = float(u[3]) if use_lfj5 else 0.0
    return out, pos, err


def cluster_gantry_bounds(
    arm, key: Tuple[Tuple[int, int], ...]
) -> Tuple[float, float, float, float, float, float, bool, bool]:
    """Compute feasible `(tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb)`."""
    tx_lo, tx_hi = -1e9, 1e9
    ty_lo, ty_hi = -1e9, 1e9
    ideal_xs: List[float] = []
    has_black = False
    has_black_thumb = False

    for pitch, finger in key:
        black = arm._key_black[pitch]
        has_black = has_black or black
        if finger == 1 and black:
            has_black_thumb = True
        kx, k_ylo, k_yhi = arm._key_box[pitch]
        fx_lo, fx_hi = arm._x_bounds(finger, black)
        tx_lo = max(tx_lo, kx - fx_hi)
        tx_hi = min(tx_hi, kx - fx_lo)
        ideal_xs.append(kx - arm._x_rest(finger))

        fy_lo, fy_hi = (FINGER_Y_BLACK if black else FINGER_Y_WHITE)[finger]
        ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
        ky_lo = max(k_ylo + 0.004, ky_safe_lo)
        ky_hi = min(k_yhi - 0.004, ky_safe_hi)
        ty_lo = max(ty_lo, ky_lo - fy_hi)
        ty_hi = min(ty_hi, ky_hi - fy_lo)

    tx_min, tx_max = arm._joint_range[arm._gantry_map["tx"]]
    ty_min, ty_max = arm._joint_range[arm._gantry_map["ty"]]

    tx_ideal = float(np.mean(ideal_xs))
    if tx_lo <= tx_hi:
        tx_lo = max(tx_lo, float(tx_min))
        tx_hi = min(tx_hi, float(tx_max))
        tx_ideal = float(np.clip(tx_ideal, tx_lo, tx_hi))
    else:
        tx_ideal = float(np.clip(tx_ideal, tx_min, tx_max))
        tx_lo = tx_hi = tx_ideal

    ty_thumb_lo = ty_lo
    for pitch, finger in key:
        if finger == 1 and not arm._key_black[pitch]:
            kx, k_ylo, _ = arm._key_box[pitch]
            abs_lx = abs(kx - tx_ideal)
            if abs_lx < 0.095:
                frac = min(1.0, max(0.0, (0.095 - abs_lx) / 0.040))
                th_y_hi = 0.340 - 0.080 * frac
                ky_lo = max(k_ylo + 0.004, WHITE_KEY_Y_SAFE[0])
                ty_thumb_lo = max(ty_thumb_lo, ky_lo - th_y_hi)

    ty_ideal = TY_NOMINAL
    if ty_lo <= ty_hi:
        ty_lo = max(ty_lo, float(ty_min))
        ty_hi = min(ty_hi, float(ty_max))
        if has_black_thumb:
            ty_pref = min(ty_hi, max(ty_thumb_lo, ty_lo + 0.035))
        else:
            ty_pref = min(ty_hi, max(ty_thumb_lo, TY_NOMINAL))
        ty_ideal = float(np.clip(ty_pref, ty_lo, ty_hi))
    else:
        ty_ideal = float(np.clip(ty_ideal, ty_min, ty_max))
        ty_lo = ty_hi = ty_ideal

    return tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb


def compute_cluster_pose(
    arm,
    cluster: Sequence,
    tx_override: Optional[float] = None,
    ty_override: Optional[float] = None,
) -> ClusterPose:
    """Solve gantry `(tx, ty)` and per-finger press/hover/cruise joints for a chord cluster."""
    key = tuple(sorted((int(n.pitch), int(n.finger)) for n in cluster))
    if tx_override is None and ty_override is None:
        cached = arm._pose_cache.get(key)
        if cached is not None:
            return cached

    tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb = (
        arm._cluster_gantry_bounds(key)
    )
    tx = float(np.clip(tx_override, tx_lo, tx_hi)) if tx_override is not None else tx_ideal
    ty = float(np.clip(ty_override, ty_lo, ty_hi)) if ty_override is not None else ty_ideal

    press_joints = arm._idle_joints()
    hover_joints = arm._idle_joints()
    cruise_joints = arm._idle_joints()

    p = arm.prefix
    ok = True
    for pitch, finger in key:
        black = arm._key_black[pitch]
        kx, k_ylo, k_yhi = arm._key_box[pitch]
        top_z = float(arm._key_site[pitch][2])
        ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
        ky_lo = max(k_ylo + 0.003, ky_safe_lo)
        has_white_thumb = any(f == 1 and not arm._key_black[p2] for p2, f in key)
        extra_back = (
            0.009 if (finger == 5 and not black and has_white_thumb) else (0.002 if not black else 0.0)
        )
        ky_hi = min(k_yhi - 0.003, ky_safe_hi - extra_back)

        local_x = kx - tx
        local_ylo = ky_lo - ty
        local_yhi = ky_hi - ty

        press_d = PRESS_DEPTH_BLACK if black else PRESS_DEPTH
        z_press_local = (top_z + TIP_RADIUS - press_d) - TZ_PRESS
        qj_p, _, err_p = arm._solve_finger_ik(
            finger,
            local_x,
            z_press_local,
            local_ylo,
            local_yhi,
            black,
            allow_lfj5=has_white_thumb,
        )
        if err_p > 0.0065:
            ok = False
        press_joints.update(qj_p)
        hover_joints.update(qj_p)

        if finger == 1:
            if black:
                for jn, jv in zip(
                    (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1"),
                    arm._idle_thumb_q(),
                ):
                    cruise_joints[jn] = float(jv)
            else:
                cruise_joints.update(qj_p)
        else:
            fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[finger]
            cruise_joints[f"{p}_{fp}J4"] = qj_p[f"{p}_{fp}J4"]
            cruise_joints[f"{p}_{fp}J3"] = 0.35
            cruise_joints[f"{p}_{fp}J2"] = 0.05
            cruise_joints[f"{p}_{fp}J1"] = 0.05
            if finger == 5:
                cruise_joints[f"{p}_LFJ5"] = 0.0

    if ty_override is None:
        re_lo, re_hi = -1e9, 1e9
        arm._kin.qpos[:] = 0.0
        for name in arm._all_finger_joints:
            arm._kin.qpos[arm._joint_q[name]] = press_joints.get(name, 0.0)
        mujoco.mj_kinematics(arm.model, arm._kin)
        for pitch, finger in key:
            black = arm._key_black[pitch]
            _, k_ylo, k_yhi = arm._key_box[pitch]
            ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            front_pad = 0.007 if (finger == 1 and not black) else 0.005
            ky_lo = max(k_ylo + front_pad, ky_safe_lo)
            ky_hi = min(k_yhi - 0.005, ky_safe_hi - (0.0 if black else 0.004))
            tip_y_local = float(arm._kin.site_xpos[arm._tip_site[finger]][1])
            re_lo = max(re_lo, ky_lo - tip_y_local)
            re_hi = min(re_hi, ky_hi - tip_y_local)
        ty_min, ty_max = arm._joint_range[arm._gantry_map["ty"]]
        if re_lo <= re_hi:
            ty = float(np.clip(TY_NOMINAL, re_lo, re_hi))
        else:
            ty = 0.75 * re_lo + 0.25 * re_hi
        ty = float(np.clip(ty, ty_min, ty_max))

    pose = ClusterPose(
        tx=tx,
        ty=ty,
        tx_lo=tx_lo,
        tx_hi=tx_hi,
        ty_lo=ty_lo,
        ty_hi=ty_hi,
        press_joints=press_joints,
        hover_joints=hover_joints,
        cruise_joints=cruise_joints,
        has_black=has_black,
        has_black_thumb=has_black_thumb,
        ok=ok,
    )
    if tx_override is None and ty_override is None:
        arm._pose_cache[key] = pose
    return pose
