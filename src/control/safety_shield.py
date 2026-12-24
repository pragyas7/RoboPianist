"""Bimanual crossing clearance & live 1 kHz OSQP Layer A safety shield.

Extracted from `src/control/player.py` to keep real-time collision avoidance
modular, independently testable, and cleanly separated from finger FSM logic.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse

from src.control.servo import ChordServo, ConstraintBlock, RobotState


def compute_bimanual_hover(
    rh,
    lh,
    t: float,
    cross_dist_m: float = 0.095,
    idle_cross_dist_m: float = 0.085,
    soon_window_s: float = 0.045,
) -> Tuple[bool, bool]:
    """Decide whether RH or LH should hover cleanly over the other hand during crossings.

    Returns `(rh_hover, lh_hover)` booleans.
    """
    rh_x = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    lh_x = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tx"]]])
    # Also anticipate desired gantry goals so the idle hand lifts BEFORE palms enter collision range
    rh_goal_x = float(rh._gantry[0]) if hasattr(rh, "_gantry") else rh_x
    lh_goal_x = float(lh._gantry[0]) if hasattr(lh, "_gantry") else lh_x
    sep_now = rh_x - lh_x
    sep_goal = rh_goal_x - lh_goal_x
    if sep_now >= cross_dist_m and sep_goal >= cross_dist_m:
        return False, False

    rh_busy = any(rh._active[f] is not None for f in range(1, 6))
    lh_busy = any(lh._active[f] is not None for f in range(1, 6))
    rh_nxt = rh._select_next_cluster(t)
    lh_nxt = lh._select_next_cluster(t)
    rh_soon = rh_nxt is not None and (rh._fitted[rh_nxt][0][0].onset - t) < soon_window_s
    lh_soon = lh_nxt is not None and (lh._fitted[lh_nxt][0][0].onset - t) < soon_window_s

    if rh_busy and not lh_busy and not lh_soon:
        return False, True
    if lh_busy and not rh_busy and not rh_soon:
        return True, False
    if not rh_busy and not lh_busy and min(sep_now, sep_goal) < idle_cross_dist_m:
        return True, False
    return False, False


def apply_layer_a_shield(
    rh,
    lh,
    qp_servo: ChordServo,
    dt: float,
    trigger_sep_m: float = 0.082,
    min_sep_m: float = 0.077,
    z_band_m: float = 0.025,
) -> bool:
    """Enforce real-time bimanual palm separation via 1 kHz OSQP velocity projection.

    Accounts for the 20mm combined palm mount offset (`dx_palm = rh_x - lh_x - 0.020`)
    and `26mm` palm half-widths (`52mm` contact threshold -> `77mm` gantry sep = 5mm clearance),
    plus vertical Z-clearance when hands cross (`dx_palm < 42mm`).
    Returns True when the OSQP shield actively intervened on this tick.
    """
    rh_x = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    lh_x = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tx"]]])
    rh_z = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tz"]]])
    lh_z = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tz"]]])
    dx_now = rh_x - lh_x
    dx_cmd = float(rh._gantry[0] - lh._gantry[0])
    # Fully separated either uncrossed (dx >= trigger_sep_m) or well past crossing (dx <= -0.042m)
    if (dx_now >= trigger_sep_m and dx_cmd >= trigger_sep_m) or abs(rh_z - lh_z) >= z_band_m:
        return False
    if dx_now <= -0.042 and dx_cmd <= -0.042:
        return False

    rh_y = float(rh.data.qpos[rh._joint_q[rh._gantry_map["ty"]]])
    lh_y = float(lh.data.qpos[lh._joint_q[lh._gantry_map["ty"]]])
    q_g = np.array([rh_x, rh_y, rh_z, lh_x, lh_y, lh_z], dtype=float)
    qd_g = np.array(
        [
            float(rh.data.qvel[rh._joint_dof[rh._gantry_map["tx"]]]),
            float(rh.data.qvel[rh._joint_dof[rh._gantry_map["ty"]]]),
            float(rh.data.qvel[rh._joint_dof[rh._gantry_map["tz"]]]),
            float(lh.data.qvel[lh._joint_dof[lh._gantry_map["tx"]]]),
            float(lh.data.qvel[lh._joint_dof[lh._gantry_map["ty"]]]),
            float(lh.data.qvel[lh._joint_dof[lh._gantry_map["tz"]]]),
        ],
        dtype=float,
    )
    qp_servo.prev_q_dot = qd_g.copy()
    q_nom_vel = (np.concatenate([rh._gantry, lh._gantry]) - q_g) / dt

    # True hand crossing (palms already overlapping past side-by-side contact):
    # lift the idle (or higher) hand vertically over the other palm instead of fighting X!
    if min(dx_now, dx_cmd) < 0.056:
        rh_busy = any(rh._active[f] is not None for f in range(1, 6))
        lh_busy = any(lh._active[f] is not None for f in range(1, 6))
        z_clear = max(rh_z, lh_z) + 0.028
        if not rh_busy and lh_busy:
            rh._gantry[2] = max(float(rh._gantry[2]), min(0.145, lh_z + 0.030))
        elif not lh_busy and rh_busy:
            lh._gantry[2] = max(float(lh._gantry[2]), min(0.145, rh_z + 0.030))
        elif rh_z >= lh_z:
            rh._gantry[2] = max(float(rh._gantry[2]), min(0.145, z_clear))
        else:
            lh._gantry[2] = max(float(lh._gantry[2]), min(0.145, z_clear))
        rh._command(rh._gantry, rh._joints)
        lh._command(lh._gantry, lh._joints)
        return True

    # Side-by-side OSQP separation constraint: (rh_x + v_rh_x * dt) - (lh_x + v_lh_x * dt) >= min_sep_m
    A_sep = sparse.csc_matrix(np.array([[dt, 0.0, 0.0, -dt, 0.0, 0.0]]))
    l_sep = np.array([min_sep_m - dx_now])
    u_sep = np.array([np.inf])
    sep_block = ConstraintBlock(A=A_sep, l=l_sep, u=u_sep)
    rstate = RobotState(q=q_g, q_dot=qd_g, J=np.zeros((6, 6)), ee_pos=q_g[:3], ee_rot=np.eye(3))
    v_safe, _ = qp_servo.step(rstate, q_nom_vel, sep_constraints=sep_block)

    rh._gantry[0] = rh_x + float(v_safe[0]) * dt
    lh._gantry[0] = lh_x + float(v_safe[3]) * dt
    rh._command(rh._gantry, rh._joints)
    lh._command(lh._gantry, lh._joints)
    return True
