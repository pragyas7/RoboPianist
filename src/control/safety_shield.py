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
    cross_dist_m: float = 0.085,
    idle_cross_dist_m: float = 0.075,
    soon_window_s: float = 0.06,
) -> Tuple[bool, bool]:
    """Decide whether RH or LH should hover cleanly over the other hand during crossings.

    Returns `(rh_hover, lh_hover)` booleans.
    """
    rh_x = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    lh_x = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tx"]]])
    if (rh_x - lh_x) >= cross_dist_m:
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
    if not rh_busy and not lh_busy and (rh_x - lh_x) < idle_cross_dist_m:
        return True, False
    return False, False


def apply_layer_a_shield(
    rh,
    lh,
    qp_servo: ChordServo,
    dt: float,
    trigger_sep_m: float = 0.074,
    min_sep_m: float = 0.072,
    z_band_m: float = 0.018,
) -> bool:
    """Enforce real-time bimanual palm separation via 1 kHz OSQP velocity projection.

    Returns True when the OSQP shield actively intervened on this tick.
    """
    rh_x = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    lh_x = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tx"]]])
    rh_z = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tz"]]])
    lh_z = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tz"]]])
    if (rh_x - lh_x) >= trigger_sep_m or abs(rh_z - lh_z) >= z_band_m:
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

    # Separation constraint: (rh_x + v_rh_x * dt) - (lh_x + v_lh_x * dt) >= min_sep_m
    A_sep = sparse.csc_matrix(np.array([[dt, 0.0, 0.0, -dt, 0.0, 0.0]]))
    l_sep = np.array([min_sep_m - (rh_x - lh_x)])
    u_sep = np.array([np.inf])
    sep_block = ConstraintBlock(A=A_sep, l=l_sep, u=u_sep)
    rstate = RobotState(q=q_g, q_dot=qd_g, J=np.zeros((6, 6)), ee_pos=q_g[:3], ee_rot=np.eye(3))
    v_safe, _ = qp_servo.step(rstate, q_nom_vel, sep_constraints=sep_block)

    rh._gantry[0] = rh_x + float(v_safe[0]) * dt
    lh._gantry[0] = lh_x + float(v_safe[3]) * dt
    rh._command(rh._gantry, rh._joints)
    lh._command(lh._gantry, lh._joints)
    return True
