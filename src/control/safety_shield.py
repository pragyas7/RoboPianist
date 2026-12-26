"""Bimanual crossing clearance & live 1 kHz OSQP Layer A safety shield.

Extracted from `src/control/player.py` to keep real-time collision avoidance
modular, independently testable, and cleanly separated from finger FSM logic.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import sparse

from src.control.servo import ChordServo, ConstraintBlock, RobotState

# Half-width of the X band (centred on the 20mm palm mount offset) in which the palms overlap:
# 26mm palm half-widths x 2 = 52mm contact, plus a 4mm margin.
X_OVERLAP_HALF_M = 0.056
# Vertical clearance kept between stacked (X-overlapping) hands.
Z_STACK_CLEAR_M = 0.032
# Height above the lower hand that the higher hand is lifted to when both are idle or both busy.
CROSS_LIFT_CLEAR_M = 0.060


def compute_bimanual_hover(
    rh,
    lh,
    t: float,
    cross_dist_m: float = 0.105,
    idle_cross_dist_m: float = 0.092,
    soon_window_s: float = 0.035,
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
    trigger_sep_m: float = 0.086,
    min_sep_m: float = 0.079,
    z_band_m: float = 0.028,
    sep_gamma: float = 60.0,
) -> bool:
    """Enforce real-time bimanual palm separation via 1 kHz OSQP velocity projection.

    Accounts for the 20mm combined palm mount offset (`dx_palm = rh_x - lh_x - 0.020`)
    and `26mm` palm half-widths (`52mm` contact threshold -> `79mm` gantry sep = 7mm clearance),
    plus vertical Z-clearance while holding X separation until vertical clearance is achieved.
    While the palms overlap in X (hands stacked during a crossing), neither hand may close the
    vertical gap below `Z_STACK_CLEAR_M`; an idle lower hand blocking the upper hand's descent
    yields sideways to the nearer non-overlapping side.
    Returns True when the shield intervened on this tick (the OSQP barrier ran or a lift /
    stacked-hands rule changed a gantry command).
    """
    rh_x = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tx"]]])
    lh_x = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tx"]]])
    rh_z = float(rh.data.qpos[rh._joint_q[rh._gantry_map["tz"]]])
    lh_z = float(lh.data.qpos[lh._joint_q[lh._gantry_map["tz"]]])
    dx_now = rh_x - lh_x
    dx_cmd = float(rh._gantry[0] - lh._gantry[0])
    dz_now = rh_z - lh_z
    # Palms overlap in X (contact threshold |dx - 0.020| < 0.052, plus a 4mm margin): the hands
    # are stacked one above the other and must not close their vertical gap.
    x_overlap = (0.020 - X_OVERLAP_HALF_M) < dx_now < (0.020 + X_OVERLAP_HALF_M)
    if not x_overlap:
        # Fully separated either uncrossed (dx >= trigger_sep_m), vertically cleared, or well past crossing
        if (dx_now >= trigger_sep_m and dx_cmd >= trigger_sep_m) or abs(dz_now) >= z_band_m:
            return False
        if dx_now <= -0.045 and dx_cmd <= -0.045:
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
    cmd_before = np.concatenate([rh._gantry, lh._gantry])
    qp_ran = False

    # Pre-emptively lift the idle (or higher) hand vertically when crossing begins (< 68mm),
    # AND keep enforcing X-separation below until vertical clearance (z_band_m) is actually reached!
    if min(dx_now, dx_cmd) < 0.068:
        rh_busy = any(rh._active[f] is not None for f in range(1, 6))
        lh_busy = any(lh._active[f] is not None for f in range(1, 6))
        # Anchored to the lower hand (a target relative to the higher hand's own height would ratchet
        # it upward every tick toward the gantry ceiling)
        z_clear = min(rh_z, lh_z) + CROSS_LIFT_CLEAR_M
        if not rh_busy and lh_busy:
            rh._gantry[2] = max(float(rh._gantry[2]), min(0.150, lh_z + 0.034))
        elif not lh_busy and rh_busy:
            lh._gantry[2] = max(float(lh._gantry[2]), min(0.150, rh_z + 0.034))
        elif rh_z >= lh_z:
            rh._gantry[2] = max(float(rh._gantry[2]), min(0.150, z_clear))
        else:
            lh._gantry[2] = max(float(lh._gantry[2]), min(0.150, z_clear))

    # Stacked hands: neither may close the vertical gap (the upper hand may not descend onto, and
    # the lower hand may not rise into, the other palm) until X separation is restored. If the
    # upper hand is being held off a descent by an idle lower hand, the lower hand yields
    # sideways to the nearer non-overlapping side.
    gap = abs(dz_now)
    if x_overlap and gap >= 0.003:
        upper, lower = (rh, lh) if dz_now > 0 else (lh, rh)
        z_up = max(rh_z, lh_z)
        z_low = min(rh_z, lh_z)
        # Restore full clearance by raising the upper hand (never ratchet the gap down), and never
        # let the lower hand rise into it (the lower hand is not pushed down: it may be pressing keys).
        floor_up = z_low + Z_STACK_CLEAR_M
        wants_down = float(upper._gantry[2]) < floor_up - 1e-4
        upper._gantry[2] = max(float(upper._gantry[2]), floor_up)
        lower._gantry[2] = min(float(lower._gantry[2]), max(z_low, z_up - Z_STACK_CLEAR_M))
        lower_busy = any(lower._active[f] is not None for f in range(1, 6))
        if wants_down and not lower_busy:
            # Exit separations in dx = rh_x - lh_x on either side of the overlap band
            exits = (0.020 + X_OVERLAP_HALF_M + 0.003, 0.020 - X_OVERLAP_HALF_M - 0.003)
            if lower is lh:
                targets = [rh_x - e for e in exits]
                low_x = lh_x
            else:
                targets = [lh_x + e for e in exits]
                low_x = rh_x
            lower._gantry[0] = min(targets, key=lambda x: abs(x - low_x))

    # Side-by-side OSQP separation barrier while palms are within the same vertical band, in
    # velocity units so the quadratic slack penalty dominates nominal tracking:
    #   v_rh_x - v_lh_x >= sep_gamma * (min_sep_m - dx)
    # (approach slows exponentially toward min_sep_m; inside it, the hands are pushed apart).
    if dx_now >= 0.015 and gap < z_band_m:
        # Nominal velocity from the commands as adjusted above (keeps a lower hand's sideways yield)
        q_nom_vel = (np.concatenate([rh._gantry, lh._gantry]) - q_g) / dt
        A_sep = sparse.csc_matrix(np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]]))
        l_sep = np.array([sep_gamma * (min_sep_m - dx_now)])
        u_sep = np.array([np.inf])
        sep_block = ConstraintBlock(A=A_sep, l=l_sep, u=u_sep)
        rstate = RobotState(q=q_g, q_dot=qd_g, J=np.zeros((6, 6)), ee_pos=q_g[:3], ee_rot=np.eye(3))
        v_safe, _ = qp_servo.step(rstate, q_nom_vel, sep_constraints=sep_block)
        qp_ran = True
        rh._gantry[0] = rh_x + float(v_safe[0]) * dt
        lh._gantry[0] = lh_x + float(v_safe[3]) * dt

    rh._command(rh._gantry, rh._joints)
    lh._command(lh._gantry, lh._joints)
    return qp_ran or not np.array_equal(cmd_before, np.concatenate([rh._gantry, lh._gantry]))
