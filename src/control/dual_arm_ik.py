"""Whole-body 62-DOF SE(3) OSQP IK & Concert Player for Dual 7-DOF Arms + Articulated Shadow Hands.

Maps bimanual piano trajectories onto two 7-DOF KUKA-class serial manipulators
mounted with two articulated 24-DOF Shadow Hands (`assets/scene_dual_arm.xml`:
62 robot DOFs, 54 actuators, 10 fingertip tactile sensors, physical RH<->LH palm
collisions, and physical same-hand inter-finger collision capsules):

1. `DualArmWholeBodyController`:
   - Full 6-DOF SE(3) (position + level-palm orientation) or 3-DOF translational
     14-DOF OSQP differential IK using exact MuJoCo `mj_jacSite` Jacobians.
   - Enforces joint limits, joint velocity limits, inter-wrist separation, and
     inter-elbow separation constraints via active-set KKT / OSQP projection.
2. `DualArmConcertPlayer`:
   - Plays complete MusicXML / MIDI pieces end-to-end on the true 62-DOF hardware
     scene under full Earth gravity (`-9.81 m/s²`) with 62-DOF RNE gravity comp,
     live closed-loop finger FSM feedback from real 62-DOF wrist/finger/key states,
     and full robotics + musical telemetry (20 Hz F1, ±50ms Onset F1, wrist/ori
     RMS, elbow/wrist separation, palm & same-hand inter-finger contact tracking).
"""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np
import osqp
from scipy import sparse

from src.control.gantry_planner import (
    ScheduledNote,
    estimate_sustain_pedal,
    plan_sustain_pedal_schedule,
    schedule_notes,
)
from src.control.ik import KEY_DOWN, TY_NOMINAL, TZ_HOVER
from src.control.player import HandPlayer, PlayResult, calibrate_physical_velocity, record_strike_velocity
from src.control.safety_shield import compute_bimanual_hover


@dataclass
class DualArmTrackResult:
    steps: int
    rh_rms_mm: float
    lh_rms_mm: float
    rh_max_mm: float
    lh_max_mm: float
    min_ee_separation_mm: float
    joint_limit_violations: int


@dataclass
class DualArmConcertResult:
    """Combined musical + 62-DOF hardware robotics telemetry from a dual-arm concert run."""

    play: PlayResult
    rh_wrist_rms_mm: float
    lh_wrist_rms_mm: float
    rh_ori_rms_deg: float
    lh_ori_rms_deg: float
    min_wrist_sep_mm: float
    min_elbow_sep_mm: float
    joint_limit_violations: int
    inter_finger_contact_steps: int
    qp_active_steps: int
    total_steps: int


def _rot_err_to_identity(R: np.ndarray) -> np.ndarray:
    """3-vector angular velocity direction driving current rotation `R` -> `I` (`0.5 * sum_i R[:,i] x e_i`)."""
    return 0.5 * np.array(
        [
            R[1, 2] - R[2, 1],
            R[2, 0] - R[0, 2],
            R[0, 1] - R[1, 0],
        ],
        dtype=float,
    )


def _rot_err_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((float(np.trace(R)) - 1.0) * 0.5, -1.0, 1.0))))


class DualArmWholeBodyController:
    """14-DOF SE(3) OSQP differential IK tracker for dual 7-DOF piano robot arms (62-DOF scene)."""

    def __init__(self, scene_path: Optional[str] = None) -> None:
        if scene_path is None:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            scene_path = os.path.join(repo_root, "assets", "scene_dual_arm.xml")
        self.scene_path = scene_path
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)

        self.rh_joints = [f"rh_j{i}" for i in range(1, 8)]
        self.lh_joints = [f"lh_j{i}" for i in range(1, 8)]
        self.all_joints = self.rh_joints + self.lh_joints

        self.q_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in self.all_joints
        ]
        self.dof_adrs = [
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in self.all_joints
        ]
        self.act_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"a_{jn}"))
            for jn in self.all_joints
        ]
        self.q_min = np.array([
            float(self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)][0])
            for jn in self.all_joints
        ])
        self.q_max = np.array([
            float(self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)][1])
            for jn in self.all_joints
        ])
        self.q_nominal = np.array([
            0.0, -0.45, 0.0, -0.85, 0.0, 0.40, 0.0,
            0.0, -0.45, 0.0, -0.85, 0.0, 0.40, 0.0,
        ], dtype=float)

        self.rh_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rh_ee_site")
        self.lh_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "lh_ee_site")
        self.rh_link7_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rh_link7")
        self.lh_link7_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "lh_link7")
        self.rh_elbow_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rh_elbow_site")
        self.lh_elbow_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "lh_elbow_site")

        # All non-piano robot DOFs (14 arm + 48 mounted Shadow Hand = 62 DOFs) for RNE gravity comp
        piano_dofs = {
            int(self.model.jnt_dofadr[i])
            for i in range(self.model.njnt)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").startswith("k")
            or (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or "") == "sustain_pedal"
        }
        self.robot_dofs = np.array([d for d in range(self.model.nv) if d not in piano_dofs], dtype=int)
        self._jacp_r = np.zeros((3, self.model.nv))
        self._jacr_r = np.zeros((3, self.model.nv))
        self._jacp_l = np.zeros((3, self.model.nv))
        self._jacr_l = np.zeros((3, self.model.nv))
        self._jacp_er = np.zeros((3, self.model.nv))
        self._jacp_el = np.zeros((3, self.model.nv))
        self.last_qp_active = False
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for idx, qadr in enumerate(self.q_adrs):
            self.data.qpos[qadr] = self.q_nominal[idx]
            self.data.ctrl[self.act_ids[idx]] = self.q_nominal[idx]
        mujoco.mj_forward(self.model, self.data)

    def _ee_pos(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self.rh_site_id].copy(),
            self.data.site_xpos[self.lh_site_id].copy(),
        )

    def _ee_rot(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.data.xmat[self.rh_link7_id].reshape(3, 3).copy(),
            self.data.xmat[self.lh_link7_id].reshape(3, 3).copy(),
        )

    def _elbow_pos(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.rh_elbow_id >= 0 and self.lh_elbow_id >= 0:
            return (
                self.data.site_xpos[self.rh_elbow_id].copy(),
                self.data.site_xpos[self.lh_elbow_id].copy(),
            )
        return self._ee_pos()

    def solve_ik_step(
        self,
        rh_target: np.ndarray,
        lh_target: np.ndarray,
        dt: float = 0.002,
        kp_pos: float = 45.0,
        kp_rot: float = 35.0,
        track_orientation: bool = False,
        w_ori: float = 0.45,
        min_sep_x: float = 0.078,
        min_elbow_sep_x: float = 0.10,
        max_qdot: float = 8.0,
        rh_vel_ff: Optional[np.ndarray] = None,
        lh_vel_ff: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve 14-DOF SE(3) or R^3 OSQP differential IK for joint velocities `q_dot`."""
        mujoco.mj_jacSite(self.model, self.data, self._jacp_r, self._jacr_r if track_orientation else None, self.rh_site_id)
        mujoco.mj_jacSite(self.model, self.data, self._jacp_l, self._jacr_l if track_orientation else None, self.lh_site_id)

        J_pr = self._jacp_r[:, self.dof_adrs]  # (3, 14)
        J_pl = self._jacp_l[:, self.dof_adrs]  # (3, 14)

        p_r, p_l = self._ee_pos()
        vr_ff = np.zeros(3) if rh_vel_ff is None else np.asarray(rh_vel_ff, dtype=float)
        vl_ff = np.zeros(3) if lh_vel_ff is None else np.asarray(lh_vel_ff, dtype=float)
        v_pr = kp_pos * (np.asarray(rh_target, dtype=float) - p_r) + vr_ff
        v_pl = kp_pos * (np.asarray(lh_target, dtype=float) - p_l) + vl_ff

        if track_orientation:
            R_r, R_l = self._ee_rot()
            J_rr = self._jacr_r[:, self.dof_adrs] * float(w_ori)
            J_rl = self._jacr_l[:, self.dof_adrs] * float(w_ori)
            v_rr = kp_rot * _rot_err_to_identity(R_r) * float(w_ori)
            v_rl = kp_rot * _rot_err_to_identity(R_l) * float(w_ori)
            J = np.vstack([J_pr, J_rr, J_pl, J_rl])   # (12, 14)
            v_des = np.concatenate([v_pr, v_rr, v_pl, v_rl])
        else:
            J = np.vstack([J_pr, J_pl])               # (6, 14)
            v_des = np.concatenate([v_pr, v_pl])

        q_cur = np.array([float(self.data.qpos[qa]) for qa in self.q_adrs])
        w_task = 250.0
        w_reg = 0.06
        w_post = 0.03
        qd_post = 2.0 * (self.q_nominal - q_cur)

        H = w_task * (J.T @ J) + (w_reg + w_post) * np.eye(14)
        rhs = w_task * (J.T @ v_des) + w_post * qd_post

        # Constraints:
        # 1) Joint position + velocity bounds
        lo_qd = np.maximum(-max_qdot, (self.q_min - q_cur) / max(dt, 1e-4))
        hi_qd = np.minimum(max_qdot, (self.q_max - q_cur) / max(dt, 1e-4))

        # 2) Inter-wrist separation (only active when hands are within same height band)
        enforce_wrist_sep = abs(float(p_r[2] - p_l[2])) < 0.028
        a_rows = [np.eye(14)]
        l_rows = [lo_qd]
        u_rows = [hi_qd]

        a_sep_w = ((J_pr[0, :] - J_pl[0, :]) * dt).reshape(1, 14)
        l_sep_w = np.array([min_sep_x - float(p_r[0] - p_l[0])]) if enforce_wrist_sep else np.array([-np.inf])
        if enforce_wrist_sep:
            a_rows.append(a_sep_w)
            l_rows.append(l_sep_w)
            u_rows.append(np.array([np.inf]))

        # 3) Inter-elbow separation
        has_elbows = self.rh_elbow_id >= 0 and self.lh_elbow_id >= 0
        if has_elbows:
            mujoco.mj_jacSite(self.model, self.data, self._jacp_er, None, self.rh_elbow_id)
            mujoco.mj_jacSite(self.model, self.data, self._jacp_el, None, self.lh_elbow_id)
            e_r, e_l = self._elbow_pos()
            a_sep_e = ((self._jacp_er[0, self.dof_adrs] - self._jacp_el[0, self.dof_adrs]) * dt).reshape(1, 14)
            l_sep_e = np.array([min_elbow_sep_x - float(e_r[0] - e_l[0])])
            a_rows.append(a_sep_e)
            l_rows.append(l_sep_e)
            u_rows.append(np.array([np.inf]))

        # Exact KKT fast-path: if the unconstrained minimizer strictly satisfies all
        # box + wrist/elbow separation constraints, it IS the exact OSQP global optimum!
        qd_unc = np.linalg.solve(H, rhs)
        box_ok = bool(np.all(qd_unc >= lo_qd - 1e-6) and np.all(qd_unc <= hi_qd + 1e-6))
        w_ok = (not enforce_wrist_sep) or bool((a_sep_w @ qd_unc)[0] >= l_sep_w[0] - 1e-6)
        e_ok = (not has_elbows) or bool((a_sep_e @ qd_unc)[0] >= l_sep_e[0] - 1e-6)
        if box_ok and w_ok and e_ok:
            self.last_qp_active = False
            return np.clip(qd_unc, lo_qd, hi_qd)

        # Active constraint hit -> solve exact convex QP via OSQP
        self.last_qp_active = True
        P = 2.0 * H
        q_lin = -2.0 * rhs
        A = sparse.csc_matrix(np.vstack(a_rows))
        l = np.concatenate(l_rows)
        u = np.concatenate(u_rows)

        prob = osqp.OSQP()
        prob.setup(
            P=sparse.csc_matrix(0.5 * (P + P.T)),
            q=q_lin,
            A=A,
            l=l,
            u=u,
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=200,
        )
        res = prob.solve()
        if res.x is None or res.info.status_val not in (1, 2):
            return np.clip(qd_unc, lo_qd, hi_qd)
        return np.clip(np.asarray(res.x, dtype=float), lo_qd, hi_qd)

    def warm_start_pose(
        self,
        rh_target: np.ndarray,
        lh_target: np.ndarray,
        track_orientation: bool = True,
        iters: int = 80,
    ) -> np.ndarray:
        """Converge 14 arm joints cleanly onto initial `(rh_target, lh_target)` SE(3) pose."""
        for _ in range(iters):
            qd = self.solve_ik_step(
                rh_target,
                lh_target,
                dt=0.02,
                kp_pos=35.0,
                kp_rot=35.0,
                track_orientation=track_orientation,
                max_qdot=8.0,
            )
            for idx, qadr in enumerate(self.q_adrs):
                self.data.qpos[qadr] = float(
                    np.clip(self.data.qpos[qadr] + qd[idx] * 0.02, self.q_min[idx], self.q_max[idx])
                )
            mujoco.mj_forward(self.model, self.data)
            p_r, p_l = self._ee_pos()
            if (
                np.linalg.norm(p_r - rh_target) < 4e-4
                and np.linalg.norm(p_l - lh_target) < 4e-4
                and (not track_orientation or max(_rot_err_deg(self._ee_rot()[0]), _rot_err_deg(self._ee_rot()[1])) < 0.3)
            ):
                break
        q_cmd = np.array([float(self.data.qpos[qa]) for qa in self.q_adrs])
        for idx, aid in enumerate(self.act_ids):
            self.data.ctrl[aid] = q_cmd[idx]
        return q_cmd

    def track_waypoints(
        self,
        rh_targets: Sequence[np.ndarray],
        lh_targets: Sequence[np.ndarray],
        steps_per_waypoint: int = 80,
        track_orientation: bool = False,
    ) -> DualArmTrackResult:
        """Track a sequence of bimanual 3D wrist waypoints with gravity comp + OSQP IK."""
        self.reset()
        dt = float(self.model.opt.timestep)
        q_cmd = self.warm_start_pose(rh_targets[0], lh_targets[0], track_orientation=track_orientation)

        rh_errs: List[float] = []
        lh_errs: List[float] = []
        min_sep = float("inf")
        violations = 0
        total_steps = 0

        for i in range(len(rh_targets)):
            r0 = np.asarray(rh_targets[max(0, i - 1)], dtype=float)
            r1 = np.asarray(rh_targets[i], dtype=float)
            l0 = np.asarray(lh_targets[max(0, i - 1)], dtype=float)
            l1 = np.asarray(lh_targets[i], dtype=float)
            seg_dur = max(dt, steps_per_waypoint * dt)
            vr_ff = (r1 - r0) / seg_dur
            vl_ff = (l1 - l0) / seg_dur
            for s in range(steps_per_waypoint):
                alpha = (s + 1) / float(steps_per_waypoint)
                rt = (1.0 - alpha) * r0 + alpha * r1
                lt = (1.0 - alpha) * l0 + alpha * l1

                qd = self.solve_ik_step(
                    rt,
                    lt,
                    dt=dt,
                    kp_pos=60.0,
                    track_orientation=track_orientation,
                    rh_vel_ff=vr_ff,
                    lh_vel_ff=vl_ff,
                )
                q_cmd = np.clip(q_cmd + qd * dt, self.q_min, self.q_max)
                for idx, aid in enumerate(self.act_ids):
                    self.data.ctrl[aid] = q_cmd[idx]
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[self.robot_dofs] = self.data.qfrc_bias[self.robot_dofs]
                mujoco.mj_step(self.model, self.data)

                p_r, p_l = self._ee_pos()
                if s >= steps_per_waypoint // 2:
                    rh_errs.append(float(np.linalg.norm(p_r - rt)) * 1000.0)
                    lh_errs.append(float(np.linalg.norm(p_l - lt)) * 1000.0)
                min_sep = min(min_sep, float(p_r[0] - p_l[0]) * 1000.0)
                for idx, qadr in enumerate(self.q_adrs):
                    q_val = float(self.data.qpos[qadr])
                    if q_val < self.q_min[idx] - 1e-3 or q_val > self.q_max[idx] + 1e-3:
                        violations += 1
                total_steps += 1

        return DualArmTrackResult(
            steps=total_steps,
            rh_rms_mm=float(np.sqrt(np.mean(np.square(rh_errs)))) if rh_errs else 0.0,
            lh_rms_mm=float(np.sqrt(np.mean(np.square(lh_errs)))) if lh_errs else 0.0,
            rh_max_mm=float(np.max(rh_errs)) if rh_errs else 0.0,
            lh_max_mm=float(np.max(lh_errs)) if lh_errs else 0.0,
            min_ee_separation_mm=min_sep,
            joint_limit_violations=violations,
        )


class DualArmConcertPlayer:
    """Executes full MusicXML / MIDI piano concerts on the true 62-DOF Dual-Arm + Shadow Hand robot.

    Combines:
      - `DualArmWholeBodyController` (14-DOF SE(3) OSQP arm IK + 62-DOF RNE gravity comp)
      - Kinematics-grounded Shadow Hand finger IK & 500 Hz closed-loop per-finger FSM
        reading real 62-DOF wrist positions, finger angles, and piano key depressions.
      - Active physical RH<->LH palm collision & same-hand inter-finger (`fcol`) monitoring.
    """

    # Exact rigid offset from virtual gantry origin (scene_shadow.xml) to wrist site (scene_dual_arm.xml)
    # Predictive strike trigger tuning for arm-driven wrists, which decelerate into their targets
    # more slowly than the gantry (the gantry defaults added strays on the dual-arm Revolutionary)
    PREDICT_ETA_SAFETY = 3.5
    PREDICT_CONTACT_TOL_M = 0.0015
    RH_GANTRY_TO_WRIST = np.array([-0.010, 0.213, 0.0], dtype=float)
    # Idle-hand parking: default x, clearance beyond the playing hand's planned range, and the
    # reachable bounds (arm bases sit at x = 0.38 / 0.92; keys span x ~= 0.10-1.29).
    IDLE_PARK_RH_X = 1.05
    IDLE_PARK_LH_X = 0.25
    IDLE_PARK_MARGIN_M = 0.22
    IDLE_PARK_MIN_X = -0.25
    IDLE_PARK_MAX_X = 1.55
    LH_GANTRY_TO_WRIST = np.array([+0.010, 0.213, 0.0], dtype=float)

    def __init__(self, scene_path: Optional[str] = None, hinged: bool = False) -> None:
        if scene_path is None and hinged:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            scene_path = os.path.join(repo_root, "assets", "scene_dual_arm_hinged.xml")
        self.arm_ctrl = DualArmWholeBodyController(scene_path=scene_path)
        self.model = self.arm_ctrl.model
        self.data = self.arm_ctrl.data

        # Stiffen mounted Shadow Hand fingers & wrists and counterweight keys under -9.81 m/s^2
        self._stiffen_hands()
        self._counterweight_keys_for_gravity()

        # Reference Shadow Hand kinematic/FSM planner (read-only physics; synced live from 62-DOF data!)
        self.ref_player = HandPlayer()
        for ref_arm in (self.ref_player.rh, self.ref_player.lh):
            if ref_arm is not None:
                ref_arm.predict_eta_safety = self.PREDICT_ETA_SAFETY
                ref_arm.predict_contact_tol = self.PREDICT_CONTACT_TOL_M

        # Build fast joint/actuator/key/sensor index maps on the real 62-DOF model
        self._key_q: Dict[int, int] = {}
        self._key_dof: Dict[int, int] = {}
        self._key_scale: Dict[int, float] = {}
        for midi in range(21, 109):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid >= 0:
                self._key_q[midi] = int(self.model.jnt_qposadr[jid])
                self._key_dof[midi] = int(self.model.jnt_dofadr[jid])
                if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_HINGE):
                    max_q = float(self.model.jnt_range[jid][1])
                    self._key_scale[midi] = (0.012 / max_q) if max_q > 1e-6 else 1.0
                else:
                    self._key_scale[midi] = 1.0

        # Physical 1-DOF CC64 sustain pedal actuator + joint
        ped_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
        self._sustain_qadr: int = int(self.model.jnt_qposadr[ped_jid]) if ped_jid >= 0 else -1
        self._sustain_aid: int = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "A_sustain_pedal")

        self._hand_q_map: List[Tuple[int, int]] = []  # (real_qadr, ref_qadr)
        for jn, ref_qadr in list(self.ref_player.rh._joint_q.items()) + (
            list(self.ref_player.lh._joint_q.items()) if self.ref_player.lh is not None else []
        ):
            if jn.startswith(("rh_", "lh_")):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    self._hand_q_map.append((int(self.model.jnt_qposadr[jid]), ref_qadr))

        self._hand_act_map: List[Tuple[int, int]] = []  # (real_aid, ref_aid)
        for aid in range(self.model.nu):
            aname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if aname.startswith(("rh_A_", "lh_A_")):
                ref_aid = mujoco.mj_name2id(self.ref_player.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if ref_aid >= 0:
                    self._hand_act_map.append((aid, ref_aid))

        self._rh_palm_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rh_palm_col")
        self._lh_palm_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lh_palm_col")
        self._fcol_gids: Set[int] = {
            gid
            for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").endswith("_fcol")
        }
        self._touch_sensors: Dict[str, int] = {}
        for side in ("rh", "lh"):
            for f in range(1, 6):
                sname = f"{side}_touch_{f}"
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
                if sid >= 0:
                    self._touch_sensors[sname] = int(self.model.sensor_adr[sid])

    def _stiffen_hands(self) -> None:
        for aid in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if not name.startswith(("rh_A_", "lh_A_")):
                continue
            if "WRJ" in name:
                self.model.actuator_gainprm[aid, 0] = 450.0
                self.model.actuator_biasprm[aid, 1] = -450.0
                self.model.actuator_biasprm[aid, 2] = -22.0
                self.model.actuator_forcerange[aid] = np.array([-100.0, 100.0])
            else:
                self.model.actuator_gainprm[aid, 0] = 105.0
                self.model.actuator_biasprm[aid, 1] = -105.0
                self.model.actuator_biasprm[aid, 2] = -1.6
                self.model.actuator_forcerange[aid] = np.array([-38.0, 38.0])

    def _counterweight_keys_for_gravity(self) -> None:
        gz = float(self.model.opt.gravity[2])
        if abs(gz) < 1e-6:
            return
        for midi in range(21, 109):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid < 0:
                continue
            stiff = float(self.model.jnt_stiffness[jid])
            if stiff <= 0.0:
                continue
            body = int(self.model.jnt_bodyid[jid])
            mass = float(self.model.body_mass[body])
            qadr = int(self.model.jnt_qposadr[jid])
            jtype = int(self.model.jnt_type[jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                self.model.qpos_spring[qadr] = -(mass * abs(gz)) / stiff
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                r_com = abs(float(self.model.jnt_pos[jid][1]))
                self.model.qpos_spring[qadr] = -(mass * abs(gz) * r_com) / stiff

    def _sync_real_state_to_ref(self) -> None:
        """Copy live physical 62-DOF wrist poses, finger angles, and key depths to ref FSM."""
        p_r, p_l = self.arm_ctrl._ee_pos()
        rh_g = p_r - self.RH_GANTRY_TO_WRIST
        lh_g = p_l - self.LH_GANTRY_TO_WRIST
        rd = self.ref_player.data

        for i, ax in enumerate(("tx", "ty", "tz")):
            rd.qpos[self.ref_player.rh._joint_q[self.ref_player.rh._gantry_map[ax]]] = rh_g[i]
            if self.ref_player.lh is not None:
                rd.qpos[self.ref_player.lh._joint_q[self.ref_player.lh._gantry_map[ax]]] = lh_g[i]

        for real_q, ref_q in self._hand_q_map:
            rd.qpos[ref_q] = self.data.qpos[real_q]
        for midi, real_kq in self._key_q.items():
            ref_kq = self.ref_player._key_q.get(midi)
            if ref_kq is not None:
                rd.qpos[ref_kq] = self.data.qpos[real_kq] * self._key_scale.get(midi, 1.0)

        mujoco.mj_kinematics(self.ref_player.model, rd)

    def _sync_hand_gains_and_ctrl(self) -> None:
        """Mirror per-finger strike/hold impedance & 40 Shadow Hand actuator commands to 62-DOF model."""
        rm = self.ref_player.model
        rd = self.ref_player.data
        for real_aid, ref_aid in self._hand_act_map:
            self.model.actuator_gainprm[real_aid, 0] = rm.actuator_gainprm[ref_aid, 0]
            self.model.actuator_biasprm[real_aid, 1] = rm.actuator_biasprm[ref_aid, 1]
            self.model.actuator_biasprm[real_aid, 2] = rm.actuator_biasprm[ref_aid, 2]
            self.data.ctrl[real_aid] = rd.ctrl[ref_aid]

    def _open_viewer(self, enabled: bool):
        if not enabled:
            return nullcontext(None)
        import mujoco.viewer

        return mujoco.viewer.launch_passive(self.model, self.data)

    def play(
        self,
        events: Sequence[dict],
        hands: str = "both",
        on_step=None,
        pedal_intervals: Optional[Sequence[Tuple[float, float]]] = None,
        viewer: bool = False,
        realtime: bool = False,
        max_qdot: float = 28.0,
        hw_w_ori: float = 0.45,
        hw_ref_window: float = 0.14,
        hw_cmd_lead_s: float = 0.012,
        hw_leap_lift_m: float = 0.025,
        hw_leap_gain: float = 0.5,
        hw_leap_dx_m: float = 0.015,
    ) -> DualArmConcertResult:
        """Play events end-to-end on the true 62-DOF dual-arm + Shadow Hand MuJoCo scene.

        When `max_qdot <= 6.0` (KUKA iiwa-class hardware limits), the arm joints track a
        velocity-bounded reference integrator: `hw_ref_window` (rad) bounds how far the
        reference may run ahead of the measured joints (anti-windup), `hw_cmd_lead_s` adds a
        velocity feedforward lead to the PD setpoint, and `hw_w_ori` is the palm-orientation
        task weight. Lookahead leap smoothing raises each wrist target by
        `min(hw_leap_lift_m, hw_leap_gain * (|dx| - hw_leap_dx_m))` while its remaining lateral
        travel `|dx|` exceeds `hw_leap_dx_m`, so speed-limited arms arc over the keys during
        leaps instead of dragging fingertips across them, and land at press height.
        """
        use_rh = hands in ("right", "both")
        use_lh = hands in ("left", "both") and self.ref_player.lh is not None
        rh_notes = schedule_notes(events, staff=1) if use_rh else []
        lh_notes = schedule_notes(events, staff=2) if use_lh else []

        mujoco.mj_resetData(self.ref_player.model, self.ref_player.data)
        self.arm_ctrl.reset()

        active_arms = []
        durations: List[float] = []
        # An idle hand parks beyond the playing hand's planned lateral range (not at a fixed x
        # over the keys), so a one-handed piece never sweeps the playing hand into it.
        planned_tx: List[float] = []
        if rh_notes:
            fitted_r, dr = self.ref_player.rh.init_run(rh_notes)
            planned_tx.extend(p.tx for _, _, p in fitted_r)
            self.ref_player.rh.write_initial_state()
            active_arms.append(self.ref_player.rh)
            durations.append(dr)

        if lh_notes and self.ref_player.lh is not None:
            fitted_l, dl = self.ref_player.lh.init_run(lh_notes)
            planned_tx.extend(p.tx for _, _, p in fitted_l)
            self.ref_player.lh.write_initial_state()
            active_arms.append(self.ref_player.lh)
            durations.append(dl)
        elif self.ref_player.lh is not None:
            park_l = min(self.IDLE_PARK_LH_X, min(planned_tx, default=1.0) - self.IDLE_PARK_MARGIN_M)
            self.ref_player.lh._gantry = np.array(
                [max(park_l, self.IDLE_PARK_MIN_X), TY_NOMINAL, TZ_HOVER], dtype=float
            )
            self.ref_player.lh._joints = self.ref_player.lh._idle_joints()
            self.ref_player.lh.write_initial_state()

        if not rh_notes:
            park_r = max(self.IDLE_PARK_RH_X, max(planned_tx, default=0.0) + self.IDLE_PARK_MARGIN_M)
            self.ref_player.rh._gantry = np.array(
                [min(park_r, self.IDLE_PARK_MAX_X), TY_NOMINAL, TZ_HOVER], dtype=float
            )
            self.ref_player.rh._joints = self.ref_player.rh._idle_joints()
            self.ref_player.rh.write_initial_state()

        if not active_arms:
            raise RuntimeError(f"No notes to play for hands={hands!r}")

        # Warm-start all 14 KUKA arm joints directly onto the opening SE(3) wrist poses
        rh_w0 = self.ref_player.rh._gantry + self.RH_GANTRY_TO_WRIST
        lh_w0 = (
            self.ref_player.lh._gantry + self.LH_GANTRY_TO_WRIST
            if self.ref_player.lh is not None
            else np.array([0.25, TY_NOMINAL + 0.213, TZ_HOVER], dtype=float)
        )
        q_arm_cmd = self.arm_ctrl.warm_start_pose(rh_w0, lh_w0, track_orientation=True, iters=100)

        # Initialize the 48 Shadow Hand finger joints & actuators on the real 62-DOF model
        for real_q, ref_q in self._hand_q_map:
            self.data.qpos[real_q] = self.ref_player.data.qpos[ref_q]
        self._sync_hand_gains_and_ctrl()
        mujoco.mj_forward(self.model, self.data)

        duration = max(durations)
        dt = float(self.model.opt.timestep)
        frame_stride = max(1, int(round(0.05 / dt)))  # 20 Hz official RoboPianist frame grid

        used_events = [
            e
            for e in events
            if (use_rh and int(e.get("staff", 1)) == 1) or (use_lh and int(e.get("staff", 1)) == 2)
        ]
        planned_flat: List[ScheduledNote] = []
        for arm in active_arms:
            for cl, _, _ in arm._fitted:
                planned_flat.extend(cl)
        planned_pedal = plan_sustain_pedal_schedule(
            used_events, planned_flat, duration, explicit_pedal=pedal_intervals
        )
        ped_idx = 0
        ped_lead = 0.020

        peaks = {midi: 0.0 for midi in self._key_q}
        key_peak_vel = {midi: 0.0 for midi in self._key_q}
        held_down: Set[int] = set()
        sustain_latched: Set[int] = set()
        strikes: List[Tuple[float, int]] = []
        open_presses: Dict[int, Tuple[float, int, int]] = {}
        strike_events: List[Tuple[float, int, int, float]] = []
        phys_strike_events: List[Tuple[float, int, int, float]] = []
        key_roll_frames: List[np.ndarray] = []
        sounding_roll_frames: List[np.ndarray] = []
        pedal_roll_frames: List[bool] = []
        phys_pedal_intervals: List[Tuple[float, float]] = []
        phys_ped_open: Optional[float] = None
        tactile_peaks: Dict[str, float] = {k: 0.0 for k in self._touch_sensors}

        rh_pos_errs: List[float] = []
        lh_pos_errs: List[float] = []
        rh_ori_errs: List[float] = []
        lh_ori_errs: List[float] = []
        min_wrist_sep = float("inf")
        min_elbow_sep = float("inf")
        joint_violations = 0
        palm_collisions = 0
        inter_finger_steps = 0
        qp_active_steps = 0

        prev_rh_w = rh_w0.copy()
        prev_lh_w = lh_w0.copy()
        q_arm_ref = q_arm_cmd.copy()
        hw_limited = float(max_qdot) <= 6.0

        def _planned_vel_and_finger(midi: int) -> Tuple[int, bool]:
            for arm in active_arms:
                for f in range(1, 6):
                    act = arm._active[f]
                    if act is not None and act.note.pitch == midi:
                        return int(act.note.velocity), (f == 1)
            return 80, False

        step_idx = 0
        t = 0.0
        wall0 = time.perf_counter()
        with self._open_viewer(viewer) as view:
            if view is not None:
                view.cam.lookat[:] = [0.64, -0.10, 0.06]
                view.cam.distance = 1.25
                view.cam.azimuth = 112.0
                view.cam.elevation = -28.0
                view.sync()

            while t < duration and (view is None or view.is_running()):
                # 1) Feed live physical 62-DOF wrist/finger/key state into finger FSM
                self._sync_real_state_to_ref()

                rh_hover, lh_hover = (False, False)
                if len(active_arms) == 2 and self.ref_player.lh is not None:
                    rh_hover, lh_hover = compute_bimanual_hover(self.ref_player.rh, self.ref_player.lh, t)

                for arm in active_arms:
                    pref_h = rh_hover if arm is self.ref_player.rh else lh_hover
                    arm.step_control(t, dt, prefer_hover=pref_h)

                # 2) Compute desired 3D wrist targets & feedforward velocities
                rh_w_des = self.ref_player.rh._gantry + self.RH_GANTRY_TO_WRIST
                lh_w_des = (
                    self.ref_player.lh._gantry + self.LH_GANTRY_TO_WRIST
                    if self.ref_player.lh is not None
                    else prev_lh_w
                )
                if hw_limited and hw_leap_lift_m > 0.0:
                    # Copy: lh_w_des aliases prev_lh_w when there is no LH reference arm
                    rh_w_des = rh_w_des.copy()
                    lh_w_des = lh_w_des.copy()
                    rh_ee, lh_ee = self.arm_ctrl._ee_pos()
                    for w_des, ee in ((rh_w_des, rh_ee), (lh_w_des, lh_ee)):
                        lat = abs(float(w_des[0]) - float(ee[0]))
                        if lat > hw_leap_dx_m:
                            w_des[2] += min(hw_leap_lift_m, hw_leap_gain * (lat - hw_leap_dx_m))
                vr_ff = np.clip((rh_w_des - prev_rh_w) / dt, -12.0, 12.0)
                vl_ff = np.clip((lh_w_des - prev_lh_w) / dt, -12.0, 12.0)
                prev_rh_w = rh_w_des.copy()
                prev_lh_w = lh_w_des.copy()

                # 3) Solve 14-DOF SE(3) Whole-Body OSQP IK (position + level palm + wrist/elbow clearance)
                qd_arm = self.arm_ctrl.solve_ik_step(
                    rh_w_des,
                    lh_w_des,
                    dt=dt,
                    kp_pos=180.0,
                    kp_rot=105.0,
                    track_orientation=True,
                    w_ori=float(hw_w_ori) if hw_limited else 0.45,
                    min_sep_x=0.060,
                    min_elbow_sep_x=0.10,
                    max_qdot=float(max_qdot),
                    rh_vel_ff=vr_ff,
                    lh_vel_ff=vl_ff,
                )
                if self.arm_ctrl.last_qp_active:
                    qp_active_steps += 1
                q_cur_arm = np.array([float(self.data.qpos[qa]) for qa in self.arm_ctrl.q_adrs])
                if hw_limited:
                    # Velocity-bounded reference integrator with anti-windup so KUKA-spec arms
                    # achieve their full physical 3.1 rad/s speed without PD servo lag
                    q_arm_ref = np.clip(
                        q_arm_ref + qd_arm * dt,
                        np.maximum(self.arm_ctrl.q_min, q_cur_arm - float(hw_ref_window)),
                        np.minimum(self.arm_ctrl.q_max, q_cur_arm + float(hw_ref_window)),
                    )
                    q_arm_cmd = np.clip(
                        q_arm_ref + qd_arm * float(hw_cmd_lead_s),
                        self.arm_ctrl.q_min,
                        self.arm_ctrl.q_max,
                    )
                else:
                    q_arm_cmd = np.clip(q_cur_arm + qd_arm * (dt * 2.5), self.arm_ctrl.q_min, self.arm_ctrl.q_max)
                for idx, aid in enumerate(self.arm_ctrl.act_ids):
                    self.data.ctrl[aid] = q_arm_cmd[idx]

                # 4) Command all 40 Shadow Hand actuators + physical CC64 sustain pedal & step physics
                self._sync_hand_gains_and_ctrl()
                if self._sustain_aid >= 0:
                    while ped_idx < len(planned_pedal) and (planned_pedal[ped_idx][1] - ped_lead) < t:
                        ped_idx += 1
                    ped_cmd = (
                        1.0
                        if (
                            ped_idx < len(planned_pedal)
                            and (planned_pedal[ped_idx][0] - ped_lead) <= t < (planned_pedal[ped_idx][1] - ped_lead)
                        )
                        else 0.0
                    )
                    self.data.ctrl[self._sustain_aid] = ped_cmd
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[self.arm_ctrl.robot_dofs] = self.data.qfrc_bias[self.arm_ctrl.robot_dofs]
                mujoco.mj_step(self.model, self.data)

                # 5) Telemetry: wrist/ori tracking, wrist/elbow sep, joint limits, palm & inter-finger collisions
                p_r, p_l = self.arm_ctrl._ee_pos()
                R_r, R_l = self.arm_ctrl._ee_rot()
                e_r, e_l = self.arm_ctrl._elbow_pos()
                rh_pos_errs.append(float(np.linalg.norm(p_r - rh_w_des)) * 1000.0)
                lh_pos_errs.append(float(np.linalg.norm(p_l - lh_w_des)) * 1000.0)
                rh_ori_errs.append(_rot_err_deg(R_r))
                lh_ori_errs.append(_rot_err_deg(R_l))
                min_wrist_sep = min(min_wrist_sep, float(p_r[0] - p_l[0]) * 1000.0)
                min_elbow_sep = min(min_elbow_sep, float(e_r[0] - e_l[0]) * 1000.0)
                for idx, qadr in enumerate(self.arm_ctrl.q_adrs):
                    qv = float(self.data.qpos[qadr])
                    if qv < self.arm_ctrl.q_min[idx] - 1e-3 or qv > self.arm_ctrl.q_max[idx] + 1e-3:
                        joint_violations += 1

                if self.data.ncon > 0:
                    palm_hit = False
                    fcol_hit = False
                    for ci in range(self.data.ncon):
                        c = self.data.contact[ci]
                        g1, g2 = int(c.geom1), int(c.geom2)
                        if not palm_hit and (
                            (g1 == self._rh_palm_gid and g2 == self._lh_palm_gid)
                            or (g1 == self._lh_palm_gid and g2 == self._rh_palm_gid)
                        ):
                            palm_hit = True
                        if not fcol_hit and (g1 in self._fcol_gids and g2 in self._fcol_gids):
                            fcol_hit = True
                    if palm_hit:
                        palm_collisions += 1
                    if fcol_hit:
                        inter_finger_steps += 1

                # 6) Physical CC64 sustain pedal, key strikes, tactile sensors, 20 Hz frame rolls
                pedal_down = bool(self._sustain_qadr >= 0 and float(self.data.qpos[self._sustain_qadr]) >= 0.5)
                if pedal_down and phys_ped_open is None:
                    phys_ped_open = round(t, 4)
                elif not pedal_down and phys_ped_open is not None:
                    if t - phys_ped_open >= 0.04:
                        phys_pedal_intervals.append((phys_ped_open, round(t, 4)))
                    phys_ped_open = None
                if not pedal_down:
                    sustain_latched.clear()

                for midi, qadr in self._key_q.items():
                    scale = self._key_scale.get(midi, 1.0)
                    depth = float(self.data.qpos[qadr]) * scale
                    kv_now = abs(float(self.data.qvel[self._key_dof[midi]])) * scale
                    if 0.0005 <= depth <= 0.0115 and kv_now > key_peak_vel[midi]:
                        key_peak_vel[midi] = kv_now
                    peaks[midi] = max(peaks[midi], depth)
                    if depth >= KEY_DOWN:
                        if pedal_down:
                            sustain_latched.add(midi)
                        if midi not in held_down:
                            held_down.add(midi)
                            st = round(t, 4)
                            strikes.append((st, midi))
                            kv_phys = max(key_peak_vel[midi], kv_now)
                            score_vel, is_thumb = _planned_vel_and_finger(midi)
                            phys_vel = calibrate_physical_velocity(
                                kv_phys, self.ref_player._key_black.get(midi, False), is_thumb=is_thumb
                            )
                            vel_out = int(np.clip(round(0.45 * phys_vel + 0.55 * score_vel), 20, 127))
                            open_presses[midi] = (st, vel_out, phys_vel)
                            record_strike_velocity(active_arms, midi, score_vel, phys_vel)
                    elif depth < 0.0045:
                        key_peak_vel[midi] = 0.0
                        if midi in held_down:
                            held_down.discard(midi)
                            prev_p = open_presses.pop(midi, None)
                            if prev_p is not None:
                                strike_events.append((prev_p[0], midi, prev_p[1], round(t, 4)))
                                phys_strike_events.append((prev_p[0], midi, prev_p[2], round(t, 4)))

                for sname, sadr in self._touch_sensors.items():
                    val = float(self.data.sensordata[sadr])
                    if val > tactile_peaks[sname]:
                        tactile_peaks[sname] = val

                if step_idx % frame_stride == 0:
                    row = np.zeros(88, dtype=bool)
                    srow = np.zeros(88, dtype=bool)
                    for midi, qadr in self._key_q.items():
                        if float(self.data.qpos[qadr]) * self._key_scale.get(midi, 1.0) >= KEY_DOWN:
                            row[midi - 21] = True
                            srow[midi - 21] = True
                        elif midi in sustain_latched:
                            srow[midi - 21] = True
                    key_roll_frames.append(row)
                    sounding_roll_frames.append(srow)
                    pedal_roll_frames.append(pedal_down)

                if on_step is not None:
                    on_step(step_idx, t, self.model, self.data)
                if view is not None and step_idx % 16 == 0:
                    view.sync()
                if realtime and step_idx % 16 == 0:
                    ahead = t - (time.perf_counter() - wall0)
                    if ahead > 0.0:
                        time.sleep(ahead)

                step_idx += 1
                t += dt

        intended: List[ScheduledNote] = []
        skipped: List[ScheduledNote] = []
        max_travel_z = 0.0
        residuals: List[float] = []
        leads: List[float] = []
        for arm in active_arms:
            inc, skp, mtz = arm.finalize_records()
            intended.extend(inc)
            skipped.extend(skp)
            max_travel_z = max(max_travel_z, mtz)
            residuals.extend(arm._lead_ctrl.residuals)
            leads.append(arm._lead_ctrl.lead)
        intended.sort(key=lambda n: (n.onset, n.pitch))
        skipped.sort(key=lambda n: (n.onset, n.pitch))

        for midi, (st, vel_out, pvel) in list(open_presses.items()):
            strike_events.append((st, midi, vel_out, round(duration, 4)))
            phys_strike_events.append((st, midi, pvel, round(duration, 4)))
        strike_events.sort(key=lambda x: (x[0], x[1]))
        phys_strike_events.sort(key=lambda x: (x[0], x[1]))

        if phys_ped_open is not None and duration - phys_ped_open >= 0.04:
            phys_pedal_intervals.append((phys_ped_open, round(duration, 4)))
        pedal_intervals_out = (
            phys_pedal_intervals if self._sustain_qadr >= 0 else estimate_sustain_pedal(used_events)
        )

        play_res = PlayResult(
            peaks={m: d for m, d in peaks.items() if d > 1e-5},
            intended=intended,
            skipped=skipped,
            duration=duration,
            strikes=strikes,
            max_travel_tip_z=max_travel_z,
            timing_residuals=residuals,
            final_strike_lead=float(np.mean(leads)) if leads else 0.024,
            strike_events=strike_events,
            phys_strike_events=phys_strike_events,
            pedal_intervals=pedal_intervals_out,
            hand_collisions=palm_collisions,
            layer_a_qp_steps=qp_active_steps,
            key_roll_20hz=np.asarray(key_roll_frames, dtype=bool) if key_roll_frames else None,
            sounding_roll_20hz=np.asarray(sounding_roll_frames, dtype=bool) if sounding_roll_frames else None,
            pedal_roll_20hz=np.asarray(pedal_roll_frames, dtype=bool) if pedal_roll_frames else None,
            tactile_peak_n=tactile_peaks,
        )
        return DualArmConcertResult(
            play=play_res,
            rh_wrist_rms_mm=float(np.sqrt(np.mean(np.square(rh_pos_errs)))) if rh_pos_errs else 0.0,
            lh_wrist_rms_mm=float(np.sqrt(np.mean(np.square(lh_pos_errs)))) if lh_pos_errs else 0.0,
            rh_ori_rms_deg=float(np.sqrt(np.mean(np.square(rh_ori_errs)))) if rh_ori_errs else 0.0,
            lh_ori_rms_deg=float(np.sqrt(np.mean(np.square(lh_ori_errs)))) if lh_ori_errs else 0.0,
            min_wrist_sep_mm=min_wrist_sep,
            min_elbow_sep_mm=min_elbow_sep,
            joint_limit_violations=joint_violations,
            inter_finger_contact_steps=inter_finger_steps,
            qp_active_steps=qp_active_steps,
            total_steps=step_idx,
        )
