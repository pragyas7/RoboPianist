"""Whole-body differential IK / OSQP QP controller for dual 7-DOF articulated arms.

Maps 6-DOF bimanual wrist trajectories (from RoboPianist's fingering/gantry planner)
onto two 7-DOF articulated serial manipulators (`assets/scene_dual_arm.xml`) using
MuJoCo's exact analytical site Jacobians (`mj_jacSite`) and an OSQP quadratic program
enforcing joint limits, velocity limits, posture regularization, and inter-arm
minimum separation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import osqp
from scipy import sparse


@dataclass
class DualArmTrackResult:
    steps: int
    rh_rms_mm: float
    lh_rms_mm: float
    rh_max_mm: float
    lh_max_mm: float
    min_ee_separation_mm: float
    joint_limit_violations: int


class DualArmWholeBodyController:
    """14-DOF OSQP differential IK tracker for dual 7-DOF piano robot arms."""

    def __init__(self, scene_path: Optional[str] = None) -> None:
        if scene_path is None:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            scene_path = os.path.join(repo_root, "assets", "scene_dual_arm.xml")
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
            0.0, -0.35, 0.0, -0.75, 0.0, 0.25, 0.0,
            0.0, -0.35, 0.0, -0.75, 0.0, 0.25, 0.0,
        ], dtype=float)

        self.rh_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rh_ee_site")
        self.lh_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "lh_ee_site")
        # All non-key robot DOFs (14 arm + 48 mounted Shadow Hand = 62 DOFs) for RNE gravity comp
        key_dofs = {
            int(self.model.jnt_dofadr[i])
            for i in range(self.model.njnt)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").startswith("k")
        }
        self.robot_dofs = np.array([d for d in range(self.model.nv) if d not in key_dofs], dtype=int)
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

    def solve_ik_step(
        self,
        rh_target: np.ndarray,
        lh_target: np.ndarray,
        dt: float = 0.002,
        kp_pos: float = 45.0,
        min_sep_x: float = 0.085,
        max_qdot: float = 6.0,
        rh_vel_ff: Optional[np.ndarray] = None,
        lh_vel_ff: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve 14-DOF OSQP differential IK for joint velocities `q_dot`."""
        nv = self.model.nv
        jacp_r = np.zeros((3, nv))
        jacp_l = np.zeros((3, nv))
        mujoco.mj_jacSite(self.model, self.data, jacp_r, None, self.rh_site_id)
        mujoco.mj_jacSite(self.model, self.data, jacp_l, None, self.lh_site_id)

        J_r = jacp_r[:, self.dof_adrs]  # (3, 14)
        J_l = jacp_l[:, self.dof_adrs]  # (3, 14)
        J = np.vstack([J_r, J_l])       # (6, 14)

        p_r, p_l = self._ee_pos()
        vr_ff = np.zeros(3) if rh_vel_ff is None else np.asarray(rh_vel_ff, dtype=float)
        vl_ff = np.zeros(3) if lh_vel_ff is None else np.asarray(lh_vel_ff, dtype=float)
        v_des = np.concatenate([
            kp_pos * (np.asarray(rh_target, dtype=float) - p_r) + vr_ff,
            kp_pos * (np.asarray(lh_target, dtype=float) - p_l) + vl_ff,
        ])

        q_cur = np.array([float(self.data.qpos[qa]) for qa in self.q_adrs])
        # Minimize ||J qd - v_des||^2 + w_reg ||qd||^2 + w_post ||qd - 2*(q_nom - q_cur)||^2
        w_task = 250.0
        w_reg = 0.08
        w_post = 0.04
        qd_post = 2.0 * (self.q_nominal - q_cur)

        P = 2.0 * (w_task * (J.T @ J) + (w_reg + w_post) * np.eye(14))
        q_lin = -2.0 * (w_task * (J.T @ v_des) + w_post * qd_post)

        # Constraints:
        # 1) Joint position + velocity bounds: lo_qd <= qd <= hi_qd
        lo_qd = np.maximum(-max_qdot, (self.q_min - q_cur) / max(dt, 1e-4))
        hi_qd = np.minimum(max_qdot, (self.q_max - q_cur) / max(dt, 1e-4))
        # 2) Inter-arm separation: (p_r[0] + J_r[0]@qd*dt) - (p_l[0] + J_l[0]@qd*dt) >= min_sep_x
        a_sep = ((J_r[0, :] - J_l[0, :]) * dt).reshape(1, 14)
        l_sep = np.array([min_sep_x - float(p_r[0] - p_l[0])])
        u_sep = np.array([np.inf])

        A = sparse.csc_matrix(np.vstack([np.eye(14), a_sep]))
        l = np.concatenate([lo_qd, l_sep])
        u = np.concatenate([hi_qd, u_sep])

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
            # Damped least-squares fallback
            qd = np.linalg.solve(J.T @ J + 1e-2 * np.eye(14), J.T @ v_des)
            return np.clip(qd, lo_qd, hi_qd)
        return np.clip(np.asarray(res.x, dtype=float), lo_qd, hi_qd)

    def track_waypoints(
        self,
        rh_targets: Sequence[np.ndarray],
        lh_targets: Sequence[np.ndarray],
        steps_per_waypoint: int = 80,
    ) -> DualArmTrackResult:
        """Track a sequence of bimanual 3D wrist waypoints with gravity comp + OSQP IK."""
        self.reset()
        dt = float(self.model.opt.timestep)
        # Warm-start initial pose directly at first waypoint
        for _ in range(60):
            qd = self.solve_ik_step(rh_targets[0], lh_targets[0], dt=0.02)
            for idx, qadr in enumerate(self.q_adrs):
                self.data.qpos[qadr] = float(np.clip(self.data.qpos[qadr] + qd[idx] * 0.02, self.q_min[idx], self.q_max[idx]))
            mujoco.mj_forward(self.model, self.data)
        q_cmd = np.array([float(self.data.qpos[qa]) for qa in self.q_adrs])
        for idx, aid in enumerate(self.act_ids):
            self.data.ctrl[aid] = q_cmd[idx]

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
                    rt, lt, dt=dt, kp_pos=60.0, rh_vel_ff=vr_ff, lh_vel_ff=vl_ff
                )
                q_cmd = np.clip(q_cmd + qd * dt, self.q_min, self.q_max)
                for idx, aid in enumerate(self.act_ids):
                    self.data.ctrl[aid] = q_cmd[idx]
                # Active RNE gravity compensation on all 62 robot DOFs (arms + mounted Shadow Hands)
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
