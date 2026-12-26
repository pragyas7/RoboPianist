"""Play piano plans on articulated Shadow Hand(s) in MuJoCo.

Clean top-level orchestrator composing four specialized control modules:
- `src/control/ik.py`: Damped-least-squares Shadow Hand finger IK, retract poses,
  and cluster workspace bounds.
- `src/control/gantry_planner.py`: Score-to-cluster scheduling, Gauss-Seidel
  lookahead gantry smoothing, polyphonic frame-locking, and sustain pedaling.
- `src/control/finger_fsm.py`: Independent 1 kHz per-finger strike/hold/release
  FSM, curled-knuckle white<->black flips, active-strike/firm-hold impedance,
  and online Layer B strike-lead adaptation.
- `src/control/safety_shield.py`: Bimanual crossing clearance & live 1 kHz OSQP
  Layer A palm-separation velocity shield.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np

from src.control.finger_fsm import (
    MAX_GANTRY_SPEED,
    STRIKE_LEAD,
    ActiveFingerNote as _ActiveFingerNote,
    AdaptiveLeadController as _AdaptiveLeadController,
    AdaptiveVelocityController as _AdaptiveVelocityController,
    select_next_cluster,
    step_arm_control,
)
from src.control.gantry_planner import (
    ScheduledNote,
    estimate_sustain_pedal,
    fit_cluster,
    load_events as load_events,  # re-exported for `from src.control.player import load_events`
    plan_clusters,
    plan_sustain_pedal_schedule,
    schedule_notes,
)
from src.control.ik import (
    BLACK_FRONT_Y,
    GANTRY_JOINTS,
    IDLE_THUMB_Q,
    KEY_DOWN,
    STRAY_DEPTH,
    TIP_RADIUS,
    TY_NOMINAL,
    TZ_HOVER,
    TZ_PRESS,
    ClusterPose,
    as_joints as _as_joints,
    cluster_gantry_bounds,
    compute_cluster_pose,
    finger_actuators as _finger_actuators,
    idle_joints_for_prefix,
    retract_finger_joints,
    solve_finger_ik,
    x_bounds_for_hand,
    x_rest_for_hand,
)
from src.control import finger_fsm as _finger_fsm
from src.control.safety_shield import apply_layer_a_shield, compute_bimanual_hover
from src.control.servo import ChordServo
from src.planning.kinematics import resolve_model_path

# Backwards-compatible constant for right hand
FINGER_ACTUATORS: Dict[int, List[Tuple[str, object]]] = _finger_actuators("rh")


def record_strike_velocity(arms, midi: int, score_vel: int, phys_vel: int) -> None:
    """Feed a measured strike into the striking finger's online velocity calibration."""
    for arm in arms:
        if arm._vel_ctrl is None:
            continue
        for f in range(1, 6):
            act = arm._active[f]
            if act is not None and act.note.pitch == midi:
                # Only calibrate from the non-fast strikes the multiplier is applied to
                if not act.is_fast:
                    arm._vel_ctrl.record(f, act.is_black, score_vel, phys_vel)
                return


def calibrate_physical_velocity(kv_phys: float, is_black: bool, is_thumb: bool = False) -> int:
    """Map peak MuJoCo key travel velocity `max|qvel[k_midi]| * scale` (m/s) to MIDI [20, 127].

    White keys, black keys, and thumb-axis strikes have distinct lever geometries and impact
    speed regimes, so each uses its own linear physical sensor calibration.
    """
    if is_black:
        v = 28.0 + (kv_phys - 0.370) * 182.0
    elif is_thumb:
        v = 28.0 + (kv_phys - 0.275) * 425.0
    else:
        v = 28.0 + (kv_phys - 1.730) * 58.0
    return int(np.clip(round(v), 20, 127))


@dataclass
class PlayResult:
    peaks: Dict[int, float]
    intended: List[ScheduledNote]
    skipped: List[ScheduledNote] = field(default_factory=list)
    duration: float = 0.0
    # (time, midi) when a key first reached the bed. Repeats after it releases.
    strikes: List[Tuple[float, int]] = field(default_factory=list)
    # Highest any fingertip went while the hand was between presses.
    max_travel_tip_z: float = 0.0
    # Stage 3: Layer B online timing adaptation diagnostics
    timing_residuals: List[float] = field(default_factory=list)
    final_strike_lead: float = STRIKE_LEAD
    # Stage 4: Expressive strike metadata (time, midi, velocity_0_127, release_sec)
    strike_events: List[Tuple[float, int, int, float]] = field(default_factory=list)
    # Pure physical MuJoCo key-velocity strikes (100% from |qvel[k_midi]|, zero score blending)
    phys_strike_events: List[Tuple[float, int, int, float]] = field(default_factory=list)
    pedal_intervals: List[Tuple[float, float]] = field(default_factory=list)
    # Part 2: Physical contact safety telemetry (steps with RH<->LH palm contact)
    hand_collisions: int = 0
    layer_a_qp_steps: int = 0
    # Benchmark rigor: official RoboPianist 20 Hz binary key roll (T, 88), physical CC64 damper-lift
    # sounding roll (T, 88), physical sustain pedal state (T,), & fingertip tactile peaks
    key_roll_20hz: Optional[np.ndarray] = None
    sounding_roll_20hz: Optional[np.ndarray] = None
    pedal_roll_20hz: Optional[np.ndarray] = None
    tactile_peak_n: Dict[str, float] = field(default_factory=dict)

    @property
    def strays(self) -> List[int]:
        intended = {n.pitch for n in self.intended}
        return sorted(
            midi
            for midi, depth in self.peaks.items()
            if midi not in intended and depth >= STRAY_DEPTH
        )

    def pressed(self, midi: int, threshold: float = KEY_DOWN) -> bool:
        return self.peaks.get(midi, 0.0) >= threshold

    def summary(self) -> str:
        lines = [f"Played {self.duration:.2f}s"]
        for note in self.intended:
            depth = self.peaks.get(note.pitch, 0.0) * 1000.0
            flag = "down" if depth >= KEY_DOWN * 1000.0 else "MISSED"
            lines.append(
                f"  t={note.onset:.2f} pitch={note.pitch} finger={note.finger} "
                f"{depth:.1f}mm {flag}"
            )
        if self.skipped:
            skipped = ", ".join(f"{n.pitch}(f{n.finger})" for n in self.skipped)
            lines.append(f"Skipped: {skipped}")
        if self.strays:
            lines.append(f"Stray keys: {self.strays}")
        lines.append(
            f"Highest fingertip over the keys between notes: "
            f"{self.max_travel_tip_z * 1000:.0f}mm"
        )
        return "\n".join(lines)


class _HandArm:
    """Single articulated Shadow Hand (right or left) mounted on a 6-DOF gantry."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        kin: mujoco.MjData,
        key_site: Dict[int, np.ndarray],
        key_q: Dict[int, int],
        key_box: Dict[int, Tuple[float, float, float]],
        key_black: Dict[int, bool],
        keybed_y: Tuple[float, float],
        hand: str = "right",
        key_scale: Optional[Dict[int, float]] = None,
    ):
        self.model = model
        self.data = data
        self._kin = kin
        self.hand = hand
        self.staff = 1 if hand == "right" else 2
        self.prefix = "rh" if hand == "right" else "lh"
        self.gantry_prefix = "" if hand == "right" else "lh_"
        self.tip_prefix = "tip_" if hand == "right" else "lh_tip_"

        self._key_site = key_site
        self._key_q = key_q
        self._key_scale = key_scale or {m: 1.0 for m in key_q}
        self._key_box = key_box
        self._key_black = key_black
        self._keybed_y = keybed_y

        self._finger_act_spec = _finger_actuators(self.prefix)
        self._gantry_joints = tuple(f"{self.gantry_prefix}{j}" for j in GANTRY_JOINTS)
        self._gantry_map = {j: f"{self.gantry_prefix}{j}" for j in GANTRY_JOINTS}

        self._act: Dict[str, int] = {}
        for j in GANTRY_JOINTS:
            aname = f"a_{self.gantry_prefix}{j}"
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid < 0:
                raise RuntimeError(f"Gantry actuator {aname} missing from model")
            self._act[j] = aid

        self._joint_q: Dict[str, int] = {}
        self._joint_dof: Dict[str, int] = {}
        self._joint_range: Dict[str, np.ndarray] = {}
        all_finger_joints = [
            j
            for acts in self._finger_act_spec.values()
            for _, spec in acts
            for j in _as_joints(spec)
        ]
        self._all_finger_joints = all_finger_joints
        for name in list(self._gantry_joints) + all_finger_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"Joint {name} missing from the model")
            self._joint_q[name] = int(self.model.jnt_qposadr[jid])
            self._joint_dof[name] = int(self.model.jnt_dofadr[jid])
            self._joint_range[name] = self.model.jnt_range[jid].copy()

        self._finger_act: Dict[Tuple[int, str], Tuple[int, object]] = {}
        self._flex_acts: Dict[int, List[int]] = {f: [] for f in range(1, 6)}
        for finger, acts in self._finger_act_spec.items():
            for act_name, spec in acts:
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
                if aid < 0:
                    raise RuntimeError(f"Actuator {act_name} missing from the model")
                self._finger_act[(finger, act_name)] = (aid, spec)
                if act_name.endswith(("J3", "J0", "THJ5")):
                    self._flex_acts[finger].append(aid)
        self._base_flex_kp: Dict[int, float] = {
            aid: float(self.model.actuator_gainprm[aid, 0])
            for aids in self._flex_acts.values()
            for aid in aids
        }
        self._base_flex_kv: Dict[int, float] = {
            aid: float(-self.model.actuator_biasprm[aid, 2])
            for aids in self._flex_acts.values()
            for aid in aids
        }

        self._tip_site: Dict[int, int] = {}
        for finger in range(1, 6):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{self.tip_prefix}{finger}")
            if sid < 0:
                raise RuntimeError(f"Site {self.tip_prefix}{finger} missing from the model")
            self._tip_site[finger] = sid

        self._finger_joint_names: Dict[int, Tuple[str, ...]] = {}
        for finger, acts in self._finger_act_spec.items():
            jnames: List[str] = []
            for _, spec in acts:
                jnames.extend(_as_joints(spec))
            self._finger_joint_names[finger] = tuple(jnames)

        self._jacp = np.zeros((3, self.model.nv))
        self._jacr = np.zeros((3, self.model.nv))
        self._pose_cache: Dict[Tuple[Tuple[int, int], ...], ClusterPose] = {}

    # --- Delegated IK & Retract Helpers (src/control/ik.py) ---
    def _x_bounds(self, finger: int, is_black: bool) -> Tuple[float, float]:
        return x_bounds_for_hand(self.hand, finger, is_black)

    def _x_rest(self, finger: int) -> float:
        return x_rest_for_hand(self.hand, finger)

    def _idle_thumb_q(self) -> np.ndarray:
        return IDLE_THUMB_Q.copy()

    def _idle_joints(self) -> Dict[str, float]:
        return idle_joints_for_prefix(self.prefix)

    def _retract_finger_joints(
        self,
        finger: int,
        regime: str,
        pre_j4: float = 0.0,
        next_thumb_press: Optional[Dict[str, float]] = None,
        lfj5: float = 0.0,
    ) -> Dict[str, float]:
        return retract_finger_joints(self, finger, regime, pre_j4, next_thumb_press, lfj5)

    def _solve_finger_ik(
        self,
        finger: int,
        target_x: float,
        target_z: float,
        y_lo: float,
        y_hi: float,
        is_black: bool,
        allow_lfj5: bool = False,
    ) -> Tuple[Dict[str, float], np.ndarray, float]:
        return solve_finger_ik(self, finger, target_x, target_z, y_lo, y_hi, is_black, allow_lfj5)

    def _cluster_gantry_bounds(
        self, key: Tuple[Tuple[int, int], ...]
    ) -> Tuple[float, float, float, float, float, float, bool, bool]:
        return cluster_gantry_bounds(self, key)

    def _compute_cluster_pose(
        self,
        cluster: Sequence[ScheduledNote],
        tx_override: Optional[float] = None,
        ty_override: Optional[float] = None,
    ) -> ClusterPose:
        return compute_cluster_pose(self, cluster, tx_override, ty_override)

    # --- Delegated Trajectory Planning (src/control/gantry_planner.py) ---
    def _fit_cluster(
        self, cluster: Sequence[ScheduledNote]
    ) -> Tuple[List[ScheduledNote], List[ScheduledNote]]:
        return fit_cluster(self, cluster)

    def _plan_clusters(
        self, notes: Sequence[ScheduledNote]
    ) -> List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]]:
        return plan_clusters(self, notes)

    # --- Stateful Execution Lifecycle ---
    def init_run(
        self, notes: Sequence[ScheduledNote]
    ) -> Tuple[List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]], float]:
        self._fitted = self._plan_clusters(notes)
        self._n_clusters = len(self._fitted)
        self._seen_clusters: Set[int] = set()
        self._triggered_clusters: Set[int] = set()
        self._intended: List[ScheduledNote] = []
        self._skipped: List[ScheduledNote] = []

        p = self.prefix
        self._finger_future: Dict[
            int, List[Tuple[int, int, bool, float, Optional[Dict[str, float]]]]
        ] = {f: [] for f in range(1, 6)}
        for c_idx, (cl, _, pose) in enumerate(self._fitted):
            for note in cl:
                f = note.finger
                is_b = self._key_black[note.pitch]
                if f == 1:
                    j4 = 0.0
                    th_p = {
                        jn: pose.press_joints[jn]
                        for jn in self._finger_joint_names[1]
                        if jn in pose.press_joints
                    }
                else:
                    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                    j4 = pose.press_joints.get(f"{p}_{fp}J4", 0.0)
                    th_p = None
                self._finger_future[f].append((c_idx, note.pitch, is_b, j4, th_p))

        self._regime: Dict[int, str] = {}
        for f in range(1, 6):
            if self._finger_future[f]:
                _, _, is_b, _, _ = self._finger_future[f][0]
                self._regime[f] = "black" if is_b else "white"
            else:
                self._regime[f] = "black"

        self._active: Dict[int, Optional[_ActiveFingerNote]] = {f: None for f in range(1, 6)}
        self._releasing: Dict[int, bool] = {f: False for f in range(1, 6)}
        self._release_fast: Dict[int, bool] = {f: False for f in range(1, 6)}
        self._release_j4: Dict[int, float] = {f: 0.0 for f in range(1, 6)}
        self._release_lfj5: float = 0.0
        self._release_lift: Dict[int, bool] = {f: False for f in range(1, 6)}
        self._release_thumb_press: Optional[Dict[str, float]] = None
        self._flip_stage: Dict[int, Optional[str]] = {f: None for f in range(1, 6)}
        self._switching_hover: bool = False

        first_pose = self._fitted[0][2]
        start_z = TZ_HOVER if first_pose.has_black_thumb else TZ_PRESS
        self._gantry = np.array([first_pose.tx, first_pose.ty, start_z], dtype=float)
        self._joints = self._idle_joints()
        for f in range(1, 6):
            pre_j4 = self._finger_future[f][0][3] if self._finger_future[f] else 0.0
            th_p = self._finger_future[f][0][4] if (f == 1 and self._finger_future[f]) else None
            self._joints.update(
                self._retract_finger_joints(f, self._regime[f], pre_j4=pre_j4, next_thumb_press=th_p)
            )

        self._rest_pose = first_pose
        self._prev_tx: Optional[float] = None
        self._prev_ty: Optional[float] = None
        self._max_travel_z = 0.0
        self._lead_ctrl = _AdaptiveLeadController()
        self._vel_ctrl = _AdaptiveVelocityController() if _finger_fsm.ADAPTIVE_VELOCITY else None
        for aids in self._flex_acts.values():
            for aid in aids:
                self._base_flex_kp[aid] = float(self.model.actuator_gainprm[aid, 0])
                self._base_flex_kv[aid] = float(-self.model.actuator_biasprm[aid, 2])
        # The finger FSM modulates these gains during the run; restore_base_gains() undoes it.
        self._gains_dirty = True

        duration = max(n.release for cl, _, _ in self._fitted for n in cl) + 0.28
        return self._fitted, duration

    def write_initial_state(self) -> None:
        for i, name in enumerate(("tx", "ty", "tz")):
            self.data.qpos[self._joint_q[self._gantry_map[name]]] = self._gantry[i]
        for name in self._all_finger_joints:
            self.data.qpos[self._joint_q[name]] = self._joints.get(name, 0.0)
        self._command(self._gantry, self._joints)

    def _next_future_for_finger(
        self, finger: int, min_c_idx: int
    ) -> Optional[Tuple[int, int, bool, float, Optional[Dict[str, float]]]]:
        for item in self._finger_future[finger]:
            if item[0] >= min_c_idx and item[0] not in self._triggered_clusters:
                return item
        return None

    def _finger_needs_regime_switch(self, finger: int, is_black: bool) -> bool:
        target = "black" if is_black else "white"
        return self._regime[finger] != target

    def _finger_in_regime(self, finger: int, regime: str) -> bool:
        p = self.prefix
        if finger == 1:
            if regime == "black":
                cur_tz = float(self.data.qpos[self._joint_q[self._gantry_map["tz"]]])
                return self._active[1] is not None or cur_tz >= 0.111
            cur_th4 = float(self.data.qpos[self._joint_q[f"{p}_THJ4"]])
            return cur_th4 <= 0.40
        if self._flip_stage[finger] is not None:
            return False
        fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[finger]
        cur_j3 = float(self.data.qpos[self._joint_q[f"{p}_{fp}J3"]])
        cur_j0 = (
            float(self.data.qpos[self._joint_q[f"{p}_{fp}J2"]])
            + float(self.data.qpos[self._joint_q[f"{p}_{fp}J1"]])
        )
        if regime == "white":
            return cur_j3 >= 1.05 and (self._active[finger] is not None or cur_j0 >= 1.20)
        return cur_j3 <= 0.78 and (self._active[finger] is not None or cur_j0 <= 0.60)

    def _finger_clear_of_keybed(self, finger: int) -> bool:
        tip = self.data.site_xpos[self._tip_site[finger]]
        y_lo, y_hi = self._keybed_y
        if float(tip[1]) < y_lo or float(tip[1]) > y_hi:
            return True
        if self._regime[finger] == "black" or float(tip[1]) > BLACK_FRONT_Y:
            return float(tip[2]) >= (0.030 + TIP_RADIUS + 0.005)
        return float(tip[2]) >= (0.010 + TIP_RADIUS + 0.005)

    def _any_tip_blocking_xy(self) -> bool:
        for f in range(1, 6):
            if self._active[f] is not None:
                return True
            if not self._finger_clear_of_keybed(f):
                return True
        return False

    # --- Delegated 1 kHz Finger FSM (src/control/finger_fsm.py) ---
    def _select_next_cluster(self, t: float) -> Optional[int]:
        return select_next_cluster(self, t)

    def step_control(
        self,
        t: float,
        dt: float,
        tx_clamp: Optional[Tuple[float, float]] = None,
        prefer_hover: bool = False,
    ) -> None:
        step_arm_control(self, t, dt, tx_clamp=tx_clamp, prefer_hover=prefer_hover)

    def observe_after_step(self) -> None:
        y_lo, y_hi = self._keybed_y
        any_pressing = any(self._active[f] is not None for f in range(1, 6))
        if not any_pressing:
            for sid in self._tip_site.values():
                tip = self.data.site_xpos[sid]
                if y_lo <= float(tip[1]) <= y_hi:
                    self._max_travel_z = max(self._max_travel_z, float(tip[2]))

    def finalize_records(self) -> Tuple[List[ScheduledNote], List[ScheduledNote], float]:
        for c_idx, (cl_kept, cl_skipped, _) in enumerate(self._fitted):
            if c_idx not in self._seen_clusters:
                self._intended.extend(cl_kept)
                self._skipped.extend(cl_skipped)
        self.restore_base_gains()
        return self._intended, self._skipped, self._max_travel_z

    def restore_base_gains(self) -> None:
        """Undo the FSM's per-strike finger gain modulation (no-op outside a run)."""
        if not getattr(self, "_gains_dirty", False):
            return
        for aids in self._flex_acts.values():
            for aid in aids:
                kp0 = self._base_flex_kp[aid]
                kv0 = self._base_flex_kv[aid]
                self.model.actuator_gainprm[aid, 0] = kp0
                self.model.actuator_biasprm[aid, 1] = -kp0
                self.model.actuator_biasprm[aid, 2] = -kv0
        self._gains_dirty = False

    def _command(self, gantry: np.ndarray, joints: Dict[str, float]) -> None:
        for i, name in enumerate(("tx", "ty", "tz")):
            self.data.ctrl[self._act[name]] = gantry[i]
        for name in ("rx", "ry", "rz"):
            self.data.ctrl[self._act[name]] = 0.0
        for (_finger, _act_name), (aid, spec) in self._finger_act.items():
            if isinstance(spec, tuple):
                val = sum(joints.get(j, 0.0) for j in spec)
            else:
                val = joints.get(spec, 0.0)
            if self.model.actuator_ctrllimited[aid]:
                lo, hi = self.model.actuator_ctrlrange[aid]
                val = float(np.clip(val, lo, hi))
            self.data.ctrl[aid] = val


class HandPlayer:
    """Executes right-hand or bimanual (left + right hand) plans in MuJoCo."""

    def __init__(self, model_path: Optional[str] = None):
        self.model = mujoco.MjModel.from_xml_path(resolve_model_path(model_path))
        self.data = mujoco.MjData(self.model)
        self._kin = mujoco.MjData(self.model)
        self._stiffen_hands()
        self._tune_gantries()
        self._counterweight_keys_for_gravity()

        mujoco.mj_forward(self.model, self.data)
        self._key_site: Dict[int, np.ndarray] = {}
        self._key_q: Dict[int, int] = {}
        self._key_dof: Dict[int, int] = {}
        self._key_scale: Dict[int, float] = {}
        self._key_box: Dict[int, Tuple[float, float, float]] = {}
        self._key_black: Dict[int, bool] = {}
        for midi in range(21, 109):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"s_{midi}")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if sid < 0 or jid < 0:
                continue
            self._key_site[midi] = self.data.site_xpos[sid].copy()
            self._key_q[midi] = int(self.model.jnt_qposadr[jid])
            self._key_dof[midi] = int(self.model.jnt_dofadr[jid])
            jtype = int(self.model.jnt_type[jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                jpos = self.model.jnt_pos[jid]
                spos = self.model.site_pos[sid]
                self._key_scale[midi] = float(abs(jpos[1] - spos[1]))
            else:
                self._key_scale[midi] = 1.0
            self._key_box[midi] = self._key_rectangle(jid)
            self._key_black[midi] = (midi % 12) in (1, 3, 6, 8, 10)

        y_lo = min(box[1] for box in self._key_box.values())
        y_hi = max(box[2] for box in self._key_box.values())
        self._keybed_y = (y_lo - TIP_RADIUS - 0.004, y_hi + TIP_RADIUS + 0.004)

        self.rh = _HandArm(
            self.model,
            self.data,
            self._kin,
            self._key_site,
            self._key_q,
            self._key_box,
            self._key_black,
            self._keybed_y,
            hand="right",
            key_scale=self._key_scale,
        )
        self.has_left_hand = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "lh_tx") >= 0
        )
        self.lh: Optional[_HandArm] = (
            _HandArm(
                self.model,
                self.data,
                self._kin,
                self._key_site,
                self._key_q,
                self._key_box,
                self._key_black,
                self._keybed_y,
                hand="left",
                key_scale=self._key_scale,
            )
            if self.has_left_hand
            else None
        )

        self._sustain_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sustain_pedal")
        self._sustain_qadr = (
            int(self.model.jnt_qposadr[self._sustain_jid]) if self._sustain_jid >= 0 else -1
        )
        self._sustain_dof = (
            int(self.model.jnt_dofadr[self._sustain_jid]) if self._sustain_jid >= 0 else -1
        )
        self._sustain_act_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "A_sustain_pedal"
        )

        key_dofs = set(self._key_dof.values())
        if self._sustain_dof >= 0:
            key_dofs.add(self._sustain_dof)
        self._arm_dofs = np.array(
            [d for d in range(self.model.nv) if d not in key_dofs], dtype=int
        )
        self._rh_palm_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "rh_palm_col")
        self._lh_palm_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lh_palm_col")
        self._touch_sensors: Dict[str, int] = {}
        for side in ("rh", "lh"):
            for f in range(1, 6):
                sname = f"{side}_touch_{f}"
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
                if sid >= 0:
                    self._touch_sensors[sname] = int(self.model.sensor_adr[sid])

        self._layer_a_qp = ChordServo(
            n_dof=6, acc_limit=1500.0, v_max=MAX_GANTRY_SPEED, dt=float(self.model.opt.timestep)
        )
        self.layer_a_qp_steps = 0

        # Backwards-compatible aliases pointing to right hand internals
        self._joint_q = self.rh._joint_q
        self._joint_dof = self.rh._joint_dof
        self._joint_range = self.rh._joint_range
        self._tip_site = self.rh._tip_site
        self._solve_finger_ik = self.rh._solve_finger_ik
        self._compute_cluster_pose = self.rh._compute_cluster_pose

    def _stiffen_hands(self) -> None:
        """Fast, well-damped finger & wrist position servos (zero contact bounce)."""
        for aid in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if not (name.startswith("rh_A_") or name.startswith("lh_A_")):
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
        """Preload each piano key's return spring by m_key * |g_z| so keys rest flush at 0mm."""
        gz = float(self.model.opt.gravity[2])
        if abs(gz) < 1e-6:
            return
        for midi in range(21, 109):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid < 0:
                continue
            jtype = int(self.model.jnt_type[jid])
            stiff = float(self.model.jnt_stiffness[jid])
            if stiff <= 0.0:
                continue
            body = int(self.model.jnt_bodyid[jid])
            mass = float(self.model.body_mass[body])
            qadr = int(self.model.jnt_qposadr[jid])
            if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                self.model.qpos_spring[qadr] = -(mass * abs(gz)) / stiff
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                r_com = abs(float(self.model.jnt_pos[jid][1]))
                self.model.qpos_spring[qadr] = -(mass * abs(gz) * r_com) / stiff

    def _tune_gantries(self) -> None:
        """Critically damped (zeta ~ 0.96) fast gantry servos: ~10-12ms settling, zero overshoot."""
        base_gains = {
            "tx": (360000.0, 4300.0),
            "ty": (180000.0, 2600.0),
            "tz": (150000.0, 1850.0),
            "rx": (10000.0, 320.0),
            "ry": (10000.0, 320.0),
            "rz": (10000.0, 320.0),
        }
        for prefix in ("a_", "a_lh_"):
            for j, (kp, kv) in base_gains.items():
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{j}")
                if aid < 0:
                    continue
                self.model.actuator_gainprm[aid, 0] = kp
                self.model.actuator_biasprm[aid, 1] = -kp
                self.model.actuator_biasprm[aid, 2] = -kv
                self.model.actuator_forcerange[aid] = np.array([-12000.0, 12000.0])

    def _key_rectangle(self, joint_id: int) -> Tuple[float, float, float]:
        body = int(self.model.jnt_bodyid[joint_id])
        best = None
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) != body:
                continue
            if int(self.model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            size = self.model.geom_size[gid]
            area = float(size[0] * size[1])
            if best is None or area > best[0]:
                best = (area, gid, size)
        if best is None:
            raise RuntimeError(f"Key joint {joint_id} has no box geom")
        _, gid, size = best
        pos = self.data.geom_xpos[gid]
        return (float(pos[0]), float(pos[1] - size[1]), float(pos[1] + size[1]))

    def play(
        self,
        events: Sequence[dict],
        viewer: bool = False,
        realtime: bool = False,
        hands: str = "right",
        on_step=None,
        pedal_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> PlayResult:
        """Play events in MuJoCo (`hands` in {'right', 'left', 'both'})."""
        try:
            return self._play(
                events, viewer=viewer, realtime=realtime, hands=hands,
                on_step=on_step, pedal_intervals=pedal_intervals,
            )
        except BaseException:
            # An interrupted run (Ctrl-C, on_step error) must not leave modulated finger gains
            # behind, or the next init_run would adopt them as its new baseline.
            for arm in (self.rh, self.lh):
                if arm is not None:
                    arm.restore_base_gains()
            raise

    def _play(
        self,
        events: Sequence[dict],
        viewer: bool,
        realtime: bool,
        hands: str,
        on_step,
        pedal_intervals: Optional[Sequence[Tuple[float, float]]],
    ) -> PlayResult:
        use_rh = hands in ("right", "both")
        use_lh = hands in ("left", "both") and self.lh is not None

        rh_notes = schedule_notes(events, staff=1) if use_rh else []
        lh_notes = schedule_notes(events, staff=2) if use_lh else []

        active_arms: List[_HandArm] = []
        durations: List[float] = []
        all_txs: List[float] = []

        mujoco.mj_resetData(self.model, self.data)
        if rh_notes:
            fitted_rh, dur_rh = self.rh.init_run(rh_notes)
            self.rh.write_initial_state()
            active_arms.append(self.rh)
            durations.append(dur_rh)
            all_txs.extend(p.tx for _, _, p in fitted_rh)
        elif self.lh is not None and lh_notes:
            park_tx = float(self.rh._joint_range[self.rh._gantry_map["tx"]][1])
            self.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            self.rh._joints = self.rh._idle_joints()
            self.rh.write_initial_state()

        if lh_notes and self.lh is not None:
            fitted_lh, dur_lh = self.lh.init_run(lh_notes)
            self.lh.write_initial_state()
            active_arms.append(self.lh)
            durations.append(dur_lh)
            all_txs.extend(p.tx for _, _, p in fitted_lh)
        elif self.lh is not None:
            park_tx = float(self.lh._joint_range[self.lh._gantry_map["tx"]][0])
            self.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            self.lh._joints = self.lh._idle_joints()
            self.lh.write_initial_state()

        if not active_arms:
            raise RuntimeError(f"No notes to play for hands={hands!r}")

        mujoco.mj_forward(self.model, self.data)

        peaks = {midi: 0.0 for midi in self._key_q}
        key_peak_vel = {midi: 0.0 for midi in self._key_q}
        held_down: Set[int] = set()
        strikes: List[Tuple[float, int]] = []
        open_presses: Dict[int, Tuple[float, int, int]] = {}
        strike_events: List[Tuple[float, int, int, float]] = []
        phys_strike_events: List[Tuple[float, int, int, float]] = []
        hand_collisions = 0
        self.layer_a_qp_steps = 0
        has_gravity = abs(float(self.model.opt.gravity[2])) > 1e-6
        duration = max(durations)
        dt = float(self.model.opt.timestep)
        frame_stride = max(1, int(round(0.05 / dt)))  # 20 Hz official RoboPianist frame grid
        key_roll_frames: List[np.ndarray] = []
        sounding_roll_frames: List[np.ndarray] = []
        pedal_roll_frames: List[bool] = []
        tactile_peaks: Dict[str, float] = {k: 0.0 for k in self._touch_sensors}

        used_events = [
            e
            for e in events
            if (use_rh and int(e.get("staff", 1)) == 1) or (use_lh and int(e.get("staff", 1)) == 2)
        ]
        planned_flat: List[ScheduledNote] = []
        for arm in active_arms:
            for cl, _, _ in arm._fitted:
                planned_flat.extend(cl)
        pedal_schedule = plan_sustain_pedal_schedule(
            used_events, planned_flat, duration, explicit_pedal=pedal_intervals
        )
        sustain_latched: Set[int] = set()
        phys_pedal_intervals: List[Tuple[float, float]] = []
        phys_ped_open: Optional[float] = None
        ped_lead = 0.020  # compensate ~18ms mechanical settling of physical spring-loaded brass pedal

        def _pedal_target_at(t_now: float) -> float:
            for p_start, p_end in pedal_schedule:
                if (p_start - ped_lead) <= t_now < (p_end - ped_lead):
                    return 1.0
            return 0.0

        def _planned_vel_and_finger(midi: int) -> Tuple[int, bool]:
            for arm in active_arms:
                for f in range(1, 6):
                    act = arm._active[f]
                    if act is not None and act.note.pitch == midi:
                        return int(act.note.velocity), (f == 1)
            return 80, False

        def _record_strike_velocity(midi: int, score_vel: int, phys_vel: int) -> None:
            record_strike_velocity(active_arms, midi, score_vel, phys_vel)

        with self._open_viewer(viewer) as view:
            if view is not None:
                mid_x = float(np.median(all_txs))
                view.cam.lookat[:] = [mid_x, -0.10, 0.04]
                view.cam.distance = 0.85 if len(active_arms) == 2 else 0.65
                view.cam.azimuth = 115.0
                view.cam.elevation = -32.0
                view.sync()

            wall_start = time.perf_counter()
            step_idx = 0
            t = 0.0
            while t < duration and (view is None or view.is_running()):
                rh_hover, lh_hover = (False, False)
                if len(active_arms) == 2 and self.lh is not None:
                    rh_hover, lh_hover = compute_bimanual_hover(self.rh, self.lh, t)

                for arm in active_arms:
                    pref_h = rh_hover if arm is self.rh else lh_hover
                    arm.step_control(t, dt, prefer_hover=pref_h)

                if len(active_arms) == 2 and self.lh is not None:
                    if apply_layer_a_shield(self.rh, self.lh, self._layer_a_qp, dt):
                        self.layer_a_qp_steps += 1

                if self.lh is not None and self.lh not in active_arms:
                    self.lh._command(self.lh._gantry, self.lh._joints)
                if self.rh not in active_arms:
                    self.rh._command(self.rh._gantry, self.rh._joints)
                if self._sustain_act_id >= 0:
                    self.data.ctrl[self._sustain_act_id] = _pedal_target_at(t)

                if has_gravity:
                    self.data.qfrc_applied[:] = 0.0
                    self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]

                mujoco.mj_step(self.model, self.data)

                if self._rh_palm_gid >= 0 and self._lh_palm_gid >= 0 and self.data.ncon > 0:
                    for ci in range(self.data.ncon):
                        c = self.data.contact[ci]
                        if (c.geom1 == self._rh_palm_gid and c.geom2 == self._lh_palm_gid) or (
                            c.geom1 == self._lh_palm_gid and c.geom2 == self._rh_palm_gid
                        ):
                            hand_collisions += 1
                            break

                for arm in active_arms:
                    arm.observe_after_step()

                pedal_down = (
                    self._sustain_qadr >= 0 and float(self.data.qpos[self._sustain_qadr]) >= 0.5
                )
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
                                kv_phys, self._key_black.get(midi, False), is_thumb=is_thumb
                            )
                            vel_out = int(np.clip(round(0.45 * phys_vel + 0.55 * score_vel), 20, 127))
                            open_presses[midi] = (st, vel_out, phys_vel)
                            _record_strike_velocity(midi, score_vel, phys_vel)
                    elif depth < 0.0045:
                        key_peak_vel[midi] = 0.0
                        if midi in held_down:
                            held_down.discard(midi)
                            prev_p = open_presses.pop(midi, None)
                            if prev_p is not None:
                                strike_events.append((prev_p[0], midi, prev_p[1], round(t, 4)))
                                phys_strike_events.append((prev_p[0], midi, prev_p[2], round(t, 4)))

                if self._touch_sensors:
                    for sname, sadr in self._touch_sensors.items():
                        val = float(self.data.sensordata[sadr])
                        if val > tactile_peaks[sname]:
                            tactile_peaks[sname] = val

                if step_idx % frame_stride == 0:
                    frame_row = np.zeros(88, dtype=bool)
                    sound_row = np.zeros(88, dtype=bool)
                    for midi, qadr in self._key_q.items():
                        if float(self.data.qpos[qadr]) * self._key_scale.get(midi, 1.0) >= KEY_DOWN:
                            frame_row[midi - 21] = True
                            sound_row[midi - 21] = True
                        elif midi in sustain_latched:
                            sound_row[midi - 21] = True
                    key_roll_frames.append(frame_row)
                    sounding_roll_frames.append(sound_row)
                    pedal_roll_frames.append(pedal_down)

                if on_step is not None:
                    on_step(step_idx, t, self.model, self.data)

                if view is not None and (step_idx % 16 == 0):
                    view.sync()
                    if realtime:
                        ahead = t - (time.perf_counter() - wall_start)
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
        pedal_intervals = (
            phys_pedal_intervals
            if self._sustain_qadr >= 0
            else estimate_sustain_pedal(used_events)
        )

        return PlayResult(
            peaks={m: d for m, d in peaks.items() if d > 1e-5},
            intended=intended,
            skipped=skipped,
            duration=duration,
            strikes=strikes,
            max_travel_tip_z=max_travel_z,
            timing_residuals=residuals,
            final_strike_lead=float(np.mean(leads)) if leads else STRIKE_LEAD,
            strike_events=strike_events,
            phys_strike_events=phys_strike_events,
            pedal_intervals=pedal_intervals,
            hand_collisions=hand_collisions,
            layer_a_qp_steps=self.layer_a_qp_steps,
            key_roll_20hz=np.asarray(key_roll_frames, dtype=bool) if key_roll_frames else None,
            sounding_roll_20hz=np.asarray(sounding_roll_frames, dtype=bool) if sounding_roll_frames else None,
            pedal_roll_20hz=np.asarray(pedal_roll_frames, dtype=bool) if pedal_roll_frames else None,
            tactile_peak_n=tactile_peaks,
        )

    def _open_viewer(self, viewer: bool):
        if not viewer:
            return contextlib.nullcontext(None)
        try:
            import mujoco.viewer  # submodule is not loaded by `import mujoco`

            return mujoco.viewer.launch_passive(self.model, self.data)
        except RuntimeError as exc:
            if "mjpython" in str(exc):
                print("\n!!! macOS ERROR DETECTED !!!")
                print("Run this command instead:\n")
                print("    mjpython -m tests.sim_loop <json_path>\n")
                raise SystemExit(1) from exc
            raise
