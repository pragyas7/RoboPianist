"""Gymnasium-compatible Residual RL environment wrapping bimanual HandPlayer.

The DP fingering planner + IK + Layer A QP safety shield provides a strong
nominal controller (`action = 0` plays at ~95-100% key accuracy). An RL policy
outputs bounded low-dimensional residual corrections on top of the nominal
controller to learn micro-timing, fast-passage transitions, and virtuoso
ornaments without learning piano playing from scratch.

Observation space (float32, shape=(134,)):
  - [0:6]     RH gantry (tx, ty, tz, vx, vy, vz)
  - [6:12]    LH gantry (tx, ty, tz, vx, vy, vz)
  - [12:22]   Next upcoming intended key targets (5 RH + 5 LH normalized MIDI)
  - [22:110]  88 normalized piano key depressions (`qpos / KEY_DOWN` clipped [0, 1.5])
  - [110:120] 10-D fingertip `<touch>` peak contact forces (`tanh(F_N * 0.2)`, RH 1..5 + LH 1..5)
  - [120:130] 10-D per-finger proprioceptive tracking lag (`clip(mean(q_nom - q_act), -1, 1)`)
  - [130:132] 2-D per-hand active intended key deficit (`[rh_deficit, lh_deficit]`)
  - [132:134] 2-D per-hand signed neighbor-key lateral slip (`[rh_lat_slip, lh_lat_slip]`)

Action space (float32, shape=(16,), range=[-1, 1]):
  - [0:3]    RH gantry residual (d_tx, d_ty, d_tz) scaled by `gantry_residual_m`
  - [3:8]    RH per-finger tracking-error / virtual-stiffness residual (f1..f5)
  - [8:11]   LH gantry residual (d_tx, d_ty, d_tz) scaled by `gantry_residual_m`
  - [11:16]  LH per-finger tracking-error / virtual-stiffness residual (f1..f5)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from src.control.gantry_planner import plan_sustain_pedal_schedule
from src.control.player import (
    KEY_DOWN,
    TY_NOMINAL,
    TZ_HOVER,
    HandPlayer,
    ScheduledNote,
    load_events,
    schedule_notes,
)
from src.control.safety_shield import apply_layer_a_shield, compute_bimanual_hover

try:
    import gymnasium as gym
    from gymnasium import spaces as gym_spaces

    _BASE_ENV = gym.Env
    _HAS_GYM = True
except ImportError:  # pragma: no cover - lightweight fallback when gymnasium is not installed
    _BASE_ENV = object
    _HAS_GYM = False


@dataclass
class _SimpleBox:
    """Minimal Gym-compatible Box space when `gymnasium` is not installed."""

    low: np.ndarray
    high: np.ndarray
    shape: Tuple[int, ...]
    dtype: Any = np.float32

    def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        gen = rng or np.random.default_rng()
        return gen.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, x: np.ndarray) -> bool:
        arr = np.asarray(x)
        return arr.shape == self.shape and bool(np.all(arr >= self.low) and np.all(arr <= self.high))


def _make_box(low: float, high: float, shape: Tuple[int, ...]) -> Any:
    if _HAS_GYM:
        return gym_spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)
    return _SimpleBox(
        low=np.full(shape, low, dtype=np.float32),
        high=np.full(shape, high, dtype=np.float32),
        shape=shape,
        dtype=np.float32,
    )


class BimanualPianoResidualEnv(_BASE_ENV):
    """Residual RL environment on top of RoboPianist's bimanual MuJoCo controller."""

    OBS_DIM = 134
    ACT_DIM = 16
    TACTILE_SLICE = slice(110, 120)
    LAG_SLICE = slice(120, 130)
    CONTACT_ERR_SLICE = slice(130, 134)

    def __init__(
        self,
        events: Optional[Sequence[dict]] = None,
        plan_path: Optional[str] = None,
        hands: str = "both",
        control_hz: float = 50.0,
        gantry_residual_m: float = 0.008,
        finger_residual_rad: float = 0.08,
        finger_stiffness_gain: float = 1.35,
        scene_path: Optional[str] = None,
        randomize_physics: bool = False,
        hold_reward: float = 0.0,
        unintended_hold_penalty: float = 0.0,
    ) -> None:
        if events is None and plan_path is not None:
            events = load_events(plan_path)
        if not events:
            raise ValueError("Provide either `events` or `plan_path` with at least one event.")

        self.events = [dict(e) for e in events]
        self.hands = hands
        self.control_hz = float(control_hz)
        self.gantry_residual_m = float(gantry_residual_m)
        self.finger_residual_rad = float(finger_residual_rad)
        self.finger_stiffness_gain = float(finger_stiffness_gain)
        self.randomize_physics = bool(randomize_physics)
        # Optional dense frame-hold shaping (off by default): reward per fully-held 20 Hz
        # frame-equivalent (50ms) of an intended key inside [onset, release], and the mirrored
        # penalty for keys held outside any intended window (frame-F1 false positives). With the
        # predictive-trigger FSM it no longer improves TD-MPC2 frame F1 (see README ablation).
        self.hold_reward = float(hold_reward)
        self.unintended_hold_penalty = float(unintended_hold_penalty)
        self.player = HandPlayer(model_path=scene_path)
        self._base_key_stiff = {
            midi: float(self.player.model.jnt_stiffness[
                mujoco.mj_name2id(self.player.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            ])
            for midi in self.player._key_q
        }
        self._base_key_damp = {
            midi: float(self.player.model.dof_damping[
                self.player.model.jnt_dofadr[
                    mujoco.mj_name2id(self.player.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
                ]
            ])
            for midi in self.player._key_q
        }
        self._base_act_gain = self.player.model.actuator_gainprm[:, 0].copy()
        # The finger FSM also modulates damping mid-episode; snapshot it so reset() can undo that.
        self._base_act_damp = self.player.model.actuator_biasprm[:, 2].copy()

        self.observation_space = _make_box(-10.0, 10.0, (self.OBS_DIM,))
        self.action_space = _make_box(-1.0, 1.0, (self.ACT_DIM,))

        self._dt = float(self.player.model.opt.timestep)
        self._substeps = max(1, int(round(1.0 / (self.control_hz * self._dt))))
        self._has_gravity = float(np.linalg.norm(self.player.model.opt.gravity)) > 1e-6

        self._t = 0.0
        self._duration = 1.0
        self._active_arms = []
        self._intended_notes: List[ScheduledNote] = []
        self._intended_pitches: set[int] = set()
        self._matched_note_idxs: set[int] = set()
        self._held_down: set[int] = set()
        self._strikes_1khz: List[Tuple[float, int]] = []
        self._total_strikes = 0
        self._total_hits = 0
        self._total_strays = 0
        self._total_collisions = 0
        self._step_tactile_peak = np.zeros(10, dtype=np.float32)
        self._step_finger_lag = np.zeros(10, dtype=np.float32)
        self._step_contact_err = np.zeros(4, dtype=np.float32)
        self._pedal_schedule: List[Tuple[float, float]] = []
        self._rng = np.random.default_rng()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if _HAS_GYM:
            super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "events" in options:
            self.events = [dict(e) for e in options["events"]]

        use_rh = self.hands in ("right", "both")
        use_lh = self.hands in ("left", "both") and self.player.lh is not None
        rh_notes = schedule_notes(self.events, staff=1) if use_rh else []
        lh_notes = schedule_notes(self.events, staff=2) if use_lh else []

        mujoco.mj_resetData(self.player.model, self.player.data)
        if self.randomize_physics:
            # Domain randomization: perturb key spring stiffness (+/-10%) and actuator gain (+/-8%)
            stiff_scale = float(self._rng.uniform(0.90, 1.10))
            gain_scale = float(self._rng.uniform(0.92, 1.08))
        else:
            stiff_scale = 1.0
            gain_scale = 1.0
        for midi, base_k in self._base_key_stiff.items():
            jid = mujoco.mj_name2id(self.player.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid >= 0:
                self.player.model.jnt_stiffness[jid] = base_k * stiff_scale
                dof = int(self.player.model.jnt_dofadr[jid])
                self.player.model.dof_damping[dof] = self._base_key_damp[midi]
        self.player._counterweight_keys_for_gravity()
        for aid in range(self.player.model.nu):
            name = mujoco.mj_id2name(self.player.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if name.startswith(("rh_A_", "lh_A_")):
                g = float(self._base_act_gain[aid]) * gain_scale
                self.player.model.actuator_gainprm[aid, 0] = g
                self.player.model.actuator_biasprm[aid, 1] = -g
                self.player.model.actuator_biasprm[aid, 2] = float(self._base_act_damp[aid])
        self._active_arms = []
        end_times: List[float] = []
        if use_rh and rh_notes:
            _, dur_rh = self.player.rh.init_run(rh_notes)
            self.player.rh.write_initial_state()
            end_times.append(dur_rh)
            self._active_arms.append(self.player.rh)
        else:
            park_tx = float(self.player.rh._joint_range[self.player.rh._gantry_map["tx"]][1])
            self.player.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            self.player.rh._joints = self.player.rh._idle_joints()
            self.player.rh.write_initial_state()
        if self.player.lh is not None:
            if use_lh and lh_notes:
                _, dur_lh = self.player.lh.init_run(lh_notes)
                self.player.lh.write_initial_state()
                end_times.append(dur_lh)
                self._active_arms.append(self.player.lh)
            else:
                park_tx = float(self.player.lh._joint_range[self.player.lh._gantry_map["tx"]][0])
                self.player.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
                self.player.lh._joints = self.player.lh._idle_joints()
                self.player.lh.write_initial_state()

        mujoco.mj_forward(self.player.model, self.player.data)
        self._duration = max(end_times) if end_times else 0.5
        self._t = 0.0
        self._intended_notes = sorted(rh_notes + lh_notes, key=lambda n: (n.onset, n.pitch))
        self._intended_pitches = {n.pitch for n in self._intended_notes}
        self._pedal_schedule = plan_sustain_pedal_schedule(self.events, self._intended_notes, self._duration)
        self._pitch_windows: Dict[int, List[Tuple[float, float]]] = {}
        for n in self._intended_notes:
            self._pitch_windows.setdefault(n.pitch, []).append((n.onset - 0.06, n.release + 0.06))
        self._hold_credit = 0.0
        self._target_hold_s = sum(max(0.0, n.release - n.onset) for n in self._intended_notes)
        self._unintended_hold_s = 0.0
        self._matched_note_idxs = set()
        self._held_down = set()
        self._strikes_1khz = []
        self._total_strikes = 0
        self._total_hits = 0
        self._total_strays = 0
        self._total_collisions = 0
        self._step_tactile_peak = np.zeros(10, dtype=np.float32)
        self._step_finger_lag = np.zeros(10, dtype=np.float32)
        self._step_contact_err = np.zeros(4, dtype=np.float32)

        return self._get_obs(), self._info()

    @staticmethod
    def _finger_joint_groups(prefix: str) -> Dict[int, Tuple[str, ...]]:
        return {
            1: (f"{prefix}_THJ5", f"{prefix}_THJ4", f"{prefix}_THJ3", f"{prefix}_THJ2", f"{prefix}_THJ1"),
            2: (f"{prefix}_FFJ4", f"{prefix}_FFJ3", f"{prefix}_FFJ2", f"{prefix}_FFJ1"),
            3: (f"{prefix}_MFJ4", f"{prefix}_MFJ3", f"{prefix}_MFJ2", f"{prefix}_MFJ1"),
            4: (f"{prefix}_RFJ4", f"{prefix}_RFJ3", f"{prefix}_RFJ2", f"{prefix}_RFJ1"),
            5: (f"{prefix}_LFJ5", f"{prefix}_LFJ4", f"{prefix}_LFJ3", f"{prefix}_LFJ2", f"{prefix}_LFJ1"),
        }

    def _read_tactile_raw(self) -> np.ndarray:
        out = np.zeros(10, dtype=np.float32)
        sensors = self.player._touch_sensors
        if not sensors:
            return out
        sd = self.player.data.sensordata
        for s_idx, side in enumerate(("rh", "lh")):
            for f in range(1, 6):
                sadr = sensors.get(f"{side}_touch_{f}")
                if sadr is not None:
                    out[s_idx * 5 + (f - 1)] = float(sd[sadr])
        return out

    def _compute_finger_lag(self) -> np.ndarray:
        """Per-finger signed proprioceptive tracking lag `mean(q_nom - q_act)` (RH 1..5, LH 1..5)."""
        lag = np.zeros(10, dtype=np.float32)
        d = self.player.data
        for h_idx, arm in enumerate((self.player.rh, self.player.lh)):
            if arm is None:
                continue
            groups = self._finger_joint_groups(arm.prefix)
            for f_idx, jnames in groups.items():
                diffs = [
                    float(arm._joints[jn]) - float(d.qpos[arm._joint_q[jn]])
                    for jn in jnames
                    if jn in arm._joints and jn in arm._joint_q
                ]
                if diffs:
                    lag[h_idx * 5 + (f_idx - 1)] = float(np.clip(np.mean(diffs) * 2.5, -1.0, 1.0))
        return lag

    def _compute_contact_err(self) -> np.ndarray:
        """Per-hand active key deficit & signed neighbor-key lateral slip `[rh_def, lh_def, rh_lat, lh_lat]`."""
        err = np.zeros(4, dtype=np.float32)
        d = self.player.data
        for h_idx, arm in enumerate((self.player.rh, self.player.lh)):
            if arm is None or arm not in self._active_arms or not hasattr(arm, "_active"):
                continue
            deficits: List[float] = []
            slips: List[float] = []
            for f_idx in range(1, 6):
                act = arm._active[f_idx]
                if act is None:
                    continue
                p = int(act.note.pitch)
                qadr = self.player._key_q.get(p)
                scale = self.player._key_scale.get(p, 1.0)
                depth = (float(d.qpos[qadr]) * scale) / KEY_DOWN if qadr is not None else 0.0
                deficits.append(float(np.clip(1.0 - depth, 0.0, 1.0)))
                right_d = 0.0
                left_d = 0.0
                for dp in (1, 2):
                    qr = self.player._key_q.get(p + dp)
                    ql = self.player._key_q.get(p - dp)
                    if qr is not None:
                        sr = self.player._key_scale.get(p + dp, 1.0)
                        right_d += float(np.clip((d.qpos[qr] * sr) / KEY_DOWN, 0.0, 1.0))
                    if ql is not None:
                        sl = self.player._key_scale.get(p - dp, 1.0)
                        left_d += float(np.clip((d.qpos[ql] * sl) / KEY_DOWN, 0.0, 1.0))
                slips.append(float(np.clip(right_d - left_d, -1.0, 1.0)))
            if deficits:
                err[h_idx] = float(np.mean(deficits))
                err[2 + h_idx] = float(np.mean(slips))
        return err

    def _apply_residual(self, arm, act_slice: np.ndarray) -> None:
        """Apply bounded Cartesian gantry offset + ctrl-only per-finger virtual-stiffness residual."""
        g_off = act_slice[:3] * self.gantry_residual_m
        f_gain = act_slice[3:8] * self.finger_stiffness_gain
        gantry_cmd = arm._gantry + g_off
        joints_cmd = dict(arm._joints)
        d = self.player.data
        groups = self._finger_joint_groups(arm.prefix)
        for f_idx, jnames in groups.items():
            beta = float(f_gain[f_idx - 1])
            if abs(beta) < 1e-5:
                continue
            for jn in jnames:
                if jn in joints_cmd and jn in arm._joint_q:
                    q_act = float(d.qpos[arm._joint_q[jn]])
                    q_nom = float(joints_cmd[jn])
                    # Pure position-target error amplification (strictly clamped to real ctrlrange)
                    joints_cmd[jn] = float(q_nom + beta * (q_nom - q_act))
        w_beta = float(np.mean(f_gain))
        if abs(w_beta) > 1e-5:
            for jn in (f"{arm.prefix}_WRJ2", f"{arm.prefix}_WRJ1"):
                if jn in joints_cmd and jn in arm._joint_q:
                    q_act = float(d.qpos[arm._joint_q[jn]])
                    q_nom = float(joints_cmd[jn])
                    joints_cmd[jn] = float(q_nom + w_beta * (q_nom - q_act))
        arm._command(gantry_cmd, joints_cmd)

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.ACT_DIM), -1.0, 1.0)
        rh_act = act[:8]
        lh_act = act[8:16]
        use_both = (
            self.player.rh in self._active_arms
            and self.player.lh is not None
            and self.player.lh in self._active_arms
        )

        step_hits = 0
        step_timing_bonus = 0.0
        step_strays = 0
        step_collisions = 0
        step_hold = 0.0
        step_unintended_hold = 0.0
        frame_dt = 0.05
        t_end = self._t + self._substeps * self._dt
        step_notes = [n for n in self._intended_notes if n.onset < t_end and n.release > self._t]
        tac_peak = np.zeros(10, dtype=np.float32)
        lag_acc = np.zeros(10, dtype=np.float32)
        cerr_acc = np.zeros(4, dtype=np.float32)
        n_sub = 0

        for _ in range(self._substeps):
            if self._t >= self._duration:
                break

            rh_hover = False
            lh_hover = False
            if use_both:
                rh_hover, lh_hover = compute_bimanual_hover(self.player.rh, self.player.lh, self._t)

            for arm in self._active_arms:
                arm.step_control(
                    self._t,
                    self._dt,
                    prefer_hover=(rh_hover if arm is self.player.rh else lh_hover),
                )

            if use_both:
                apply_layer_a_shield(self.player.rh, self.player.lh, self.player._layer_a_qp, self._dt)

            for arm in self._active_arms:
                arm_act = rh_act if arm is self.player.rh else lh_act
                if np.any(arm_act):
                    self._apply_residual(arm, arm_act)

            if self.player.lh is not None and self.player.lh not in self._active_arms:
                self.player.lh._command(self.player.lh._gantry, self.player.lh._joints)
            if self.player.rh not in self._active_arms:
                self.player.rh._command(self.player.rh._gantry, self.player.rh._joints)
            if self.player._sustain_act_id >= 0:
                ped_cmd = 1.0 if any((a - 0.020) <= self._t < (b - 0.020) for a, b in self._pedal_schedule) else 0.0
                self.player.data.ctrl[self.player._sustain_act_id] = ped_cmd

            if self._has_gravity:
                self.player.data.qfrc_applied[:] = 0.0
                self.player.data.qfrc_applied[self.player._arm_dofs] = self.player.data.qfrc_bias[
                    self.player._arm_dofs
                ]

            mujoco.mj_step(self.player.model, self.player.data)

            if (
                self.player._rh_palm_gid >= 0
                and self.player._lh_palm_gid >= 0
                and self.player.data.ncon > 0
            ):
                for ci in range(self.player.data.ncon):
                    c = self.player.data.contact[ci]
                    if (c.geom1 == self.player._rh_palm_gid and c.geom2 == self.player._lh_palm_gid) or (
                        c.geom1 == self.player._lh_palm_gid and c.geom2 == self.player._rh_palm_gid
                    ):
                        step_collisions += 1
                        break

            for arm in self._active_arms:
                arm.observe_after_step()

            tac_peak = np.maximum(tac_peak, self._read_tactile_raw())
            lag_acc += self._compute_finger_lag()
            cerr_acc += self._compute_contact_err()
            n_sub += 1

            for note in step_notes:
                if note.onset <= self._t < note.release:
                    qadr = self.player._key_q.get(note.pitch)
                    if qadr is None:
                        continue
                    frac = float(self.player.data.qpos[qadr]) * self.player._key_scale.get(note.pitch, 1.0) / KEY_DOWN
                    # Full credit for a bottomed-out key, small partial-depth shaping otherwise
                    credit = 1.0 if frac >= 1.0 else 0.25 * float(np.clip(frac, 0.0, 1.0))
                    step_hold += credit * self._dt / frame_dt
                    self._hold_credit += credit * self._dt

            for midi, qadr in self.player._key_q.items():
                depth = float(self.player.data.qpos[qadr]) * self.player._key_scale.get(midi, 1.0)
                if depth >= KEY_DOWN:
                    if not any(a <= self._t <= b for a, b in self._pitch_windows.get(midi, ())):
                        step_unintended_hold += self._dt / frame_dt
                        self._unintended_hold_s += self._dt
                    if midi not in self._held_down:
                        self._held_down.add(midi)
                        self._total_strikes += 1
                        self._strikes_1khz.append((round(self._t, 4), midi))
                        matched_idx = None
                        for idx, note in enumerate(self._intended_notes):
                            if idx in self._matched_note_idxs:
                                continue
                            if note.pitch == midi and (note.onset - 0.06) <= self._t <= (note.release + 0.16):
                                matched_idx = idx
                                break
                        if matched_idx is not None:
                            self._matched_note_idxs.add(matched_idx)
                            step_hits += 1
                            self._total_hits += 1
                            lat_err = abs(self._t - self._intended_notes[matched_idx].onset)
                            if lat_err <= 0.06:
                                step_timing_bonus += 0.25 * (1.0 - lat_err / 0.06)
                        elif midi not in self._intended_pitches:
                            step_strays += 1
                            self._total_strays += 1
                elif depth < 0.002:
                    self._held_down.discard(midi)

            self._t += self._dt

        self._total_collisions += step_collisions
        self._step_tactile_peak = np.tanh(tac_peak * 0.2).astype(np.float32)
        denom = float(max(1, n_sub))
        self._step_finger_lag = (lag_acc / denom).astype(np.float32)
        self._step_contact_err = (cerr_acc / denom).astype(np.float32)
        action_pen = 0.0025 * float(np.sum(act * act))
        reward = float(
            step_hits * 1.0
            + step_timing_bonus
            + self.hold_reward * step_hold
            - self.unintended_hold_penalty * step_unintended_hold
            - step_strays * 2.0
            - step_collisions * 5.0
            - action_pen
        )
        terminated = bool(self._t >= self._duration)
        truncated = False
        return self._get_obs(), reward, terminated, truncated, self._info()

    @property
    def episode_strikes(self) -> List[Tuple[float, int]]:
        """Exact 1 kHz physical key-strike timestamps `(time_sec, midi)` from the current episode."""
        return list(self._strikes_1khz)

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        d = self.player.data
        # RH gantry pos + vel
        rh = self.player.rh
        for i, axis in enumerate(("tx", "ty", "tz")):
            obs[i] = float(d.qpos[rh._joint_q[rh._gantry_map[axis]]])
            obs[3 + i] = float(d.qvel[rh._joint_dof[rh._gantry_map[axis]]]) * 0.2
        # LH gantry pos + vel
        if self.player.lh is not None:
            lh = self.player.lh
            for i, axis in enumerate(("tx", "ty", "tz")):
                obs[6 + i] = float(d.qpos[lh._joint_q[lh._gantry_map[axis]]])
                obs[9 + i] = float(d.qvel[lh._joint_dof[lh._gantry_map[axis]]]) * 0.2
        # Next 5 upcoming RH + 5 upcoming LH notes normalized to [0, 1]
        up_rh = [n.pitch for n in self._intended_notes if n.staff == 1 and n.onset >= self._t - 0.05][:5]
        up_lh = [n.pitch for n in self._intended_notes if n.staff == 2 and n.onset >= self._t - 0.05][:5]
        for i, p in enumerate(up_rh):
            obs[12 + i] = (p - 21.0) / 87.0
        for i, p in enumerate(up_lh):
            obs[17 + i] = (p - 21.0) / 87.0
        # 88 key depressions normalized by KEY_DOWN
        for midi in range(21, 109):
            qadr = self.player._key_q.get(midi)
            if qadr is not None:
                scale = self.player._key_scale.get(midi, 1.0)
                obs[22 + (midi - 21)] = float(np.clip((d.qpos[qadr] * scale) / KEY_DOWN, 0.0, 1.5))
        # 10-D fingertip <touch> peak contact forces + 10-D proprioceptive tracking lag + 4-D contact errors
        obs[110:120] = self._step_tactile_peak
        obs[120:130] = self._step_finger_lag
        obs[130:134] = self._step_contact_err
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _info(self) -> Dict[str, Any]:
        return {
            "time": round(self._t, 4),
            "duration": round(self._duration, 4),
            "hits": self._total_hits,
            "planned": len(self._intended_notes),
            "strikes": self._total_strikes,
            "strays": self._total_strays,
            "hand_collisions": self._total_collisions,
            "hold_frac": round(self._hold_credit / max(1e-6, self._target_hold_s), 4),
            "unintended_hold_s": round(self._unintended_hold_s, 4),
            "tactile": self._step_tactile_peak.copy(),
            "finger_lag": self._step_finger_lag.copy(),
            "contact_err": self._step_contact_err.copy(),
        }
