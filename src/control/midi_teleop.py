"""Real-Time Zero-Lookahead Streaming MIDI & Keyboard Teleop for RoboPianist.

Drives the bimanual Shadow Hands + physical 1-DOF CC64 sustain pedal in MuJoCo strictly
online—processing incoming `(note_on, note_off, cc64)` events with ZERO future lookahead:
  1. `OnlineFingeringAssigner`: microsecond biomechanical finger allocator tracking live
     held fingers per hand, natural lateral geometry, and thumb-on-black avoidance.
  2. `StreamingPianoTeleop`: real-time MuJoCo physics loop accepting live events from:
     - USB / virtual MIDI controllers via `mido` / `python-rtmidi` (`--midi-port`),
     - Live event-by-event MIDI file streaming (`--midi-file`, zero external deps!),
     - Interactive terminal QWERTY piano (`--keyboard`: `a w s e d f t g y h u j k` = C4-C5,
       `space` = CC64 sustain pedal).

Usage:
    robopianist teleop --midi-file data/raw/repertoire/robopianist_twinkle_rousseau.mid --max-seconds 10
    robopianist teleop --keyboard
    robopianist teleop --midi-port "IAC Driver Bus 1" --viewer
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from src.control.finger_fsm import MAX_GANTRY_SPEED, MAX_JOINT_SPEED, slew
from src.control.gantry_planner import ScheduledNote
from src.control.ik import (
    KEY_DOWN,
    TY_NOMINAL,
    TZ_PRESS,
)
from src.control.player import HandPlayer, calibrate_physical_velocity
from src.fingering.constraints import BiomechanicalHand


# Natural finger pitch offsets (semitones relative to palm center finger 3)
_RH_SEMITONE_OFF = {1: -4.0, 2: -2.0, 3: 0.0, 4: 2.0, 5: 4.5}
_LH_SEMITONE_OFF = {5: -4.5, 4: -2.0, 3: 0.0, 2: 2.0, 1: 4.0}

# QWERTY keyboard -> MIDI pitch mapping (C4..C5)
QWERTY_MIDI_MAP: Dict[str, int] = {
    "a": 60, "w": 61, "s": 62, "e": 63, "d": 64, "f": 65,
    "t": 66, "g": 67, "y": 68, "h": 69, "u": 70, "j": 71, "k": 72,
    "z": 48, "x": 50, "c": 52, "v": 53, "b": 55, "n": 57, "m": 59,
}


@dataclass
class TeleopEvent:
    time_sec: float
    kind: str  # "note_on", "note_off", "cc64"
    pitch: int  # MIDI pitch (21..108) or CC64 value (0..127)
    velocity: int = 80


@dataclass
class TeleopResult:
    duration: float
    events_received: int
    notes_requested: int
    notes_hit: int
    hit_pct: float
    mean_latency_ms: float
    strikes: List[Tuple[float, int]]
    strike_events: List[Tuple[float, int, int, float]]
    pedal_intervals: List[Tuple[float, float]]


class OnlineFingeringAssigner:
    """Zero-lookahead biomechanical finger allocator for live streaming MIDI."""

    def __init__(self, split_pitch: int = 60) -> None:
        self.split_pitch = int(split_pitch)
        self.bio = {
            "right": BiomechanicalHand(hand="right"),
            "left": BiomechanicalHand(hand="left"),
        }
        self.held: Dict[str, Dict[int, int]] = {"right": {}, "left": {}}  # finger -> pitch
        self.palm_pitch: Dict[str, float] = {"right": 67.0, "left": 53.0}

    def reset(self) -> None:
        self.held = {"right": {}, "left": {}}
        self.palm_pitch = {"right": 67.0, "left": 53.0}

    def assign_note_on(self, pitch: int) -> Tuple[str, int, List[int]]:
        """Assign incoming MIDI `pitch` to `(hand, finger, released_fingers)` using dynamic hand proximity."""
        rh_free = [f for f in range(1, 6) if f not in self.held["right"]]
        lh_free = [f for f in range(1, 6) if f not in self.held["left"]]

        def _hand_score(h: str, free_f: List[int]) -> float:
            # Soft prior around split_pitch + strong distance to current palm
            dist = abs(float(pitch) - self.palm_pitch[h])
            split_pen = max(0.0, float(self.split_pitch - pitch)) * 1.1 if h == "right" else max(0.0, float(pitch - self.split_pitch)) * 1.1
            full_pen = 0.0 if free_f else 25.0
            other = "left" if h == "right" else "right"
            cross_pen = 0.0
            for op in self.held[other].values():
                if h == "right" and pitch < op:
                    cross_pen += 50.0
                if h == "left" and pitch > op:
                    cross_pen += 50.0
            return dist + split_pen + full_pen + cross_pen

        hand = "right" if _hand_score("right", rh_free) <= _hand_score("left", lh_free) else "left"

        # Physically release any held note in the same hand that exceeds a playable 11-semitone span
        # (e.g., Rousseau Twinkle's 4-second bass octave held by sustain pedal during Alberti leaps)
        released_f: List[int] = []
        for hf, hp in list(self.held[hand].items()):
            if abs(pitch - hp) > 11:
                del self.held[hand][hf]
                released_f.append(hf)

        free_f = [f for f in range(1, 6) if f not in self.held[hand]]
        cands = free_f if free_f else [1, 2, 3, 4, 5]
        offs = _RH_SEMITONE_OFF if hand == "right" else _LH_SEMITONE_OFF
        is_black = self.bio[hand].is_black_key(pitch)

        best_f = cands[0]
        best_cost = float("inf")
        for f in cands:
            target_palm = float(pitch) - offs[f]
            cost = abs(target_palm - self.palm_pitch[hand])
            if f == 1 and is_black:
                cost += 6.0
            for hf, hp in self.held[hand].items():
                if hand == "right":
                    if (f < hf and pitch > hp) or (f > hf and pitch < hp):
                        cost += 25.0
                else:
                    if (f < hf and pitch < hp) or (f > hf and pitch > hp):
                        cost += 25.0
            if cost < best_cost:
                best_cost = cost
                best_f = f

        self.held[hand][best_f] = pitch
        self.palm_pitch[hand] = 0.35 * self.palm_pitch[hand] + 0.65 * (float(pitch) - offs[best_f])
        return hand, best_f, released_f

    def release_pitch(self, pitch: int) -> Optional[Tuple[str, int]]:
        for hand in ("right", "left"):
            for f, p in list(self.held[hand].items()):
                if p == pitch:
                    del self.held[hand][f]
                    return hand, f
        return None


class StreamingPianoTeleop:
    """Real-time zero-lookahead MuJoCo bimanual teleop controller."""

    def __init__(self, split_pitch: int = 60, model_path: Optional[str] = None) -> None:
        self.player = HandPlayer(model_path=model_path)
        self.assigner = OnlineFingeringAssigner(split_pitch=split_pitch)
        self.model = self.player.model
        self.data = self.player.data

    def _compute_hand_targets(
        self,
        arm,
        active_notes: Dict[int, Tuple[int, int, float]],  # finger -> (pitch, vel, onset_t)
        cur_gantry: np.ndarray,
        t: float,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Solve instant cached online gantry + 5-finger IK targets for live pressed keys."""
        if not active_notes:
            g = np.array([cur_gantry[0], TY_NOMINAL, TZ_PRESS], dtype=float)
            j = arm._idle_joints()
            for f in range(1, 6):
                j.update(arm._retract_finger_joints(f, "white"))
            return g, j

        live_cluster = [
            ScheduledNote(pitch=pitch, finger=f, onset=0.0, release=0.5, velocity=vel)
            for f, (pitch, vel, _) in sorted(active_notes.items())
        ]
        pose = arm._compute_cluster_pose(live_cluster)
        gantry_err = abs(float(cur_gantry[0]) - float(pose.tx))
        moving = gantry_err > 0.016
        g = np.array(
            [
                float(np.clip(pose.tx, *arm._joint_range[arm._gantry_map["tx"]])),
                float(np.clip(pose.ty, *arm._joint_range[arm._gantry_map["ty"]])),
                TZ_PRESS,
            ],
            dtype=float,
        )
        joints = arm._idle_joints()
        regime = "black" if pose.has_black else "white"
        for f in range(1, 6):
            if f not in active_notes:
                joints.update(arm._retract_finger_joints(f, regime))

        # Arrival & re-trigger hover gate at constant TZ_PRESS (retracted fingers stay clear!)
        for f, (_, _, on_t) in active_notes.items():
            if moving or (t - on_t) < 0.020:
                joints.update(arm._retract_finger_joints(f, regime))
            else:
                for jn in arm._finger_joint_names[f]:
                    if jn in pose.press_joints:
                        joints[jn] = pose.press_joints[jn]
        return g, joints

    def run_stream(
        self,
        events: Sequence[TeleopEvent],
        max_seconds: Optional[float] = None,
        viewer: bool = False,
        realtime: bool = False,
    ) -> TeleopResult:
        """Execute a timestamped stream of online MIDI events strictly causally (zero lookahead)."""
        # Strictly order note_off before note_on at identical timestamps (classic legato MIDI!)
        ev_sorted = sorted(events, key=lambda e: (e.time_sec, 0 if e.kind == "note_off" else 1))
        if not ev_sorted:
            return TeleopResult(0.0, 0, 0, 0, 100.0, 0.0, [], [], [])
        # Trim leading silence >0.5s
        t0_ev = ev_sorted[0].time_sec
        if t0_ev > 0.5:
            shift = t0_ev - 0.25
            ev_sorted = [TeleopEvent(e.time_sec - shift, e.kind, e.pitch, e.velocity) for e in ev_sorted]
        if max_seconds is not None:
            ev_sorted = [e for e in ev_sorted if e.time_sec <= float(max_seconds)]
            if not ev_sorted:
                return TeleopResult(0.0, 0, 0, 0, 100.0, 0.0, [], [], [])

        def _ready_joints(arm) -> Dict[str, float]:
            j = arm._idle_joints()
            for f in range(1, 6):
                j.update(arm._retract_finger_joints(f, "white"))
            return j

        self.assigner.reset()
        mujoco.mj_resetData(self.model, self.data)
        self.player.rh._gantry = np.array([0.74, TY_NOMINAL, TZ_PRESS], dtype=float)
        self.player.rh._joints = _ready_joints(self.player.rh)
        self.player.rh.write_initial_state()
        if self.player.lh is not None:
            self.player.lh._gantry = np.array([0.52, TY_NOMINAL, TZ_PRESS], dtype=float)
            self.player.lh._joints = _ready_joints(self.player.lh)
            self.player.lh.write_initial_state()
        mujoco.mj_forward(self.model, self.data)

        # Boost flexion servo tracking for crisp zero-lookahead response (restored in finally)
        saved_gains: List[Tuple[int, float, float, float]] = []
        for arm in (self.player.rh, self.player.lh):
            if arm is None:
                continue
            for aids in arm._flex_acts.values():
                for aid in aids:
                    saved_gains.append(
                        (
                            aid,
                            float(self.model.actuator_gainprm[aid, 0]),
                            float(self.model.actuator_biasprm[aid, 1]),
                            float(self.model.actuator_biasprm[aid, 2]),
                        )
                    )
                    kp = arm._base_flex_kp[aid] * 2.15
                    kv = arm._base_flex_kv[aid] * 1.10
                    self.model.actuator_gainprm[aid, 0] = kp
                    self.model.actuator_biasprm[aid, 1] = -kp
                    self.model.actuator_biasprm[aid, 2] = -kv

        dt = float(self.model.opt.timestep)
        has_gravity = abs(float(self.model.opt.gravity[2])) > 1e-6
        duration = max(e.time_sec for e in ev_sorted) + 0.55

        active: Dict[str, Dict[int, Tuple[int, int, float]]] = {"right": {}, "left": {}}
        requested_onsets: List[Tuple[float, int]] = []
        held_down = set()
        strikes: List[Tuple[float, int]] = []
        open_presses: Dict[int, Tuple[float, int]] = {}
        strike_events: List[Tuple[float, int, int, float]] = []
        pedal_down_cmd = 0.0
        pedal_intervals: List[Tuple[float, float]] = []
        ped_open: Optional[float] = None

        ev_idx = 0
        t = 0.0
        step = 0
        wall0 = time.perf_counter()

        try:
            with self.player._open_viewer(viewer) as view:
                if view is not None:
                    view.cam.lookat[:] = [0.64, -0.10, 0.04]
                    view.cam.distance = 0.85
                    view.cam.azimuth = 115.0
                    view.cam.elevation = -32.0
                    view.sync()

                while t <= duration and (view is None or view.is_running()):
                    # Ingest ONLY events with e.time_sec <= t (strict zero lookahead!)
                    while ev_idx < len(ev_sorted) and ev_sorted[ev_idx].time_sec <= t:
                        e = ev_sorted[ev_idx]
                        ev_idx += 1
                        if e.kind == "note_on" and e.velocity > 0 and 21 <= e.pitch <= 108:
                            # Release any prior assignment on the exact same pitch before re-striking
                            prev_rel = self.assigner.release_pitch(e.pitch)
                            if prev_rel is not None:
                                active[prev_rel[0]].pop(prev_rel[1], None)
                            hand, fg, rel_fs = self.assigner.assign_note_on(e.pitch)
                            for rf in rel_fs:
                                active[hand].pop(rf, None)
                            active[hand][fg] = (e.pitch, e.velocity, t)
                            requested_onsets.append((t, e.pitch))
                        elif e.kind == "note_off" or (e.kind == "note_on" and e.velocity == 0):
                            rel = self.assigner.release_pitch(e.pitch)
                            if rel is not None:
                                active[rel[0]].pop(rel[1], None)
                        elif e.kind == "cc64":
                            pedal_down_cmd = 1.0 if e.pitch >= 64 else 0.0

                    # Update gantry + finger targets online every 2ms (step_dt = 2 * dt)
                    if step % 2 == 0:
                        step_dt = 2.0 * dt
                        rh_g_des, rh_j_des = self._compute_hand_targets(
                            self.player.rh, active["right"], self.player.rh._gantry, t
                        )
                        lh_g_des, lh_j_des = (
                            self._compute_hand_targets(self.player.lh, active["left"], self.player.lh._gantry, t)
                            if self.player.lh is not None
                            else (None, None)
                        )
                        # Enforce minimum bimanual palm separation (75mm)
                        if lh_g_des is not None and rh_g_des[0] - lh_g_des[0] < 0.075:
                            mid = 0.5 * (rh_g_des[0] + lh_g_des[0])
                            rh_g_des[0] = mid + 0.038
                            lh_g_des[0] = mid - 0.038

                        self.player.rh._gantry = slew(self.player.rh._gantry, rh_g_des, MAX_GANTRY_SPEED * 2.2 * step_dt)
                        for jn, tgt in rh_j_des.items():
                            cur = self.player.rh._joints.get(jn, 0.0)
                            self.player.rh._joints[jn] = float(
                                cur + np.clip(tgt - cur, -MAX_JOINT_SPEED * 2.5 * step_dt, MAX_JOINT_SPEED * 2.5 * step_dt)
                            )
                        self.player.rh._command(self.player.rh._gantry, self.player.rh._joints)

                        if self.player.lh is not None and lh_g_des is not None and lh_j_des is not None:
                            self.player.lh._gantry = slew(self.player.lh._gantry, lh_g_des, MAX_GANTRY_SPEED * 2.2 * step_dt)
                            for jn, tgt in lh_j_des.items():
                                cur = self.player.lh._joints.get(jn, 0.0)
                                self.player.lh._joints[jn] = float(
                                    cur + np.clip(tgt - cur, -MAX_JOINT_SPEED * 2.5 * step_dt, MAX_JOINT_SPEED * 2.5 * step_dt)
                                )
                            self.player.lh._command(self.player.lh._gantry, self.player.lh._joints)

                        if self.player._sustain_act_id >= 0:
                            self.data.ctrl[self.player._sustain_act_id] = pedal_down_cmd

                    if has_gravity:
                        self.data.qfrc_applied[:] = 0.0
                        self.data.qfrc_applied[self.player._arm_dofs] = self.data.qfrc_bias[self.player._arm_dofs]
                    mujoco.mj_step(self.model, self.data)

                    # Physical sustain pedal telemetry
                    p_down = bool(self.player._sustain_qadr >= 0 and float(self.data.qpos[self.player._sustain_qadr]) >= 0.5)
                    if p_down and ped_open is None:
                        ped_open = round(t, 4)
                    elif not p_down and ped_open is not None:
                        pedal_intervals.append((ped_open, round(t, 4)))
                        ped_open = None

                    # Key strikes
                    for midi, qadr in self.player._key_q.items():
                        scale = self.player._key_scale.get(midi, 1.0)
                        depth = float(self.data.qpos[qadr]) * scale
                        if depth >= KEY_DOWN:
                            if midi not in held_down:
                                held_down.add(midi)
                                st = round(t, 4)
                                strikes.append((st, midi))
                                kv = abs(float(self.data.qvel[self.player._key_dof[midi]])) * scale
                                pvel = calibrate_physical_velocity(kv, self.player._key_black.get(midi, False))
                                open_presses[midi] = (st, pvel)
                        elif depth < 0.0045 and midi in held_down:
                            held_down.discard(midi)
                            prev = open_presses.pop(midi, None)
                            if prev is not None:
                                strike_events.append((prev[0], midi, prev[1], round(t, 4)))

                    if view is not None and step % 16 == 0:
                        view.sync()
                    if realtime and step % 16 == 0:
                        ahead = t - (time.perf_counter() - wall0)
                        if ahead > 0.0:
                            time.sleep(ahead)

                    step += 1
                    t += dt
        finally:
            for aid, kp0, bp1, bp2 in saved_gains:
                self.model.actuator_gainprm[aid, 0] = kp0
                self.model.actuator_biasprm[aid, 1] = bp1
                self.model.actuator_biasprm[aid, 2] = bp2

        for midi, (st, pvel) in open_presses.items():
            strike_events.append((st, midi, pvel, round(duration, 4)))
        if ped_open is not None:
            pedal_intervals.append((ped_open, round(duration, 4)))

        # Match online strikes against requested note_on events (within 220ms zero-lookahead window)
        used_s = set()
        lats_ms = []
        for req_t, req_p in requested_onsets:
            best_i = None
            best_lat = 0.25
            for i, (st, pm) in enumerate(strikes):
                if i in used_s or pm != req_p:
                    continue
                lat = st - req_t
                if -0.02 <= lat <= 0.22 and lat < best_lat:
                    best_lat = lat
                    best_i = i
            if best_i is not None:
                used_s.add(best_i)
                lats_ms.append(best_lat * 1000.0)

        hits = len(lats_ms)
        req_n = len(requested_onsets)
        return TeleopResult(
            duration=round(duration, 2),
            events_received=len(ev_sorted),
            notes_requested=req_n,
            notes_hit=hits,
            hit_pct=round(100.0 * hits / max(1, req_n), 1),
            mean_latency_ms=round(float(np.mean(lats_ms)), 1) if lats_ms else 0.0,
            strikes=strikes,
            strike_events=strike_events,
            pedal_intervals=pedal_intervals,
        )

    def run_live(
        self,
        event_queue: "queue.Queue[TeleopEvent]",
        stop_event: threading.Event,
        max_seconds: Optional[float] = None,
        viewer: bool = False,
        realtime: bool = True,
    ) -> TeleopResult:
        """Concurrent real-time MuJoCo physics loop consuming live events from a thread-safe queue."""
        def _ready_joints(arm) -> Dict[str, float]:
            j = arm._idle_joints()
            for f in range(1, 6):
                j.update(arm._retract_finger_joints(f, "white"))
            return j

        self.assigner.reset()
        mujoco.mj_resetData(self.model, self.data)
        self.player.rh._gantry = np.array([0.74, TY_NOMINAL, TZ_PRESS], dtype=float)
        self.player.rh._joints = _ready_joints(self.player.rh)
        self.player.rh.write_initial_state()
        if self.player.lh is not None:
            self.player.lh._gantry = np.array([0.52, TY_NOMINAL, TZ_PRESS], dtype=float)
            self.player.lh._joints = _ready_joints(self.player.lh)
            self.player.lh.write_initial_state()
        mujoco.mj_forward(self.model, self.data)

        saved_gains: List[Tuple[int, float, float, float]] = []
        for arm in (self.player.rh, self.player.lh):
            if arm is None:
                continue
            for aids in arm._flex_acts.values():
                for aid in aids:
                    saved_gains.append(
                        (
                            aid,
                            float(self.model.actuator_gainprm[aid, 0]),
                            float(self.model.actuator_biasprm[aid, 1]),
                            float(self.model.actuator_biasprm[aid, 2]),
                        )
                    )
                    kp = arm._base_flex_kp[aid] * 2.15
                    kv = arm._base_flex_kv[aid] * 1.10
                    self.model.actuator_gainprm[aid, 0] = kp
                    self.model.actuator_biasprm[aid, 1] = -kp
                    self.model.actuator_biasprm[aid, 2] = -kv

        dt = float(self.model.opt.timestep)
        has_gravity = abs(float(self.model.opt.gravity[2])) > 1e-6

        active: Dict[str, Dict[int, Tuple[int, int, float]]] = {"right": {}, "left": {}}
        deferred: List[TeleopEvent] = []
        requested_onsets: List[Tuple[float, int]] = []
        events_received = 0
        held_down = set()
        strikes: List[Tuple[float, int]] = []
        open_presses: Dict[int, Tuple[float, int]] = {}
        strike_events: List[Tuple[float, int, int, float]] = []
        pedal_down_cmd = 0.0
        pedal_intervals: List[Tuple[float, float]] = []
        ped_open: Optional[float] = None

        t = 0.0
        step = 0
        wall0 = time.perf_counter()

        try:
            with self.player._open_viewer(viewer) as view:
                if view is not None:
                    view.cam.lookat[:] = [0.64, -0.10, 0.04]
                    view.cam.distance = 0.85
                    view.cam.azimuth = 115.0
                    view.cam.elevation = -32.0
                    view.sync()

                while (not stop_event.is_set()) and (max_seconds is None or t <= float(max_seconds)) and (view is None or view.is_running()):
                    # Drain all live events pushed by producer thread(s) without blocking physics
                    while True:
                        try:
                            ev = event_queue.get_nowait()
                        except queue.Empty:
                            break
                        events_received += 1
                        deferred.append(ev)

                    if deferred:
                        ready = [e for e in deferred if e.time_sec <= t + 1e-6]
                        if ready:
                            deferred = [e for e in deferred if e.time_sec > t + 1e-6]
                            ready.sort(key=lambda e: (e.time_sec, 0 if e.kind == "note_off" else 1))
                            for e in ready:
                                if e.kind == "note_on" and e.velocity > 0 and 21 <= e.pitch <= 108:
                                    prev_rel = self.assigner.release_pitch(e.pitch)
                                    if prev_rel is not None:
                                        active[prev_rel[0]].pop(prev_rel[1], None)
                                    hand, fg, rel_fs = self.assigner.assign_note_on(e.pitch)
                                    for rf in rel_fs:
                                        active[hand].pop(rf, None)
                                    active[hand][fg] = (e.pitch, e.velocity, t)
                                    requested_onsets.append((t, e.pitch))
                                elif e.kind == "note_off" or (e.kind == "note_on" and e.velocity == 0):
                                    rel = self.assigner.release_pitch(e.pitch)
                                    if rel is not None:
                                        active[rel[0]].pop(rel[1], None)
                                elif e.kind == "cc64":
                                    pedal_down_cmd = 1.0 if e.pitch >= 64 else 0.0

                    if step % 2 == 0:
                        step_dt = 2.0 * dt
                        rh_g_des, rh_j_des = self._compute_hand_targets(
                            self.player.rh, active["right"], self.player.rh._gantry, t
                        )
                        lh_g_des, lh_j_des = (
                            self._compute_hand_targets(self.player.lh, active["left"], self.player.lh._gantry, t)
                            if self.player.lh is not None
                            else (None, None)
                        )
                        if lh_g_des is not None and rh_g_des[0] - lh_g_des[0] < 0.075:
                            mid = 0.5 * (rh_g_des[0] + lh_g_des[0])
                            rh_g_des[0] = mid + 0.038
                            lh_g_des[0] = mid - 0.038

                        self.player.rh._gantry = slew(self.player.rh._gantry, rh_g_des, MAX_GANTRY_SPEED * 2.2 * step_dt)
                        for jn, tgt in rh_j_des.items():
                            cur = self.player.rh._joints.get(jn, 0.0)
                            self.player.rh._joints[jn] = float(
                                cur + np.clip(tgt - cur, -MAX_JOINT_SPEED * 2.5 * step_dt, MAX_JOINT_SPEED * 2.5 * step_dt)
                            )
                        self.player.rh._command(self.player.rh._gantry, self.player.rh._joints)

                        if self.player.lh is not None and lh_g_des is not None and lh_j_des is not None:
                            self.player.lh._gantry = slew(self.player.lh._gantry, lh_g_des, MAX_GANTRY_SPEED * 2.2 * step_dt)
                            for jn, tgt in lh_j_des.items():
                                cur = self.player.lh._joints.get(jn, 0.0)
                                self.player.lh._joints[jn] = float(
                                    cur + np.clip(tgt - cur, -MAX_JOINT_SPEED * 2.5 * step_dt, MAX_JOINT_SPEED * 2.5 * step_dt)
                                )
                            self.player.lh._command(self.player.lh._gantry, self.player.lh._joints)

                        if self.player._sustain_act_id >= 0:
                            self.data.ctrl[self.player._sustain_act_id] = pedal_down_cmd

                    if has_gravity:
                        self.data.qfrc_applied[:] = 0.0
                        self.data.qfrc_applied[self.player._arm_dofs] = self.data.qfrc_bias[self.player._arm_dofs]
                    mujoco.mj_step(self.model, self.data)

                    p_down = bool(self.player._sustain_qadr >= 0 and float(self.data.qpos[self.player._sustain_qadr]) >= 0.5)
                    if p_down and ped_open is None:
                        ped_open = round(t, 4)
                    elif not p_down and ped_open is not None:
                        pedal_intervals.append((ped_open, round(t, 4)))
                        ped_open = None

                    for midi, qadr in self.player._key_q.items():
                        scale = self.player._key_scale.get(midi, 1.0)
                        depth = float(self.data.qpos[qadr]) * scale
                        if depth >= KEY_DOWN:
                            if midi not in held_down:
                                held_down.add(midi)
                                st = round(t, 4)
                                strikes.append((st, midi))
                                kv = abs(float(self.data.qvel[self.player._key_dof[midi]])) * scale
                                pvel = calibrate_physical_velocity(kv, self.player._key_black.get(midi, False))
                                open_presses[midi] = (st, pvel)
                        elif depth < 0.0045 and midi in held_down:
                            held_down.discard(midi)
                            prev = open_presses.pop(midi, None)
                            if prev is not None:
                                strike_events.append((prev[0], midi, prev[1], round(t, 4)))

                    if view is not None and step % 16 == 0:
                        view.sync()
                    if realtime and step % 8 == 0:
                        ahead = t - (time.perf_counter() - wall0)
                        if ahead > 0.0:
                            time.sleep(min(ahead, 0.015))

                    step += 1
                    t += dt
        finally:
            stop_event.set()
            for aid, kp0, bp1, bp2 in saved_gains:
                self.model.actuator_gainprm[aid, 0] = kp0
                self.model.actuator_biasprm[aid, 1] = bp1
                self.model.actuator_biasprm[aid, 2] = bp2

        for midi, (st, pvel) in open_presses.items():
            strike_events.append((st, midi, pvel, round(t, 4)))
        if ped_open is not None:
            pedal_intervals.append((ped_open, round(t, 4)))

        used_s = set()
        lats_ms = []
        for req_t, req_p in requested_onsets:
            best_i = None
            best_lat = 0.25
            for i, (st, pm) in enumerate(strikes):
                if i in used_s or pm != req_p:
                    continue
                lat = st - req_t
                if -0.02 <= lat <= 0.22 and lat < best_lat:
                    best_lat = lat
                    best_i = i
            if best_i is not None:
                used_s.add(best_i)
                lats_ms.append(best_lat * 1000.0)

        hits = len(lats_ms)
        req_n = len(requested_onsets)
        return TeleopResult(
            duration=round(t, 2),
            events_received=events_received,
            notes_requested=req_n,
            notes_hit=hits,
            hit_pct=round(100.0 * hits / max(1, req_n), 1),
            mean_latency_ms=round(float(np.mean(lats_ms)), 1) if lats_ms else 0.0,
            strikes=strikes,
            strike_events=strike_events,
            pedal_intervals=pedal_intervals,
        )


def midi_file_to_teleop_events(midi_path: str) -> List[TeleopEvent]:
    """Convert any `.mid` / `.mxl` score into a chronological stream of `TeleopEvent`s."""
    from src.ingest.parse_musicxml import extract_note_table, extract_pedal_marks, parse_score

    score = parse_score(midi_path)
    notes = extract_note_table(score)
    pedals = extract_pedal_marks(score, musicxml_path=midi_path)
    evs: List[TeleopEvent] = []
    for n in notes:
        evs.append(TeleopEvent(float(n.onset_sec), "note_on", int(n.pitch_midi), int(n.velocity)))
        evs.append(TeleopEvent(float(n.onset_sec + max(0.06, n.duration_sec)), "note_off", int(n.pitch_midi), 0))
    for p_on, p_off in pedals:
        evs.append(TeleopEvent(float(p_on), "cc64", 127, 0))
        evs.append(TeleopEvent(float(p_off), "cc64", 0, 0))
    evs.sort(key=lambda e: e.time_sec)
    return evs


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Real-time zero-lookahead MIDI / keyboard teleop in MuJoCo.")
    parser.add_argument("--midi-file", default=None, help="Stream a .mid/.mxl file strictly online (zero lookahead).")
    parser.add_argument("--midi-port", default=None, help="Live USB/virtual MIDI input port name (requires mido).")
    parser.add_argument("--keyboard", action="store_true", help="Interactive terminal QWERTY piano (C4-C5 + space pedal).")
    parser.add_argument("--split", type=int, default=60, help="MIDI split pitch between LH (<split) and RH (>=split).")
    parser.add_argument("--max-seconds", type=float, default=12.0)
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo viewer (use mjpython on macOS).")
    parser.add_argument("--realtime", action="store_true", help="Pace simulation to wall-clock time.")
    args = parser.parse_args(argv)

    teleop = StreamingPianoTeleop(split_pitch=args.split)

    if args.midi_file:
        evs = midi_file_to_teleop_events(args.midi_file)
        res = teleop.run_stream(evs, max_seconds=args.max_seconds, viewer=args.viewer, realtime=args.realtime)
        print(
            f"[Online Zero-Lookahead Teleop] {os.path.basename(args.midi_file)}: "
            f"{res.notes_hit}/{res.notes_requested} notes hit ({res.hit_pct:.1f}%), "
            f"mean_latency={res.mean_latency_ms:.1f}ms, dur={res.duration:.2f}s, "
            f"pedal_intervals={len(res.pedal_intervals)}"
        )
        return

    if args.midi_port:
        try:
            import mido  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Live MIDI port teleop requires `pip install mido python-rtmidi`.") from exc
        print(f"[Live MIDI Teleop] Streaming live port '{args.midi_port}' into MuJoCo (Ctrl+C to stop)...")
        ev_q: "queue.Queue[TeleopEvent]" = queue.Queue()
        stop_ev = threading.Event()
        t0 = time.perf_counter()

        def _midi_reader() -> None:
            try:
                with mido.open_input(args.midi_port) as port:
                    while not stop_ev.is_set():
                        for msg in port.iter_pending():
                            now = time.perf_counter() - t0
                            if msg.type == "note_on":
                                ev_q.put(TeleopEvent(now, "note_on", int(msg.note), int(msg.velocity)))
                            elif msg.type == "note_off":
                                ev_q.put(TeleopEvent(now, "note_off", int(msg.note), 0))
                            elif msg.type == "control_change" and msg.control == 64:
                                ev_q.put(TeleopEvent(now, "cc64", int(msg.value), 0))
                        time.sleep(0.001)
            except Exception as exc:
                print(f"[Live MIDI Teleop] MIDI reader stopped: {exc}", file=sys.stderr)
                stop_ev.set()

        reader_th = threading.Thread(target=_midi_reader, daemon=True)
        reader_th.start()
        try:
            res = teleop.run_live(
                ev_q, stop_ev, max_seconds=args.max_seconds, viewer=args.viewer, realtime=True
            )
        except KeyboardInterrupt:
            stop_ev.set()
            res = TeleopResult(0.0, 0, 0, 0, 100.0, 0.0, [], [], [])
        finally:
            stop_ev.set()
            reader_th.join(timeout=0.5)
        print(f"[Live MIDI Teleop] {res.notes_hit}/{res.notes_requested} notes hit ({res.hit_pct:.1f}%), lat={res.mean_latency_ms:.1f}ms")
        return

    # Interactive QWERTY keyboard mode: real-time concurrent key streaming on TTY, deterministic demo otherwise
    print(
        "[QWERTY Piano Teleop] Live keys: a..k = C4..C5, z..m = C3..B3, space = toggle sustain pedal, q/Esc = quit"
    )
    if sys.stdin.isatty():
        import select
        import termios
        import tty

        ev_q = queue.Queue()
        stop_ev = threading.Event()
        t0 = time.perf_counter()
        fd = sys.stdin.fileno()
        old_tty = termios.tcgetattr(fd)

        def _kbd_reader() -> None:
            ped = False
            try:
                tty.setcbreak(fd)
                while not stop_ev.is_set():
                    ready, _, _ = select.select([sys.stdin], [], [], 0.02)
                    if not ready:
                        continue
                    ch = sys.stdin.read(1).lower()
                    if ch in ("q", "\x1b", "\x03"):
                        stop_ev.set()
                        break
                    now = time.perf_counter() - t0
                    if ch == " ":
                        ped = not ped
                        ev_q.put(TeleopEvent(now, "cc64", 127 if ped else 0, 0))
                        continue
                    p = QWERTY_MIDI_MAP.get(ch)
                    if p is not None:
                        ev_q.put(TeleopEvent(now, "note_on", p, 92))
                        ev_q.put(TeleopEvent(now + 0.24, "note_off", p, 0))
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)

        kbd_th = threading.Thread(target=_kbd_reader, daemon=True)
        kbd_th.start()
        try:
            res = teleop.run_live(
                ev_q, stop_ev, max_seconds=args.max_seconds, viewer=args.viewer, realtime=True
            )
        except KeyboardInterrupt:
            stop_ev.set()
            res = TeleopResult(0.0, 0, 0, 0, 100.0, 0.0, [], [], [])
        finally:
            stop_ev.set()
            kbd_th.join(timeout=0.5)
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        print(f"[Live QWERTY Teleop] {res.notes_hit}/{res.notes_requested} notes hit ({res.hit_pct:.1f}%), lat={res.mean_latency_ms:.1f}ms")
        return

    for seq in ["asdfghjk"]:
        evs: List[TeleopEvent] = []
        t = 0.25
        ped = False
        for ch in seq:
            if ch == " ":
                ped = not ped
                evs.append(TeleopEvent(t, "cc64", 127 if ped else 0, 0))
                continue
            p = QWERTY_MIDI_MAP.get(ch)
            if p is not None:
                evs.append(TeleopEvent(t, "note_on", p, 92))
                evs.append(TeleopEvent(t + 0.22, "note_off", p, 0))
                t += 0.28
        res = teleop.run_stream(evs, max_seconds=args.max_seconds, viewer=args.viewer, realtime=args.realtime)
        print(f"[QWERTY Teleop] {res.notes_hit}/{res.notes_requested} notes hit ({res.hit_pct:.1f}%), lat={res.mean_latency_ms:.1f}ms")


if __name__ == "__main__":
    main()
