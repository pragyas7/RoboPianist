"""Play piano plans on articulated Shadow Hand(s) in MuJoCo.

Decouples smooth, continuous gantry transport from fast, independent per-finger
strikes and releases:
- Lookahead gantry trajectory smoothing keeps (tx, ty) steady across fast runs
  and broken chords so fingers abduct and strike without arm jitter.
- Independent per-finger retraction at playing height (TZ_PRESS = 85mm):
    * White-key fingers retract by curling backward/upward off the front edge
      of the white keys (bot >= +39mm, y <= -167mm) without ever crossing over
      black keys or bouncing the heavy gantry arm.
    * Black-key fingers retract straight upward (bot >= +61mm) above black keys.
    * Thumb retracts backward off the front edge of the keyboard.
  The gantry only lifts to TZ_HOVER (117mm) when the *same* finger switches
  between white-key and black-key regimes (or thumb enters/leaves a black key).
- Per-finger strike/hold/release state machines support true polyphony & legato
  (holding a sustained voice while other fingers play inside the same frame)
  and virtuoso 16th-note / sextuplet passages (65-85ms inter-onset intervals).
- Structured around a reusable HandArm controller so right-hand and bimanual
  (left + right hand) MuJoCo scenes share the exact same control logic.
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np

from src.control.servo import ChordServo, ConstraintBlock, RobotState
from src.fingering.constraints import (
    BLACK_KEY_Y_SAFE,
    FINGER_X_BOUNDS_BLACK,
    FINGER_X_BOUNDS_WHITE,
    FINGER_X_REST,
    FINGER_Y_BLACK,
    FINGER_Y_WHITE,
    WHITE_KEY_Y_SAFE,
)
from src.planning.kinematics import resolve_model_path

TIP_RADIUS = 0.006
# Key travel is 12mm (range 0..0.012). Commanding past first contact
# compensates for ~1.5-2mm finger-servo compliance under the 2.4N key spring so
# both white and black keys cleanly reach 11-12mm (well past KEY_DOWN = 9mm).
PRESS_DEPTH = 0.0124
PRESS_DEPTH_BLACK = 0.0165
KEY_DOWN = 0.009
STRAY_DEPTH = 0.004

# Unified nominal gantry Y (meters) where all regimes align cleanly:
#   - thumb (y_local ~ 0.340) -> y_world ~ -0.166 (front of white key)
#   - fingers 2..4 white (y_local ~ 0.380) -> y_world ~ -0.126 (front clear zone)
#   - finger 5 white (y_local ~ 0.399) -> y_world ~ -0.107 (front clear zone)
#   - fingers 2..4 black (y_local ~ 0.424) -> y_world ~ -0.082 (center of black key)
TY_NOMINAL = -0.508
# Primary playing height: fingers strike white keys, black keys, AND retract
# cleanly above/in front of keys without lifting the heavy gantry.
TZ_PRESS = 0.085
# High clearance height used ONLY when a single finger switches between white
# and black regimes (or thumb enters/leaves a black key).
TZ_HOVER = 0.117
HOVER_Z_OFFSET = 0.015

APPROACH = 0.35
MIN_HOLD = 0.16
STRIKE_LEAD = 0.024  # base white-finger strike lead before onset; adapted online by Layer B
MIN_STRIKE_LEAD = 0.014
MAX_STRIKE_LEAD = 0.046
MAX_GANTRY_SPEED = 14.0  # m/s slew on gantry command
MAX_JOINT_SPEED = 148.0  # rad/s slew on lightweight finger joints
ALIGN_TOL = 0.0065  # m, horizontal alignment gate before descending
SPEED_GATE = 0.45  # m/s, lateral gantry speed gate before descending
CHORD_WINDOW = 0.03
BLACK_FRONT_Y = -0.106  # world Y threshold separating front white zone from black keys
IDLE_CLEAR_Z = 0.030 + TIP_RADIUS + 0.008  # 44mm, clear above black keys

# Per-finger retracted poses at TZ_PRESS:
# - BLACK_RETRACT / IDLE: extended high above black keys (z_bot >= 60mm)
# - WHITE_RETRACT: curled back/up off the front white-key edge (z_bot >= 39mm, y <= -167mm)
IDLE_THUMB_Q = np.array([-1.00, 1.12, 0.18, -0.62, 1.22], dtype=float)
WHITE_RETRACT_THUMB_Q = np.array([-1.04, 0.0, -0.21, 0.10, 1.45], dtype=float)
IDLE_FINGER_J3 = 0.22
IDLE_FINGER_J12 = 0.0
WHITE_RETRACT_J3 = {2: 1.48, 3: 1.48, 4: 1.48, 5: 1.50}
WHITE_RETRACT_J12 = {2: 0.92, 3: 0.92, 4: 0.92, 5: 0.95}

GANTRY_JOINTS = ("tx", "ty", "tz", "rx", "ry", "rz")


def _finger_actuators(prefix: str) -> Dict[int, List[Tuple[str, object]]]:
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


# Backwards-compatible constant for right hand
FINGER_ACTUATORS: Dict[int, List[Tuple[str, object]]] = _finger_actuators("rh")


@dataclass
class ScheduledNote:
    pitch: int
    finger: int
    onset: float
    release: float
    staff: int = 1
    velocity: int = 80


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


@dataclass
class _ActiveFingerNote:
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
    pedal_intervals: List[Tuple[float, float]] = field(default_factory=list)
    # Part 2: Physical contact safety telemetry (steps with RH<->LH palm contact)
    hand_collisions: int = 0
    layer_a_qp_steps: int = 0
    # Benchmark rigor: official RoboPianist 20 Hz binary key roll (T, 88) & fingertip tactile peaks
    key_roll_20hz: Optional[np.ndarray] = None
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


def load_events(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        events = payload.get("events", [])
    else:
        events = payload
    if not events:
        raise RuntimeError(f"No events in {path}")
    return events


def schedule_notes(events: Sequence[dict], staff: int = 1) -> List[ScheduledNote]:
    """Schedule notes for one hand (`staff=1` right, `staff=2` left).

    Preserves musical durations so independent fingers can sustain polyphonic
    notes, capping release early only when the same finger/pitch is reused or
    the hand must depart to a distant register.
    """
    raw: List[ScheduledNote] = []
    valid_fingers = {1, 2, 3, 4, 5}
    for event in events:
        if int(event.get("staff", 1)) != staff:
            continue

        durations: Dict[int, float] = {}
        velocities: Dict[int, int] = {}
        for note in event.get("notes") or []:
            if "pitch_midi" in note:
                pm = int(note["pitch_midi"])
                durations[pm] = float(
                    note.get("duration_sec", note.get("duration", 0.25))
                )
                if "velocity" in note and note["velocity"] is not None:
                    velocities[pm] = int(note["velocity"])

        contacts = event.get("contacts") or []
        if contacts:
            for contact in contacts:
                if int(contact.get("staff", staff)) != staff:
                    continue
                finger = contact.get("finger")
                if finger is None:
                    continue
                finger = int(finger)
                pitch = int(contact["pitch"])
                if finger not in valid_fingers:
                    continue
                onset = float(contact.get("strike_time_sec", contact.get("onset_sec", 0.0)))
                if pitch in durations:
                    release = onset + max(0.04, durations[pitch])
                else:
                    release = float(contact.get("hold_end_sec", onset + MIN_HOLD))
                vel = int(contact.get("velocity", velocities.get(pitch, 80)))
                raw.append(
                    ScheduledNote(pitch, finger, onset, max(release, onset + 0.04), staff=staff, velocity=vel)
                )
            continue

        pitches = [int(p) for p in event.get("pitches") or []]
        fingers = list(event.get("fingering") or [])
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        for pitch, finger in zip(pitches, fingers):
            if finger is None:
                continue
            finger = int(finger)
            if finger not in valid_fingers:
                continue
            dur = max(0.04, durations.get(pitch, 0.20))
            vel = velocities.get(pitch, 80)
            raw.append(ScheduledNote(pitch, finger, onset, onset + dur, staff=staff, velocity=vel))

    raw.sort(key=lambda n: (n.onset, n.pitch))

    # Cap hold durations for same-finger reuse, same-pitch re-attack, or
    # hand departure to a pitch beyond physical span (>12 semitones).
    for i, note in enumerate(raw):
        cap = note.release
        for other in raw[i + 1 :]:
            if abs(other.onset - note.onset) <= CHORD_WINDOW:
                continue
            gap = other.onset - note.onset
            if other.onset > cap + 0.08:
                break
            same_fp = other.finger == note.finger or other.pitch == note.pitch
            far_pitch = abs(other.pitch - note.pitch) > 12
            if same_fp or far_pitch:
                margin = min(0.045, max(0.022, gap * 0.25))
                cap = min(cap, other.onset - margin)
                break
        if i == len(raw) - 1:
            cap = max(cap, note.onset + MIN_HOLD)
        note.release = max(note.onset + 0.025, cap)
    return raw


def estimate_sustain_pedal(events: Sequence[dict]) -> List[Tuple[float, float]]:
    """Estimate musical damper-pedal intervals (down_sec, up_sec) from harmony/bass changes.

    Holds sustain cleanly through arpeggios, broken chords, and rolled chords,
    lifting briefly (re-pedaling) whenever the lowest bass pitch changes or a
    long phrase/measure boundary occurs so harmonies stay clear, never muddy.
    """
    timed: List[Tuple[float, int, float]] = []
    for e in events:
        pitches = [int(p) for p in (e.get("pitches") or [])]
        if not pitches:
            continue
        onset = float(e.get("onset_sec", e.get("onset", 0.0)))
        dur = max(
            (float(n.get("duration_sec", n.get("duration", 0.25))) for n in (e.get("notes") or [])),
            default=0.25,
        )
        timed.append((onset, min(pitches), onset + dur))
    if len(timed) < 2:
        return []
    timed.sort(key=lambda x: x[0])

    intervals: List[Tuple[float, float]] = []
    ped_start = timed[0][0]
    bass_ref = timed[0][1]
    last_end = timed[0][2]

    for onset, low_p, end_t in timed[1:]:
        span = onset - ped_start
        # Re-pedal on a new bass pitch below C4 (or after >= 1.6s of sustain)
        bass_change = (low_p < 60 and abs(low_p - bass_ref) >= 1 and span >= 0.35)
        long_span = span >= 1.6
        if bass_change or long_span:
            if onset - ped_start >= 0.15:
                intervals.append((round(ped_start, 4), round(max(ped_start + 0.1, onset - 0.025), 4)))
            ped_start = onset
            bass_ref = low_p
        else:
            bass_ref = min(bass_ref, low_p)
        last_end = max(last_end, end_t)

    if last_end - ped_start >= 0.15:
        intervals.append((round(ped_start, 4), round(last_end + 0.25, 4)))
    return intervals


class _AdaptiveLeadController:
    """Layer B online timing adaptation: tracks key-down residuals
    r_k = t_key_down - onset_k and adapts strike lead m via
    m <- clip(m + alpha * (r_bar + 0.35 * sigma_r), MIN_STRIKE_LEAD, MAX_STRIKE_LEAD).

    Compensates automatically for high-tempo latency in virtuoso 16th-note runs
    (Chopin Winter Wind, Revolutionary Etude, Pletnev Pas de Deux) while keeping
    slow pieces dead-on the beat.
    """

    def __init__(self, base_lead: float = STRIKE_LEAD, window: int = 10):
        self.lead = float(base_lead)
        self.base_lead = float(base_lead)
        self.window = int(window)
        self.residuals: List[float] = []

    def record(self, onset: float, key_down_time: float) -> None:
        r = float(key_down_time - onset)
        # Ignore large leap/gantry-blocked outliers so lead never ratchets upward
        # and causes subsequent unblocked notes to fire prematurely.
        if abs(r) > 0.055:
            return
        self.residuals.append(r)
        recent = self.residuals[-self.window :]
        r_bar = float(np.mean(recent))
        # Target ~-4ms latency so key is firmly down on the exact 20 Hz onset frame
        # while staying dead-center inside ±50ms Onset F1 (zero sigma ratchet!).
        err = r_bar - (-0.004)
        if err > 0.004:
            self.lead = float(np.clip(self.lead + 0.16 * err, MIN_STRIKE_LEAD, MAX_STRIKE_LEAD))
        elif err < -0.004:
            self.lead = float(np.clip(self.lead + 0.25 * err, MIN_STRIKE_LEAD, MAX_STRIKE_LEAD))
        else:
            self.lead = float(self.lead + 0.05 * (self.base_lead - self.lead))

    def effective_lead(self, gap: float, extra: float = 0.0) -> float:
        # Allow per-regime feedforward extra lead, capped safely by inter-onset gap
        cap = max(MIN_STRIKE_LEAD, gap * 0.65) if gap < 0.14 else max(MIN_STRIKE_LEAD + extra, gap * 0.58)
        return float(min(self.lead + extra, cap))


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

    def _x_bounds(self, finger: int, is_black: bool) -> Tuple[float, float]:
        lo, hi = (FINGER_X_BOUNDS_BLACK if is_black else FINGER_X_BOUNDS_WHITE)[finger]
        return (lo, hi) if self.hand == "right" else (-hi, -lo)

    def _x_rest(self, finger: int) -> float:
        x = -0.102 if finger == 1 else FINGER_X_REST[finger]
        return x if self.hand == "right" else -x

    def _idle_thumb_q(self) -> np.ndarray:
        return IDLE_THUMB_Q.copy()

    def _idle_joints(self) -> Dict[str, float]:
        p = self.prefix
        q: Dict[str, float] = {}
        th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
        for j, val in zip(th_names, self._idle_thumb_q()):
            q[j] = float(val)
        for fp in ("FF", "MF", "RF", "LF"):
            if fp == "LF":
                q[f"{p}_LFJ5"] = 0.0
            q[f"{p}_{fp}J4"] = 0.0
            q[f"{p}_{fp}J3"] = IDLE_FINGER_J3
            q[f"{p}_{fp}J2"] = IDLE_FINGER_J12
            q[f"{p}_{fp}J1"] = IDLE_FINGER_J12
        return q

    def _retract_finger_joints(
        self,
        finger: int,
        regime: str,
        pre_j4: float = 0.0,
        next_thumb_press: Optional[Dict[str, float]] = None,
        lfj5: float = 0.0,
    ) -> Dict[str, float]:
        p = self.prefix
        if finger == 1:
            th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
            if regime == "white":
                if next_thumb_press is not None:
                    # Pre-position THJ4..THJ1 for the upcoming thumb white key
                    # while holding THJ5=-1.04 so the tip hovers directly above
                    # the key (+20mm clear) and drops straight down onto its top!
                    out = {j: float(next_thumb_press[j]) for j in th_names if j in next_thumb_press}
                    if len(out) == 5:
                        out[f"{p}_THJ5"] = -1.04
                        out[f"{p}_THJ4"] = min(out[f"{p}_THJ4"], 0.06)
                        return out
                return {j: float(v) for j, v in zip(th_names, WHITE_RETRACT_THUMB_Q)}
            return {j: float(v) for j, v in zip(th_names, self._idle_thumb_q())}
        fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[finger]
        j4_name = f"{p}_{fp}J4"
        lo_j4, hi_j4 = self._joint_range[j4_name]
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

    # ------------------------------------------------------------------
    # Kinematic IK
    # ------------------------------------------------------------------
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
        """Solve gantry-local joint angles for one finger to reach (target_x, target_z)
        with tip Y inside [y_lo, y_hi]. Returns (joint_dict, achieved_pos, err)."""
        sid = self._tip_site[finger]
        p = self.prefix

        if finger == 1:
            th_names = (f"{p}_THJ5", f"{p}_THJ4", f"{p}_THJ3", f"{p}_THJ2", f"{p}_THJ1")
            qadrs = [self._joint_q[j] for j in th_names]
            dofs = [self._joint_dof[j] for j in th_names]
            lo = np.array([self._joint_range[j][0] for j in th_names])
            hi = np.array([self._joint_range[j][1] for j in th_names])

            seeds = [
                np.array([-0.55, 0.25, -0.10, -0.15, 0.65]),
                np.array([-0.68, 0.75, 0.05, 0.45, 0.85]),
                np.array([-0.48, 0.90, 0.18, 0.65, 1.10]),
                np.array([-0.80, 0.10, -0.20, -0.45, 1.15]),
            ]
            best = None
            for seed in seeds:
                self._kin.qpos[:] = 0.0
                q = np.clip(seed.copy(), lo, hi)
                for _ in range(35):
                    for adr, val in zip(qadrs, q):
                        self._kin.qpos[adr] = val
                    mujoco.mj_kinematics(self.model, self._kin)
                    mujoco.mj_comPos(self.model, self._kin)
                    pos = self._kin.site_xpos[sid]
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
                    mujoco.mj_jacSite(self.model, self._kin, self._jacp, self._jacr, sid)
                    J = self._jacp[:, dofs]
                    W = np.diag([1.0, wy, 1.0])
                    H = J.T @ W @ J + 2e-4 * np.eye(5)
                    dq = np.linalg.solve(H, J.T @ W @ np.array([ex, ey, ez]))
                    q = np.clip(q + 0.75 * dq, lo, hi)

                for adr, val in zip(qadrs, q):
                    self._kin.qpos[adr] = val
                mujoco.mj_kinematics(self.model, self._kin)
                pos = self._kin.site_xpos[sid].copy()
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

        q_j4 = self._joint_q[j4_name]
        q_j3 = self._joint_q[j3_name]
        q_j2 = self._joint_q[j2_name]
        q_j1 = self._joint_q[j1_name]
        d_j4 = self._joint_dof[j4_name]
        d_j3 = self._joint_dof[j3_name]
        d_j2 = self._joint_dof[j2_name]
        d_j1 = self._joint_dof[j1_name]

        use_lfj5 = finger == 5 and not is_black and allow_lfj5
        if use_lfj5:
            lf5_name = f"{p}_LFJ5"
            q_lf5 = self._joint_q[lf5_name]
            d_lf5 = self._joint_dof[lf5_name]
            lo = np.array([
                self._joint_range[j4_name][0],
                self._joint_range[j3_name][0],
                0.0,
                0.0,
            ])
            hi = np.array([
                self._joint_range[j4_name][1],
                self._joint_range[j3_name][1],
                0.60,
                min(0.32, float(self._joint_range[lf5_name][1])),
            ])
        else:
            lo = np.array([
                self._joint_range[j4_name][0],
                self._joint_range[j3_name][0],
                0.0,
            ])
            hi = np.array([
                self._joint_range[j4_name][1],
                self._joint_range[j3_name][1],
                0.60,
            ])

        j3_init = 0.65 if is_black else 1.12
        j12_init = 0.12 if is_black else 0.24
        if target_z > -0.055:
            j3_init = 0.45
            j12_init = 0.08

        u = np.array([0.0, j3_init, j12_init, 0.0] if use_lfj5 else [0.0, j3_init, j12_init], dtype=float)
        u = np.clip(u, lo, hi)

        self._kin.qpos[:] = 0.0
        for _ in range(30):
            self._kin.qpos[q_j4] = u[0]
            self._kin.qpos[q_j3] = u[1]
            self._kin.qpos[q_j2] = u[2]
            self._kin.qpos[q_j1] = u[2]
            if use_lfj5:
                self._kin.qpos[q_lf5] = u[3]
            mujoco.mj_kinematics(self.model, self._kin)
            mujoco.mj_comPos(self.model, self._kin)
            pos = self._kin.site_xpos[sid]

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

            mujoco.mj_jacSite(self.model, self._kin, self._jacp, self._jacr, sid)
            cols = [
                self._jacp[:, d_j4],
                self._jacp[:, d_j3],
                self._jacp[:, d_j2] + self._jacp[:, d_j1],
            ]
            if use_lfj5:
                cols.append(self._jacp[:, d_lf5])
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

        self._kin.qpos[q_j4] = u[0]
        self._kin.qpos[q_j3] = u[1]
        self._kin.qpos[q_j2] = u[2]
        self._kin.qpos[q_j1] = u[2]
        if use_lfj5:
            self._kin.qpos[q_lf5] = u[3]
        mujoco.mj_kinematics(self.model, self._kin)
        pos = self._kin.site_xpos[sid].copy()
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

    def _cluster_gantry_bounds(
        self, key: Tuple[Tuple[int, int], ...]
    ) -> Tuple[float, float, float, float, float, float, bool, bool]:
        """Compute feasible (tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb)."""
        tx_lo, tx_hi = -1e9, 1e9
        ty_lo, ty_hi = -1e9, 1e9
        ideal_xs: List[float] = []
        has_black = False
        has_black_thumb = False

        for pitch, finger in key:
            black = self._key_black[pitch]
            has_black = has_black or black
            if finger == 1 and black:
                has_black_thumb = True
            kx, k_ylo, k_yhi = self._key_box[pitch]
            fx_lo, fx_hi = self._x_bounds(finger, black)
            tx_lo = max(tx_lo, kx - fx_hi)
            tx_hi = min(tx_hi, kx - fx_lo)
            ideal_xs.append(kx - self._x_rest(finger))

            fy_lo, fy_hi = (FINGER_Y_BLACK if black else FINGER_Y_WHITE)[finger]
            ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            ky_lo = max(k_ylo + 0.004, ky_safe_lo)
            ky_hi = min(k_yhi - 0.004, ky_safe_hi)
            ty_lo = max(ty_lo, ky_lo - fy_hi)
            ty_hi = min(ty_hi, ky_hi - fy_lo)

        tx_min, tx_max = self._joint_range[self._gantry_map["tx"]]
        ty_min, ty_max = self._joint_range[self._gantry_map["ty"]]

        # Estimate tx_ideal first so we can account for thumb X-Y coupling
        tx_ideal = float(np.mean(ideal_xs))
        if tx_lo <= tx_hi:
            tx_lo = max(tx_lo, float(tx_min))
            tx_hi = min(tx_hi, float(tx_max))
            tx_ideal = float(np.clip(tx_ideal, tx_lo, tx_hi))
        else:
            tx_ideal = float(np.clip(tx_ideal, tx_min, tx_max))
            tx_lo = tx_hi = tx_ideal

        # Account for thumb X-Y coupling (matches constraints.py): when the thumb
        # reaches closer to the index finger (|local_x| < 0.095), its max local Y
        # drops from 0.340 toward 0.260. Shift ty forward within existing ty_hi so
        # we never violate other fingers' black-key clearance (e.g., pinky).
        ty_thumb_lo = ty_lo
        for pitch, finger in key:
            if finger == 1 and not self._key_black[pitch]:
                kx, k_ylo, _ = self._key_box[pitch]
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
                # Shift forward comfortably into the black-key thumb reach zone
                # so THJ1 never saturates at pi/2 and strikes dead-center (12mm).
                ty_pref = min(ty_hi, max(ty_thumb_lo, ty_lo + 0.035))
            else:
                ty_pref = min(ty_hi, max(ty_thumb_lo, TY_NOMINAL))
            ty_ideal = float(np.clip(ty_pref, ty_lo, ty_hi))
        else:
            ty_ideal = float(np.clip(ty_ideal, ty_min, ty_max))
            ty_lo = ty_hi = ty_ideal

        return tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb

    def _compute_cluster_pose(
        self,
        cluster: Sequence[ScheduledNote],
        tx_override: Optional[float] = None,
        ty_override: Optional[float] = None,
    ) -> ClusterPose:
        """Solve gantry (tx, ty) and finger joints for a cluster."""
        key = tuple(sorted((int(n.pitch), int(n.finger)) for n in cluster))
        if tx_override is None and ty_override is None:
            cached = self._pose_cache.get(key)
            if cached is not None:
                return cached

        tx_lo, tx_hi, tx_ideal, ty_lo, ty_hi, ty_ideal, has_black, has_black_thumb = (
            self._cluster_gantry_bounds(key)
        )
        tx = float(np.clip(tx_override, tx_lo, tx_hi)) if tx_override is not None else tx_ideal
        ty = float(np.clip(ty_override, ty_lo, ty_hi)) if ty_override is not None else ty_ideal

        press_joints = self._idle_joints()
        hover_joints = self._idle_joints()
        cruise_joints = self._idle_joints()

        p = self.prefix
        ok = True
        for pitch, finger in key:
            black = self._key_black[pitch]
            kx, k_ylo, k_yhi = self._key_box[pitch]
            top_z = float(self._key_site[pitch][2])
            ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            ky_lo = max(k_ylo + 0.003, ky_safe_lo)
            # When the thumb is also playing a white key in this chord, keep
            # finger 5 slightly further back (via LFJ5) so ty can sit forward
            # enough to keep the thumb solidly inside the front edge.
            has_white_thumb = any(f == 1 and not self._key_black[p2] for p2, f in key)
            extra_back = 0.009 if (finger == 5 and not black and has_white_thumb) else (0.002 if not black else 0.0)
            ky_hi = min(k_yhi - 0.003, ky_safe_hi - extra_back)

            local_x = kx - tx
            local_ylo = ky_lo - ty
            local_yhi = ky_hi - ty

            press_d = PRESS_DEPTH_BLACK if black else PRESS_DEPTH
            z_press_local = (top_z + TIP_RADIUS - press_d) - TZ_PRESS
            qj_p, _, err_p = self._solve_finger_ik(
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
                        self._idle_thumb_q(),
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

        # Recenter ty using actual solved press fingertip Y positions when not overridden
        if ty_override is None:
            re_lo, re_hi = -1e9, 1e9
            self._kin.qpos[:] = 0.0
            for name in self._all_finger_joints:
                self._kin.qpos[self._joint_q[name]] = press_joints.get(name, 0.0)
            mujoco.mj_kinematics(self.model, self._kin)
            for pitch, finger in key:
                black = self._key_black[pitch]
                _, k_ylo, k_yhi = self._key_box[pitch]
                ky_safe_lo, ky_safe_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
                front_pad = 0.007 if (finger == 1 and not black) else 0.005
                ky_lo = max(k_ylo + front_pad, ky_safe_lo)
                ky_hi = min(k_yhi - 0.005, ky_safe_hi - (0.0 if black else 0.004))
                tip_y_local = float(self._kin.site_xpos[self._tip_site[finger]][1])
                re_lo = max(re_lo, ky_lo - tip_y_local)
                re_hi = min(re_hi, ky_hi - tip_y_local)
            ty_min, ty_max = self._joint_range[self._gantry_map["ty"]]
            if re_lo <= re_hi:
                ty = float(np.clip(TY_NOMINAL, re_lo, re_hi))
            else:
                # Favor keeping thumb inside the front white-key edge (-175mm)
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
            self._pose_cache[key] = pose
        return pose

    def _fit(
        self, cluster: Sequence[ScheduledNote]
    ) -> Tuple[List[ScheduledNote], List[ScheduledNote]]:
        """Keep every note the articulated Shadow Hand can hold simultaneously."""
        kept: List[ScheduledNote] = []
        dropped: List[ScheduledNote] = []
        # Melody anchor: highest pitch for RH, lowest (bass) pitch for LH
        ordered = sorted(
            cluster,
            key=lambda n: (-n.pitch if self.hand == "right" else n.pitch),
        )
        for note in ordered:
            if any(k.finger == note.finger or k.pitch == note.pitch for k in kept):
                dropped.append(note)
                continue
            trial = kept + [note]
            if len(trial) == 1 or self._compute_cluster_pose(trial).ok:
                kept.append(note)
            else:
                dropped.append(note)
        return kept, dropped

    def _plan_clusters(
        self, notes: Sequence[ScheduledNote]
    ) -> List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]]:
        """Fit clusters, smooth lookahead gantry (tx, ty), refine polyphonic holds."""
        raw_clusters = _group_clusters(notes)
        fitted: List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]] = []
        for raw_cl in raw_clusters:
            kept, dropped = self._fit(raw_cl)
            base_pose = self._compute_cluster_pose(kept)
            fitted.append((kept, dropped, base_pose))

        n = len(fitted)
        if n == 0:
            return fitted

        # 1) Lookahead gantry smoothing via projected Gauss-Seidel over feasible
        #    [tx_lo, tx_hi] intervals. Keeps the arm rock-steady during fast runs!
        txs = np.array([p.tx for _, _, p in fitted], dtype=float)
        tx_ideals = txs.copy()
        tx_los = np.array([p.tx_lo for _, _, p in fitted], dtype=float)
        tx_his = np.array([p.tx_hi for _, _, p in fitted], dtype=float)
        onsets = np.array([cl[0].onset for cl, _, _ in fitted], dtype=float)
        # Tighten smoothing intervals:
        # - Single-note white fingers 2..4 stay within +/-7mm (+/-10mm <120ms),
        #   and pinky (f5) within +/-4mm so WHITE_RETRACT never clips neighbor keys.
        # - Single-note white thumb keeps |local_x| >= 0.096 so it stays out of
        #   the tucked-thumb zone and strikes cleanly at TZ_PRESS without hover.
        for i, (kept, _, base_p) in enumerate(fitted):
            local_dt = min(
                (float(onsets[i] - onsets[i - 1]) if i > 0 else 1.0),
                (float(onsets[i + 1] - onsets[i]) if i + 1 < n else 1.0),
            )
            if len(kept) == 1 and not self._key_black[kept[0].pitch]:
                if kept[0].finger == 5:
                    half_w = 0.009 if local_dt < 0.12 else (0.0055 if local_dt < 0.18 else 0.0035)
                    tx_los[i] = max(tx_los[i], tx_ideals[i] - half_w)
                    tx_his[i] = min(tx_his[i], tx_ideals[i] + half_w)
                elif kept[0].finger != 1:
                    half_w = 0.011 if local_dt < 0.18 else 0.007
                    tx_los[i] = max(tx_los[i], tx_ideals[i] - half_w)
                    tx_his[i] = min(tx_his[i], tx_ideals[i] + half_w)
                else:
                    kx = self._key_box[kept[0].pitch][0]
                    if self.hand == "right":
                        tx_los[i] = max(tx_los[i], kx + 0.096)
                    else:
                        tx_his[i] = min(tx_his[i], kx - 0.096)
                if tx_los[i] <= tx_his[i]:
                    txs[i] = float(np.clip(txs[i], tx_los[i], tx_his[i]))
            else:
                width = tx_his[i] - tx_los[i]
                if width > 0.010:
                    margin = min(0.003, 0.15 * width)
                    tx_los[i] += margin
                    tx_his[i] -= margin
                    txs[i] = float(np.clip(txs[i], tx_los[i], tx_his[i]))

        w_links = np.zeros(max(0, n - 1), dtype=float)
        for i in range(n - 1):
            dt_gap = max(0.05, float(onsets[i + 1] - onsets[i]))
            jump = abs(float(tx_ideals[i + 1] - tx_ideals[i]))
            if jump > 0.08:
                w_links[i] = 0.0
            elif dt_gap < 0.18:
                w_links[i] = 0.50 / (dt_gap * dt_gap)
            else:
                w_links[i] = 0.08 / (dt_gap * dt_gap)

        w_rest = 1.5
        for _ in range(35):
            for i in range(n):
                num = w_rest * tx_ideals[i]
                den = w_rest
                if i > 0:
                    w = w_links[i - 1]
                    num += w * txs[i - 1]
                    den += w
                if i + 1 < n:
                    w = w_links[i]
                    num += w * txs[i + 1]
                    den += w
                txs[i] = float(np.clip(num / den, tx_los[i], tx_his[i]))

        # Re-solve per-cluster IK at the smoothed tx; fall back if IK doesn't converge cleanly
        smoothed: List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]] = []
        for i, (kept, dropped, base_pose) in enumerate(fitted):
            if abs(txs[i] - base_pose.tx) > 1e-4:
                trial_pose = self._compute_cluster_pose(kept, tx_override=float(txs[i]))
                if trial_pose.ok:
                    smoothed.append((kept, dropped, trial_pose))
                else:
                    smoothed.append((kept, dropped, base_pose))
            else:
                smoothed.append((kept, dropped, base_pose))

        # 1b) Polyphonic held-voice frame-locking: when sustained note(s) from an
        #     earlier cluster remain active at cluster j's onset, lock cluster j
        #     onto the held voice's exact gantry tx (or a mutually feasible shared
        #     tx when anchor is a single non-thumb note) whenever MuJoCo IK verifies
        #     joint simultaneous feasibility without over-abduction or thumb tuck.
        p_pref = self.prefix
        for j in range(1, n):
            cl_j, drop_j, pose_j = smoothed[j]
            onset_j = cl_j[0].onset
            anchor_idx: Optional[int] = None
            anchor_tx: Optional[float] = None
            anchor_ty: float = pose_j.ty
            held_notes: List[ScheduledNote] = []
            for i in range(j - 1, max(-1, j - 8), -1):
                cl_i, _, pose_i = smoothed[i]
                ov = [
                    nt
                    for nt in cl_i
                    if nt.release > onset_j + 0.04
                    and all(o.finger != nt.finger and o.pitch != nt.pitch for o in cl_j)
                ]
                if not ov:
                    continue
                if anchor_tx is None:
                    anchor_idx = i
                    anchor_tx = pose_i.tx
                    anchor_ty = pose_i.ty
                    held_notes.extend(ov)
                elif abs(pose_i.tx - anchor_tx) <= 0.002 and abs(pose_i.ty - anchor_ty) <= 0.002:
                    for nt in ov:
                        if all(h.finger != nt.finger and h.pitch != nt.pitch for h in held_notes):
                            held_notes.append(nt)
                else:
                    break
            if anchor_tx is None or anchor_idx is None or abs(pose_j.tx - anchor_tx) <= 0.0015:
                continue
            if abs(pose_j.tx - anchor_tx) > 0.040:
                continue

            def _j4_safe(cl_check: Sequence[ScheduledNote], pose_check: ClusterPose) -> bool:
                for o in cl_check:
                    if o.finger != 1 and not self._key_black[o.pitch]:
                        fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[o.finger]
                        lim = 0.17 if o.finger == 5 else 0.28
                        if abs(pose_check.press_joints.get(f"{p_pref}_{fp}J4", 0.0)) > lim:
                            return False
                return True

            # Try 1-way lock at anchor_tx first (never perturbs anchor cluster)
            locked = False
            tucked = any(
                o.finger == 1 and abs(self._key_box[o.pitch][0] - anchor_tx) < 0.092
                for o in cl_j
            )
            if not tucked and abs(pose_j.tx - anchor_tx) <= 0.038:
                trial_joint = self._compute_cluster_pose(held_notes + cl_j, tx_override=anchor_tx)
                if trial_joint.ok:
                    trial_j = self._compute_cluster_pose(cl_j, tx_override=anchor_tx)
                    if trial_j.ok and abs(trial_j.ty - anchor_ty) <= 0.002 and _j4_safe(cl_j, trial_j):
                        smoothed[j] = (cl_j, drop_j, trial_j)
                        locked = True

            # Fallback: if anchor is an immediate single non-thumb note (anchor_idx == j-1),
            # check if a shared midpoint inside [tx_lo_i, tx_hi_i] ∩ [tx_lo_j, tx_hi_j] works
            if not locked and anchor_idx == j - 1:
                cl_a, drop_a, pose_a = smoothed[anchor_idx]
                if len(cl_a) == 1 and cl_a[0].finger != 1 and all(o.finger != 1 for o in cl_j):
                    sh_lo = max(pose_a.tx_lo, pose_j.tx_lo)
                    sh_hi = min(pose_a.tx_hi, pose_j.tx_hi)
                    if sh_lo <= sh_hi:
                        tx_sh = float(np.clip(0.5 * (pose_a.tx + pose_j.tx), sh_lo, sh_hi))
                        if abs(tx_sh - pose_a.tx) <= 0.014 and abs(tx_sh - pose_j.tx) <= 0.020:
                            tj = self._compute_cluster_pose(held_notes + cl_j, tx_override=tx_sh)
                            if tj.ok:
                                pa_sh = self._compute_cluster_pose(cl_a, tx_override=tx_sh)
                                pj_sh = self._compute_cluster_pose(cl_j, tx_override=tx_sh)
                                if (
                                    pa_sh.ok
                                    and pj_sh.ok
                                    and abs(pa_sh.ty - pj_sh.ty) <= 0.002
                                    and _j4_safe(cl_a, pa_sh)
                                    and _j4_safe(cl_j, pj_sh)
                                ):
                                    smoothed[anchor_idx] = (cl_a, drop_a, pa_sh)
                                    smoothed[j] = (cl_j, drop_j, pj_sh)

        # 2) Precompute which clusters genuinely require TZ_HOVER (only thumb on
        #    black key or tightly tucked thumb in a chord; fingers 2..5 switch
        #    white<->black in parallel at TZ_PRESS via the curled knuckle arc!).
        cluster_needs_hover: List[bool] = []
        for cl, _, pose_c in smoothed:
            needs_h = pose_c.has_black_thumb or any(
                o.finger == 1 and abs(self._key_box[o.pitch][0] - pose_c.tx) < 0.088
                for o in cl
            )
            cluster_needs_hover.append(needs_h)

        # 3) Refine per-note release times using actual smoothed gantry motion
        #    and thumb hover needs so held notes sustain whenever the arm stays
        #    within 4mm and release cleanly before arm travel or finger reuse.
        for i, (cl, _, pose_i) in enumerate(smoothed):
            onset_i = cl[0].onset
            for note in cl:
                cap = note.release
                for j in range(i + 1, n):
                    cl_j, _, pose_j = smoothed[j]
                    onset_j = cl_j[0].onset
                    if onset_j > cap + 0.11:
                        break
                    gap = onset_j - onset_i
                    same_fp = any(o.finger == note.finger or o.pitch == note.pitch for o in cl_j)
                    same_finger_flip = any(
                        o.finger == note.finger
                        and self._key_black[o.pitch] != self._key_black[note.pitch]
                        for o in cl_j
                    )
                    arm_moves = (
                        abs(pose_j.tx - pose_i.tx) > 0.002
                        or abs(pose_j.ty - pose_i.ty) > 0.002
                    )
                    need_hover = cluster_needs_hover[j]
                    if same_fp or arm_moves or need_hover:
                        jump_x = abs(pose_j.tx - pose_i.tx)
                        # Physics-aware travel margin: only carve out what retraction +
                        # gantry transit + next-note regime lead genuinely require,
                        # preserving written hold durations for 20 Hz F1 & musicality.
                        if jump_x > 0.025:
                            travel_need = jump_x / 6.5 + 0.032
                        elif jump_x > 0.002:
                            travel_need = jump_x / 4.5 + 0.024
                        else:
                            travel_need = 0.0
                        if need_hover:
                            margin = min(0.088, max(0.068, travel_need))
                        elif same_finger_flip:
                            margin = min(0.068, max(0.048, travel_need))
                        elif same_fp:
                            margin = min(gap * 0.50, max(0.036, travel_need + 0.008))
                        else:
                            # Different finger with gantry move: crisp active-gain retract
                            # (~8ms) + transit + ~17-24ms strike allows high hold ratio AND ~0ms lat.
                            black_extra = 0.012 if pose_j.has_black else 0.007
                            margin = min(gap * 0.50, max(0.028, travel_need + black_extra))
                        cap = min(cap, onset_j - margin)
                        break
                if i == n - 1:
                    cap = max(cap, onset_i + MIN_HOLD)
                note.release = max(onset_i + 0.010, cap)

        return smoothed

    # ------------------------------------------------------------------
    # Per-Step Stateful Execution (supports single-hand or bimanual loop)
    # ------------------------------------------------------------------
    def init_run(
        self, notes: Sequence[ScheduledNote]
    ) -> Tuple[List[Tuple[List[ScheduledNote], List[ScheduledNote], ClusterPose]], float]:
        self._fitted = self._plan_clusters(notes)
        self._n_clusters = len(self._fitted)
        self._seen_clusters: Set[int] = set()
        self._triggered_clusters: Set[int] = set()
        self._intended: List[ScheduledNote] = []
        self._skipped: List[ScheduledNote] = []

        # Build per-finger chronological schedule of (cluster_idx, pitch, is_black, press_j4, thumb_press)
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

        # Initialize each finger's regime from its first note (unused -> "black"/idle high)
        self._regime: Dict[int, str] = {}
        for f in range(1, 6):
            if self._finger_future[f]:
                _, _, is_b, _, _ = self._finger_future[f][0]
                self._regime[f] = "black" if is_b else "white"
            else:
                self._regime[f] = "black"

        self._active: Dict[int, Optional[_ActiveFingerNote]] = {f: None for f in range(1, 6)}
        self._releasing: Dict[int, bool] = {f: False for f in range(1, 6)}
        self._release_j4: Dict[int, float] = {f: 0.0 for f in range(1, 6)}
        self._release_lfj5: float = 0.0
        self._release_lift: Dict[int, bool] = {f: False for f in range(1, 6)}
        self._release_thumb_press: Optional[Dict[str, float]] = None
        # Per-finger in-place white<->black transition state at TZ_PRESS:
        # None | "w2b_curl" | "w2b_lift" | "b2w_curl"
        self._flip_stage: Dict[int, Optional[str]] = {f: None for f in range(1, 6)}
        self._switching_hover: bool = False

        # Start hovering smoothly at TZ_PRESS (unless first cluster has black thumb)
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
        self._max_travel_z = 0.0
        self._lead_ctrl = _AdaptiveLeadController()
        # Snapshot current actuator gains (respects any env domain randomization)
        for aids in self._flex_acts.values():
            for aid in aids:
                self._base_flex_kp[aid] = float(self.model.actuator_gainprm[aid, 0])
                self._base_flex_kv[aid] = float(-self.model.actuator_biasprm[aid, 2])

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
                # Black-key thumb pre-poses overhead at TZ_HOVER with press_joints
                # (whose THJ4 is ~0.0..0.5, not >=0.70), so ready once at hover or active.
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

    def _select_next_cluster(self, t: float) -> Optional[int]:
        if self._n_clusters == 0:
            return None
        first_onset = self._fitted[0][0][0].onset
        if t < first_onset - APPROACH:
            return 0

        for idx in range(self._n_clusters):
            if idx in self._triggered_clusters:
                continue
            cl, cl_skipped, _ = self._fitted[idx]
            onset = cl[0].onset
            release = max(n.release for n in cl)
            next_onset = (
                self._fitted[idx + 1][0][0].onset
                if idx + 1 < self._n_clusters
                else release + 0.25
            )
            deadline = min(release + 0.08, next_onset - 0.012)
            if t > deadline:
                # Record as seen/intended even if missed, then move on
                if idx not in self._seen_clusters:
                    self._seen_clusters.add(idx)
                    self._intended.extend(cl)
                    self._skipped.extend(cl_skipped)
                self._triggered_clusters.add(idx)
                continue
            if t >= onset - APPROACH:
                return idx
            return idx if idx == 0 else None
        return None

    def step_control(
        self,
        t: float,
        dt: float,
        tx_clamp: Optional[Tuple[float, float]] = None,
        prefer_hover: bool = False,
    ) -> None:
        """Compute one 1 kHz control tick for this hand."""
        cur_tx = float(self.data.qpos[self._joint_q[self._gantry_map["tx"]]])
        cur_ty = float(self.data.qpos[self._joint_q[self._gantry_map["ty"]]])
        cur_tz = float(self.data.qpos[self._joint_q[self._gantry_map["tz"]]])
        gantry_vx = abs(cur_tx - self._prev_tx) / dt if (self._prev_tx is not None and dt > 0.0) else 0.0
        self._prev_tx = cur_tx

        p = self.prefix

        # 1) Update currently active (striking / holding) fingers
        for f in range(1, 6):
            act = self._active[f]
            if act is None:
                continue
            key_depth = float(self.data.qpos[self._key_q[act.note.pitch]]) * self._key_scale.get(act.note.pitch, 1.0)
            if key_depth >= KEY_DOWN and act.down_at is None:
                act.down_at = t
                self._lead_ctrl.record(act.note.onset, t)

            done = False
            if act.down_at is not None:
                # Anticipate ~14ms physical key-return rebound (13mm -> 9mm) so the
                # key crosses KEY_DOWN right on written release (higher 20 Hz F1
                # precision + earlier gantry departure for fast 16th-note runs).
                rel_lead = 0.014 if (act.note.release - act.note.onset) >= 0.045 else 0.0
                if (t - act.down_at) >= act.min_dwell and t >= (act.note.release - rel_lead):
                    done = True
            elif t > act.deadline:
                done = True

            if done:
                self._release_lift[f] = False
                if f == 1:
                    self._release_thumb_press = dict(act.press_joints)
                else:
                    fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                    j4_n = f"{p}_{fp}J4"
                    j4_p = act.press_joints.get(j4_n, 0.0)
                    # If heavily abducted on a white key (e.g., wide chord), lift
                    # straight up slightly before curling so shrinking lever arm
                    # cannot sweep onto an adjacent white key.
                    if f == 5:
                        self._release_lfj5 = act.press_joints.get(f"{p}_LFJ5", 0.0)
                    if not act.is_black and abs(j4_p) > 0.15:
                        self._release_lift[f] = True
                    self._release_j4[f] = j4_p * (1.60 if not act.is_black else 1.0)
                self._active[f] = None
                self._releasing[f] = True

        # Update releasing flags once a finger lifts cleanly off its key
        for f in range(1, 6):
            if self._releasing[f] and self._finger_clear_of_keybed(f):
                self._releasing[f] = False
                self._release_lift[f] = False

        # 2) Select next cluster to prepare / trigger
        c_idx = self._select_next_cluster(t)
        any_active = any(self._active[f] is not None for f in range(1, 6))

        # Auto-recover thumb regime back to "white" once clear of keybed if its
        # next note is a white key—prevents a single black-key thumb note from
        # stranding subsequent rapid white-key thumb runs in TZ_HOVER!
        min_c_look = c_idx if c_idx is not None else self._n_clusters
        if self._regime[1] == "black" and self._active[1] is None and not self._releasing[1]:
            nxt1 = self._next_future_for_finger(1, min_c_look)
            if nxt1 is not None and not nxt1[2]:
                tip1 = self.data.site_xpos[self._tip_site[1]]
                if float(tip1[1]) < self._keybed_y[0] or float(tip1[2]) >= 0.042 or cur_tz >= 0.105:
                    self._regime[1] = "white"

        # Eagerly initiate parallel white<->black transitions at TZ_PRESS for any
        # idle, clear finger 2..5 whose next upcoming note is in the opposite regime!
        for f in range(2, 6):
            if self._active[f] is not None or self._releasing[f]:
                continue
            nxt = self._next_future_for_finger(f, min_c_look)
            if nxt is None:
                continue
            want = "black" if nxt[2] else "white"
            if self._regime[f] != want and self._flip_stage[f] is None:
                if self._regime[f] == "white" and want == "black":
                    self._flip_stage[f] = "w2b_curl"
                elif self._regime[f] == "black" and want == "white":
                    self._flip_stage[f] = "b2w_curl"

        goal_tx = self._rest_pose.tx
        goal_ty = self._rest_pose.ty
        goal_tz = TZ_PRESS
        prepose_thumb_for_hover: Optional[Dict[str, float]] = None

        if c_idx is not None:
            cl, cl_skipped, pose = self._fitted[c_idx]
            onset = cl[0].onset
            release = max(n.release for n in cl)
            next_onset = (
                self._fitted[c_idx + 1][0][0].onset
                if c_idx + 1 < self._n_clusters
                else release + 0.25
            )
            gap = next_onset - onset
            prev_onset = self._fitted[c_idx - 1][0][0].onset if c_idx > 0 else onset - 0.5
            is_fast = gap < 0.12
            tucked_thumb = any(
                n.finger == 1 and abs(self._key_box[n.pitch][0] - pose.tx) < 0.088
                for n in cl
            )
            regime_switches = [
                n for n in cl if self._finger_needs_regime_switch(n.finger, self._key_black[n.pitch])
            ]
            thumb_regime_switch = any(n.finger == 1 for n in regime_switches)
            vertical_thumb = pose.has_black_thumb or tucked_thumb or thumb_regime_switch

            # Per-note physics feedforward drop-time compensation (over base white f2..4 ~16ms
            # with active-strike stiffness): synchronizes white/black/thumb/soft onto t = onset.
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
                elif self._key_black[n.pitch]:
                    ex = 0.006 if is_fast else 0.009
                elif n.finger == 5:
                    ex = 0.002
                if not is_fast and n.velocity < 75:
                    ex += ((75.0 - max(20.0, float(n.velocity))) / 55.0) * 0.008
                note_extras[n.finger] = ex
            cluster_extra = max(note_extras.values()) if note_extras else 0.0

            lead = self._lead_ctrl.effective_lead(
                min(gap, max(0.05, onset - prev_onset)), extra=cluster_extra
            )
            deadline = min(release + 0.08, next_onset - 0.010)

            if c_idx not in self._seen_clusters and t >= onset - lead - 1e-9:
                self._seen_clusters.add(c_idx)
                self._intended.extend(cl)
                self._skipped.extend(cl_skipped)

            self._rest_pose = pose
            goal_tx = pose.tx
            goal_ty = pose.ty

            # Determine if any finger in c_idx still needs regime settling
            not_settled = [
                n
                for n in cl
                if not self._finger_in_regime(
                    n.finger, "black" if self._key_black[n.pitch] else "white"
                )
            ]
            dx_rem = abs(pose.tx - cur_tx)
            dy_rem = abs(pose.ty - cur_ty)

            # Gantry ONLY lifts to TZ_HOVER for thumb vertical descent or huge Y shift;
            # fingers 2..5 flip regimes completely in-place at TZ_PRESS!
            need_hover = (
                (vertical_thumb and cur_tz < 0.111 and not any_active)
                or (dy_rem > 0.025 and not any_active)
            )

            if need_hover:
                goal_tz = TZ_HOVER
                self._switching_hover = True
            elif vertical_thumb and not any_active:
                # At TZ_HOVER: flip thumb regime and pre-position thumb press_joints
                # cleanly overhead before dropping straight onto the key.
                self._switching_hover = False
                goal_tz = TZ_HOVER
                for n in cl:
                    if n.finger == 1:
                        self._regime[1] = "black" if self._key_black[n.pitch] else "white"
                        prepose_thumb_for_hover = {
                            jn: pose.press_joints[jn]
                            for jn in self._finger_joint_names[1]
                            if jn in pose.press_joints
                        }
            else:
                self._switching_hover = False
                goal_tz = TZ_PRESS

            # Check if gantry XY can move right now:
            # 1) Never drag the gantry off an actively pressing/holding finger's pose
            #    unless the next cluster shares that exact pose within 2mm!
            # 2) Otherwise enforce stricter 2mm cap while a finger is releasing.
            any_rel = any(self._releasing.values())
            if any_active:
                active_notes = [self._active[f] for f in range(1, 6) if self._active[f] is not None]
                if any(
                    abs(goal_tx - a.pose_tx) > 0.002 or abs(goal_ty - a.pose_ty) > 0.002
                    for a in active_notes
                ):
                    goal_tx = active_notes[-1].pose_tx
                    goal_ty = active_notes[-1].pose_ty
            else:
                small_lim = 0.002 if any_rel else 0.004
                small_move = dx_rem <= small_lim and dy_rem <= small_lim
                if not small_move and self._any_tip_blocking_xy():
                    goal_tx = cur_tx
                    goal_ty = cur_ty

            # Check whether cluster c_idx can fire right now!
            # Layer A clearance guard: do not fire a new note that shifts tx/ty >2mm
            # while another finger is still holding or releasing off the keybed.
            in_window = (onset - lead) <= t <= deadline
            active_hold_ok = True
            if any_active:
                active_notes = [self._active[f] for f in range(1, 6) if self._active[f] is not None]
                if any(abs(pose.tx - a.pose_tx) > 0.002 or abs(pose.ty - a.pose_ty) > 0.002 for a in active_notes):
                    active_hold_ok = False
            release_clear = active_hold_ok and not any(self._release_lift.values()) and (
                (dx_rem <= 0.002 and dy_rem <= 0.002) or not any(self._releasing.values())
            )
            fingers_free = release_clear and all(
                self._active[n.finger] is None
                and not self._releasing[n.finger]
                and self._flip_stage[n.finger] is None
                for n in cl
            )
            regimes_ready = (not regime_switches) and (not not_settled)
            if in_window and fingers_free and regimes_ready and not self._switching_hover:
                has_thumb = any(n.finger == 1 for n in cl)
                is_fast = gap < 0.12
                align_tol = (0.0040 if is_fast else 0.0034) if pose.has_black else (0.0048 if has_thumb else ALIGN_TOL)
                speed_gate = (
                    (0.45 if is_fast else 0.36)
                    if pose.has_black
                    else ((0.58 if is_fast else 0.44) if has_thumb else (0.80 if is_fast else 0.62))
                )
                xy_ok = abs(cur_tx - pose.tx) <= align_tol and abs(cur_ty - pose.ty) <= 0.006
                speed_ok = gantry_vx <= speed_gate
                j4_ok = True
                for n in cl:
                    if n.finger != 1:
                        fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[n.finger]
                        j4_name = f"{p}_{fp}J4"
                        cur_j4 = float(self.data.qpos[self._joint_q[j4_name]])
                        j4_tol = (0.055 if is_fast else 0.045) if self._key_black[n.pitch] else 0.085
                        if abs(cur_j4 - pose.press_joints[j4_name]) > j4_tol:
                            j4_ok = False
                            break
                if vertical_thumb and has_thumb:
                    th4_err = abs(
                        float(self.data.qpos[self._joint_q[f"{p}_THJ4"]])
                        - pose.press_joints.get(f"{p}_THJ4", 0.0)
                    )
                    th5_err = abs(
                        float(self.data.qpos[self._joint_q[f"{p}_THJ5"]])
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
                            for jn in self._finger_joint_names[n.finger]
                            if jn in pose.press_joints
                        }
                        # Synchronize mixed white+black chords: faster fingers wait briefly
                        # (only when gap >= 12ms and not descending from TZ_HOVER) so white
                        # and black keys land together on t = onset without disturbing hover.
                        n_extra = note_extras.get(n.finger, 0.0)
                        stagger = cluster_extra - n_extra
                        if len(cl) > 1 and not vertical_thumb and stagger >= 0.012:
                            n_lead = max(0.024, lead - stagger)
                            press_at = max(t, onset - n_lead)
                        else:
                            press_at = t
                        self._active[n.finger] = _ActiveFingerNote(
                            cluster_idx=c_idx,
                            note=n,
                            is_black=self._key_black[n.pitch],
                            press_joints=f_joints,
                            pose_tx=pose.tx,
                            pose_ty=pose.ty,
                            deadline=max(strike_deadline, press_at + 0.042),
                            min_dwell=min_dwell,
                            press_at=press_at,
                            is_fast=is_fast,
                        )
                    self._triggered_clusters.add(c_idx)
                    goal_tz = TZ_PRESS
        else:
            if not any_active and not any(self._releasing.values()):
                goal_tz = TZ_PRESS

        # Keep gantry at TZ_PRESS whenever any finger is actively pressing/holding;
        # if an abducted white-key finger needs a straight vertical release lift,
        # raise tz slightly until it clears the key.
        if any(self._active[f] is not None for f in range(1, 6)):
            goal_tz = TZ_PRESS
        elif any(self._release_lift.values()):
            goal_tz = max(goal_tz, TZ_PRESS + 0.020)
        elif prefer_hover:
            goal_tz = TZ_HOVER

        # 3) Build independent per-finger joint goals
        min_c = c_idx if c_idx is not None else self._n_clusters
        goal_joints = dict(self._joints)
        for f in range(1, 6):
            act = self._active[f]
            if act is not None:
                if t >= act.press_at:
                    goal_joints.update(act.press_joints)
                else:
                    # Waiting briefly for chord-partner sync: stay pre-aligned & retracted
                    pre_j4 = 0.0
                    if f != 1:
                        fp_s = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                        pre_j4 = act.press_joints.get(f"{p}_{fp_s}J4", 0.0)
                    th_p = act.press_joints if f == 1 else None
                    goal_joints.update(
                        self._retract_finger_joints(f, self._regime[f], pre_j4=pre_j4, next_thumb_press=th_p)
                    )
                continue

            if f == 1 and prepose_thumb_for_hover is not None and cur_tz >= 0.111:
                goal_joints.update(prepose_thumb_for_hover)
                continue

            # Finger is idle, releasing, or flipping white<->black in-place at TZ_PRESS
            if self._releasing[f]:
                if self._release_lift[f] and not any_active:
                    continue
                pre_j4 = 0.0 if f == 1 else self._release_j4[f]
                th_p = self._release_thumb_press if f == 1 else None
                lf5 = self._release_lfj5 if f == 5 else 0.0
                goal_joints.update(
                    self._retract_finger_joints(
                        f, self._regime[f], pre_j4=pre_j4, next_thumb_press=th_p, lfj5=lf5
                    )
                )
                continue

            nxt = self._next_future_for_finger(f, min_c)
            pre_j4 = nxt[3] if nxt is not None else 0.0
            th_p = nxt[4] if (f == 1 and nxt is not None) else None

            # Two-stage curled knuckle arc for fingers 2..5 (min_bot >= +35.8mm at TZ_PRESS!)
            stage = self._flip_stage[f]
            if f != 1 and stage is not None:
                fp = {2: "FF", 3: "MF", 4: "RF", 5: "LF"}[f]
                j4_n = f"{p}_{fp}J4"
                j3_n = f"{p}_{fp}J3"
                j2_n = f"{p}_{fp}J2"
                j1_n = f"{p}_{fp}J1"
                cur_j3 = float(self.data.qpos[self._joint_q[j3_n]])
                cur_j0 = (
                    float(self.data.qpos[self._joint_q[j2_n]])
                    + float(self.data.qpos[self._joint_q[j1_n]])
                )
                lo_j4, hi_j4 = self._joint_range[j4_n]
                j4_clamped = float(np.clip(pre_j4, lo_j4, hi_j4))
                if f == 5:
                    goal_joints[f"{p}_LFJ5"] = 0.0
                goal_joints[j4_n] = j4_clamped

                if stage == "w2b_curl":
                    # First tighten coupled distal tendon J0=J2+J1 before lifting knuckle
                    goal_joints[j3_n] = WHITE_RETRACT_J3[f]
                    goal_joints[j2_n] = 1.25
                    goal_joints[j1_n] = 1.25
                    if cur_j0 >= 2.05:
                        self._flip_stage[f] = "w2b_lift"
                elif stage == "w2b_lift":
                    # Lift knuckle to -0.24 while keeping J0 tightly curled (+35.8mm min_bot!)
                    goal_joints[j3_n] = -0.24
                    goal_joints[j2_n] = 1.25
                    goal_joints[j1_n] = 1.25
                    if cur_j3 <= -0.10:
                        self._flip_stage[f] = "w2b_uncurl"
                elif stage == "w2b_uncurl":
                    # Uncurl J0 at hyperextended knuckle J3=-0.24 (+39.0mm min_bot!)
                    goal_joints[j3_n] = -0.24
                    goal_joints[j2_n] = 0.0
                    goal_joints[j1_n] = 0.0
                    if cur_j0 <= 0.50:
                        self._regime[f] = "black"
                        self._flip_stage[f] = None
                elif stage == "b2w_curl":
                    # Raise knuckle to -0.24 and curl J0 to 2.50 (+39.0mm min_bot!)
                    goal_joints[j3_n] = -0.24
                    goal_joints[j2_n] = 1.25
                    goal_joints[j1_n] = 1.25
                    if cur_j0 >= 2.05 and cur_j3 <= -0.08:
                        self._flip_stage[f] = "b2w_lower"
                elif stage == "b2w_lower":
                    # Lower knuckle to WHITE_RETRACT while keeping J0 tightly curled (+35.8mm min_bot!)
                    goal_joints[j3_n] = WHITE_RETRACT_J3[f]
                    goal_joints[j2_n] = 1.25
                    goal_joints[j1_n] = 1.25
                    if cur_j3 >= 1.20:
                        self._regime[f] = "white"
                        self._flip_stage[f] = None
                continue

            retract = self._retract_finger_joints(
                f, self._regime[f], pre_j4=pre_j4, next_thumb_press=th_p
            )
            goal_joints.update(retract)

        # 4) Clip gantry goals to joint limits (and optional bimanual clamp)
        tx_lo_lim, tx_hi_lim = self._joint_range[self._gantry_map["tx"]]
        if tx_clamp is not None:
            tx_lo_lim = max(float(tx_lo_lim), tx_clamp[0])
            tx_hi_lim = min(float(tx_hi_lim), tx_clamp[1])
        goal_gantry = np.array(
            [
                float(np.clip(goal_tx, tx_lo_lim, tx_hi_lim)),
                float(np.clip(goal_ty, *self._joint_range[self._gantry_map["ty"]])),
                float(np.clip(goal_tz, *self._joint_range[self._gantry_map["tz"]])),
            ],
            dtype=float,
        )

        # Smooth command slewing with velocity-modulated strike attack speed:
        # softer MIDI velocities descend gently on normal/slow notes while fast
        # passages keep full speed for crisp virtuoso timing.
        self._gantry = _slew(self._gantry, goal_gantry, MAX_GANTRY_SPEED * dt)
        joint_steps: Dict[str, float] = {}
        for f in range(1, 6):
            act = self._active[f]
            if act is not None and act.down_at is None and t >= act.press_at and not act.is_fast:
                # Map MIDI velocity [20..127] -> speed scale [0.55..1.10]
                v_norm = float(np.clip((act.note.velocity - 20.0) / 107.0, 0.0, 1.0))
                scale = 0.55 + 0.55 * v_norm
                step_f = MAX_JOINT_SPEED * scale * dt
            elif act is not None and act.down_at is None and t >= act.press_at:
                # Virtuoso fast-passage strike snap
                step_f = MAX_JOINT_SPEED * 1.45 * dt
            elif self._releasing[f]:
                # Crisp key release lift-off (~8ms keybed clearance)
                step_f = MAX_JOINT_SPEED * 1.65 * dt
            elif self._flip_stage[f] is not None:
                # Crisp in-place curled-knuckle white<->black flip (>=+35.8mm above keys)
                step_f = MAX_JOINT_SPEED * 1.90 * dt
            else:
                step_f = MAX_JOINT_SPEED * dt
            for jn in self._finger_joint_names[f]:
                joint_steps[jn] = step_f

        # Active-strike / firm-hold / crisp-retract flexion impedance:
        # - During descent (down_at is None): 2.1x kp for crisp 16-24ms strike.
        # - During active hold (down_at is not None): 1.85x kp + 1.35x kv
        #   overdamps keybed impact so keys never rebound below KEY_DOWN=9mm!
        # - During non-abducted release: 2.1x kp for ~8ms keybed clearance.
        # - Idle / abduction joints stay at gentle 1.0x kp with zero strays.
        for f in range(1, 6):
            act = self._active[f]
            striking = act is not None and act.down_at is None and t >= act.press_at
            holding = act is not None and act.down_at is not None
            retracting = (
                (f != 1)
                and self._releasing[f]
                and not self._release_lift[f]
                and abs(self._release_j4[f]) <= 0.14
            )
            for aid in self._flex_acts[f]:
                base_kp = self._base_flex_kp[aid]
                base_kv = self._base_flex_kv[aid]
                if striking or retracting:
                    kp_f = base_kp * (2.25 if (f == 1 and act is not None and act.is_fast) else 2.10)
                    kv_f = base_kv * (1.15 if f == 1 else 1.00)
                elif holding:
                    kp_f = base_kp * 1.85
                    kv_f = base_kv * 1.35
                else:
                    kp_f = base_kp
                    kv_f = base_kv
                self.model.actuator_gainprm[aid, 0] = kp_f
                self.model.actuator_biasprm[aid, 1] = -kp_f
                self.model.actuator_biasprm[aid, 2] = -kv_f

        self._joints = _slew_joints_per_key(self._joints, goal_joints, joint_steps, MAX_JOINT_SPEED * dt)
        self._command(self._gantry, self._joints)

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
        # Restore baseline flexion actuator gains so repeated runs on the same model stay clean
        for aids in self._flex_acts.values():
            for aid in aids:
                kp0 = self._base_flex_kp[aid]
                kv0 = self._base_flex_kv[aid]
                self.model.actuator_gainprm[aid, 0] = kp0
                self.model.actuator_biasprm[aid, 1] = -kp0
                self.model.actuator_biasprm[aid, 2] = -kv0
        return self._intended, self._skipped, self._max_travel_z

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

        # Collect all gantry + hand DOFs for real-time RNE gravity compensation
        # (authentic robotic gravity-comp feedforward under gravity = -9.81 m/s^2).
        key_dofs = set(self._key_dof.values())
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

        # Unified Layer A OSQP velocity shield (enforces workspace & bimanual
        # separation constraints at 1 kHz when both hands are at imminent palm-contact range).
        self._layer_a_qp = ChordServo(n_dof=6, acc_limit=1500.0, v_max=MAX_GANTRY_SPEED, dt=float(self.model.opt.timestep))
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
                # Stiff, overdamped wrist prevents inertial whip (WRJ2) during
                # fast leaps while absorbing key-strike impact cleanly without bounce.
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
        """Preload each piano key's return spring by m_key * |g_z| so keys rest
        flush at 0.000mm under Earth gravity (like lead counterweights on real keys)."""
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
                # Key slide axis is (0, 0, -1), so gravity pulls in +q by mass*|gz|
                self.model.qpos_spring[qadr] = -(mass * abs(gz)) / stiff
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                # Key hinge pivot is at jnt_pos[1] behind body COM (0,0,0), so
                # gravitational torque is +mass * |gz| * r_com in +theta.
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
    ) -> PlayResult:
        """Play events in MuJoCo.

        Args:
            events: event dicts with pitches, fingering/contacts, onset_sec, staff.
            viewer: launch passive MuJoCo viewer.
            realtime: pace viewer updates to wall-clock time.
            hands: "right" (default, backwards-compatible), "left", or "both".
        """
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
            # Park unused right hand cleanly out of the way to the treble end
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
            # Park unused left hand cleanly out of the way to the bass end
            park_tx = float(self.lh._joint_range[self.lh._gantry_map["tx"]][0])
            self.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
            self.lh._joints = self.lh._idle_joints()
            self.lh.write_initial_state()

        if not active_arms:
            raise RuntimeError(f"No notes to play for hands={hands!r}")

        mujoco.mj_forward(self.model, self.data)

        peaks = {midi: 0.0 for midi in self._key_q}
        held_down: Set[int] = set()
        strikes: List[Tuple[float, int]] = []
        # Track active physical key presses: midi -> (strike_t, vel_0_127)
        open_presses: Dict[int, Tuple[float, int]] = {}
        strike_events: List[Tuple[float, int, int, float]] = []
        hand_collisions = 0
        self.layer_a_qp_steps = 0
        has_gravity = abs(float(self.model.opt.gravity[2])) > 1e-6
        duration = max(durations)
        dt = float(self.model.opt.timestep)
        frame_stride = max(1, int(round(0.05 / dt)))  # 20 Hz official RoboPianist frame grid
        key_roll_frames: List[np.ndarray] = []
        tactile_peaks: Dict[str, float] = {k: 0.0 for k in self._touch_sensors}

        def _planned_vel_for(midi: int) -> int:
            for arm in active_arms:
                for f in range(1, 6):
                    act = arm._active[f]
                    if act is not None and act.note.pitch == midi:
                        return int(act.note.velocity)
            return 80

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
                # Bimanual crossing clearance: if both hands approach palm-contact
                # range (rh_x - lh_x < 0.085m), lift whichever hand is idle/traveling
                # cleanly over the other hand so palm boxes never lock horns.
                rh_hover = False
                lh_hover = False
                if len(active_arms) == 2 and self.lh is not None:
                    rh_x = float(self.data.qpos[self.rh._joint_q[self.rh._gantry_map["tx"]]])
                    lh_x = float(self.data.qpos[self.lh._joint_q[self.lh._gantry_map["tx"]]])
                    if (rh_x - lh_x) < 0.085:
                        rh_busy = any(self.rh._active[f] is not None for f in range(1, 6))
                        lh_busy = any(self.lh._active[f] is not None for f in range(1, 6))
                        rh_nxt = self.rh._select_next_cluster(t)
                        lh_nxt = self.lh._select_next_cluster(t)
                        rh_soon = rh_nxt is not None and (self.rh._fitted[rh_nxt][0][0].onset - t) < 0.06
                        lh_soon = lh_nxt is not None and (self.lh._fitted[lh_nxt][0][0].onset - t) < 0.06
                        if rh_busy and not lh_busy and not lh_soon:
                            lh_hover = True
                        elif lh_busy and not rh_busy and not rh_soon:
                            rh_hover = True
                        elif not rh_busy and not lh_busy and (rh_x - lh_x) < 0.075:
                            # Neither pressing yet while crossing: lift RH over LH
                            rh_hover = True

                for arm in active_arms:
                    pref_h = rh_hover if arm is self.rh else lh_hover
                    arm.step_control(t, dt, prefer_hover=pref_h)

                # Live Layer A 1 kHz OSQP safety shield when both hands approach
                # imminent palm-contact distance (<0.072m at same height): projects
                # nominal gantry velocities to enforce safe palm clearance.
                if len(active_arms) == 2 and self.lh is not None:
                    rh_x = float(self.data.qpos[self.rh._joint_q[self.rh._gantry_map["tx"]]])
                    lh_x = float(self.data.qpos[self.lh._joint_q[self.lh._gantry_map["tx"]]])
                    rh_z = float(self.data.qpos[self.rh._joint_q[self.rh._gantry_map["tz"]]])
                    lh_z = float(self.data.qpos[self.lh._joint_q[self.lh._gantry_map["tz"]]])
                    if (rh_x - lh_x) < 0.074 and abs(rh_z - lh_z) < 0.018:
                        from scipy import sparse

                        rh_y = float(self.data.qpos[self.rh._joint_q[self.rh._gantry_map["ty"]]])
                        lh_y = float(self.data.qpos[self.lh._joint_q[self.lh._gantry_map["ty"]]])
                        q_g = np.array([rh_x, rh_y, rh_z, lh_x, lh_y, lh_z], dtype=float)
                        qd_g = np.array([
                            float(self.data.qvel[self.rh._joint_dof[self.rh._gantry_map["tx"]]]),
                            float(self.data.qvel[self.rh._joint_dof[self.rh._gantry_map["ty"]]]),
                            float(self.data.qvel[self.rh._joint_dof[self.rh._gantry_map["tz"]]]),
                            float(self.data.qvel[self.lh._joint_dof[self.lh._gantry_map["tx"]]]),
                            float(self.data.qvel[self.lh._joint_dof[self.lh._gantry_map["ty"]]]),
                            float(self.data.qvel[self.lh._joint_dof[self.lh._gantry_map["tz"]]]),
                        ], dtype=float)
                        self._layer_a_qp.prev_q_dot = qd_g.copy()
                        q_nom_vel = (np.concatenate([self.rh._gantry, self.lh._gantry]) - q_g) / dt
                        # Separation constraint: (rh_x + v_rh_x*dt) - (lh_x + v_lh_x*dt) >= 0.072
                        A_sep = sparse.csc_matrix(np.array([[dt, 0.0, 0.0, -dt, 0.0, 0.0]]))
                        l_sep = np.array([0.072 - (rh_x - lh_x)])
                        u_sep = np.array([np.inf])
                        sep_block = ConstraintBlock(A=A_sep, l=l_sep, u=u_sep)
                        rstate = RobotState(
                            q=q_g, q_dot=qd_g, J=np.zeros((6, 6)), ee_pos=q_g[:3], ee_rot=np.eye(3)
                        )
                        v_safe, _ = self._layer_a_qp.step(rstate, q_nom_vel, sep_constraints=sep_block)
                        self.layer_a_qp_steps += 1
                        self.rh._gantry[0] = rh_x + float(v_safe[0]) * dt
                        self.lh._gantry[0] = lh_x + float(v_safe[3]) * dt
                        self.rh._command(self.rh._gantry, self.rh._joints)
                        self.lh._command(self.lh._gantry, self.lh._joints)
                # Keep parked unused arm held in place if present
                if self.lh is not None and self.lh not in active_arms:
                    self.lh._command(self.lh._gantry, self.lh._joints)
                if self.rh not in active_arms:
                    self.rh._command(self.rh._gantry, self.rh._joints)

                # Active RNE gravity-compensation feedforward on gantry + hand DOFs
                if has_gravity:
                    self.data.qfrc_applied[:] = 0.0
                    self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]

                mujoco.mj_step(self.model, self.data)

                # Monitor RH <-> LH palm collisions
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

                for midi, qadr in self._key_q.items():
                    scale = self._key_scale.get(midi, 1.0)
                    depth = float(self.data.qpos[qadr]) * scale
                    peaks[midi] = max(peaks[midi], depth)
                    if depth >= KEY_DOWN:
                        if midi not in held_down:
                            held_down.add(midi)
                            st = round(t, 4)
                            strikes.append((st, midi))
                            # Measure physical key velocity at strike time + blend with score dynamics
                            kv_phys = abs(float(self.data.qvel[self._key_dof[midi]])) * scale
                            phys_vel = int(np.clip(32.0 + kv_phys * 190.0, 24, 126))
                            score_vel = _planned_vel_for(midi)
                            vel_out = int(np.clip(round(0.45 * phys_vel + 0.55 * score_vel), 20, 127))
                            open_presses[midi] = (st, vel_out)
                    elif depth < 0.0045:
                        # Double-escapement repetition threshold (4.5mm): allows rapid repeated
                        # strikes in virtuoso passages without waiting for full 0.0mm key return.
                        if midi in held_down:
                            held_down.discard(midi)
                            prev_p = open_presses.pop(midi, None)
                            if prev_p is not None:
                                strike_events.append((prev_p[0], midi, prev_p[1], round(t, 4)))

                if self._touch_sensors:
                    for sname, sadr in self._touch_sensors.items():
                        val = float(self.data.sensordata[sadr])
                        if val > tactile_peaks[sname]:
                            tactile_peaks[sname] = val

                if step_idx % frame_stride == 0:
                    frame_row = np.zeros(88, dtype=bool)
                    for midi, qadr in self._key_q.items():
                        if float(self.data.qpos[qadr]) * self._key_scale.get(midi, 1.0) >= KEY_DOWN:
                            frame_row[midi - 21] = True
                    key_roll_frames.append(frame_row)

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

        # Close any keys still held at end of simulation
        for midi, (st, vel_out) in list(open_presses.items()):
            strike_events.append((st, midi, vel_out, round(duration, 4)))
        strike_events.sort(key=lambda x: (x[0], x[1]))

        used_events = [
            e
            for e in events
            if (use_rh and int(e.get("staff", 1)) == 1) or (use_lh and int(e.get("staff", 1)) == 2)
        ]
        pedal_intervals = estimate_sustain_pedal(used_events)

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
            pedal_intervals=pedal_intervals,
            hand_collisions=hand_collisions,
            layer_a_qp_steps=self.layer_a_qp_steps,
            key_roll_20hz=np.asarray(key_roll_frames, dtype=bool) if key_roll_frames else None,
            tactile_peak_n=tactile_peaks,
        )

    def _open_viewer(self, viewer: bool):
        if not viewer:
            return contextlib.nullcontext(None)
        try:
            return mujoco.viewer.launch_passive(self.model, self.data)
        except RuntimeError as exc:
            if "mjpython" in str(exc):
                print("\n!!! macOS ERROR DETECTED !!!")
                print("Run this command instead:\n")
                print("    mjpython -m tests.sim_loop <json_path>\n")
                raise SystemExit(1) from exc
            raise


def _as_joints(spec) -> Iterable[str]:
    if isinstance(spec, tuple):
        return spec
    return (spec,)


def _group_clusters(notes: Sequence[ScheduledNote]) -> List[List[ScheduledNote]]:
    clusters: List[List[ScheduledNote]] = []
    for note in notes:
        if clusters and abs(note.onset - clusters[-1][0].onset) <= CHORD_WINDOW:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    return clusters


def _slew(current: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    delta = target - current
    dist = float(np.linalg.norm(delta))
    if dist <= max_step or dist < 1e-9:
        return target.copy()
    return current + delta * (max_step / dist)


def _slew_joints(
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


def _slew_joints_per_key(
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
