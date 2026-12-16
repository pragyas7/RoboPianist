"""Kinematics-grounded hand model for the palm-down Shadow Hand.

The Shadow Hand has real lateral dexterity:
- Fingers 2..5 abduct at their knuckles (J4 in [-0.349, +0.349] rad), giving
  +/-17mm lateral reach on white keys and +/-27mm on black keys.
- The thumb (finger 1) has 5 DOFs (THJ5..THJ1), reaching from right beside
  the index finger (-55mm) all the way out to -145mm (spanning more than an
  octave to the pinky at +40mm).
- Each finger flexes independently (J3/J0), so white keys (top z=10mm, front
  clear zone y in [-172, -108]mm) and black keys (top z=30mm, y in [-94, -6]mm)
  can be pressed simultaneously in mixed chords.

All offsets below are verified directly against assets/scene_shadow.xml.
Left-hand coordinates mirror right-hand X so finger 5 sits on the bass side
and finger 1 on the treble side.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

from src.planning.piano_geometry import PianoGeometry

# Neutral resting press-pose fingertip X relative to gantry tx (meters, RH).
# Spacing is ~22-25mm, matching a natural 5-finger C-D-E-F-G hand frame.
FINGER_X_REST: Dict[int, float] = {
    1: -0.068,
    2: -0.043,
    3: -0.021,
    4: 0.001,
    5: 0.023,
}

# Backwards-compatible alias
FINGER_X: Dict[int, float] = dict(FINGER_X_REST)

# Reachable fingertip X intervals relative to gantry tx (meters, RH),
# verified via Shadow Hand forward/inverse kinematics at comfortable press curl.
FINGER_X_BOUNDS_WHITE: Dict[int, Tuple[float, float]] = {
    1: (-0.145, -0.055),
    2: (-0.057, -0.029),
    3: (-0.035, -0.007),
    4: (-0.013, 0.015),
    5: (0.009, 0.036),
}

FINGER_X_BOUNDS_BLACK: Dict[int, Tuple[float, float]] = {
    1: (-0.145, -0.100),
    2: (-0.068, -0.018),
    3: (-0.046, 0.004),
    4: (-0.024, 0.026),
    5: (-0.002, 0.048),
}

# Fingertip Y offsets relative to gantry ty (meters) in press posture.
# White-key press (J3=1.15, J12=0.35 for fingers 2..5) pulls tips back closer
# to the thumb while black-key press (J3=0.68, J12=0.10) reaches forward +43mm
# and +20mm higher in Z.
FINGER_Y_WHITE: Dict[int, Tuple[float, float]] = {
    1: (0.260, 0.340),  # thumb Y varies smoothly with X reach
    2: (0.372, 0.393),
    3: (0.372, 0.393),
    4: (0.372, 0.393),
    5: (0.391, 0.412),
}

FINGER_Y_BLACK: Dict[int, Tuple[float, float]] = {
    1: (0.330, 0.350),
    2: (0.420, 0.430),
    3: (0.420, 0.430),
    4: (0.420, 0.430),
    5: (0.438, 0.448),
}

# Safe playing Y bands in world frame (meters) that leave >=6mm tip-radius
# clearance from black keys (y = -0.100) when pressing a white key.
WHITE_KEY_Y_SAFE = (-0.172, -0.112)
BLACK_KEY_Y_SAFE = (-0.094, -0.008)

# Minimum lateral center-to-center distance between two simultaneously pressed
# fingertips (each tip sphere has radius 6mm -> 12mm diameter).
MIN_TIP_SEP = 0.013

# Legacy constant kept for backwards compatibility
SPAN_TOL = 0.008


@dataclass(frozen=True)
class FingerState:
    """Fingers assigned to the notes struck at one moment."""

    pitches: Tuple[int, ...]
    fingers: Tuple[int, ...]

    @property
    def center_pitch(self) -> float:
        if not self.pitches:
            return 0.0
        return sum(self.pitches) / len(self.pitches)


class BiomechanicalHand:
    """Kinematic and biomechanical model for one Shadow Hand (right or left)."""

    def __init__(self, hand: str = "right"):
        if hand not in ("right", "left"):
            raise ValueError(f"hand must be 'right' or 'left', got {hand!r}")
        self.hand = hand
        self.piano = PianoGeometry()

        # Cost weights (shared with heuristics.py)
        self.w_black_thumb = 3.2
        self.w_black_pinky = 0.6
        self.w_thumb = 0.15
        self.w_stretch = 240.0
        self.w_travel = 28.0
        self.w_travel_y = 14.0
        self.w_same_finger = 2.0
        self.w_crossing_bad = 6.5

        # Geometry caches (keyed by (tuple(pitches), tuple(fingers)))
        self._x_int_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Optional[Tuple[float, float]]] = {}
        self._y_int_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Optional[Tuple[float, float]]] = {}
        self._xy_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Optional[Tuple[float, float]]] = {}

    def is_black_key(self, pitch: int) -> bool:
        return (int(pitch) % 12) in (1, 3, 6, 8, 10)

    def key_x(self, pitch: int) -> float:
        return float(self.piano.get_key_location(int(pitch)).center_x)

    def finger_x_rest(self, finger: int) -> float:
        x = FINGER_X_REST[int(finger)]
        return x if self.hand == "right" else -x

    def finger_x_bounds(self, finger: int, is_black: bool) -> Tuple[float, float]:
        table = FINGER_X_BOUNDS_BLACK if is_black else FINGER_X_BOUNDS_WHITE
        lo, hi = table[int(finger)]
        if self.hand == "right":
            return (lo, hi)
        return (-hi, -lo)

    def finger_y_bounds(self, finger: int, is_black: bool) -> Tuple[float, float]:
        table = FINGER_Y_BLACK if is_black else FINGER_Y_WHITE
        return table[int(finger)]

    def feasible_gantry_x_interval(
        self, pitches: Sequence[int], fingers: Sequence[int]
    ) -> Optional[Tuple[float, float]]:
        """Return feasible [tx_lo, tx_hi] for holding all (pitch, finger) pairs,
        or None if kinematically infeasible in X, Y, or fingertip clearance."""
        if not pitches:
            return None
        ckey = (tuple(pitches), tuple(fingers))
        if ckey in self._x_int_cache:
            return self._x_int_cache[ckey]
        res = self._compute_feasible_gantry_x_interval(pitches, fingers)
        self._x_int_cache[ckey] = res
        return res

    def _compute_feasible_gantry_x_interval(
        self, pitches: Sequence[int], fingers: Sequence[int]
    ) -> Optional[Tuple[float, float]]:
        if not pitches:
            return None
        if len(pitches) != len(fingers):
            return None
        if len(set(int(f) for f in fingers)) != len(fingers):
            return None

        # Sort pairs by ascending pitch to check ordering and separation
        pairs = sorted(zip((int(p) for p in pitches), (int(f) for f in fingers)))
        for idx in range(len(pairs) - 1):
            p1, f1 = pairs[idx]
            p2, f2 = pairs[idx + 1]
            # Strict anatomical finger order within a single simultaneous chord
            if self.hand == "right" and f1 >= f2:
                return None
            if self.hand == "left" and f1 <= f2:
                return None
            # Physical fingertip clearance
            if abs(self.key_x(p2) - self.key_x(p1)) < MIN_TIP_SEP:
                return None

        tx_lo = -1e9
        tx_hi = 1e9
        ty_lo = -1e9
        ty_hi = 1e9

        for pitch, finger in pairs:
            black = self.is_black_key(pitch)
            kx = self.key_x(pitch)
            fx_lo, fx_hi = self.finger_x_bounds(finger, black)
            tx_lo = max(tx_lo, kx - fx_hi)
            tx_hi = min(tx_hi, kx - fx_lo)

            fy_lo, fy_hi = self.finger_y_bounds(finger, black)
            ky_lo, ky_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            # A valid gantry ty exists if there is some fy in [fy_lo, fy_hi]
            # with ty + fy in [ky_lo, ky_hi] => ty in [ky_lo - fy_hi, ky_hi - fy_lo].
            ty_lo = max(ty_lo, ky_lo - fy_hi)
            ty_hi = min(ty_hi, ky_hi - fy_lo)

        if tx_lo > tx_hi + 1e-9:
            return None
        if ty_lo > ty_hi + 1e-9:
            return None

        # Extra thumb-specific Y coupling check: when thumb reaches close to
        # the index finger (local x > -0.095 on RH), its tip sits further back
        # in Y (y <= 0.28), so verify it still fits Y with fingers 2..5 in chords.
        if len(pairs) >= 2:
            for pitch, finger in pairs:
                if finger == 1 and not self.is_black_key(pitch):
                    # Optimal tx estimate inside [tx_lo, tx_hi]
                    tx_mid = 0.5 * (tx_lo + tx_hi)
                    local_x = self.key_x(pitch) - tx_mid
                    if self.hand == "left":
                        local_x = -local_x
                    if local_x > -0.095:
                        # Thumb Y max drops linearly from 0.34 at -0.095 to 0.26 at -0.055
                        frac = min(1.0, max(0.0, (local_x - (-0.095)) / 0.040))
                        th_y_hi = 0.340 - 0.080 * frac
                        # Re-check Y feasibility with tighter thumb Y bound
                        ty_lo_c = -1e9
                        ty_hi_c = 1e9
                        for p2, f2 in pairs:
                            b2 = self.is_black_key(p2)
                            fy_l, fy_h = self.finger_y_bounds(f2, b2)
                            if f2 == 1 and not b2:
                                fy_h = min(fy_h, th_y_hi)
                            ky_l, ky_h = BLACK_KEY_Y_SAFE if b2 else WHITE_KEY_Y_SAFE
                            ty_lo_c = max(ty_lo_c, ky_l - fy_h)
                            ty_hi_c = min(ty_hi_c, ky_h - fy_l)
                        if ty_lo_c > ty_hi_c + 1e-9:
                            return None

        return (min(tx_lo, tx_hi), max(tx_lo, tx_hi))

    def feasible_gantry_y_interval(
        self, pitches: Sequence[int], fingers: Sequence[int]
    ) -> Optional[Tuple[float, float]]:
        """Return feasible [ty_lo, ty_hi] keeping all fingertips inside safe key Y bands."""
        if not pitches or len(pitches) != len(fingers):
            return None
        ckey = (tuple(pitches), tuple(fingers))
        if ckey in self._y_int_cache:
            return self._y_int_cache[ckey]
        ty_lo = -1e9
        ty_hi = 1e9
        for pitch, finger in zip(pitches, fingers):
            black = self.is_black_key(pitch)
            fy_lo, fy_hi = self.finger_y_bounds(finger, black)
            ky_lo, ky_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            ty_lo = max(ty_lo, ky_lo - fy_hi)
            ty_hi = min(ty_hi, ky_hi - fy_lo)
        res = None if ty_lo > ty_hi + 1e-9 else (min(ty_lo, ty_hi), max(ty_lo, ty_hi))
        self._y_int_cache[ckey] = res
        return res

    def optimal_gantry_xy(
        self, pitches: Sequence[int], fingers: Sequence[int]
    ) -> Optional[Tuple[float, float]]:
        """Return optimal (tx, ty) minimizing finger abduction from rest."""
        if not pitches:
            return None
        ckey = (tuple(pitches), tuple(fingers))
        if ckey in self._xy_cache:
            return self._xy_cache[ckey]
        interval = self.feasible_gantry_x_interval(pitches, fingers)
        # Ideal tx averages (key_x - finger_x_rest)
        ideal_tx = sum(
            self.key_x(p) - self.finger_x_rest(f)
            for p, f in zip(pitches, fingers)
        ) / len(pitches)
        if interval is not None:
            tx = min(max(ideal_tx, interval[0]), interval[1])
        else:
            tx = ideal_tx

        # Optimal ty centers fingertips inside their safe Y bands
        ty_lo = -1e9
        ty_hi = 1e9
        pref_ys = []
        for pitch, finger in zip(pitches, fingers):
            black = self.is_black_key(pitch)
            fy_lo, fy_hi = self.finger_y_bounds(finger, black)
            fy_mid = 0.5 * (fy_lo + fy_hi)
            ky_lo, ky_hi = BLACK_KEY_Y_SAFE if black else WHITE_KEY_Y_SAFE
            ky_mid = 0.5 * (ky_lo + ky_hi)
            ty_lo = max(ty_lo, ky_lo - fy_hi)
            ty_hi = min(ty_hi, ky_hi - fy_lo)
            pref_ys.append(ky_mid - fy_mid)
        ideal_ty = sum(pref_ys) / len(pref_ys)
        ty = min(max(ideal_ty, ty_lo), ty_hi) if ty_lo <= ty_hi else ideal_ty
        res = (tx, ty)
        self._xy_cache[ckey] = res
        return res

    def gantry_x(
        self, pitches: Sequence[int], fingers: Sequence[int]
    ) -> Optional[float]:
        """Arm X position that puts these fingertips on these keys."""
        xy = self.optimal_gantry_xy(pitches, fingers)
        return None if xy is None else xy[0]

    def span_ok(self, pitches: Sequence[int], fingers: Sequence[int]) -> bool:
        if len(pitches) == 0:
            return True
        if len(pitches) == 1:
            return int(fingers[0]) in (1, 2, 3, 4, 5)
        return self.feasible_gantry_x_interval(pitches, fingers) is not None

    def get_valid_configurations(self, pitches: List[int]) -> List[FingerState]:
        """Return all kinematically feasible fingerings for the chord.

        If the full chord exceeds what the hand can physically span (e.g., >5
        notes or >10th), keep the largest playable subset that preserves the
        melody (top note for RH, bottom note for LH).
        """
        if not pitches:
            return [FingerState(tuple(), tuple())]

        ordered = sorted({int(p) for p in pitches})
        if len(ordered) == 1:
            p = ordered[0]
            return [FingerState((p,), (f,)) for f in range(1, 6)]

        # Try largest playable subset size first, keeping melody anchor.
        max_k = min(5, len(ordered))
        melody = ordered[-1] if self.hand == "right" else ordered[0]
        bass = ordered[0] if self.hand == "right" else ordered[-1]
        others = [p for p in ordered if p != melody]

        for k in range(max_k, 0, -1):
            found: List[FingerState] = []
            if k == 1:
                return [FingerState((melody,), (f,)) for f in range(1, 6)]
            # Prefer subsets containing both melody and bass first
            subsets = []
            for comb in combinations(others, k - 1):
                sub = tuple(sorted(comb + (melody,)))
                has_bass = 0 if bass in sub else 1
                subsets.append((has_bass, sub))
            subsets.sort(key=lambda x: x[0])

            # Check subsets with bass first; if any fit, only keep bass-preserving ones
            best_tier = None
            for tier, sub in subsets:
                if best_tier is not None and tier > best_tier:
                    break
                states = self._enumerate(list(sub))
                if states:
                    best_tier = tier
                    found.extend(states)
            if found:
                return found

        return [FingerState((melody,), (3,))]

    def _enumerate(self, pitches: List[int]) -> List[FingerState]:
        found: List[FingerState] = []
        n = len(pitches)
        if n > 5:
            return found

        if self.hand == "right":
            for combo in combinations(range(1, 6), n):
                if self.span_ok(pitches, combo):
                    found.append(FingerState(tuple(pitches), combo))
        else:
            # Left hand: ascending pitches map to descending finger numbers (5..1)
            for combo in combinations(range(5, 0, -1), n):
                if self.span_ok(pitches, combo):
                    found.append(FingerState(tuple(pitches), combo))
        return found

    def static_cost(
        self, state: FingerState, held_pitches: Optional[Sequence[int]] = None
    ) -> float:
        from src.fingering.heuristics import compute_static_cost
        return compute_static_cost(self, state, held_pitches=held_pitches)

    def transition_cost(
        self, prev: FingerState, curr: FingerState, dt: float
    ) -> float:
        from src.fingering.heuristics import compute_transition_cost
        return compute_transition_cost(self, prev, curr, dt)
