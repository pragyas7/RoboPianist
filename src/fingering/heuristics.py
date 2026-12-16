"""Biomechanical and musical cost heuristics for piano fingering.

Combines exact Shadow Hand kinematics (reachable X/Y intervals, abduction
stretch, arm travel) with established piano fingering principles (Parncutt /
Hart / Nakamura):
- Prefer staying within one stationary 5-finger frame whenever keys fit.
- Strongly avoid hopping the same finger onto a different pitch, especially in
  fast passages (scales, runs, arpeggios).
- Allow classic thumb-under (3->1, 4->1, 2->1) and finger-over-thumb
  (1->3, 1->4, 1->2) scale crossings at moderate cost, while penalizing
  awkward non-thumb finger crossings.
- Avoid thumb (and gently avoid pinky) on black keys unless forced.
- Account for both lateral (X) and in/out depth (Y) arm motion scaled by tempo.
"""

from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from src.fingering.constraints import BiomechanicalHand, FingerState

# Gentle per-finger tie-breaker so neutral positions feel natural without
# discouraging walking through 4 and 5 in a scale.
FINGER_BIAS = {
    1: 0.10,
    2: 0.00,
    3: 0.00,
    4: 0.05,
    5: 0.10,
}

# Ergonomic cost of a thumb-under / finger-over-thumb crossing by pivot finger.
# Crossing via finger 3 or 4 is standard piano technique; crossing via 5 is
# awkward and avoided unless needed.
THUMB_CROSS_COST = {
    2: 1.35,
    3: 0.90,
    4: 1.05,
    5: 2.60,
}


def _urgency(dt: float) -> float:
    """Tempo urgency multiplier: higher for fast notes, softens at phrase breaks."""
    dt_clamped = max(float(dt), 0.06)
    if dt_clamped >= 0.85:
        # Phrase break / rest: arm has plenty of time to reset cleanly.
        return 0.65
    return 1.0 + 0.30 / dt_clamped


def compute_static_cost(
    hand: "BiomechanicalHand",
    state: "FingerState",
    held_pitches: Optional[Sequence[int]] = None,
) -> float:
    """Static posture cost of holding `state`."""
    if not state.pitches:
        return 0.0

    cost = 0.0
    xy = hand.optimal_gantry_xy(state.pitches, state.fingers)
    tx = xy[0] if xy is not None else 0.0

    for pitch, finger in zip(state.pitches, state.fingers):
        f = int(finger)
        black = hand.is_black_key(pitch)

        # Black-key ergonomics
        if black:
            if f == 1:
                cost += hand.w_black_thumb
            elif f == 5:
                cost += hand.w_black_pinky

        # Mild neutral finger bias (only when single-note or small chord)
        cost += FINGER_BIAS.get(f, 0.0)

        # Quadratic stretch cost for abducting finger away from natural rest X
        local_x = hand.key_x(pitch) - tx
        rest_x = hand.finger_x_rest(f)
        dx = local_x - rest_x
        # Thumb naturally has a wider comfortable excursion than J4 knuckles
        scale = 0.35 if f == 1 else 1.0
        cost += hand.w_stretch * scale * (dx * dx)

    # Polyphonic voice-leading awareness: reserve outer fingers for sustained
    # held notes so the hand can hold a melody/bass voice while inner fingers move.
    if held_pitches:
        hi_held = max(int(p) for p in held_pitches)
        lo_held = min(int(p) for p in held_pitches)
        for pitch, finger in zip(state.pitches, state.fingers):
            p = int(pitch)
            f = int(finger)
            if hand.hand == "right":
                # Sustained higher melody note inside hand span -> leave finger 5 free
                if 0 < hi_held - p <= 12 and f == 5:
                    cost += 2.2
                # Sustained lower note inside hand span -> leave thumb free
                if 0 < p - lo_held <= 12 and f == 1:
                    cost += 2.2
            else:
                # Left hand mirrored: sustained lower bass -> leave finger 5 free
                if 0 < p - lo_held <= 12 and f == 5:
                    cost += 2.2
                # Sustained higher inner note -> leave thumb free
                if 0 < hi_held - p <= 12 and f == 1:
                    cost += 2.2

    return cost


def _interval_distance(
    a: Optional[tuple[float, float]], b: Optional[tuple[float, float]]
) -> float:
    """Minimum distance between two closed intervals [lo, hi]; 0 if they overlap."""
    if a is None or b is None:
        return 0.0
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def compute_transition_cost(
    hand: "BiomechanicalHand",
    prev: "FingerState",
    curr: "FingerState",
    dt: float,
) -> float:
    """Transition cost from `prev` to `curr` over `dt` seconds."""
    if not prev.pitches or not curr.pitches:
        return 0.0

    urg = _urgency(dt)
    cost = 0.0

    # 1) Arm / gantry travel cost (both hard interval gap and neutral drift)
    xy_prev = hand.optimal_gantry_xy(prev.pitches, prev.fingers)
    xy_curr = hand.optimal_gantry_xy(curr.pitches, curr.fingers)
    int_prev = hand.feasible_gantry_x_interval(prev.pitches, prev.fingers)
    int_curr = hand.feasible_gantry_x_interval(curr.pitches, curr.fingers)
    yint_prev = hand.feasible_gantry_y_interval(prev.pitches, prev.fingers)
    yint_curr = hand.feasible_gantry_y_interval(curr.pitches, curr.fingers)

    if xy_prev is not None and xy_curr is not None:
        # Hard required gantry shift (0 if both notes fit in one hand frame!)
        req_dx = _interval_distance(int_prev, int_curr)
        req_dy = _interval_distance(yint_prev, yint_curr)
        # Neutral rest drift (keeps the hand centered over active passages)
        rest_dx = abs(xy_curr[0] - xy_prev[0])
        rest_dy = abs(xy_curr[1] - xy_prev[1])
        cost += hand.w_travel * (0.70 * req_dx + 0.30 * rest_dx) * urg
        cost += hand.w_travel_y * (0.85 * req_dy + 0.15 * rest_dy) * urg

    # 2) Finger-to-finger ergonomic rules (evaluated on primary/melody voice
    #    for single-note transitions and chord-to-single transitions)
    if len(prev.pitches) == 1 and len(curr.pitches) == 1:
        p1, f1 = prev.pitches[0], prev.fingers[0]
        p2, f2 = curr.pitches[0], curr.fingers[0]
        dp = p2 - p1

        # Normalize direction so "up" means moving from thumb toward pinky:
        # RH: ascending pitch (dp > 0) -> ascending finger (f2 > f1).
        # LH: descending pitch (dp < 0) -> ascending finger (f2 > f1).
        signed_dp = dp if hand.hand == "right" else -dp
        df = f2 - f1

        if dp == 0:
            # Repeated identical pitch
            if dt < 0.16:
                # Fast repetition benefits slightly from alternating fingers
                if f1 == f2:
                    cost += 0.45
            else:
                # Normal/slow repetition: reusing the same finger is clean
                if f1 != f2:
                    cost += 0.45
        elif f1 == f2:
            # Hopping the SAME finger onto a DIFFERENT pitch forces release ->
            # lift -> lateral move -> strike sequentially. Strongly discourage,
            # especially at speed!
            cost += hand.w_same_finger * urg
        else:
            if signed_dp > 0:
                # Moving toward pinky side (ascending in RH, descending in LH)
                if df > 0:
                    # Natural finger order: compare physical key spacing vs
                    # natural finger spacing so adjacent keys prefer adjacent
                    # fingers (e.g., C-D-E -> 1-2-3 rather than 1-3-5).
                    key_dist = abs(hand.key_x(p2) - hand.key_x(p1))
                    nat_dist = abs(hand.finger_x_rest(f2) - hand.finger_x_rest(f1))
                    mismatch = abs(key_dist - nat_dist)
                    cost += 8.0 * mismatch
                elif f2 == 1:
                    # Thumb-under crossing (e.g., 3->1 or 4->1 ascending RH)
                    cross = THUMB_CROSS_COST.get(f1, 2.0)
                    if hand.is_black_key(p2):
                        cross += 1.8  # thumb-under onto a black key is awkward
                    if not hand.is_black_key(p1) and hand.is_black_key(p2):
                        cross += 0.8
                    # Reward thumb-under when coming off a black key onto a white key
                    if hand.is_black_key(p1) and not hand.is_black_key(p2):
                        cross *= 0.75
                    cost += cross * (0.7 + 0.3 * min(urg, 2.5))
                else:
                    # Awkward non-thumb crossing (e.g., 4->2 ascending RH)
                    # Allowed across phrase breaks (dt >= 0.85), heavily penalized otherwise
                    if dt < 0.85:
                        cost += hand.w_crossing_bad * min(urg, 3.0)
                    else:
                        cost += 0.6
            else:
                # Moving toward thumb side (descending in RH, ascending in LH)
                if df < 0:
                    # Natural descending finger order
                    key_dist = abs(hand.key_x(p2) - hand.key_x(p1))
                    nat_dist = abs(hand.finger_x_rest(f2) - hand.finger_x_rest(f1))
                    mismatch = abs(key_dist - nat_dist)
                    cost += 8.0 * mismatch
                elif f1 == 1:
                    # Finger-over-thumb crossing (e.g., 1->3 or 1->4 descending RH)
                    cross = THUMB_CROSS_COST.get(f2, 2.0)
                    if hand.is_black_key(p1):
                        cross += 1.4
                    if not hand.is_black_key(p1) and hand.is_black_key(p2):
                        cross *= 0.8  # crossing onto black key over white thumb is very natural
                    cost += cross * (0.7 + 0.3 * min(urg, 2.5))
                else:
                    # Awkward backwards crossing (e.g., 2->4 descending RH)
                    if dt < 0.85:
                        cost += hand.w_crossing_bad * min(urg, 3.0)
                    else:
                        cost += 0.6
    else:
        # Chord-involved transition: penalize reusing the exact same finger on a
        # different pitch when dt is short.
        prev_map = dict(zip(prev.fingers, prev.pitches))
        curr_map = dict(zip(curr.fingers, curr.pitches))
        for f, p_curr in curr_map.items():
            if f in prev_map and prev_map[f] != p_curr:
                cost += 0.7 * hand.w_same_finger * min(urg, 2.5)

    return cost
