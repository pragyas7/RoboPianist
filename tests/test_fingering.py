"""Fingering tests for the articulated Shadow Hand model.

Verifies both musical/ergonomic quality (textbook scales with thumb-under,
F-major black-key avoidance, fast-run finger alternation, left-hand mirroring)
and exact Shadow Hand kinematic feasibility (abduction spreads, mixed
white+black chords, octaves, and graceful melody-preserving fallback on
physically impossible spans).
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.fingering.constraints import BiomechanicalHand
from src.fingering.dp_solver import DPSolver


def _solve_line(pitches, dt=0.25, hand="right"):
    events = [
        {"pitches": [p] if isinstance(p, int) else list(p), "onset_sec": dt * i}
        for i, p in enumerate(pitches)
    ]
    return DPSolver(hand=hand).solve(events)


def test_c_major_scale_ascending():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    fingerings = _solve_line(pitches, dt=0.25)
    flat = [row[0] for row in fingerings]
    print("C major up:", flat)
    assert flat == [1, 2, 3, 1, 2, 3, 4, 5], f"expected textbook scale, got {flat}"


def test_c_major_scale_descending():
    pitches = [72, 71, 69, 67, 65, 64, 62, 60]
    fingerings = _solve_line(pitches, dt=0.25)
    flat = [row[0] for row in fingerings]
    print("C major down:", flat)
    assert flat == [5, 4, 3, 2, 1, 3, 2, 1], f"expected textbook descending scale, got {flat}"


def test_f_major_scale_avoids_black_thumb():
    # F G A Bb C D E F: thumb should never land on Bb (70)
    pitches = [65, 67, 69, 70, 72, 74, 76, 77]
    fingerings = _solve_line(pitches, dt=0.25)
    flat = [row[0] for row in fingerings]
    print("F major up:", flat)
    assert flat[3] != 1, f"thumb placed on Bb: {flat}"
    assert flat == [1, 2, 3, 4, 1, 2, 3, 4], f"expected F major textbook scale, got {flat}"


def test_fast_scale_avoids_same_finger_hopping():
    pitches = [60, 62, 64, 65, 67, 69, 71, 72]
    fingerings = _solve_line(pitches, dt=0.125)
    flat = [row[0] for row in fingerings]
    print("fast scale:", flat)
    hops = sum(1 for a, b in zip(flat, flat[1:]) if a == b)
    assert hops == 0, f"fast scale hopped same finger: {flat}"
    assert flat == [1, 2, 3, 1, 2, 3, 4, 5]


def test_left_hand_mirrored_scale():
    up = [row[0] for row in _solve_line([48, 50, 52, 53, 55, 57, 59, 60], dt=0.25, hand="left")]
    down = [row[0] for row in _solve_line([60, 59, 57, 55, 53, 52, 50, 48], dt=0.25, hand="left")]
    print("LH up:", up, "LH down:", down)
    assert up == [5, 4, 3, 2, 1, 3, 2, 1]
    assert down == [1, 2, 3, 1, 2, 3, 4, 5]


def test_triad_and_third_held():
    hand = BiomechanicalHand("right")
    for chord in ([60, 64], [60, 64, 67], [59, 62, 67]):
        fingers = DPSolver().solve([{"pitches": chord, "onset_sec": 0.0}])[0]
        print("chord", chord, "->", fingers)
        assert all(f is not None for f in fingers), f"dropped note in {chord}: {fingers}"
        assert hand.span_ok(chord, fingers)


def test_mixed_white_and_black_chords_held():
    hand = BiomechanicalHand("right")
    for chord in ([62, 66], [61, 64], [64, 68, 73]):
        fingers = DPSolver().solve([{"pitches": chord, "onset_sec": 0.0}])[0]
        print("mixed", chord, "->", fingers)
        assert all(f is not None for f in fingers), f"dropped note in mixed chord {chord}: {fingers}"
        assert hand.span_ok(chord, fingers)
    # C#4 + E4 should not put thumb on C#4
    cs_e = DPSolver().solve([{"pitches": [61, 64], "onset_sec": 0.0}])[0]
    assert cs_e[0] != 1


def test_octave_is_held():
    hand = BiomechanicalHand("right")
    fingers = DPSolver().solve([{"pitches": [60, 72], "onset_sec": 0.0}])[0]
    print("octave chord:", fingers)
    assert fingers == [1, 5]
    assert hand.span_ok([60, 72], fingers)


def test_octave_leap_shifts_thumb_to_pinky():
    fingerings = _solve_line([60, 72], dt=0.5)
    print("octave leap:", fingerings)
    assert fingerings == [[1], [5]]


def test_impossible_wide_chord_keeps_melody():
    # C4 + F5 (17 semitones) is wider than any hand; melody (F5) must be kept.
    fingers = DPSolver().solve([{"pitches": [60, 77], "onset_sec": 0.0}])[0]
    print("impossible 17st:", fingers)
    assert len(fingers) == 2
    assert fingers[0] is None
    assert fingers[1] in (1, 2, 3, 4, 5)


def test_rolled_chord_preserves_all_pitches():
    from src.fingering.dp_solver import expand_rolled_chords

    # Wide 14-semitone chord C4-G4-D5 -> rolled into playable sub-events with 0 omitted
    events = [{"staff": 1, "onset_sec": 0.0, "pitches": [60, 67, 74]}]
    rolled = expand_rolled_chords(events, hand="right")
    assert len(rolled) >= 2
    fings = DPSolver("right").solve(rolled)
    all_pitches = sorted(p for e in rolled for p in e["pitches"])
    assert all_pitches == [60, 67, 74]
    assert all(f is not None for row in fings for f in row)
    print("rolled chord [60,67,74] ->", [(e["pitches"], f) for e, f in zip(rolled, fings)])


def test_held_pitch_reserves_outer_finger():
    # Holding G5 (79) above while playing C5 (72) should avoid assigning finger 5 to C5
    events = [{"pitches": [72], "held_pitches": [79], "onset_sec": 0.0}]
    f = DPSolver("right").solve(events)[0][0]
    print("held G5 while attacking C5 -> finger", f)
    assert f != 5


def test_three_staff_redistribution_balances_hands():
    import music21 as m21
    from src.ingest.parse_musicxml import extract_note_table, notes_to_events

    score = m21.converter.parse(
        "data/raw/the-nutcracker-suite-no-7-pas-de-deux-tchaikovsky-pletnev.mxl"
    )
    events = notes_to_events(extract_note_table(score))
    rh = [e for e in events if e.staff == 1]
    lh = [e for e in events if e.staff == 2]
    print(f"Pas de Deux 3-staff split: RH={len(rh)} events, LH={len(lh)} events")
    assert len(rh) > 800 and len(lh) > 600
    max_lh_span = max((max(e.pitches) - min(e.pitches) for e in lh if len(e.pitches) > 1), default=0)
    assert max_lh_span < 36, f"LH still has absurd span {max_lh_span}st"


if __name__ == "__main__":
    test_c_major_scale_ascending()
    test_c_major_scale_descending()
    test_f_major_scale_avoids_black_thumb()
    test_fast_scale_avoids_same_finger_hopping()
    test_left_hand_mirrored_scale()
    test_triad_and_third_held()
    test_mixed_white_and_black_chords_held()
    test_octave_is_held()
    test_octave_leap_shifts_thumb_to_pinky()
    test_impossible_wide_chord_keeps_melody()
    test_rolled_chord_preserves_all_pitches()
    test_held_pitch_reserves_outer_finger()
    test_three_staff_redistribution_balances_hands()
    print("ALL FINGERING TESTS PASSED")
