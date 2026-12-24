"""The hand has to put keys down. These tests run headless."""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.control.player import KEY_DOWN, HandPlayer, load_events, schedule_notes


def _assert_pressed(result, pitches):
    for pitch in pitches:
        depth = result.peaks.get(pitch, 0.0)
        assert depth >= KEY_DOWN, f"pitch {pitch} only moved {depth * 1000:.1f}mm"
    assert result.strays == [], f"stray keys {result.strays}"


def test_one_note():
    events = [{
        "onset_sec": 1.0,
        "staff": 1,
        "pitches": [60],
        "fingering": [3],
        "notes": [{"pitch_midi": 60, "velocity": 64, "duration_sec": 0.20}],
        "contacts": [{
            "pitch": 60,
            "finger": 3,
            "staff": 1,
            "onset_sec": 1.0,
            "velocity": 64,
            "key_center": [0.636, -0.1, 0.0],
            "is_black": False,
            "pretouch_start_sec": 0.85,
            "strike_time_sec": 1.0,
            "hold_end_sec": 1.2,
            "release_end_sec": 1.4,
        }],
    }]
    result = HandPlayer().play(events)
    print(result.summary())
    _assert_pressed(result, [60])


def test_scale():
    # C D E F G, one finger change per note, half a second apart.
    pitches = [60, 62, 64, 65, 67]
    fingers = [3, 3, 2, 4, 5]
    events = []
    for i, (pitch, finger) in enumerate(zip(pitches, fingers)):
        onset = 0.40 + 0.50 * i
        events.append({
            "onset_sec": onset,
            "staff": 1,
            "pitches": [pitch],
            "fingering": [finger],
            "contacts": [{
                "pitch": pitch,
                "finger": finger,
                "staff": 1,
                "strike_time_sec": onset,
                "hold_end_sec": onset + 0.16,
                "release_end_sec": onset + 0.30,
            }],
        })
    result = HandPlayer().play(events)
    print(result.summary())
    _assert_pressed(result, pitches)


def test_black_key():
    events = [{
        "staff": 1,
        "contacts": [{
            "pitch": 61,
            "finger": 3,
            "staff": 1,
            "strike_time_sec": 0.4,
            "hold_end_sec": 0.65,
            "release_end_sec": 0.85,
        }],
    }]
    result = HandPlayer().play(events)
    print(result.summary())
    _assert_pressed(result, [61])


def test_thumb_plays():
    events = [
        {"staff": 1, "contacts": [{
            "pitch": 60, "finger": 1, "staff": 1,
            "strike_time_sec": 0.4, "hold_end_sec": 0.7, "release_end_sec": 0.9,
        }]},
        {"staff": 1, "contacts": [{
            "pitch": 64, "finger": 1, "staff": 1,
            "strike_time_sec": 1.0, "hold_end_sec": 1.3, "release_end_sec": 1.5,
        }]},
    ]
    result = HandPlayer().play(events)
    print(result.summary())
    _assert_pressed(result, [60, 64])
    assert all(n.finger == 1 for n in result.intended)


def _events(pitches, fingers, gap):
    events = []
    for i, (pitch, finger) in enumerate(zip(pitches, fingers)):
        onset = 0.40 + gap * i
        events.append({
            "staff": 1,
            "contacts": [{
                "pitch": pitch,
                "finger": finger,
                "staff": 1,
                "strike_time_sec": onset,
                "hold_end_sec": onset + 0.16,
                "release_end_sec": onset + 0.30,
            }],
        })
    return events


def test_sixteenth_notes():
    # A one-key step, 125ms apart, same finger. Burgmüller's runs do this.
    pitches = [71, 72, 71, 69]
    result = HandPlayer().play(_events(pitches, [5, 5, 5, 5], 0.125))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_eighth_notes():
    # The minuet's right hand is eighth notes, 0.25s apart, one finger.
    pitches = [67, 69, 71, 72]
    result = HandPlayer().play(_events(pitches, [3, 3, 3, 3], 0.25))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_eighth_notes_onto_black_key():
    # E, F#, G. The black key sits 70mm toward the fallboard.
    pitches = [76, 78, 79]
    result = HandPlayer().play(_events(pitches, [3, 3, 3], 0.25))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_finger_change_does_not_brush_neighbor():
    # F# with the middle finger, then G with the thumb. The middle finger
    # is still curled while the hand slides over to the thumb, and it used
    # to come down on G#.
    pitches = [78, 79]
    result = HandPlayer().play(_events(pitches, [3, 1], 0.25))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_leap_does_not_hit_neighbor():
    # A with the middle finger, then middle C with the index. The hand is
    # still sliding when it first reaches C, and it used to drop onto B.
    pitches = [69, 60]
    result = HandPlayer().play(_events(pitches, [3, 2], 0.25))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_thumb_to_index_does_not_brush_neighbor():
    # G with the thumb, F# with the index, G with the thumb. The spare
    # finger used to clip F on the way in and G# on the way back.
    pitches = [67, 66, 67]
    result = HandPlayer().play(_events(pitches, [1, 2, 1], 0.25))
    print(result.summary())
    _assert_pressed(result, pitches)


def test_schedule_caps_long_holds():
    events = [
        {"staff": 1, "pitches": [60], "fingering": [3], "onset_sec": 0.0,
         "notes": [{"pitch_midi": 60, "duration_sec": 2.0}]},
        {"staff": 1, "pitches": [62], "fingering": [3], "onset_sec": 0.5,
         "notes": [{"pitch_midi": 62, "duration_sec": 2.0}]},
    ]
    notes = schedule_notes(events)
    assert notes[0].release < 0.5
    assert notes[1].onset == 0.5


def test_mixed_white_and_black_chords():
    from src.fingering.dp_solver import DPSolver

    solver = DPSolver("right")
    for chord in ([62, 66], [61, 64], [64, 68, 73]):
        events = [{"staff": 1, "onset_sec": 0.35, "pitches": chord}]
        events[0]["fingering"] = solver.solve(events)[0]
        result = HandPlayer().play(events)
        print(f"mixed chord {chord} -> {events[0]['fingering']}")
        _assert_pressed(result, chord)


def test_octave_and_triad_chords():
    from src.fingering.dp_solver import DPSolver

    solver = DPSolver("right")
    for chord in ([60, 72], [59, 62, 67], [72, 81]):
        events = [{"staff": 1, "onset_sec": 0.35, "pitches": chord}]
        events[0]["fingering"] = solver.solve(events)[0]
        result = HandPlayer().play(events)
        print(f"chord {chord} -> {events[0]['fingering']}")
        _assert_pressed(result, chord)


def test_fast_sixteenth_scale_with_thumb_under():
    from src.fingering.dp_solver import DPSolver

    solver = DPSolver("right")
    for pitches in (
        [60, 62, 64, 65, 67, 69, 71, 72],
        [72, 71, 69, 67, 65, 64, 62, 60],
    ):
        events = [
            {"staff": 1, "onset_sec": 0.30 + 0.125 * i, "pitches": [p]}
            for i, p in enumerate(pitches)
        ]
        for e, f in zip(events, solver.solve(events)):
            e["fingering"] = f
        result = HandPlayer().play(events)
        print(result.summary())
        _assert_pressed(result, pitches)


def test_polyphonic_sustained_melody_with_inner_voice():
    # Hold G4 (67, finger 5) for 1.0s while fingers 1-2-3 play C4-D4-E4 underneath!
    events = [
        {
            "staff": 1,
            "onset_sec": 0.30,
            "pitches": [60, 67],
            "fingering": [1, 5],
            "notes": [
                {"pitch_midi": 60, "duration_sec": 0.20},
                {"pitch_midi": 67, "duration_sec": 1.00},
            ],
        },
        {
            "staff": 1,
            "onset_sec": 0.55,
            "pitches": [62],
            "fingering": [2],
            "notes": [{"pitch_midi": 62, "duration_sec": 0.20}],
        },
        {
            "staff": 1,
            "onset_sec": 0.80,
            "pitches": [64],
            "fingering": [3],
            "notes": [{"pitch_midi": 64, "duration_sec": 0.20}],
        },
    ]
    result = HandPlayer().play(events)
    print(result.summary())
    _assert_pressed(result, [60, 62, 64, 67])
    # Verify G4 was only struck ONCE (held continuously, never re-struck!)
    g4_strikes = [t for t, m in result.strikes if m == 67]
    assert len(g4_strikes) == 1, f"expected sustained G4, got strikes {g4_strikes}"


def test_bimanual_scales_and_chords():
    from src.fingering.dp_solver import DPSolver

    rh_pitches = [[72], [74], [76], [77], [79], [72, 76, 79]]
    lh_pitches = [[48], [50], [52], [53], [55], [48, 52, 55]]
    rh_ev = [{"staff": 1, "onset_sec": 0.35 + 0.25 * i, "pitches": p} for i, p in enumerate(rh_pitches)]
    lh_ev = [{"staff": 2, "onset_sec": 0.35 + 0.25 * i, "pitches": p} for i, p in enumerate(lh_pitches)]
    for e, f in zip(rh_ev, DPSolver("right").solve(rh_ev)):
        e["fingering"] = f
    for e, f in zip(lh_ev, DPSolver("left").solve(lh_ev)):
        e["fingering"] = f
    result = HandPlayer().play(rh_ev + lh_ev, hands="both")
    print(result.summary())
    assert result.skipped == [], f"unexpectedly skipped chord notes: {result.skipped}"
    _assert_pressed(result, [48, 50, 52, 53, 55, 72, 74, 76, 77, 79])


def test_rolled_wide_chord_plays_all_notes():
    from src.fingering.dp_solver import DPSolver, expand_rolled_chords

    events = [{"staff": 1, "onset_sec": 0.35, "pitches": [60, 67, 74]}]
    rolled = expand_rolled_chords(events, hand="right", roll_step_sec=0.12)
    for e, f in zip(rolled, DPSolver("right").solve(rolled)):
        e["fingering"] = f
    result = HandPlayer().play(rolled)
    print(result.summary())
    _assert_pressed(result, [60, 67, 74])


def test_velocity_dynamics_and_piano_synth():
    from src.audio.piano_synth import render_piano_audio

    # Soft (pp=30) followed by loud (ff=120) note: measured strike velocities must differ
    events = [
        {
            "staff": 1,
            "onset_sec": 0.35,
            "pitches": [60],
            "fingering": [3],
            "notes": [{"pitch_midi": 60, "duration_sec": 0.35, "velocity": 30}],
        },
        {
            "staff": 1,
            "onset_sec": 0.90,
            "pitches": [64],
            "fingering": [3],
            "notes": [{"pitch_midi": 64, "duration_sec": 0.35, "velocity": 120}],
        },
    ]
    result = HandPlayer().play(events)
    _assert_pressed(result, [60, 64])
    assert len(result.strike_events) == 2, f"expected 2 strike_events, got {result.strike_events}"
    v_soft = result.strike_events[0][2]
    v_loud = result.strike_events[1][2]
    print(f"velocity dynamics: pp->{v_soft}, ff->{v_loud}, pedal={result.pedal_intervals}")
    assert v_loud > v_soft + 25, f"expected loud ({v_loud}) >> soft ({v_soft})"
    pcm = render_piano_audio(result.strike_events, result.duration, pedal_intervals=result.pedal_intervals)
    assert pcm.ndim == 2 and pcm.shape[1] == 2 and pcm.shape[0] > 44100


if __name__ == "__main__":
    test_schedule_caps_long_holds()
    test_one_note()
    test_scale()
    test_black_key()
    test_thumb_plays()
    test_sixteenth_notes()
    test_eighth_notes()
    test_eighth_notes_onto_black_key()
    test_finger_change_does_not_brush_neighbor()
    test_leap_does_not_hit_neighbor()
    test_thumb_to_index_does_not_brush_neighbor()
    test_mixed_white_and_black_chords()
    test_octave_and_triad_chords()
    test_fast_sixteenth_scale_with_thumb_under()
    test_polyphonic_sustained_melody_with_inner_voice()
    test_bimanual_scales_and_chords()
    test_rolled_wide_chord_plays_all_notes()
    test_velocity_dynamics_and_piano_synth()
    print("\nALL PLAY TESTS PASSED")
