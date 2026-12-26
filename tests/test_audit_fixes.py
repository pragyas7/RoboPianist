"""Regression tests for the repository audit fixes (gain leaks, idle-arm parking, ingestion,
metrics, safe checkpoint loading, demo input validation)."""

import os
import sys
import tempfile

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.control.gantry_planner import schedule_notes
from src.control.player import HandPlayer
from src.eval.metrics import compute_robopianist_f1


def _ev(t, pitch, finger, staff=1, dur=0.3):
    return {
        "onset_sec": t,
        "staff": staff,
        "pitches": [pitch],
        "fingering": [finger],
        "notes": [{"pitch_midi": pitch, "duration_sec": dur, "velocity": 80}],
    }


SCALE = [_ev(0.3 + 0.25 * i, p, f) for i, (p, f) in enumerate(zip((60, 62, 64, 65), (1, 2, 3, 4)))]


def _finger_gains(player):
    return np.array(
        [
            (player.model.actuator_gainprm[a, 0], player.model.actuator_biasprm[a, 2])
            for aids in player.rh._flex_acts.values()
            for a in aids
        ]
    )


def test_interrupted_play_restores_finger_gains():
    p = HandPlayer()
    base = _finger_gains(p)

    def boom(step_idx, t, model, data):
        if t > 0.6:  # mid-strike, while the FSM has finger gains raised
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        p.play(SCALE, hands="right", on_step=boom)
    np.testing.assert_allclose(_finger_gains(p), base)
    # ...so a replay is identical to a fresh player's run
    assert p.play(SCALE, hands="right").strikes == HandPlayer().play(SCALE, hands="right").strikes


def test_env_reset_mid_episode_is_deterministic():
    from src.rl.env import BimanualPianoResidualEnv

    env = BimanualPianoResidualEnv(events=SCALE, hands="right")
    totals = []
    for _ in range(3):
        env.reset(seed=0)
        totals.append(sum(env.step(np.zeros(env.ACT_DIM, dtype=np.float32))[1] for _ in range(25)))
    assert totals[0] == pytest.approx(totals[1]) == pytest.approx(totals[2])


def test_schedule_notes_drops_pitches_outside_the_keyboard():
    ev = [{"onset_sec": 0.3, "staff": 1, "pitches": [109, 72, 20], "fingering": [5, 3, 1],
           "notes": [{"pitch_midi": p, "duration_sec": 0.3} for p in (109, 72, 20)]}]
    assert [n.pitch for n in schedule_notes(ev, staff=1)] == [72]


def test_dual_arm_idle_hand_parks_clear_of_one_handed_playing():
    from src.control.dual_arm_ik import DualArmConcertPlayer

    dp = DualArmConcertPlayer()
    # LH alone at the top of the keyboard used to sweep into the RH parked at x = 1.05
    lh_high = [_ev(0.4, 98, 2, staff=2), _ev(0.9, 101, 3, staff=2), _ev(1.4, 96, 2, staff=2)]
    r = dp.play(lh_high, hands="left").play
    assert sorted(p for _, p in r.strikes) == [96, 98, 101]
    assert not r.strays and r.hand_collisions == 0


def test_onset_f1_uses_maximum_matching():
    # A nearest-strike greedy pairs the 0.00 note with the 0.03 strike and strands the 0.06 note
    m = compute_robopianist_f1(
        [(60, 0.00, 0.05), (60, 0.06, 0.10)], np.zeros((4, 88), dtype=bool), [(-0.04, 60), (0.03, 60)]
    )
    assert m.onset_recall == pytest.approx(1.0) and m.onset_precision == pytest.approx(1.0)


def test_frame_f1_counts_notes_after_the_roll_ends():
    roll = np.zeros((10, 88), dtype=bool)
    roll[0:4, 60 - 21] = True
    m = compute_robopianist_f1([(60, 0.0, 0.2), (62, 5.0, 5.2)], roll, [(0.0, 60)])
    assert m.frame_recall == pytest.approx(0.5)
    with pytest.raises(ValueError):
        compute_robopianist_f1([(60, 0.0, 0.2)], np.zeros((10, 12), dtype=bool), [])


class _Part:
    def __init__(self, pid):
        self.id = pid


def test_staff2_is_left_hand_unless_its_own_part_has_a_staff3():
    from src.ingest.parse_musicxml import _infer_part_staff

    # 2-staff piano plus an unrelated second part (Ballade): P1-Staff2 is the left hand
    assert _infer_part_staff(_Part("P1-Staff2"), 1, 4, staves_in_part=2) == 2
    # Genuine 3-staff notation (Pletnev): the middle staff is shared
    assert _infer_part_staff(_Part("P1-Staff2"), 1, 3, staves_in_part=3) == 0


def test_midi_onsets_are_raw_and_performed_chords_are_grouped():
    from src.ingest.parse_musicxml import extract_note_table, notes_to_events, parse_score

    ev = notes_to_events(extract_note_table(parse_score("data/raw/repertoire/robopianist_twinkle_rousseau.mid")))
    # First note-on at tick 2821, 96 ticks/quarter, 500000 us/quarter -> 14.6927 s (raw MIDI bytes)
    assert round(ev[0].onset_sec, 3) == 14.693
    # A performed chord spread over a few ms is one event, at its first attack
    assert ev[2].pitches == [60, 72] and round(ev[2].onset_sec, 3) == 15.224


def test_safe_checkpoint_loader_refuses_pickled_code():
    torch = pytest.importorskip("torch")
    from src.checkpoint import safe_torch_load

    class Payload:
        def __reduce__(self):
            return (os.system, ("echo should-not-run",))

    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, "bad.pt")
        torch.save({"x": Payload()}, bad)
        with pytest.raises(Exception):
            safe_torch_load(bad)
        good = os.path.join(d, "good.pt")
        torch.save(
            {"w": torch.zeros(2), "stats": np.ones(3, dtype=np.float32), "hz": np.float64(40.0), "meta": {"a": [1, 2]}},
            good,
        )
        out = safe_torch_load(good)
        assert out["meta"] == {"a": [1, 2]} and np.allclose(out["stats"], 1.0) and out["hz"] == 40.0


def test_demo_clamps_clip_length_and_note_holds():
    from scripts.app_demo import MAX_CLIP_SEC, _clamp_clip_seconds
    from scripts.render_video import CLIP_TAIL_SEC, _clip_events

    assert _clamp_clip_seconds(1e9) == MAX_CLIP_SEC
    assert _clamp_clip_seconds(float("nan")) == _clamp_clip_seconds(None) == _clamp_clip_seconds("") == 10.0
    stuck = [_ev(0.5, 60, 1, dur=3600.0), _ev(30.0, 62, 2)]
    clipped = _clip_events(stuck, 5.0)
    assert len(clipped) == 1
    assert clipped[0]["notes"][0]["duration_sec"] == pytest.approx(5.0 + CLIP_TAIL_SEC - 0.5)
    assert stuck[0]["notes"][0]["duration_sec"] == 3600.0  # input not mutated


def test_dataset_piece_cap_does_not_drop_requested_pieces():
    from scripts.generate_dataset import collect_score_entries

    assert len(collect_score_entries(max_pieces=16, all_builtin=True)) == 22
    assert len(collect_score_entries(max_pieces=4)) == 4
    with tempfile.TemporaryDirectory() as d:
        for i in range(5):
            open(os.path.join(d, f"extra{i}.mid"), "wb").close()
        # The cap bounds built-in + extra-dir pieces together
        assert len(collect_score_entries(max_pieces=18, extra_dir=d)) == 18
        assert len(collect_score_entries(max_pieces=0, extra_dir=d)) == 16 + 5


def test_teleop_with_every_event_past_the_time_limit():
    from src.control.midi_teleop import StreamingPianoTeleop, TeleopEvent

    res = StreamingPianoTeleop().run_stream(
        [TeleopEvent(1.0, "note_on", 60, 80), TeleopEvent(1.3, "note_off", 60, 0)], max_seconds=0.2
    )
    assert res.notes_requested == 0 and res.strikes == []


def test_report_renders_without_results(tmp_path, monkeypatch, capsys):
    import scripts.report_tables as rt

    monkeypatch.setattr(rt, "REPO_ROOT", str(tmp_path))
    assert rt.main([]) == 0
    out = capsys.readouterr().out
    assert "not found" in out and "Traceback" not in out


def test_ablation_driver_rejects_unknown_names():
    from scripts.run_ablations import ABLATIONS, main

    assert "full" in ABLATIONS and "no_shield" in ABLATIONS
    with pytest.raises(SystemExit):
        main(["not_an_ablation"])


def test_heldout_corpus_key_is_machine_independent():
    from scripts.eval_flow_heldout import _corpus_key

    a = "/home/ci/venv/lib/python3.11/site-packages/music21/corpus/mozart/k155/movement1.mxl"
    b = "/Users/x/.venv/lib/python3.9/site-packages/music21/corpus/mozart/k155/movement1.mxl"
    assert _corpus_key(a) == _corpus_key(b) == "mozart/k155/movement1.mxl"
