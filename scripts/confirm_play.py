"""Play a plan, say whether the keys match the score, and write two wavs.

The played wav is the keys that actually reached the bed. The score wav is
the right hand as written, including notes the hand had to leave out.
Listen to both. The text report is the pass/fail.

    PYTHONPATH=. python scripts/confirm_play.py data/processed/bach_plan.json
"""

import json
import os
import sys
import wave
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.audio.piano_synth import SR as PIANO_SR, render_piano_audio, write_stereo_wav
from src.control.player import KEY_DOWN, HandPlayer, estimate_sustain_pedal, load_events

SR = 22050
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class ScoreNote:
    pitch: int
    onset: float
    release: float
    finger: Optional[int]


def pitch_name(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def _planned_notes(
    events: Sequence[dict], hands: str = "right"
) -> Tuple[List[ScoreNote], List[ScoreNote]]:
    """Notes the plan asked the hand(s) to play, and notes it left out."""
    allowed_staves = {1} if hands == "right" else ({2} if hands == "left" else {1, 2})
    played: List[ScoreNote] = []
    omitted: List[ScoreNote] = []
    for event in events:
        staff = int(event.get("staff", 1))
        if staff not in allowed_staves:
            continue
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        pitches = [int(p) for p in event.get("pitches") or []]
        fingers = list(event.get("fingering") or [])
        durations = {}
        for note in event.get("notes") or []:
            if "pitch_midi" in note:
                durations[int(note["pitch_midi"])] = float(
                    note.get("duration_sec", note.get("duration", 0.3))
                )
        finger_for = {}
        for pitch, finger in zip(pitches, fingers):
            finger_for[pitch] = finger

        contacts = event.get("contacts") or []
        asked = []
        if contacts:
            for contact in contacts:
                if int(contact.get("staff", staff)) not in allowed_staves:
                    continue
                pitch = int(contact["pitch"])
                finger = contact.get("finger")
                if finger is None:
                    continue
                start = float(contact.get("strike_time_sec", onset))
                release = float(contact.get("hold_end_sec", start + 0.2))
                asked.append(ScoreNote(pitch, start, release, int(finger)))
        else:
            for pitch in pitches:
                finger = finger_for.get(pitch)
                if finger is None:
                    continue
                dur = durations.get(pitch, 0.25)
                asked.append(ScoreNote(pitch, onset, onset + dur, int(finger)))
        played.extend(asked)

        asked_pitches = {note.pitch for note in asked}
        for pitch in pitches:
            finger = finger_for.get(pitch)
            if finger is None or pitch not in asked_pitches:
                if finger is None:
                    dur = durations.get(pitch, 0.3)
                    omitted.append(ScoreNote(pitch, onset, onset + dur, None))
    played.sort(key=lambda n: (n.onset, n.pitch))
    omitted.sort(key=lambda n: (n.onset, n.pitch))
    return played, omitted


def _right_hand(events: Sequence[dict]) -> Tuple[List[ScoreNote], List[ScoreNote]]:
    return _planned_notes(events, hands="right")


def _match(
    notes: Sequence[ScoreNote], strikes: Sequence[Tuple[float, int]]
) -> Tuple[List[Tuple[ScoreNote, float]], List[ScoreNote], List[Tuple[float, int]]]:
    """Pair each planned note with one key-down of the same pitch."""
    order = sorted(range(len(strikes)), key=lambda i: strikes[i][0])
    used = [False] * len(strikes)
    matched: List[Tuple[ScoreNote, float]] = []
    missed: List[ScoreNote] = []
    for note in notes:
        found = None
        for i in order:
            if used[i]:
                continue
            when, midi = strikes[i]
            if midi != note.pitch:
                continue
            if note.onset - 0.05 <= when <= note.release + 0.15:
                found = i
                break
        if found is None:
            missed.append(note)
            continue
        used[found] = True
        when, _ = strikes[found]
        matched.append((note, when))
    extra = [strikes[i] for i in order if not used[i]]
    return matched, missed, extra


def _tone(midi: int, dur: float) -> np.ndarray:
    count = max(1, int(SR * dur))
    t = np.arange(count) / SR
    freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    env = np.exp(-3.5 * t / max(dur, 0.05))
    attack = min(count, int(0.008 * SR))
    if attack > 1:
        env[:attack] *= np.linspace(0.0, 1.0, attack)
    wave_f = np.sin(2 * np.pi * freq * t) + 0.22 * np.sin(4 * np.pi * freq * t)
    return wave_f * env


def _render(tones: Sequence[Tuple[float, int, float]], seconds: float) -> np.ndarray:
    buf = np.zeros(int(SR * seconds) + SR, dtype=np.float64)
    for start, midi, dur in tones:
        sample = _tone(midi, dur)
        i = max(0, int(start * SR))
        end = min(len(buf), i + len(sample))
        if end > i:
            buf[i:end] += sample[: end - i]
    peak = float(np.max(np.abs(buf))) if buf.size else 1.0
    if peak < 1e-8:
        peak = 1.0
    pcm = np.clip(buf / peak * 0.85, -1.0, 1.0)
    return (pcm * 32767.0).astype(np.int16)


def _write_wav(path: str, pcm: np.ndarray) -> None:
    with wave.open(path, "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def _score_note_events(
    events: Sequence[dict], hands: str = "right"
) -> List[Tuple[float, int, int, float]]:
    allowed_staves = {1} if hands == "right" else ({2} if hands == "left" else {1, 2})
    out: List[Tuple[float, int, int, float]] = []
    for event in events:
        if int(event.get("staff", 1)) not in allowed_staves:
            continue
        onset = float(event.get("onset_sec", event.get("onset", 0.0)))
        pitches = [int(p) for p in event.get("pitches") or []]
        durations = {}
        velocities = {}
        for note in event.get("notes") or []:
            if "pitch_midi" in note:
                pm = int(note["pitch_midi"])
                durations[pm] = float(note.get("duration_sec", note.get("duration", 0.35)))
                if "velocity" in note and note["velocity"] is not None:
                    velocities[pm] = int(note["velocity"])
        for pitch in pitches:
            dur = min(2.5, max(0.10, durations.get(pitch, 0.35)))
            vel = velocities.get(pitch, 80)
            out.append((onset, pitch, vel, onset + dur))
    return out


def _played_note_events(
    result, matched: Sequence[Tuple[ScoreNote, float]]
) -> List[Tuple[float, int, int, float]]:
    if getattr(result, "strike_events", None):
        return list(result.strike_events)
    by_time = {round(when, 4): note for note, when in matched}
    ordered = sorted(result.strikes)
    out = []
    for i, (when, midi) in enumerate(ordered):
        nxt = next((t for t, m in ordered[i + 1 :] if m == midi), None)
        note = by_time.get(round(when, 4))
        dur = max(0.12, note.release - note.onset) if note is not None else 0.25
        if nxt is not None:
            dur = min(dur, max(0.08, nxt - when - 0.02))
        out.append((when, midi, 84, when + min(dur, 2.0)))
    return out


def _fmt_notes(notes: Sequence[ScoreNote], limit: int = 12) -> str:
    shown = [
        f"{pitch_name(n.pitch)}@{n.onset:.2f}s" for n in notes[:limit]
    ]
    if len(notes) > limit:
        shown.append(f"+{len(notes) - limit} more")
    return ", ".join(shown)


def confirm(path: str, hands: str = "right") -> int:
    events = load_events(path)
    player = HandPlayer()
    result = player.play(events, viewer=False, hands=hands)
    planned, omitted = _planned_notes(events, hands=hands)
    # The player may have dropped a note the fingering still named.
    # Judge the keys against the notes it was asked to play.
    if not planned:
        planned = [
            ScoreNote(n.pitch, n.onset, n.release, n.finger) for n in result.intended
        ]
    matched, missed, extra = _match(planned, result.strikes)
    # A key the plan never asked for, even if it only dipped partway.
    stray_midis = set(result.strays)
    late = sorted((when - note.onset) for note, when in matched)
    median = late[len(late) // 2] if late else 0.0

    stem = os.path.splitext(path)[0]
    suffix = "" if hands == "right" else f"_{hands}"
    end = max((n.release for n in planned), default=1.0)
    if result.strikes:
        end = max(end, max(t for t, _ in result.strikes))
    explicit_pedal = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_plan = json.load(f)
        if isinstance(raw_plan, dict) and raw_plan.get("pedal_intervals"):
            explicit_pedal = [(float(a), float(b)) for a, b in raw_plan["pedal_intervals"]]
    except Exception:
        pass
    pedal = explicit_pedal or result.pedal_intervals or estimate_sustain_pedal(events)
    score_pcm = render_piano_audio(
        _score_note_events(events, hands=hands), end + 0.4, pedal_intervals=pedal
    )
    played_pcm = render_piano_audio(
        _played_note_events(result, matched), end + 0.4, pedal_intervals=pedal
    )
    score_wav = stem + f"{suffix}_score.wav"
    played_wav = stem + f"{suffix}_played.wav"
    write_stereo_wav(score_wav, score_pcm, sr=PIANO_SR)
    write_stereo_wav(played_wav, played_pcm, sr=PIANO_SR)

    missed_depth = [
        n for n in result.intended if not result.pressed(n.pitch, KEY_DOWN)
    ]
    ok = not missed and not extra and not stray_midis and not missed_depth
    print(f"{os.path.basename(path)} ({hands}): {'PASS' if ok else 'FAIL'}")
    print(
        f"  keys matched {len(matched)}/{len(planned)} planned notes, "
        f"median {median * 1000:.0f}ms after the beat"
    )
    print(
        f"  highest fingertip over the keys between notes: {result.max_travel_tip_z * 1000:.0f}mm"
    )
    if omitted:
        print(f"  left out, hand cannot hold them with the melody: {_fmt_notes(omitted)}")
    if missed or missed_depth:
        names = _fmt_notes(missed or [
            ScoreNote(n.pitch, n.onset, n.release, n.finger) for n in missed_depth
        ])
        print(f"  MISSED: {names}")
    if extra:
        shown = [f"{pitch_name(m)}@{t:.2f}s" for t, m in extra[:12]]
        print(f"  extra key-downs: {', '.join(shown)}")
    if stray_midis:
        print(
            "  stray keys: "
            + ", ".join(pitch_name(m) for m in sorted(stray_midis))
        )
    print(f"  score:  {score_wav}")
    print(f"  played: {played_wav}")
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Confirm plan execution in MuJoCo and render wavs.")
    parser.add_argument("plan", help="Path to plan JSON")
    parser.add_argument("--hands", choices=("right", "left", "both"), default="right")
    args = parser.parse_args()
    raise SystemExit(confirm(args.plan, hands=args.hands))
