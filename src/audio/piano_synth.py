"""Expressive stereo concert-grand piano synthesizer with sustain pedal & FluidSynth support.

Uses a SoundFont via `fluidsynth` automatically if available and a `.sf2` path
is supplied (or discovered on the system). Otherwise synthesizes rich 44.1 kHz
stereo concert-grand audio in pure NumPy/SciPy with:
- Register-dependent steel-string inharmonicity: f_n = n * f_0 * sqrt(1 + B * n^2)
- Velocity-dependent harmonic brightness & felt hammer transient
- Detuned unison/trichord string beating
- Sustain (damper) pedal envelope: strings ring while pedal is depressed and
  engage a smooth felt damper upon release
- Player-perspective stereo panning (bass left -> treble right) + hall reverb
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100


def _pedal_release_time(
    key_release: float, pedal_intervals: Sequence[Tuple[float, float]]
) -> float:
    """Return effective acoustic damper engagement time accounting for sustain pedal."""
    eff = key_release
    for down, up in pedal_intervals:
        if down <= key_release <= up:
            eff = max(eff, up)
    return eff


def _inharmonicity_B(midi: int) -> float:
    """Approximate grand-piano string stiffness coefficient B by MIDI pitch."""
    # Bass wound strings ~0.00012, mid ~0.00022, high treble stiff wire ~0.0020
    x = (midi - 21) / 87.0
    return float(1.2e-4 * (12.0 ** (x * x * 1.4)))


def _synth_piano_note(
    midi: int,
    velocity: int,
    hold_dur: float,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize one expressive grand-piano note (mono float64)."""
    vel = float(np.clip(velocity, 16, 127))
    v_norm = (vel - 16.0) / 111.0  # 0.0 (ppp) .. 1.0 (fff)
    amp = 0.14 + 0.86 * (v_norm ** 1.45)

    f0 = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
    B = _inharmonicity_B(midi)

    # Register-dependent natural ring time (bass rings long, treble decays fast)
    reg = (midi - 21.0) / 87.0  # 0 (A0) .. 1 (C8)
    natural_tau = 3.8 * (0.14 ** reg) + 0.18
    damper_tail = 0.09 if midi < 88 else 0.35  # top keys have no dampers on real pianos
    total_dur = min(hold_dur + damper_tail + 0.12, max(0.30, natural_tau * 3.2))
    n_samples = max(64, int(sr * total_dur))
    t = np.arange(n_samples, dtype=np.float64) / sr

    # Number of harmonics scales with pitch (avoid aliasing) and velocity (brightness)
    max_nyq_h = int((0.44 * sr) / max(f0, 20.0))
    vel_h = int(4 + round(9 * v_norm))
    n_harm = max(2, min(14, max_nyq_h, vel_h))

    # Brightness exponent: soft strikes roll off upper harmonics rapidly
    rolloff = 2.05 - 0.95 * v_norm
    sig = np.zeros(n_samples, dtype=np.float64)

    # Subtle string detuning for rich trichord chorus (mid/treble) or bichord (bass)
    detune_cents = 0.45 + 0.35 * reg
    detune_ratio = 2.0 ** (detune_cents / 1200.0)

    for k in range(1, n_harm + 1):
        fk = k * f0 * np.sqrt(1.0 + B * k * k)
        if fk >= 0.46 * sr:
            break
        # Higher harmonics decay significantly faster than fundamental
        tau_k = natural_tau / (1.0 + 0.42 * (k - 1) ** 1.25)
        hk_amp = (1.0 / (k ** rolloff)) * (1.0 + 0.18 * (k == 2) - 0.10 * (k == 7))
        env_k = np.exp(-t / max(tau_k, 0.03))
        if k <= 4:
            # Slight unison beating from multi-string piano trichord
            w = 0.55 * np.sin(2.0 * np.pi * fk * t) + 0.45 * np.sin(
                2.0 * np.pi * (fk * detune_ratio) * t + 0.35 * k
            )
        else:
            w = np.sin(2.0 * np.pi * fk * t + 0.2 * k)
        sig += (hk_amp * env_k) * w

    # Felt hammer attack transient (~10ms low-passed impulse noise)
    n_atk = min(n_samples, int(0.016 * sr))
    if n_atk > 8:
        rng = np.random.default_rng(midi * 131 + int(vel))
        noise = rng.standard_normal(n_atk)
        # Smooth hammer thump (two-pass moving average)
        noise = lfilter([0.25, 0.5, 0.25], [1.0], noise)
        t_atk = np.arange(n_atk, dtype=np.float64) / sr
        thump_env = np.exp(-t_atk / 0.0035)
        sig[:n_atk] += (0.08 + 0.14 * v_norm) * thump_env * noise

    # Crisp felt hammer rise (2.5ms) + smooth damper release after hold_dur
    rise = min(n_samples, max(8, int(0.0025 * sr)))
    sig[:rise] *= np.linspace(0.0, 1.0, rise)

    if midi < 88:
        rel_idx = int(hold_dur * sr)
        if 0 < rel_idx < n_samples:
            t_rel = (np.arange(n_samples - rel_idx, dtype=np.float64)) / sr
            sig[rel_idx:] *= np.exp(-t_rel / 0.048)

    return sig * amp


def _apply_hall_reverb(stereo: np.ndarray, sr: int = SR, wet: float = 0.18) -> np.ndarray:
    """Fast O(N log N) stereo concert-hall convolution reverb via scipy.signal.fftconvolve."""
    if stereo.shape[0] < 100 or wet <= 0.0:
        return stereo

    ir_len = int(sr * 1.1)
    t_ir = np.arange(ir_len, dtype=np.float64) / sr
    rng = np.random.default_rng(2026)

    # Decorrelated stereo exponentially-decaying hall impulse responses with early reflections
    env = np.exp(-t_ir / 0.24)
    ir_l = rng.standard_normal(ir_len) * env
    ir_r = rng.standard_normal(ir_len) * env
    # Subtle early reflections (22ms, 37ms, 53ms)
    for d_ms, g in ((22.0, 0.35), (37.0, 0.25), (53.0, 0.18)):
        idx = int(sr * d_ms / 1000.0)
        if idx < ir_len:
            ir_l[idx] += g
            ir_r[min(ir_len - 1, idx + int(sr * 0.0023))] += g
    # Warm high-frequency air absorption in the hall
    ir_l = lfilter([0.28, 0.44, 0.28], [1.0], ir_l)
    ir_r = lfilter([0.28, 0.44, 0.28], [1.0], ir_r)
    ir_l /= max(np.sqrt(np.sum(ir_l * ir_l)), 1e-8)
    ir_r /= max(np.sqrt(np.sum(ir_r * ir_r)), 1e-8)

    wet_l = fftconvolve(stereo[:, 0], ir_l, mode="full")[: stereo.shape[0]]
    wet_r = fftconvolve(stereo[:, 1], ir_r, mode="full")[: stereo.shape[0]]
    out = np.empty_like(stereo)
    out[:, 0] = (1.0 - wet) * stereo[:, 0] + wet * (0.80 * wet_l + 0.20 * wet_r)
    out[:, 1] = (1.0 - wet) * stereo[:, 1] + wet * (0.80 * wet_r + 0.20 * wet_l)
    return out


def _find_soundfont(soundfont: Optional[str] = None) -> Optional[str]:
    if soundfont is not None:
        return soundfont if os.path.exists(soundfont) else None
    env_sf = os.environ.get("ROBO_PIANIST_SOUNDFONT")
    if env_sf and os.path.exists(env_sf):
        return env_sf
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.path.join(repo_root, "assets", "piano.sf2"),
        "assets/piano.sf2",
        "/usr/share/sounds/sf2/FluidR3_GM.sf2",
        "/opt/homebrew/share/soundfonts/default.sf2",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _vlq(value: int) -> bytes:
    """Encode an integer as a MIDI variable-length quantity."""
    val = max(0, int(value))
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def write_midi_file(
    path: str,
    notes: Sequence[Tuple[float, int, int, float]],
    pedal_intervals: Sequence[Tuple[float, float]] = (),
    tpq: int = 480,
) -> None:
    """Zero-dependency Standard MIDI File (Type 0, 120 BPM = 960 ticks/sec) writer
    supporting exact note velocities and CC64 sustain-pedal events."""
    ticks_per_sec = tpq * 2.0  # 120 BPM -> 2 quarters/sec
    midi_events: List[Tuple[int, int, bytes]] = []
    # Program change: Acoustic Grand Piano (program 0)
    midi_events.append((0, 0, bytes([0xC0, 0])))
    for down, up in pedal_intervals:
        midi_events.append((max(0, int(round(down * ticks_per_sec))), 1, bytes([0xB0, 64, 127])))
        midi_events.append((max(0, int(round(up * ticks_per_sec))), 2, bytes([0xB0, 64, 0])))
    for onset, pitch, vel, release in notes:
        t0 = max(0, int(round(onset * ticks_per_sec)))
        t1 = max(t0 + 10, int(round(release * ticks_per_sec)))
        p = int(np.clip(pitch, 21, 108))
        v = int(np.clip(vel, 16, 127))
        midi_events.append((t0, 3, bytes([0x90, p, v])))
        midi_events.append((t1, 0, bytes([0x80, p, 0])))
    midi_events.sort(key=lambda x: (x[0], x[1]))

    track = bytearray()
    # Set tempo meta event: 500,000 us/quarter (120 BPM)
    track.extend(b"\x00\xFF\x51\x03\x07\xA1\x20")
    prev_tick = 0
    for tick, _prio, msg in midi_events:
        track.extend(_vlq(tick - prev_tick))
        track.extend(msg)
        prev_tick = tick
    track.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + tpq.to_bytes(2, "big")
    trk_hdr = b"MTrk" + len(track).to_bytes(4, "big")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + trk_hdr + bytes(track))


def _render_via_fluidsynth(
    notes: Sequence[Tuple[float, int, int, float]],
    pedal_intervals: Sequence[Tuple[float, float]],
    sf2_path: str,
    sr: int = SR,
    duration: Optional[float] = None,
) -> Optional[np.ndarray]:
    fs = shutil.which("fluidsynth")
    if not fs or not sf2_path or not os.path.exists(sf2_path):
        return None
    if not notes:
        n_sil = max(sr, int(sr * max(0.5, float(duration or 1.0))))
        return np.zeros((n_sil, 2), dtype=np.int16)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mid_p = os.path.join(tmp, "score.mid")
            wav_p = os.path.join(tmp, "out.wav")
            write_midi_file(mid_p, notes, pedal_intervals)
            subprocess.run(
                [fs, "-ni", "-g", "1.0", "-F", wav_p, "-r", str(sr), sf2_path, mid_p],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with wave.open(wav_p, "r") as w:
                nch = w.getnchannels()
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            stereo = raw.reshape(-1, 2) if nch == 2 else np.hstack([raw.reshape(-1, 1), raw.reshape(-1, 1)])
            if duration is not None and duration > 0.0:
                max_samples = max(sr, int(sr * (float(duration) + 1.4)))
                min_samples = int(sr * float(duration))
                if stereo.shape[0] > max_samples:
                    stereo = stereo[:max_samples].copy()
                    fade = min(int(0.05 * sr), stereo.shape[0])
                    if fade > 1:
                        ramp = np.linspace(1.0, 0.0, fade, dtype=np.float64)[:, None]
                        stereo[-fade:] = np.round(stereo[-fade:].astype(np.float64) * ramp).astype(np.int16)
                elif stereo.shape[0] < min_samples:
                    pad = np.zeros((min_samples - stereo.shape[0], 2), dtype=np.int16)
                    stereo = np.vstack([stereo, pad])
            peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
            if peak > 1.0:
                stereo = np.clip(stereo.astype(np.float64) * (0.88 * 32767.0 / peak), -32767.0, 32767.0).astype(np.int16)
            return stereo
    except Exception:
        return None


def render_piano_audio(
    notes: Sequence[Tuple[float, int, int, float]],
    duration: float,
    pedal_intervals: Sequence[Tuple[float, float]] = (),
    sr: int = SR,
    reverb_wet: float = 0.18,
    soundfont: Optional[str] = None,
) -> np.ndarray:
    """Render expressive stereo int16 PCM from (onset_sec, midi, velocity, release_sec).

    Uses FluidSynth + SoundFont automatically when installed & available, else
    falls back to the built-in stereo physical-modeling concert grand synth.
    """
    sf2 = _find_soundfont(soundfont)
    if sf2 is not None:
        fs_pcm = _render_via_fluidsynth(notes, pedal_intervals, sf2, sr=sr, duration=duration)
        if fs_pcm is not None and fs_pcm.size > 0:
            return fs_pcm
    n_total = max(sr, int(sr * (duration + 1.4)))
    stereo = np.zeros((n_total, 2), dtype=np.float64)

    # Sort notes and cap repeated identical pitch slightly before re-strike
    ordered = sorted(notes, key=lambda x: (x[0], x[1]))
    for idx, (onset, midi, vel, release) in enumerate(ordered):
        eff_rel = _pedal_release_time(max(release, onset + 0.08), pedal_intervals)
        # If same pitch is re-struck before eff_rel, gently damp just before re-strike
        nxt_same = next((t2 for t2, m2, _, _ in ordered[idx + 1 :] if m2 == midi), None)
        if nxt_same is not None and nxt_same < eff_rel:
            eff_rel = max(onset + 0.05, nxt_same - 0.015)

        hold_dur = max(0.06, min(4.5, eff_rel - onset))
        mono = _synth_piano_note(int(midi), int(vel), hold_dur, sr=sr)

        # Stereo pan from bass (left: -0.45) to treble (right: +0.45)
        pan = -0.45 + 0.90 * np.clip((midi - 21.0) / 87.0, 0.0, 1.0)
        gain_l = np.cos((pan + 1.0) * np.pi / 4.0)
        gain_r = np.sin((pan + 1.0) * np.pi / 4.0)

        i0 = max(0, int(onset * sr))
        i1 = min(n_total, i0 + len(mono))
        if i1 > i0:
            chunk = mono[: i1 - i0]
            stereo[i0:i1, 0] += chunk * gain_l
            stereo[i0:i1, 1] += chunk * gain_r

    stereo = _apply_hall_reverb(stereo, sr=sr, wet=reverb_wet)

    # Soft mastering limiter + normalization so chords never clip
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak < 1e-8:
        peak = 1.0
    scaled = stereo / peak * 0.92
    # Gentle soft-clip warmth at peaks
    scaled = np.tanh(scaled * 1.15) / np.tanh(1.15) * 0.90
    return (np.clip(scaled, -1.0, 1.0) * 32767.0).astype(np.int16)


def write_stereo_wav(path: str, pcm_stereo: np.ndarray, sr: int = SR) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "w") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm_stereo.tobytes())
