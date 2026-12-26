"""Offscreen MuJoCo video + synced concert-grand audio renderer.

Renders the articulated Shadow Hand(s) playing a plan with live pressed-key
highlighting and stereo physical-modeling piano audio (with dynamics + sustain).

Outputs:
  - `.mp4` (H.264 + AAC synced audio) automatically if `ffmpeg` is on PATH.
  - Otherwise outputs an animated `.webp` + synced `.wav` + hero `.png` frame
    via Pillow (zero external binaries needed) and prints the one-line ffmpeg
    mux command if you later install ffmpeg.

Example:
    PYTHONPATH=. python scripts/render_video.py \
        data/processed/burgmuller.json --hands both --out outputs/burgmuller.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.audio.piano_synth import SR as PIANO_SR, render_piano_audio, write_stereo_wav
from src.control.dual_arm_ik import DualArmConcertPlayer
from src.control.player import KEY_DOWN, HandPlayer, estimate_sustain_pedal, load_events


def _draw_hud(
    frame: np.ndarray,
    t: float,
    duration: float,
    pressed_states: Dict[int, Tuple[float, bool]],
    pedal_down: bool,
    upcoming_notes: Optional[List[Tuple[float, float, int, bool]]] = None,
    roll_horizon: float = 1.6,
) -> np.ndarray:
    """Composite an 88-key live mini-keyboard + Synthesia falling-note preview + sustain HUD."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    hud_h = max(46, int(h * 0.10))
    y0 = h - hud_h
    draw.rectangle([0, y0, w, h], fill=(12, 16, 24, 215))

    # Draw 52 white keys + 36 black keys across the bottom HUD strip
    kb_x0, kb_x1 = 16, w - 150
    kb_y0, kb_y1 = y0 + 8, h - 10
    white_midis = [m for m in range(21, 109) if (m % 12) not in (1, 3, 6, 8, 10)]
    wk_w = (kb_x1 - kb_x0) / len(white_midis)
    wk_x: Dict[int, float] = {}
    key_spans: Dict[int, Tuple[float, float]] = {}
    for idx, m in enumerate(white_midis):
        x = kb_x0 + idx * wk_w
        wk_x[m] = x
        key_spans[m] = (x + 0.5, max(x + 1.5, x + wk_w - 1.5))
        alpha, is_lh = pressed_states.get(m, (0.0, False))
        if alpha > 0.15:
            col = (55, 200, 255, 255) if is_lh else (255, 200, 55, 255)
        else:
            col = (232, 236, 242, 255)
        draw.rectangle([x, kb_y0, max(x + 1.0, x + wk_w - 1.0), kb_y1], fill=col, outline=(30, 36, 48, 255))

    bk_h = int((kb_y1 - kb_y0) * 0.62)
    for m in range(21, 109):
        if (m % 12) not in (1, 3, 6, 8, 10):
            continue
        left_w = wk_x.get(m - 1)
        if left_w is None:
            continue
        bx0 = left_w + wk_w * 0.64
        bx1 = max(bx0 + 1.0, bx0 + wk_w * 0.72)
        key_spans[m] = (bx0, bx1)
        alpha, is_lh = pressed_states.get(m, (0.0, False))
        if alpha > 0.15:
            col = (35, 175, 245, 255) if is_lh else (245, 175, 35, 255)
        else:
            col = (22, 25, 32, 255)
        draw.rectangle([bx0, kb_y0, bx1, kb_y0 + bk_h], fill=col, outline=(10, 12, 16, 255))

    # Optional Synthesia-style falling-note preview ribbon right above the HUD keyboard
    if upcoming_notes:
        roll_h = max(36, int(h * 0.12))
        roll_top = y0 - roll_h
        draw.rectangle([kb_x0, roll_top, kb_x1, y0], fill=(8, 12, 20, 115))
        for n_on, n_off, midi, is_lh in upcoming_notes:
            if n_off < t or n_on > t + roll_horizon:
                continue
            span = key_spans.get(midi)
            if span is None:
                continue
            y_bot = y0 - ((max(t, n_on) - t) / roll_horizon) * roll_h
            y_top = y0 - ((min(t + roll_horizon, n_off) - t) / roll_horizon) * roll_h
            if y_bot - y_top < 3.0:
                y_top = y_bot - 3.0
            col = (55, 200, 255, 195) if is_lh else (255, 200, 55, 195)
            draw.rounded_rectangle([span[0], y_top, span[1], y_bot], radius=2, fill=col)

    # Right-side status badges: timestamp + sustain pedal indicator
    px0 = kb_x1 + 12
    ped_col = (60, 210, 130, 235) if pedal_down else (55, 62, 76, 200)
    draw.rounded_rectangle([px0, kb_y0, w - 14, kb_y0 + 18], radius=4, fill=ped_col)
    draw.text((px0 + 8, kb_y0 + 3), f"PEDAL: {'DOWN' if pedal_down else 'UP'}", fill=(10, 14, 18, 255))
    draw.text((px0 + 4, kb_y0 + 21), f"{t:5.2f}s / {duration:5.2f}s", fill=(215, 224, 238, 255))

    # Top progress hairline
    prog = min(1.0, max(0.0, t / max(duration, 1e-3)))
    draw.rectangle([0, y0, int(w * prog), y0 + 2], fill=(255, 200, 60, 255))
    return np.asarray(img)


def _load_or_plan_events(
    input_path: str,
    window: Optional[Tuple[float, float]] = None,
    neural_model: Optional[str] = None,
    neural_weight: float = 0.85,
) -> Tuple[List[dict], Optional[List[Tuple[float, float]]]]:
    """Load events from a precomputed plan JSON, or plan on-the-fly from `.mxl`/`.mid`."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".json":
        events = load_events(input_path)
        explicit_pedal = None
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                raw_plan = json.load(f)
            if isinstance(raw_plan, dict) and raw_plan.get("pedal_intervals"):
                explicit_pedal = [(float(a), float(b)) for a, b in raw_plan["pedal_intervals"]]
        except Exception:
            pass
        return events, explicit_pedal

    from src.fingering.dp_solver import DPSolver, expand_rolled_chords, redistribute_two_staff_chords
    from src.ingest.parse_musicxml import extract_note_table, extract_pedal_marks, notes_to_events, parse_score

    score = parse_score(input_path)
    events = [vars(e) for e in notes_to_events(extract_note_table(score))]
    pedals = extract_pedal_marks(score, musicxml_path=input_path)
    t_shift = 0.0
    if window is not None:
        t_lo, t_hi = window
        events = [e for e in events if t_lo <= e["onset_sec"] <= t_hi]
        if events:
            t0 = min(e["onset_sec"] for e in events)
            t_shift = t0 - 0.35
            for e in events:
                e["onset_sec"] = e["onset_sec"] - t_shift
            pedals = [
                (max(0.0, a - t_shift), max(0.0, b - t_shift))
                for a, b in pedals
                if b >= t_lo and a <= t_hi
            ]
    rh = [dict(e) for e in events if e["staff"] == 1]
    lh = [dict(e) for e in events if e["staff"] == 2]
    rh, lh, _ = redistribute_two_staff_chords(rh, lh)
    rh = expand_rolled_chords(rh, "right")
    lh = expand_rolled_chords(lh, "left")
    scorer = None
    if neural_model:
        from src.fingering.neural_scorer import NeuralTransitionScorer

        scorer = NeuralTransitionScorer.load(neural_model)
    for e, f in zip(rh, DPSolver("right", neural_scorer=scorer, neural_weight=neural_weight).solve(rh) if rh else []):
        e["fingering"] = f
    for e, f in zip(lh, DPSolver("left", neural_scorer=scorer, neural_weight=neural_weight).solve(lh) if lh else []):
        e["fingering"] = f
    all_ev = sorted(rh + lh, key=lambda x: (x["onset_sec"], x["staff"]))
    return all_ev, (pedals or None)



# Camera presets (the look-at x follows the hands during playback). All views are from the
# player's side, so low notes are on the left as on the HUD keyboard.
#   player:   gantry: elevated view over the hands; dual-arm: three-quarter view of arms and hands
#   overhead: near top-down
#   side:     the original low three-quarter view from behind the hands
CAMERA_PRESETS: Dict[str, Dict[str, Dict[str, object]]] = {
    "player": {
        "gantry": {"azimuth": 95.0, "elevation": -55.0, "distance": 0.70, "lookat": [0.65, -0.09, -0.01]},
        # Dual-arm: three-quarter view from the bass end, arms in profile and keys receding
        "dual_arm": {"azimuth": 150.0, "elevation": -30.0, "distance": 1.40, "lookat": [0.68, -0.26, 0.10]},
    },
    "overhead": {
        "gantry": {"azimuth": 90.0, "elevation": -75.0, "distance": 0.80, "lookat": [0.65, -0.08, 0.0]},
        "dual_arm": {"azimuth": 90.0, "elevation": -75.0, "distance": 1.25, "lookat": [0.65, -0.20, 0.02]},
    },
    "side": {
        "gantry": {"azimuth": 110.0, "elevation": -34.0, "distance": 0.92, "lookat": [0.68, -0.10, 0.04]},
        "dual_arm": {"azimuth": 112.0, "elevation": -28.0, "distance": 1.45, "lookat": [0.65, -0.30, 0.14]},
    },
}

CLIP_TAIL_SEC = 1.0


def _clip_events(events: List[dict], max_seconds: float) -> List[dict]:
    """Keep notes starting by `max_seconds` and cut their holds at `max_seconds + CLIP_TAIL_SEC`.

    Filtering on onsets alone is not enough: the episode lasts until the last release, so one
    long-held (or stuck MIDI) note would otherwise extend a short clip arbitrarily.
    """
    end = max_seconds + CLIP_TAIL_SEC
    clipped: List[dict] = []
    for e in events:
        onset = float(e.get("onset_sec", e.get("onset", 0.0)))
        if onset > max_seconds:
            continue
        e = dict(e)
        cap = max(0.04, end - onset)
        if e.get("notes"):
            e["notes"] = [
                {**n, **({"duration_sec": min(float(n["duration_sec"]), cap)} if "duration_sec" in n else {}),
                 **({"duration": min(float(n["duration"]), cap)} if "duration" in n else {})}
                for n in e["notes"]
            ]
        if e.get("contacts"):
            e["contacts"] = [
                {**c, **({"hold_end_sec": min(float(c["hold_end_sec"]), end)} if "hold_end_sec" in c else {})}
                for c in e["contacts"]
            ]
        clipped.append(e)
    return clipped

def render_plan_video(
    plan_path: str,
    out_path: str,
    hands: str = "both",
    fps: int = 30,
    width: int = 960,
    height: int = 540,
    max_seconds: Optional[float] = None,
    window: Optional[Tuple[float, float]] = None,
    dual_arm: bool = False,
    hinged: bool = False,
    compute_metrics: bool = False,
    neural_model: Optional[str] = None,
    neural_weight: float = 0.85,
    policy: str = "nominal",
    policy_path: Optional[str] = None,
    camera: str = "player",
    hud: bool = True,
) -> Dict[str, object]:
    if camera not in CAMERA_PRESETS:
        raise ValueError(f"camera must be one of {sorted(CAMERA_PRESETS)}, got {camera!r}")
    events, explicit_pedal = _load_or_plan_events(
        plan_path, window=window, neural_model=neural_model, neural_weight=neural_weight
    )
    if events:
        first_on = min(float(e.get("onset_sec", e.get("onset", 0.0))) for e in events)
        if first_on > 0.60:
            shift = first_on - 0.35
            for e in events:
                if "onset_sec" in e:
                    e["onset_sec"] = float(e["onset_sec"]) - shift
                if "onset" in e:
                    e["onset"] = float(e["onset"]) - shift
            if explicit_pedal:
                explicit_pedal = [
                    (max(0.0, a - shift), max(0.0, b - shift))
                    for a, b in explicit_pedal
                    if b >= shift
                ]
    if max_seconds is not None:
        events = _clip_events(events, float(max_seconds))

    if hands == "both" and not any(int(e.get("staff", 1)) == 2 for e in events):
        hands = "right"

    if dual_arm:
        da_player = DualArmConcertPlayer(hinged=hinged)
        model = da_player.model
        key_q = da_player._key_q
        key_scale = da_player._key_scale
        key_box = da_player.ref_player._key_box
        key_black = da_player.ref_player._key_black
    else:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(repo_root, "assets", "scene_shadow_hinged.xml") if hinged else None
        player = HandPlayer(model_path=model_path)
        model = player.model
        key_q = player._key_q
        key_scale = player._key_scale
        key_box = player._key_box
        key_black = player._key_black

    # Cache key geom ids and base colors so pressed keys glow live in gold/cyan
    key_geoms: Dict[int, Tuple[int, np.ndarray, bool]] = {}
    for midi, qadr in key_q.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
        body = int(model.jnt_bodyid[jid])
        is_black = key_black[midi]
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) == body:
                key_geoms[midi] = (gid, model.geom_rgba[gid].copy(), is_black)
                break

    renderer = mujoco.Renderer(model, height=height, width=width)
    preset = CAMERA_PRESETS[camera]["dual_arm" if dual_arm else "gantry"]
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = preset["azimuth"], preset["elevation"]
    cam.distance = preset["distance"] * (1.0 if hands == "both" else 0.85)
    cam.lookat[:] = preset["lookat"]
    scene_opt = mujoco.MjvOption()
    scene_opt.sitegroup[:] = 0  # hide key/fingertip marker sites

    dt = float(model.opt.timestep)
    stride = max(1, int(round(1.0 / (fps * dt))))
    frames: List[np.ndarray] = []

    rh_tx_q = None if dual_arm else player.rh._joint_q[player.rh._gantry_map["tx"]]
    lh_tx_q = None if dual_arm else (player.lh._joint_q[player.lh._gantry_map["tx"]] if player.lh is not None else None)
    smooth_look_x = None
    pedal_est = explicit_pedal or estimate_sustain_pedal(events)
    est_dur = max((float(e.get("onset_sec", e.get("onset", 0.0))) for e in events), default=1.0) + 0.5
    # Precompute Synthesia falling-note bars: (onset, offset, midi, is_lh)
    roll_notes: List[Tuple[float, float, int, bool]] = []
    for ev in events:
        st = int(ev.get("staff", 1))
        if hands == "right" and st != 1:
            continue
        if hands == "left" and st != 2:
            continue
        on = float(ev.get("onset_sec", ev.get("onset", 0.0)))
        durs = {
            int(nd["pitch_midi"]): float(nd.get("duration_sec", nd.get("duration", 0.25)))
            for nd in (ev.get("notes") or [])
            if "pitch_midi" in nd
        }
        for pm in ev.get("pitches") or []:
            pm_i = int(pm)
            roll_notes.append((on, on + max(0.08, min(1.5, durs.get(pm_i, 0.25))), pm_i, st == 2))

    def _on_step(step_idx: int, t: float, sim_model: mujoco.MjModel, sim_data: mujoco.MjData) -> None:
        nonlocal smooth_look_x
        if step_idx % stride != 0:
            return

        # Highlight pressed keys dynamically (gold for RH/high, cyan for LH/low)
        if dual_arm:
            rh_x = float(sim_data.site_xpos[da_player.arm_ctrl.rh_site_id][0])
            lh_x = float(sim_data.site_xpos[da_player.arm_ctrl.lh_site_id][0])
        else:
            rh_x = float(sim_data.qpos[rh_tx_q])
            lh_x = float(sim_data.qpos[lh_tx_q]) if lh_tx_q is not None else rh_x
        pressed_states: Dict[int, Tuple[float, bool]] = {}
        for midi, (gid, base_rgba, is_black) in key_geoms.items():
            depth = float(sim_data.qpos[key_q[midi]]) * key_scale.get(midi, 1.0)
            alpha = float(np.clip(depth / KEY_DOWN, 0.0, 1.0))
            if alpha > 0.08:
                kx = key_box[midi][0]
                is_lh_key = hands == "both" and abs(kx - lh_x) < abs(kx - rh_x)
                pressed_states[midi] = (alpha, is_lh_key)
                tint = (
                    np.array([0.20, 0.78, 1.00, 1.0])
                    if is_lh_key
                    else np.array([1.00, 0.78, 0.20, 1.0])
                )
                model.geom_rgba[gid] = (1.0 - 0.85 * alpha) * base_rgba + (0.85 * alpha) * tint
            else:
                model.geom_rgba[gid] = base_rgba

        # Smooth camera framing centered between active hands
        target_x = 0.5 * (rh_x + lh_x) if hands == "both" else (lh_x if hands == "left" else rh_x)
        if smooth_look_x is None:
            smooth_look_x = target_x
        else:
            smooth_look_x = 0.92 * smooth_look_x + 0.08 * target_x
        cam.lookat[0] = smooth_look_x

        if sim_model is not model:
            # Mirror live qpos into renderer's model/data (used when Flow policy owns its own sim)
            if sim_data.qpos.shape == data_vis.qpos.shape:
                data_vis.qpos[:] = sim_data.qpos
                mujoco.mj_forward(model, data_vis)
            renderer.update_scene(data_vis, camera=cam, scene_option=scene_opt)
        else:
            renderer.update_scene(sim_data, camera=cam, scene_option=scene_opt)
        raw_frame = renderer.render().copy()
        ped_down = any(d <= t <= u for d, u in pedal_est)
        frames.append(
            _draw_hud(raw_frame, t, est_dur, pressed_states, ped_down, upcoming_notes=roll_notes) if hud else raw_frame
        )

    data_vis = mujoco.MjData(model)
    if policy == "flow":
        from scripts.train_flow_generalist import play_with_flow_policy

        ckpt = policy_path or "outputs/flow_mirror_v2.pt"
        result = play_with_flow_policy(
            events,
            ckpt,
            hands=hands,
            dual_arm=dual_arm,
            hinged=hinged,
            on_step=_on_step,
            pedal_intervals=explicit_pedal,
        )
    elif dual_arm:
        result = da_player.play(
            events, hands=hands, on_step=_on_step, pedal_intervals=explicit_pedal
        ).play
    else:
        result = player.play(
            events, viewer=False, hands=hands, on_step=_on_step, pedal_intervals=explicit_pedal
        )
    renderer.close()

    # Restore original key colors
    for gid, base_rgba, _ in key_geoms.values():
        model.geom_rgba[gid] = base_rgba

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    stem, ext = os.path.splitext(out_path)
    wav_path = stem + ".wav"
    pcm = render_piano_audio(
        result.strike_events,
        result.duration,
        pedal_intervals=explicit_pedal or result.pedal_intervals,
        sr=PIANO_SR,
    )
    write_stereo_wav(wav_path, pcm, sr=PIANO_SR)

    # Save a crisp mid-performance hero snapshot PNG
    png_path = stem + "_frame.png"
    if frames:
        hero_idx = min(len(frames) - 1, len(frames) // 3)
        Image.fromarray(frames[hero_idx]).save(png_path)

    outputs = {"wav": wav_path, "frame_png": png_path}
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if ffmpeg and ext.lower() == ".mp4":
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, fr in enumerate(frames):
                Image.fromarray(fr).save(os.path.join(tmpdir, f"f_{i:06d}.png"))
            cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                os.path.join(tmpdir, "f_%06d.png"),
                "-i",
                wav_path,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                out_path,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        outputs["video"] = out_path
    else:
        webp_path = stem + ".webp"
        pil_frames = [Image.fromarray(fr) for fr in frames]
        if pil_frames:
            pil_frames[0].save(
                webp_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=int(round(1000.0 / fps)),
                loop=0,
                quality=82,
            )
        outputs["video"] = webp_path
        if ext.lower() == ".mp4" and not ffmpeg:
            print(
                "[render_video] ffmpeg not installed; wrote animated WebP + stereo WAV.\n"
                "  Install ffmpeg (`brew install ffmpeg`) to export synced MP4 directly."
            )

    if compute_metrics:
        from scripts.confirm_play import _match, _planned_notes
        from src.eval.metrics import compute_robopianist_f1

        planned, omitted = _planned_notes(events, hands=hands)
        matched, missed, _ = _match(planned, result.strikes)
        ref_triples = [(n.pitch, n.onset, n.release) for n in planned]
        f1_finger = compute_robopianist_f1(ref_triples, result.key_roll_20hz, result.strikes, fps=20.0, onset_tol=0.050)
        f1_pedal = (
            compute_robopianist_f1(ref_triples, result.sounding_roll_20hz, result.strikes, fps=20.0, onset_tol=0.050)
            if result.sounding_roll_20hz is not None
            else f1_finger
        )
        lats_ms = [1000.0 * (s_t - n.onset) for n, s_t in matched]
        n_ev = len(events)
        n_legal = sum(1 for e in events if all(f is not None for f in (e.get("fingering") or [])))
        outputs["metrics"] = {
            "matched": len(matched),
            "planned": len(planned),
            "omitted": len(omitted),
            "hit_pct": round(100.0 * len(matched) / max(1, len(planned)), 2),
            "frame_f1_20hz": round(float(f1_finger.frame_f1), 4),
            "pedal_f1_20hz": round(float(f1_pedal.frame_f1), 4),
            "onset_f1_50ms": round(float(f1_finger.onset_f1), 4),
            "strays": len(result.strays),
            "median_latency_ms": round(float(np.median(lats_ms)), 1) if lats_ms else 0.0,
            "hand_collisions": int(result.hand_collisions),
            "fingering_legal_pct": round(100.0 * n_legal / max(1, n_ev), 1),
            "duration_sec": round(float(result.duration), 2),
            "robot_mode": (
                ("Flow Transformer on " if policy == "flow" else "")
                + ("62-DOF Dual-Arm + Shadow Hands" if dual_arm else "Gantry Bimanual Shadow Hands")
                + (" (Hinged)" if hinged else "")
            ),
        }

    print(f"[render_video] Rendered {len(frames)} frames ({result.duration:.2f}s) -> {outputs['video']}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Render offscreen MuJoCo piano video + stereo audio.")
    parser.add_argument("plan", help="Path to plan JSON, MusicXML (.mxl), or MIDI (.mid)")
    parser.add_argument("--out", required=True, help="Output path (.mp4 or .webp)")
    parser.add_argument("--hands", choices=("right", "left", "both"), default="both")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional clip length cap (s)")
    parser.add_argument("--window", nargs=2, type=float, default=None, help="Optional excerpt [start, end] sec")
    parser.add_argument("--dual-arm", action="store_true", help="Render on true 62-DOF dual 7-DOF arms + Shadow Hands scene.")
    parser.add_argument("--hinged", action="store_true", help="Use back-pivoted hinged piano keys scene.")
    parser.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint.")
    parser.add_argument("--neural-weight", type=float, default=0.85)
    parser.add_argument("--policy", choices=("nominal", "flow"), default="nominal")
    parser.add_argument("--policy-path", default=None, help="Checkpoint path when --policy flow.")
    parser.add_argument("--camera", choices=sorted(CAMERA_PRESETS), default="player", help="Camera preset.")
    parser.add_argument("--no-hud", action="store_true", help="Plain 3D view without the falling-notes HUD.")
    args = parser.parse_args()
    render_plan_video(
        args.plan,
        args.out,
        hands=args.hands,
        fps=args.fps,
        width=args.width,
        height=args.height,
        max_seconds=args.max_seconds,
        window=tuple(args.window) if args.window else None,
        dual_arm=args.dual_arm,
        hinged=args.hinged,
        neural_model=args.neural_model,
        neural_weight=args.neural_weight,
        policy=args.policy,
        policy_path=args.policy_path,
        camera=args.camera,
        hud=not args.no_hud,
    )


if __name__ == "__main__":
    main()
