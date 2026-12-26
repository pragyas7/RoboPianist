"""Quantitative Expressive Dynamics, Physical Strike Velocity & Pedaling Benchmark.

Evaluates:
  1. 7-step `ppp` -> `fff` Physical Velocity Calibration Staircase (MIDI 28..122 on white & black keys):
     verifies monotonic physical MuJoCo key-impact velocity response with zero missed strikes.
  2. Expressive Repertoire Dynamics & CC64 Pedaling Suite across dynamic-rich concert scores
     (Clair de Lune, Official Nocturne Op. 9/2, Moonlight Sonata, Chopin Ballade No. 1, Winter Wind):
     reports pure-physical & blended MIDI Velocity MAE, Pearson r correlation, dynamic range ratio,
     and physical CC64 sustain-pedal IoU.

Usage:
    robopianist bench-dynamics --json-out outputs/dynamics_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, extract_entry_pedal_intervals, prepare_entry_events
from src.control.gantry_planner import plan_sustain_pedal_schedule
from src.control.player import HandPlayer
from src.eval.metrics import compute_dynamics_metrics


STAIRCASE_LEVELS = [
    ("ppp", 28),
    ("pp", 44),
    ("p", 60),
    ("mp", 76),
    ("mf", 92),
    ("f", 108),
    ("fff", 122),
]

REPERTOIRE_INDICES = [
    5,   # RoboPianist Official: Nocturne Op. 9/2
    6,   # Beethoven Moonlight Sonata (mvt 1)
    8,   # Debussy Clair de Lune
    11,  # Chopin Ballade No. 1 in G minor
    13,  # Chopin Winter Wind Op. 25/11 (hairpins)
]


def run_staircase_calibration() -> Dict[str, object]:
    """Play ppp -> fff staircase on white (C4) and black (C#4) keys and measure pure physical velocity."""
    events = []
    planned = []
    t = 0.35
    for label, vel in STAIRCASE_LEVELS:
        for pitch, fg in ((60, 3), (61, 3)):
            events.append(
                {
                    "onset_sec": round(t, 3),
                    "staff": 1,
                    "pitches": [pitch],
                    "fingering": [fg],
                    "notes": [{"pitch_midi": pitch, "duration_sec": 0.28, "velocity": vel}],
                }
            )
            planned.append((round(t, 3), pitch, vel))
            t += 0.55

    res = HandPlayer().play(events, viewer=False, hands="right")
    dm = compute_dynamics_metrics(planned, res.strike_events, res.phys_strike_events)

    print("=== 7-Step ppp -> fff Physical Key-Strike Velocity Calibration ===")
    print("| Marking | Score Vel | White C4 Phys Vel | Black C#4 Phys Vel | Blended Mean |")
    print("| --- | ---: | ---: | ---: | ---: |")
    def _vel_at(strike_events, onset: float, pitch: int) -> int:
        # Strike of `pitch` nearest the planned onset (0 if missed), so one miss or stray
        # does not shift every later row of the table.
        near = [e for e in strike_events if e[1] == pitch and abs(e[0] - onset) <= 0.25]
        return int(min(near, key=lambda e: abs(e[0] - onset))[2]) if near else 0

    steps = []
    for idx, (label, vel) in enumerate(STAIRCASE_LEVELS):
        (t_w, pitch_w, _), (t_b, pitch_b, _) = planned[2 * idx], planned[2 * idx + 1]
        p_w = _vel_at(res.phys_strike_events, t_w, pitch_w)
        p_b = _vel_at(res.phys_strike_events, t_b, pitch_b)
        b_w = _vel_at(res.strike_events, t_w, pitch_w)
        b_b = _vel_at(res.strike_events, t_b, pitch_b)
        steps.append({"marking": label, "score_vel": vel, "phys_white": p_w, "phys_black": p_b})
        print(f"| {label} | {vel} | {p_w} | {p_b} | {0.5 * (b_w + b_b):.1f} |")

    print(
        f"\nStaircase Summary: matched={dm.num_matched}/{len(planned)}, "
        f"Pure-Phys Pearson r={dm.phys_pearson_r:.3f}, Phys MAE={dm.phys_vel_mae:.1f}, "
        f"Blended Pearson r={dm.blended_pearson_r:.3f}, Blended MAE={dm.blended_vel_mae:.1f}, "
        f"Phys Range={dm.phys_vel_range:.0f}/{dm.score_vel_range:.0f} ({dm.dynamic_range_ratio:.2f}x)\n"
    )
    return {
        "matched": dm.num_matched,
        "total": len(planned),
        "phys_pearson_r": round(dm.phys_pearson_r, 4),
        "phys_vel_mae": round(dm.phys_vel_mae, 2),
        "blended_pearson_r": round(dm.blended_pearson_r, 4),
        "blended_vel_mae": round(dm.blended_vel_mae, 2),
        "phys_vel_range": round(dm.phys_vel_range, 1),
        "score_vel_range": round(dm.score_vel_range, 1),
        "dynamic_range_ratio": round(dm.dynamic_range_ratio, 3),
        "steps": steps,
    }


def run_repertoire_dynamics(json_out: str = "outputs/dynamics_bench.json") -> Dict[str, object]:
    staircase = run_staircase_calibration()
    player = HandPlayer()
    rows: List[dict] = []

    print("=== Expressive Repertoire Dynamics & Physical CC64 Pedaling Benchmark ===")
    print("| Piece | Matched | Score Range | Phys r | Phys MAE | Blended r | Blended MAE | Pedal IoU |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for idx in REPERTOIRE_INDICES:
        entry = CONSERVATORY_SUITE[idx]
        ev, hands = prepare_entry_events(entry, full=False)
        explicit_pedal = extract_entry_pedal_intervals(entry, full=False)
        res = player.play(ev, viewer=False, hands=hands, pedal_intervals=explicit_pedal)
        planned = [(float(n.onset), int(n.pitch), int(n.velocity)) for n in res.intended]
        ref_ped = plan_sustain_pedal_schedule(
            ev, res.intended, res.duration, explicit_pedal=explicit_pedal
        )
        dm = compute_dynamics_metrics(
            planned,
            res.strike_events,
            res.phys_strike_events,
            ref_pedal=ref_ped,
            meas_pedal=res.pedal_intervals,
        )
        row = {
            "title": entry.title,
            "matched": dm.num_matched,
            "planned": len(planned),
            "score_vel_range": round(dm.score_vel_range, 1),
            # A correlation is undefined when the score asks for a single velocity throughout
            "phys_pearson_r": round(dm.phys_pearson_r, 4) if dm.score_vel_range > 0 else None,
            "phys_vel_mae": round(dm.phys_vel_mae, 2),
            "blended_pearson_r": round(dm.blended_pearson_r, 4) if dm.score_vel_range > 0 else None,
            "blended_vel_mae": round(dm.blended_vel_mae, 2),
            "pedal_iou": round(dm.pedal_iou, 4),
        }
        rows.append(row)
        print(
            f"| {entry.title} | {dm.num_matched}/{len(planned)} | {dm.score_vel_range:.0f} | "
            f"{dm.phys_pearson_r:.3f} | {dm.phys_vel_mae:.1f} | "
            f"{dm.blended_pearson_r:.3f} | {dm.blended_vel_mae:.1f} | {dm.pedal_iou:.3f} |"
        )

    with_r = [r for r in rows if r["phys_pearson_r"] is not None]
    mean_pr = float(np.mean([r["phys_pearson_r"] for r in with_r])) if with_r else 0.0
    mean_pmae = float(np.mean([r["phys_vel_mae"] for r in rows])) if rows else 0.0
    mean_br = float(np.mean([r["blended_pearson_r"] for r in with_r])) if with_r else 0.0
    mean_bmae = float(np.mean([r["blended_vel_mae"] for r in rows])) if rows else 0.0
    mean_piou = float(np.mean([r["pedal_iou"] for r in rows])) if rows else 0.0
    print(
        f"\nMEAN REPERTOIRE DYNAMICS ({len(rows)} pieces; r over the {len(with_r)} with varying score velocity): "
        f"Pure-Phys r={mean_pr:.3f} (MAE={mean_pmae:.1f}), "
        f"Blended r={mean_br:.3f} (MAE={mean_bmae:.1f}), CC64 Pedal IoU={mean_piou:.3f}"
    )

    payload = {
        "staircase": staircase,
        "repertoire": rows,
        "num_pieces_with_r": len(with_r),
        "mean_phys_pearson_r": round(mean_pr, 4),
        "mean_phys_vel_mae": round(mean_pmae, 2),
        "mean_blended_pearson_r": round(mean_br, 4),
        "mean_blended_vel_mae": round(mean_bmae, 2),
        "mean_pedal_iou": round(mean_piou, 4),
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON -> {json_out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark physical strike dynamics and CC64 pedaling.")
    parser.add_argument("--json-out", default="outputs/dynamics_bench.json")
    args = parser.parse_args()
    run_repertoire_dynamics(json_out=args.json_out)


if __name__ == "__main__":
    main()
