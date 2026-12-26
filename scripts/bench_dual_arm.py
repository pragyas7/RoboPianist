"""62-DOF Dual 7-DOF Arm + Articulated Shadow Hand Concert Benchmark.

Executes full bimanual conservatory & official RoboPianist pieces end-to-end on
`assets/scene_dual_arm.xml` (14 arm DOFs + 48 Shadow Hand DOFs = 62 robot DOFs,
88 piano keys + 1 sustain pedal = 151 total DOFs, full Earth gravity -9.81 m/s^2, 62-DOF RNE
gravity comp, SE(3) OSQP whole-body IK with wrist+elbow separation, and active
physical RH<->LH palm & same-hand inter-finger collision monitoring).

Usage:
    PYTHONPATH=. python scripts/bench_dual_arm.py --json-out outputs/dual_arm_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, extract_entry_pedal_intervals, prepare_entry_events
from scripts.confirm_play import _match, _planned_notes
from src.control.dual_arm_ik import DualArmConcertPlayer
from src.eval.metrics import compute_robopianist_f1

# (CONSERVATORY_SUITE index, full_length)
DUAL_ARM_BENCH_PIECES: List[Tuple[int, bool]] = [
    (4, False),   # RoboPianist Official: Twinkle (Rousseau)
    (5, False),   # RoboPianist Official: Nocturne Op. 9/2
    (1, True),    # Bach Minuet in G (BWV Anh. 114) — FULL 204 notes
    (0, False),   # Bach WTC I Prelude No. 1 (BWV 846)
    (2, False),   # Mozart Sonata in C (K. 545, mvt 1)
    (3, False),   # Beethoven Fur Elise (WoO 59)
]

DUAL_ARM_TIER3_PIECES: List[Tuple[int, bool]] = [
    (10, False),  # Liszt Liebestraum No. 3
    (12, False),  # Chopin Revolutionary Etude Op. 10/12
    (14, False),  # Liszt La Campanella (Paganini No. 3)
    (15, False),  # Tchaikovsky/Pletnev Pas de Deux (3-staff)
]


def run_dual_arm_benchmark(
    json_out: str = "outputs/dual_arm_bench.json",
    include_tier3: bool = False,
    hinged: bool = False,
    max_qdot: float = 28.0,
) -> dict:
    player = DualArmConcertPlayer(hinged=hinged)
    pieces_spec = list(DUAL_ARM_BENCH_PIECES) + (list(DUAL_ARM_TIER3_PIECES) if include_tier3 else [])
    results: List[dict] = []
    t_start = time.perf_counter()

    label = "62-DOF Dual-Arm Hinged-Key" if hinged else "62-DOF Dual-Arm Robot"
    print(
        f"| Piece ({label}) | Hits | Hit % | 20Hz F1 | CC64 F1 | ±50ms F1 | "
        "Strays | Wrist RMS (R/L) | Ori RMS (R/L) | Min Sep (W/E) | Palm/FCol | LimV | Wall |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for idx, full in pieces_spec:
        entry = CONSERVATORY_SUITE[idx]
        ev, hands = prepare_entry_events(entry, full=full)
        explicit_pedal = extract_entry_pedal_intervals(entry, full=full)
        t0 = time.perf_counter()
        res = player.play(ev, hands=hands, pedal_intervals=explicit_pedal, max_qdot=max_qdot)
        wall = time.perf_counter() - t0

        planned, _ = _planned_notes(ev, hands=hands)
        matched, _, _ = _match(planned, res.play.strikes)
        ref_triples = [(n.pitch, n.onset, n.release) for n in planned]
        f1 = compute_robopianist_f1(
            ref_triples,
            res.play.key_roll_20hz,
            res.play.strikes,
            fps=20.0,
            onset_tol=0.050,
        )
        if explicit_pedal:
            from src.audio.piano_synth import _pedal_release_time

            ped_ref_triples = [
                (p, o, _pedal_release_time(r, explicit_pedal)) for p, o, r in ref_triples
            ]
        else:
            ped_ref_triples = ref_triples
        f1_ped = (
            compute_robopianist_f1(
                ped_ref_triples,
                res.play.sounding_roll_20hz,
                res.play.strikes,
                fps=20.0,
                onset_tol=0.050,
            )
            if res.play.sounding_roll_20hz is not None
            else f1
        )
        pct = 100.0 * len(matched) / max(1, len(planned))
        tag = f"{entry.title} (full)" if full else entry.title
        row = {
            "title": tag,
            "tier": entry.tier,
            "matched": len(matched),
            "planned": len(planned),
            "hit_pct": round(pct, 2),
            "frame_f1_20hz": round(f1.frame_f1, 4),
            "pedal_f1_20hz": round(f1_ped.frame_f1, 4),
            "onset_f1_50ms": round(f1.onset_f1, 4),
            "strays": len(res.play.strays),
            "rh_wrist_rms_mm": round(res.rh_wrist_rms_mm, 2),
            "lh_wrist_rms_mm": round(res.lh_wrist_rms_mm, 2),
            "rh_ori_rms_deg": round(res.rh_ori_rms_deg, 2),
            "lh_ori_rms_deg": round(res.lh_ori_rms_deg, 2),
            "min_wrist_sep_mm": round(res.min_wrist_sep_mm, 1),
            "min_elbow_sep_mm": round(res.min_elbow_sep_mm, 1),
            "palm_collisions": res.play.hand_collisions,
            "inter_finger_contact_steps": res.inter_finger_contact_steps,
            "joint_limit_violations": res.joint_limit_violations,
            "qp_active_steps": res.qp_active_steps,
            "wall_sec": round(wall, 1),
        }
        results.append(row)
        print(
            f"| {tag} | {len(matched)}/{len(planned)} | {pct:.1f}% | {f1.frame_f1:.3f} | "
            f"{f1_ped.frame_f1:.3f} | {f1.onset_f1:.3f} | {len(res.play.strays)} | "
            f"{res.rh_wrist_rms_mm:.1f}/{res.lh_wrist_rms_mm:.1f}mm | "
            f"{res.rh_ori_rms_deg:.2f}/{res.lh_ori_rms_deg:.2f}° | "
            f"{res.min_wrist_sep_mm:.0f}/{res.min_elbow_sep_mm:.0f}mm | "
            f"{res.play.hand_collisions}/{res.inter_finger_contact_steps} | "
            f"{res.joint_limit_violations} | {wall:.1f}s |",
            flush=True,
        )

    tot_m = sum(r["matched"] for r in results)
    tot_p = sum(r["planned"] for r in results)
    tot_s = sum(r["strays"] for r in results)
    tot_palm = sum(r["palm_collisions"] for r in results)
    tot_lv = sum(r["joint_limit_violations"] for r in results)
    mean_f1 = sum(r["frame_f1_20hz"] for r in results) / max(1, len(results))
    mean_pf1 = sum(r["pedal_f1_20hz"] for r in results) / max(1, len(results))
    mean_of1 = sum(r["onset_f1_50ms"] for r in results) / max(1, len(results))
    wall_tot = time.perf_counter() - t_start

    print(
        f"\n{label.upper()} TOTAL across {len(results)} pieces: "
        f"{tot_m}/{tot_p} notes ({100.0 * tot_m / max(1, tot_p):.2f}%), "
        f"Mean 20Hz F1={mean_f1:.3f} (CC64={mean_pf1:.3f}), Mean ±50ms F1={mean_of1:.3f}, "
        f"strays={tot_s}, palm_collisions={tot_palm}, limit_violations={tot_lv} (wall={wall_tot:.1f}s)"
    )

    payload = {
        "robot_dofs": int(len(player.arm_ctrl.robot_dofs)),
        "hinged_keys": bool(hinged),
        "include_tier3": bool(include_tier3),
        "max_qdot_rad_s": float(max_qdot),
        "total_matched": tot_m,
        "total_planned": tot_p,
        "overall_hit_pct": round(100.0 * tot_m / max(1, tot_p), 2),
        "mean_frame_f1_20hz": round(mean_f1, 4),
        "mean_pedal_f1_20hz": round(mean_pf1, 4),
        "mean_onset_f1_50ms": round(mean_of1, 4),
        "total_strays": tot_s,
        "total_palm_collisions": tot_palm,
        "total_joint_limit_violations": tot_lv,
        "wall_sec": round(wall_tot, 1),
        "pieces": results,
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON -> {json_out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark full piano pieces on true 62-DOF dual-arm hardware.")
    parser.add_argument("--json-out", default="outputs/dual_arm_bench.json")
    parser.add_argument("--tier3", action="store_true", help="Also include 4 Tier 3 virtuoso concert pieces.")
    parser.add_argument("--hinged", action="store_true", help="Use 62-DOF back-pivoted hinged-key piano scene.")
    parser.add_argument("--max-qdot", type=float, default=28.0, help="Joint velocity limit (rad/s) for 14-DOF arm OSQP IK.")
    parser.add_argument("--hardware-realistic", action="store_true", help="Cap arm joint velocities at KUKA iiwa real hardware spec (3.1 rad/s).")
    args = parser.parse_args()
    qdot = 3.1 if args.hardware_realistic else args.max_qdot
    run_dual_arm_benchmark(json_out=args.json_out, include_tier3=args.tier3, hinged=args.hinged, max_qdot=qdot)


if __name__ == "__main__":
    main()
