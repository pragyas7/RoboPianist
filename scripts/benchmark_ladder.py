"""Automated progressive benchmark ladder with official RoboPianist 20 Hz Frame F1
and strict ±50ms mir_eval Onset F1 metrics.

Supports two curated suites:
  - `conservatory` (default, 16 pieces): Balanced multi-era repertoire spanning
    Baroque counterpoint, Classical Alberti bass/scales, Official RoboPianist
    Rousseau MIDIs, Romantic polyphony, Impressionism, Ragtime stride, and
    Concert Virtuoso (Chopin Ballade/Études, Liszt La Campanella/Liebestraum,
    3-staff Pletnev Pas de Deux).
  - `legacy` (11 pieces): Original repository scores in `data/raw/*.mxl`.

Usage:
    PYTHONPATH=. python scripts/benchmark_ladder.py
    PYTHONPATH=. python scripts/benchmark_ladder.py --suite legacy
    PYTHONPATH=. python scripts/benchmark_ladder.py --tier 3 --json-out outputs/bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.confirm_play import _match, _planned_notes
from src.paths import resolve_repo_path
from src.control.player import HandPlayer
from src.eval.metrics import compute_robopianist_f1
from src.fingering.dp_solver import DPSolver, expand_rolled_chords, redistribute_two_staff_chords
from src.ingest.parse_musicxml import extract_note_table, extract_pedal_marks, notes_to_events, parse_score


@dataclass
class LadderEntry:
    tier: str
    title: str
    score_path: str
    hands: str = "both"
    window: Optional[Tuple[float, float]] = None  # (t_start, t_end) for fast mode
    roll_chords: bool = True


CONSERVATORY_SUITE: List[LadderEntry] = [
    # Tier 1: Baroque & Classical Foundations (Counterpoint, Arpeggios, Alberti Bass)
    LadderEntry("Tier 1", "Bach WTC I Prelude No. 1 (BWV 846)", "data/raw/repertoire/bach_wtc_prelude1_bwv846.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 1", "Bach Minuet in G (BWV Anh. 114)", "data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 1", "Mozart Sonata in C (K. 545, mvt 1)", "data/raw/repertoire/mozart_sonata_k545_mvt1.mxl", "both", (0.0, 18.0)),
    LadderEntry("Tier 1", "Beethoven Fur Elise (WoO 59)", "data/raw/repertoire/beethoven_fur_elise.mxl", "both", (0.0, 18.0)),
    # Tier 2: Official RoboPianist MIDIs, Romantic Polyphony, Impressionism & Stride
    LadderEntry("Tier 2", "RoboPianist Official: Twinkle (Rousseau)", "data/raw/repertoire/robopianist_twinkle_rousseau.mid", "both", (0.0, 22.0)),
    LadderEntry("Tier 2", "RoboPianist Official: Nocturne Op.9/2", "data/raw/repertoire/robopianist_nocturne_rousseau.mid", "both", (0.0, 24.0)),
    LadderEntry("Tier 2", "Beethoven Moonlight Sonata (mvt 1)", "data/raw/repertoire/beethoven_moonlight_mvt1.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 2", "Mozart Rondo alla Turca (K. 331)", "data/raw/repertoire/mozart_turkish_march_k331.mxl", "both", (0.0, 16.0)),
    LadderEntry("Tier 2", "Debussy Clair de Lune", "data/raw/repertoire/debussy_clair_de_lune.mxl", "both", (0.0, 24.0)),
    LadderEntry("Tier 2", "Scott Joplin Maple Leaf Rag (stride)", "data/raw/repertoire/joplin_maple_leaf_rag.mxl", "both", (0.0, 14.0)),
    # Tier 3: Concert Virtuoso Repertoire (16th Storms, Extreme Leaps, 3-Staff)
    LadderEntry("Tier 3", "Liszt Liebestraum No. 3", "data/raw/liebestraum-no-3-in-a-major-dream-of-love.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 3", "Chopin Ballade No. 1 in G minor", "data/raw/repertoire/chopin_ballade1_op23.mxl", "both", (0.0, 26.0)),
    LadderEntry("Tier 3", "Chopin Revolutionary Etude Op. 10/12", "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl", "both", (0.0, 14.0)),
    LadderEntry("Tier 3", "Chopin Winter Wind Op. 25/11 (storm)", "data/raw/etude-op25-no11-in-a-minor-winter-wind-f-chopin.mxl", "both", (15.0, 24.0)),
    LadderEntry("Tier 3", "Liszt La Campanella (Paganini No. 3)", "data/raw/repertoire/liszt_la_campanella.mxl", "both", (0.0, 18.0)),
    LadderEntry("Tier 3", "Tchaikovsky/Pletnev Pas de Deux (3-st)", "data/raw/the-nutcracker-suite-no-7-pas-de-deux-tchaikovsky-pletnev.mxl", "both", (0.0, 16.0)),
]

LEGACY_SUITE: List[LadderEntry] = [
    LadderEntry("Tier 1", "Bach Minuet in G (BWV Anh. 114)", "data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 1", "Satie Gymnopedie No. 1", "data/raw/gymnopedie-no-1-satie.mxl", "both", (0.0, 28.0)),
    LadderEntry("Tier 1", "Tchaikovsky Swan Lake Theme", "data/raw/swan-lake-theme-tchaikovsky.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 1", "Burgmuller Arabesque Op. 100", "data/raw/arabesque-by-friedrich-burgmuller-op-100-transkribtion.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 2", "Clementi Sonatina Op. 36 No. 1", "data/raw/clementi-sonatina-no-1-op-36.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 2", "Debussy Arabesque No. 1 (L. 66)", "data/raw/arabesque-l-66-no-1-in-e-major.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 2", "Chopin Nocturne in C# minor", "data/raw/nocturne-in-c-sharp-minor.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 3", "Liszt Liebestraum No. 3", "data/raw/liebestraum-no-3-in-a-major-dream-of-love.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 3", "Chopin Revolutionary Etude Op. 10/12", "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl", "both", (0.0, 14.0)),
    LadderEntry("Tier 3", "Chopin Winter Wind Op. 25/11 (storm)", "data/raw/etude-op25-no11-in-a-minor-winter-wind-f-chopin.mxl", "both", (15.0, 24.0)),
    LadderEntry("Tier 3", "Tchaikovsky/Pletnev Pas de Deux (3-st)", "data/raw/the-nutcracker-suite-no-7-pas-de-deux-tchaikovsky-pletnev.mxl", "both", (0.0, 16.0)),
]

# Backwards-compatible alias
LADDER = LEGACY_SUITE


def prepare_entry_events(
    entry: LadderEntry,
    full: bool = False,
    neural_scorer=None,
    neural_weight: float = 0.85,
) -> Tuple[List[dict], str]:
    score = parse_score(entry.score_path)
    events = [vars(e) for e in notes_to_events(extract_note_table(score))]

    if not full and entry.window is not None:
        t_lo, t_hi = entry.window
        events = [e for e in events if t_lo <= e["onset_sec"] <= t_hi]
        if events:
            t0 = min(e["onset_sec"] for e in events)
            for e in events:
                e["onset_sec"] = e["onset_sec"] - t0 + 0.35

    rh = [dict(e) for e in events if e["staff"] == 1]
    lh = [dict(e) for e in events if e["staff"] == 2]
    rh, lh, _ = redistribute_two_staff_chords(rh, lh)
    if entry.roll_chords:
        rh = expand_rolled_chords(rh, "right")
        lh = expand_rolled_chords(lh, "left")

    rh_f = DPSolver("right", neural_scorer=neural_scorer, neural_weight=neural_weight).solve(rh) if rh else []
    lh_f = DPSolver("left", neural_scorer=neural_scorer, neural_weight=neural_weight).solve(lh) if lh else []
    for e, f in zip(rh, rh_f):
        e["fingering"] = f
    for e, f in zip(lh, lh_f):
        e["fingering"] = f

    all_ev = sorted(rh + lh, key=lambda x: (x["onset_sec"], x["staff"]))
    hands = entry.hands
    if hands == "both" and not lh:
        hands = "right"
    elif hands == "both" and not rh:
        hands = "left"
    return all_ev, hands


def raw_score_notes(entry: LadderEntry, full: bool = False, hands: str = "both") -> List[Tuple[int, float, float]]:
    """Every written note in the excerpt as (pitch, onset, release), before the planner touches it.

    Uses the same windowing and time shift as `prepare_entry_events`, but no two-staff sharing,
    chord rolling or fingering, so notes the planner drops count as misses and rolled notes are
    judged against their written onsets (a planner-independent reference).
    """
    score = parse_score(entry.score_path)
    events = [vars(e) for e in notes_to_events(extract_note_table(score))]
    shift = 0.0
    if not full and entry.window is not None:
        t_lo, t_hi = entry.window
        events = [e for e in events if t_lo <= e["onset_sec"] <= t_hi]
        if events:
            shift = min(e["onset_sec"] for e in events) - 0.35
    staffs = {"right": (1,), "left": (2,)}.get(hands, (1, 2))
    out: List[Tuple[int, float, float]] = []
    for e in events:
        if int(e["staff"]) not in staffs:
            continue
        onset = float(e["onset_sec"]) - shift
        for n in e.get("notes") or []:
            out.append((int(n["pitch_midi"]), onset, onset + max(0.04, float(n.get("duration_sec", 0.25)))))
    return out


def extract_entry_pedal_intervals(
    entry: LadderEntry, full: bool = False
) -> Optional[List[Tuple[float, float]]]:
    """Extract explicit MusicXML `<pedal>` intervals aligned to `prepare_entry_events()`."""
    score = parse_score(entry.score_path)
    pedals = extract_pedal_marks(score, musicxml_path=entry.score_path)
    if not pedals:
        return None
    if not full and entry.window is not None:
        events = [vars(e) for e in notes_to_events(extract_note_table(score))]
        t_lo, t_hi = entry.window
        win_ev = [e for e in events if t_lo <= e["onset_sec"] <= t_hi]
        if not win_ev:
            return None
        t0 = min(e["onset_sec"] for e in win_ev)
        shift = t0 - 0.35
        t_max = max(e["onset_sec"] for e in win_ev) - shift + 1.0
        shifted: List[Tuple[float, float]] = []
        for a, b in pedals:
            if b < t_lo or a > t_hi:
                continue
            sa = max(0.0, a - shift)
            sb = min(t_max, b - shift)
            if sb - sa >= 0.04:
                shifted.append((round(sa, 4), round(sb, 4)))
        return shifted or None
    return pedals


def run_entry(
    entry: LadderEntry,
    full: bool = False,
    model_path: Optional[str] = None,
    neural_scorer=None,
    neural_weight: float = 0.85,
) -> dict:
    t_wall = time.perf_counter()
    all_ev, hands = prepare_entry_events(
        entry, full=full, neural_scorer=neural_scorer, neural_weight=neural_weight
    )
    explicit_pedal = extract_entry_pedal_intervals(entry, full=full)

    res = HandPlayer(model_path=model_path).play(
        all_ev, viewer=False, hands=hands, pedal_intervals=explicit_pedal
    )
    planned, omitted = _planned_notes(all_ev, hands=hands)
    matched, missed, extra = _match(planned, res.strikes)
    lats = sorted((w - n.onset) for n, w in matched)
    med_ms = lats[len(lats) // 2] * 1000.0 if lats else 0.0

    # Official RoboPianist 20 Hz Frame-wise F1 (strict finger-only AND physical CC64 damper-pedal) + ±50ms Onset F1
    planned_tuples = [(n.pitch, n.onset, n.release) for n in planned]
    f1m = compute_robopianist_f1(
        planned_tuples,
        res.key_roll_20hz,
        res.strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    if explicit_pedal:
        from src.audio.piano_synth import _pedal_release_time

        ped_ref_tuples = [
            (p, o, _pedal_release_time(r, explicit_pedal)) for p, o, r in planned_tuples
        ]
    else:
        ped_ref_tuples = planned_tuples
    f1_cc64 = compute_robopianist_f1(
        ped_ref_tuples,
        res.sounding_roll_20hz if res.sounding_roll_20hz is not None else res.key_roll_20hz,
        res.strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    raw_tuples = raw_score_notes(entry, full=full, hands=hands)
    f1_raw = compute_robopianist_f1(raw_tuples, res.key_roll_20hz, res.strikes, fps=20.0, onset_tol=0.050)
    pedal_pct = (
        100.0 * float(np.mean(res.pedal_roll_20hz))
        if res.pedal_roll_20hz is not None and len(res.pedal_roll_20hz) > 0
        else 0.0
    )
    elapsed = time.perf_counter() - t_wall

    return {
        "tier": entry.tier,
        "title": entry.title,
        "score_path": entry.score_path,
        "hands": hands,
        "matched": len(matched),
        "planned": len(planned),
        "pct": 100.0 * len(matched) / max(1, len(planned)),
        "frame_f1": f1m.frame_f1,
        "frame_precision": f1m.frame_precision,
        "frame_recall": f1m.frame_recall,
        "sounding_f1": f1_cc64.frame_f1,
        "sounding_precision": f1_cc64.frame_precision,
        "sounding_recall": f1_cc64.frame_recall,
        "pedal_pct": round(pedal_pct, 1),
        "onset_f1": f1m.onset_f1,
        "onset_mae_ms": f1m.onset_mae_ms,
        # Against the written score (planner-independent): dropped notes are misses, rolled
        # notes are judged at their written onsets
        "raw_notes": len(raw_tuples),
        "raw_frame_f1": f1_raw.frame_f1,
        "raw_onset_f1": f1_raw.onset_f1,
        "raw_onset_recall": f1_raw.onset_recall,
        "omitted": len(omitted),
        "strays": len(res.strays),
        "stray_list": res.strays,
        "collisions": res.hand_collisions,
        "median_ms": med_ms,
        "lead_ms": res.final_strike_lead * 1000.0,
        "max_touch_n": max(res.tactile_peak_n.values()) if res.tactile_peak_n else 0.0,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RoboPianist benchmark ladder with official 20 Hz F1.")
    parser.add_argument("--suite", choices=("conservatory", "legacy"), default="conservatory")
    parser.add_argument("--full", action="store_true", help="Run entire pieces instead of excerpts.")
    parser.add_argument("--tier", choices=("1", "2", "3", "all"), default="all")
    parser.add_argument("--model", default=None, help="Optional MuJoCo scene XML (e.g. assets/scene_shadow_hinged.xml).")
    parser.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint (.pt/.npz).")
    parser.add_argument("--neural-weight", type=float, default=0.85)
    parser.add_argument("--json-out", default=None, help="Optional path to save machine-readable JSON results.")
    args = parser.parse_args()

    scorer = None
    if args.neural_model:
        from src.fingering.neural_scorer import NeuralTransitionScorer

        scorer = NeuralTransitionScorer.load(args.neural_model)

    suite = CONSERVATORY_SUITE if args.suite == "conservatory" else LEGACY_SUITE
    selected = [e for e in suite if args.tier == "all" or e.tier == f"Tier {args.tier}"]

    print(
        "| Tier | Piece | Matched | Hit % | 20Hz F1 | CC64 F1 | ±50ms F1 | Omitted | Strays | Med Lat |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    results = []
    totals = [0, 0, 0, 0]
    for entry in selected:
        if not os.path.exists(resolve_repo_path(entry.score_path)):
            print(f"| {entry.tier} | {entry.title} | MISSING | - | - | - | - | - | - | - |")
            continue
        r = run_entry(
            entry,
            full=args.full,
            model_path=args.model,
            neural_scorer=scorer,
            neural_weight=args.neural_weight,
        )
        results.append(r)
        totals[0] += r["matched"]
        totals[1] += r["planned"]
        totals[2] += r["omitted"]
        totals[3] += r["strays"]
        print(
            f"| {r['tier']} | {r['title']} | {r['matched']}/{r['planned']} | "
            f"{r['pct']:.1f}% | {r['frame_f1']:.3f} | {r['sounding_f1']:.3f} | {r['onset_f1']:.3f} | "
            f"{r['omitted']} | {r['strays']} | {r['median_ms']:.0f}ms |",
            flush=True,
        )

    overall_hit = 100.0 * totals[0] / max(1, totals[1])
    mean_frame_f1 = float(np.mean([r["frame_f1"] for r in results])) if results else 0.0
    mean_sounding_f1 = float(np.mean([r["sounding_f1"] for r in results])) if results else 0.0
    mean_onset_f1 = float(np.mean([r["onset_f1"] for r in results])) if results else 0.0
    print(
        f"\nTOTAL across {len(results)} pieces ({args.suite}): "
        f"{totals[0]}/{totals[1]} notes ({overall_hit:.1f}%), "
        f"Mean 20Hz F1={mean_frame_f1:.3f}, Mean CC64 Sounding F1={mean_sounding_f1:.3f}, "
        f"Mean ±50ms Onset F1={mean_onset_f1:.3f}, "
        f"omitted={totals[2]}, strays={totals[3]}"
    )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "suite": args.suite,
                    "overall_hit_pct": round(overall_hit, 2),
                    "mean_frame_f1_20hz": round(mean_frame_f1, 4),
                    "mean_sounding_f1_20hz": round(mean_sounding_f1, 4),
                    "mean_onset_f1_50ms": round(mean_onset_f1, 4),
                    "mean_raw_frame_f1_20hz": round(float(np.mean([r["raw_frame_f1"] for r in results])), 4) if results else 0.0,
                    "mean_raw_onset_f1_50ms": round(float(np.mean([r["raw_onset_f1"] for r in results])), 4) if results else 0.0,
                    "total_matched": totals[0],
                    "total_planned": totals[1],
                    "total_omitted": totals[2],
                    "total_strays": totals[3],
                    "pieces": results,
                },
                f,
                indent=2,
            )
        print(f"Saved JSON report -> {args.json_out}")


if __name__ == "__main__":
    main()
