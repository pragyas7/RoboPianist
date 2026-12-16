"""Automated progressive benchmark ladder across all 11 MusicXML scores in data/raw/.

Runs the full pipeline (MusicXML -> 3-staff redistribution -> rolled wide chords
-> Viterbi DP fingering -> bimanual MuJoCo execution -> strike matching) and
prints a clean Markdown scoreboard with hit rate, stray count, omitted notes,
median latency, and Layer B adapted strike lead.

Usage:
    PYTHONPATH=. python scripts/benchmark_ladder.py
    PYTHONPATH=. python scripts/benchmark_ladder.py --full   # full length (slower)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import music21 as m21

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.confirm_play import _match, _planned_notes
from src.control.player import HandPlayer
from src.fingering.dp_solver import DPSolver, expand_rolled_chords, redistribute_two_staff_chords
from src.ingest.parse_musicxml import extract_note_table, notes_to_events


@dataclass
class LadderEntry:
    tier: str
    title: str
    mxl_path: str
    hands: str = "both"
    window: Optional[Tuple[float, float]] = None  # (t_start, t_end) for fast mode
    roll_chords: bool = True


LADDER: List[LadderEntry] = [
    # Tier 1: Classical & Romantic Foundations (full bimanual)
    LadderEntry("Tier 1", "Bach Minuet in G (BWV Anh. 114)", "data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 1", "Satie Gymnopedie No. 1", "data/raw/gymnopedie-no-1-satie.mxl", "both", (0.0, 28.0)),
    LadderEntry("Tier 1", "Tchaikovsky Swan Lake Theme", "data/raw/swan-lake-theme-tchaikovsky.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 1", "Burgmuller Arabesque Op. 100", "data/raw/arabesque-by-friedrich-burgmuller-op-100-transkribtion.mxl", "both", (0.0, 22.0)),
    # Tier 2: Intermediate Bimanual & Polyphonic / Expressive
    LadderEntry("Tier 2", "Clementi Sonatina Op. 36 No. 1", "data/raw/clementi-sonatina-no-1-op-36.mxl", "both", (0.0, 20.0)),
    LadderEntry("Tier 2", "Debussy Arabesque No. 1 (L. 66)", "data/raw/arabesque-l-66-no-1-in-e-major.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 2", "Chopin Nocturne in C# minor", "data/raw/nocturne-in-c-sharp-minor.mxl", "both", (0.0, 22.0)),
    # Tier 3: Virtuoso Concert Repertoire
    LadderEntry("Tier 3", "Liszt Liebestraum No. 3", "data/raw/liebestraum-no-3-in-a-major-dream-of-love.mxl", "both", (0.0, 22.0)),
    LadderEntry("Tier 3", "Chopin Revolutionary Etude Op. 10/12", "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl", "both", (0.0, 14.0)),
    LadderEntry("Tier 3", "Chopin Winter Wind Op. 25/11 (storm)", "data/raw/etude-op25-no11-in-a-minor-winter-wind-f-chopin.mxl", "both", (15.0, 24.0)),
    LadderEntry("Tier 3", "Tchaikovsky/Pletnev Pas de Deux (3-st)", "data/raw/the-nutcracker-suite-no-7-pas-de-deux-tchaikovsky-pletnev.mxl", "both", (0.0, 16.0)),
]


def run_entry(entry: LadderEntry, full: bool = False) -> dict:
    t_wall = time.perf_counter()
    score = m21.converter.parse(entry.mxl_path)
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

    rh_f = DPSolver("right").solve(rh) if rh else []
    lh_f = DPSolver("left").solve(lh) if lh else []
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

    res = HandPlayer().play(all_ev, viewer=False, hands=hands)
    planned, omitted = _planned_notes(all_ev, hands=hands)
    matched, missed, extra = _match(planned, res.strikes)
    lats = sorted((w - n.onset) for n, w in matched)
    med_ms = lats[len(lats) // 2] * 1000.0 if lats else 0.0
    elapsed = time.perf_counter() - t_wall

    return {
        "tier": entry.tier,
        "title": entry.title,
        "hands": hands,
        "matched": len(matched),
        "planned": len(planned),
        "pct": 100.0 * len(matched) / max(1, len(planned)),
        "omitted": len(omitted),
        "strays": len(res.strays),
        "stray_list": res.strays,
        "median_ms": med_ms,
        "lead_ms": res.final_strike_lead * 1000.0,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 11-piece RoboPianist benchmark ladder.")
    parser.add_argument("--full", action="store_true", help="Run entire pieces instead of excerpts.")
    parser.add_argument("--tier", choices=("1", "2", "3", "all"), default="all")
    args = parser.parse_args()

    selected = [
        e for e in LADDER if args.tier == "all" or e.tier == f"Tier {args.tier}"
    ]

    print("| Tier | Piece | Hands | Matched | Hit % | Omitted | Strays | Med Lat | Lead |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    totals = [0, 0, 0, 0]  # matched, planned, omitted, strays
    for entry in selected:
        if not os.path.exists(entry.mxl_path):
            print(f"| {entry.tier} | {entry.title} | - | MISSING | - | - | - | - | - |")
            continue
        r = run_entry(entry, full=args.full)
        totals[0] += r["matched"]
        totals[1] += r["planned"]
        totals[2] += r["omitted"]
        totals[3] += r["strays"]
        print(
            f"| {r['tier']} | {r['title']} | {r['hands']} | "
            f"{r['matched']}/{r['planned']} | {r['pct']:.1f}% | "
            f"{r['omitted']} | {r['strays']} | {r['median_ms']:.0f}ms | {r['lead_ms']:.0f}ms |",
            flush=True,
        )

    overall = 100.0 * totals[0] / max(1, totals[1])
    print(
        f"\nTOTAL across {len(selected)} pieces: "
        f"{totals[0]}/{totals[1]} notes ({overall:.1f}%), "
        f"omitted={totals[2]}, strays={totals[3]}"
    )


if __name__ == "__main__":
    main()
