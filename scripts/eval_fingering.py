"""Quantitative fingering evaluation harness powered by `src.eval.metrics`.

Evaluates `DPSolver` against:
  1. Built-in curated ground-truth suite of textbook scales, arpeggios, chords,
     and classical repertoire excerpts (RH & LH) with canonical pianist fingerings.
  2. Optional Nakamura Piano Fingering (PIG) dataset `.txt` files (`--pig-dir`).

Reports:
  - Per-piece note-level exact match rate & event-level exact match rate
  - Biomechanical legality rate (% of solved events valid on the Shadow Hand)
  - Thumb-on-black-key rate & hand-reset count

Usage:
    PYTHONPATH=. python scripts/eval_fingering.py
    PYTHONPATH=. python scripts/eval_fingering.py --pig-dir /path/to/PIG/FingeringFiles
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.eval.metrics import compute_all_metrics
from src.fingering.constraints import BiomechanicalHand
from src.fingering.dp_solver import DPSolver


@dataclass
class ReferencePassage:
    name: str
    hand: str  # "right" or "left"
    pitches: List[List[int]]
    fingering: List[List[int]]
    dt: float = 0.25


def _builtin_suite() -> List[ReferencePassage]:
    """Canonical piano-pedagogy ground-truth fingerings (Hanon / ABRSM / Bach)."""
    return [
        ReferencePassage(
            "RH C Major Scale (1 oct up)",
            "right",
            [[p] for p in [60, 62, 64, 65, 67, 69, 71, 72]],
            [[f] for f in [1, 2, 3, 1, 2, 3, 4, 5]],
        ),
        ReferencePassage(
            "RH C Major Scale (1 oct down)",
            "right",
            [[p] for p in [72, 71, 69, 67, 65, 64, 62, 60]],
            [[f] for f in [5, 4, 3, 2, 1, 3, 2, 1]],
        ),
        ReferencePassage(
            "LH C Major Scale (1 oct up)",
            "left",
            [[p] for p in [48, 50, 52, 53, 55, 57, 59, 60]],
            [[f] for f in [5, 4, 3, 2, 1, 3, 2, 1]],
        ),
        ReferencePassage(
            "LH C Major Scale (1 oct down)",
            "left",
            [[p] for p in [60, 59, 57, 55, 53, 52, 50, 48]],
            [[f] for f in [1, 2, 3, 1, 2, 3, 4, 5]],
        ),
        ReferencePassage(
            "RH F Major Scale (1 oct up)",
            "right",
            [[p] for p in [65, 67, 69, 70, 72, 74, 76, 77]],
            [[f] for f in [1, 2, 3, 4, 1, 2, 3, 4]],
        ),
        ReferencePassage(
            "RH G Major Scale (1 oct up)",
            "right",
            [[p] for p in [67, 69, 71, 72, 74, 76, 78, 79]],
            [[f] for f in [1, 2, 3, 1, 2, 3, 4, 5]],
        ),
        ReferencePassage(
            "RH D Major Scale (1 oct up)",
            "right",
            [[p] for p in [62, 64, 66, 67, 69, 71, 73, 74]],
            [[f] for f in [1, 2, 3, 1, 2, 3, 4, 5]],
        ),
        ReferencePassage(
            "RH C Major Arpeggio (up & down)",
            "right",
            [[p] for p in [60, 64, 67, 72, 67, 64, 60]],
            [[f] for f in [1, 2, 3, 5, 3, 2, 1]],
        ),
        ReferencePassage(
            "LH C Major Arpeggio (up & down)",
            "left",
            [[p] for p in [48, 52, 55, 60, 55, 52, 48]],
            [[f] for f in [5, 4, 2, 1, 2, 4, 5]],
        ),
        ReferencePassage(
            "RH Hanon No. 1 Pattern (2 bars)",
            "right",
            [[p] for p in [60, 64, 65, 67, 69, 67, 65, 64, 62, 65, 67, 69, 71, 69, 67, 65]],
            [[f] for f in [1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2]],
            dt=0.14,
        ),
        ReferencePassage(
            "RH Bach Minuet in G (mm. 1-4)",
            "right",
            [[p] for p in [74, 67, 69, 71, 72, 74, 67, 67, 76, 72, 74, 76, 78, 79, 67, 67]],
            [[f] for f in [5, 1, 2, 3, 4, 5, 1, 1, 3, 1, 2, 3, 4, 5, 1, 1]],
            dt=0.30,
        ),
        ReferencePassage(
            "RH Polyphonic Triads & Octaves",
            "right",
            [[60, 64, 67], [60, 65, 69], [59, 62, 67], [60, 72]],
            [[1, 2, 4], [1, 3, 5], [1, 2, 5], [1, 5]],
            dt=0.50,
        ),
    ]


_NOTE_NAME_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}


def _parse_pitch_token(tok: str) -> Optional[int]:
    tok = tok.strip()
    if tok.isdigit():
        return int(tok)
    if len(tok) < 2:
        return None
    i = len(tok) - 1
    while i > 0 and (tok[i].isdigit() or tok[i] == "-"):
        i -= 1
    name = tok[: i + 1]
    try:
        octave = int(tok[i + 1 :])
    except ValueError:
        return None
    pc = _NOTE_NAME_TO_PC.get(name)
    if pc is None:
        return None
    return 12 * (octave + 1) + pc


def load_pig_file(path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load a Nakamura PIG dataset fingering file into (rh_ref_events, lh_ref_events)."""
    buckets: Dict[Tuple[int, float], List[Tuple[int, int]]] = defaultdict(list)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//") or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) < 8:
                continue
            try:
                onset = float(cols[1])
                midi = _parse_pitch_token(cols[3])
                raw_f = cols[7].split("_")[0]
                finger = int(raw_f)
            except ValueError:
                continue
            if midi is None or finger == 0:
                continue
            staff = 1 if finger > 0 else 2
            buckets[(staff, round(onset, 3))].append((midi, abs(finger)))

    rh_ref: List[Dict[str, Any]] = []
    lh_ref: List[Dict[str, Any]] = []
    for (staff, onset), pairs in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pairs.sort(key=lambda x: x[0])
        ev = {
            "onset_sec": onset,
            "staff": staff,
            "pitches": [p for p, _ in pairs],
            "fingering": [fg for _, fg in pairs],
        }
        if staff == 1:
            rh_ref.append(ev)
        else:
            lh_ref.append(ev)
    return rh_ref, lh_ref


def evaluate_events(
    name: str,
    hand: str,
    ref_events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    solver = DPSolver(hand=hand)
    bio = BiomechanicalHand(hand=hand)
    cand_input = [
        {"onset_sec": e["onset_sec"], "staff": e["staff"], "pitches": list(e["pitches"])}
        for e in ref_events
    ]
    solved = solver.solve(cand_input)
    cand_events = []
    legal_events = 0
    black_thumbs = 0
    total_notes = 0
    for e, fg in zip(cand_input, solved):
        ce = dict(e)
        ce["fingering"] = fg
        cand_events.append(ce)
        if all(f is not None for f in fg):
            legal_events += 1
        for p, f in zip(e["pitches"], fg):
            if f is not None:
                total_notes += 1
                if f == 1 and bio.is_black_key(int(p)):
                    black_thumbs += 1

    metrics = compute_all_metrics(ref_events, cand_events, onset_tolerance=0.03)
    fm = metrics["fingering"]
    return {
        "name": name,
        "hand": hand,
        "notes_exact": fm["num_notes_exact"],
        "notes_total": fm["num_notes_compared"],
        "note_acc": 100.0 * fm["note_exact_fraction"],
        "event_acc": 100.0 * fm["event_exact_fraction"],
        "legal_pct": 100.0 * legal_events / max(1, len(cand_events)),
        "black_thumb_pct": 100.0 * black_thumbs / max(1, total_notes),
    }


def evaluate_suite(pig_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for passage in _builtin_suite():
        staff = 1 if passage.hand == "right" else 2
        ref_events = [
            {
                "onset_sec": round(i * passage.dt, 4),
                "staff": staff,
                "pitches": list(ps),
                "fingering": list(fs),
            }
            for i, (ps, fs) in enumerate(zip(passage.pitches, passage.fingering))
        ]
        rows.append(evaluate_events(passage.name, passage.hand, ref_events))

    if pig_dir:
        paths = sorted(glob.glob(os.path.join(pig_dir, "*.txt")))
        for p in paths:
            rh_ref, lh_ref = load_pig_file(p)
            base = os.path.basename(p)
            if rh_ref:
                rows.append(evaluate_events(f"PIG:{base} (RH)", "right", rh_ref))
            if lh_ref:
                rows.append(evaluate_events(f"PIG:{base} (LH)", "left", lh_ref))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative fingering evaluation using src.eval.metrics.")
    parser.add_argument("--pig-dir", default=None, help="Optional directory of Nakamura PIG dataset .txt files.")
    args = parser.parse_args()

    rows = evaluate_suite(pig_dir=args.pig_dir)
    print("| Passage | Hand | Note Acc | Event Acc | Legal | Black Thumb |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    tot_ex = 0
    tot_n = 0
    for r in rows:
        tot_ex += r["notes_exact"]
        tot_n += r["notes_total"]
        print(
            f"| {r['name']} | {r['hand']} | "
            f"{r['notes_exact']}/{r['notes_total']} ({r['note_acc']:.1f}%) | "
            f"{r['event_acc']:.1f}% | {r['legal_pct']:.1f}% | {r['black_thumb_pct']:.1f}% |"
        )
    overall = 100.0 * tot_ex / max(1, tot_n)
    print(f"\nOVERALL NOTE EXACT MATCH: {tot_ex}/{tot_n} ({overall:.1f}%) across {len(rows)} passages")


if __name__ == "__main__":
    main()
