"""Quantitative fingering evaluation harness powered by `src.eval.metrics`.

Evaluates `DPSolver` (symbolic Biomechanical DP or Neuro-Symbolic DP with `--neural-model`) against:
  1. Built-in curated ground-truth suite of 20 conservatory pedagogy passages (RH & LH)
     with canonical pianist fingerings (scales, chromatic, arpeggios, Hanon, Alberti, Bach, Mozart, Beethoven).
  2. Real published human-pianist MusicXML `<fingering>` editions (`--mxl-dir`, e.g. Chopin
     Revolutionary Étude's 374 human annotations + Burgmüller Arabesque in `data/raw/`).
  3. Full Nakamura Piano Fingering (PIG v1.2) dataset (`--pig-dir`) with official multi-annotator
     metrics (`M_gen`, `M_high`, `M_soft`, `M_rec`) and literature baseline comparison table
     (Nakamura FHMM, DeepFingering BiLSTM, ArGNN).

Usage:
    PYTHONPATH=. python scripts/eval_fingering.py
    PYTHONPATH=. python scripts/eval_fingering.py --mxl-dir data/raw --neural-model outputs/neural_fingering.pt
    PYTHONPATH=. python scripts/eval_fingering.py --pig-dir /path/to/PianoFingeringDataset_v1.2
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.eval.metrics import (
    PUBLISHED_PIG_BASELINES,
    compute_pig_multi_annotator_metrics,
)
from src.fingering.constraints import BiomechanicalHand
from src.fingering.dp_solver import DPSolver
from src.fingering.neural_scorer import NeuralTransitionScorer


@dataclass
class ReferencePassage:
    name: str
    hand: str  # "right" or "left"
    pitches: List[List[int]]
    fingering: List[List[int]]
    dt: float = 0.25


def _builtin_suite(extended: bool = False) -> List[ReferencePassage]:
    """Canonical piano-pedagogy ground-truth fingerings (12 core, or 20 extended RH & LH passages)."""
    core = [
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
    if not extended:
        return core
    return core + [
        # Extended conservatory repertoire & idiomatic patterns (RH & LH)
        ReferencePassage(
            "RH A Harmonic Minor Scale (1 oct up)",
            "right",
            [[p] for p in [69, 71, 72, 74, 76, 77, 80, 81]],
            [[f] for f in [1, 2, 3, 1, 2, 3, 4, 5]],
        ),
        ReferencePassage(
            "LH G Major Scale (1 oct up)",
            "left",
            [[p] for p in [43, 45, 47, 48, 50, 52, 54, 55]],
            [[f] for f in [5, 4, 3, 2, 1, 3, 2, 1]],
        ),
        ReferencePassage(
            "RH Chromatic Scale (C4-C5)",
            "right",
            [[p] for p in [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72]],
            [[f] for f in [1, 3, 1, 3, 1, 2, 3, 1, 3, 1, 3, 1, 2]],
            dt=0.14,
        ),
        ReferencePassage(
            "LH Chromatic Scale (C3-C4)",
            "left",
            [[p] for p in [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60]],
            [[f] for f in [1, 3, 1, 3, 2, 1, 3, 1, 3, 1, 3, 2, 1]],
            dt=0.14,
        ),
        ReferencePassage(
            "LH Mozart K. 545 Alberti Bass (mm. 1-2)",
            "left",
            [[p] for p in [48, 55, 52, 55, 48, 55, 52, 55, 50, 55, 53, 55, 48, 55, 52, 55]],
            [[f] for f in [5, 1, 3, 1, 5, 1, 3, 1, 4, 1, 2, 1, 5, 1, 3, 1]],
            dt=0.18,
        ),
        ReferencePassage(
            "RH Mozart K. 545 Opening Melody",
            "right",
            [[p] for p in [72, 76, 79, 71, 72, 74, 72, 69, 67, 72, 71, 72, 74, 72]],
            [[f] for f in [1, 3, 5, 1, 2, 3, 2, 1, 1, 4, 3, 4, 5, 4]],
            dt=0.28,
        ),
        ReferencePassage(
            "RH Beethoven Fur Elise Motif",
            "right",
            [[p] for p in [76, 75, 76, 75, 76, 71, 74, 72, 69]],
            [[f] for f in [5, 4, 5, 4, 5, 2, 4, 3, 1]],
            dt=0.22,
        ),
        ReferencePassage(
            "LH Cadential Triads & Octaves",
            "left",
            [[48, 52, 55], [48, 53, 57], [47, 50, 55], [36, 48]],
            [[5, 3, 1], [5, 2, 1], [5, 3, 1], [5, 1]],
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


def discover_pig_files(pig_dir: str) -> List[str]:
    """Auto-discover PIG `.txt` files in `<pig_dir>` or `<pig_dir>/FingeringFiles`."""
    candidates = sorted(glob.glob(os.path.join(pig_dir, "*.txt")))
    sub = os.path.join(pig_dir, "FingeringFiles")
    if os.path.isdir(sub):
        candidates.extend(sorted(glob.glob(os.path.join(sub, "*.txt"))))
    # Exclude non-fingering metadata files like List.txt / README.txt
    out = [
        p for p in dict.fromkeys(candidates)
        if os.path.basename(p).lower() not in ("list.txt", "readme.txt", "license.txt")
    ]
    return out


def _pig_piece_id(path: str) -> str:
    """Extract canonical piece ID (`001` from `001-1_fingering.txt`) to group multiple pianists."""
    base = os.path.basename(path)
    m = re.match(r"^(\d+)(?:[-_]\d+)?", base)
    return m.group(1) if m else os.path.splitext(base)[0]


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


def load_musicxml_fingerings(
    path: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Extract full-context RH & LH events with real human `<fingering>` annotations from MusicXML.

    Uses the full multi-tempo timeline (`_build_tempo_map`), skips tie continuations, and aligns
    chord-level or per-note `<fingering>` tags accurately to their exact MIDI pitches.
    Unannotated notes receive `None` in `fingering` so `DPSolver` solves the authentic surrounding
    score while evaluation compares strictly against human-annotated notes.
    """
    import warnings
    import music21 as m21
    from src.ingest.parse_musicxml import (
        _build_tempo_map,
        _infer_part_staff,
        _infer_staff,
        _is_attack,
        _offset_to_seconds,
        _part_prefix,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = m21.converter.parse(path)

    tempo_segments = _build_tempo_map(score)
    buckets: Dict[Tuple[int, float], Dict[int, Optional[int]]] = defaultdict(dict)
    n_annotated = 0

    def _extract_fgs(obj: Any) -> List[int]:
        return [
            int(str(a.fingerNumber).strip())
            for a in (getattr(obj, "articulations", None) or [])
            if isinstance(a, m21.articulations.Fingering)
            and str(getattr(a, "fingerNumber", "")).strip() in ("1", "2", "3", "4", "5")
        ]

    parts = list(score.parts) if score.parts else [score]
    num_parts = len(parts)
    prefix_counts: Dict[str, int] = defaultdict(int)
    for part in parts:
        prefix_counts[_part_prefix(part)] += 1
    for p_idx, part in enumerate(parts):
        part_staff = (
            _infer_part_staff(part, p_idx, num_parts, staves_in_part=prefix_counts[_part_prefix(part)])
            if isinstance(part, m21.stream.Part)
            else None
        )
        for el in part.recurse().notes:
            # Grace notes are ornaments with no rhythmic onset of their own; bucketing them at the
            # main note's offset would turn them into a fake chord.
            if float(el.duration.quarterLength) <= 0.0 or getattr(el.duration, "isGrace", False):
                continue
            try:
                off = float(el.getOffsetInHierarchy(part))
            except Exception:
                continue
            onset_sec = round(_offset_to_seconds(off, tempo_segments), 3)

            if isinstance(el, m21.note.Note):
                if not _is_attack(el):
                    continue
                midi = int(el.pitch.midi)
                staff_raw = _infer_staff(el, midi, part_staff=part_staff)
                staff = 1 if (staff_raw == 1 or (staff_raw == 0 and midi >= 60)) else 2
                fgs = _extract_fgs(el)
                fg_val = fgs[0] if fgs else None
                prev = buckets[(staff, onset_sec)].get(midi)
                if fg_val is not None or prev is None:
                    if fg_val is not None and prev is None:
                        n_annotated += 1
                    buckets[(staff, onset_sec)][midi] = fg_val
            elif isinstance(el, m21.chord.Chord):
                all_notes = list(el.notes)
                chord_notes = [cn for cn in all_notes if _is_attack(cn)]
                if not chord_notes:
                    continue
                # Prefer per-note fingerings attached directly to each chord note. A chord-level list
                # is only unambiguous when it has one finger per notated note (tied-over notes
                # included): music21 does not record which note a partial list belongs to, so those
                # notes stay unannotated.
                all_fgs = _extract_fgs(el)
                if len(all_fgs) == len(all_notes):
                    chord_fgs = [fg for cn, fg in zip(all_notes, all_fgs) if _is_attack(cn)]
                else:
                    chord_fgs = []
                per_note_fgs = [_extract_fgs(cn) for cn in chord_notes]
                has_per_note = any(per_note_fgs)
                for idx_m, cn in enumerate(chord_notes):
                    midi = int(cn.pitch.midi)
                    staff_raw = _infer_staff(cn, midi, part_staff=part_staff)
                    staff = 1 if (staff_raw == 1 or (staff_raw == 0 and midi >= 60)) else 2
                    if has_per_note:
                        fg_val = per_note_fgs[idx_m][0] if per_note_fgs[idx_m] else None
                    else:
                        fg_val = chord_fgs[idx_m] if idx_m < len(chord_fgs) else None
                    prev = buckets[(staff, onset_sec)].get(midi)
                    if fg_val is not None or prev is None:
                        if fg_val is not None and prev is None:
                            n_annotated += 1
                        buckets[(staff, onset_sec)][midi] = fg_val

    rh_ref: List[Dict[str, Any]] = []
    lh_ref: List[Dict[str, Any]] = []
    for (staff, onset_sec), pmap in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        pairs = sorted(pmap.items(), key=lambda x: x[0])
        ev = {
            "onset_sec": onset_sec,
            "staff": staff,
            "pitches": [p for p, _ in pairs],
            "fingering": [fg for _, fg in pairs],
        }
        if staff == 1:
            rh_ref.append(ev)
        else:
            lh_ref.append(ev)
    return rh_ref, lh_ref, n_annotated


def evaluate_events(
    name: str,
    hand: str,
    ref_events: List[Dict[str, Any]],
    neural_scorer: Optional[NeuralTransitionScorer] = None,
    neural_weight: float = 1.0,
) -> Dict[str, Any]:
    solver = DPSolver(hand=hand, neural_scorer=neural_scorer, neural_weight=neural_weight)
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

    # Compare strictly on positions where ref_events has non-None ground-truth fingers
    notes_compared = 0
    notes_exact = 0
    events_compared = 0
    events_exact = 0
    for re_ev, ce_ev in zip(ref_events, cand_events):
        rf = re_ev.get("fingering") or []
        cf = ce_ev.get("fingering") or []
        L = min(len(rf), len(cf))
        annot_pos = [i for i in range(L) if rf[i] is not None]
        if not annot_pos:
            continue
        events_compared += 1
        ev_ok = True
        for i in annot_pos:
            notes_compared += 1
            if cf[i] is not None and int(cf[i]) == int(rf[i]):
                notes_exact += 1
            else:
                ev_ok = False
        if ev_ok:
            events_exact += 1

    return {
        "name": name,
        "hand": hand,
        "notes_exact": notes_exact,
        "notes_total": notes_compared,
        "note_acc": 100.0 * notes_exact / max(1, notes_compared),
        "event_acc": 100.0 * events_exact / max(1, events_compared),
        "legal_pct": 100.0 * legal_events / max(1, len(cand_events)),
        "black_thumb_pct": 100.0 * black_thumbs / max(1, total_notes),
    }


def evaluate_pig_corpus(
    pig_dir: str,
    neural_scorer: Optional[NeuralTransitionScorer] = None,
    neural_weight: float = 1.0,
) -> Dict[str, Any]:
    """Run full official Nakamura PIG multi-annotator evaluation (`M_gen, M_high, M_soft, M_rec`)."""
    paths = discover_pig_files(pig_dir)
    if not paths:
        return {"num_pieces": 0, "num_files": 0, "rows": []}

    grouped: Dict[str, List[str]] = defaultdict(list)
    for p in paths:
        grouped[_pig_piece_id(p)].append(p)

    m_gen_w = m_high_w = m_soft_w = m_rec_w = 0.0
    tot_notes = 0
    legal_events = 0
    tot_events = 0
    bt_notes = 0
    tot_solved_notes = 0
    rows: List[Dict[str, Any]] = []

    for pid, p_files in sorted(grouped.items()):
        for hand, staff_idx in (("right", 0), ("left", 1)):
            ann_event_lists = []
            for pf in p_files:
                rh_e, lh_e = load_pig_file(pf)
                evs = rh_e if staff_idx == 0 else lh_e
                if evs:
                    ann_event_lists.append(evs)
            if not ann_event_lists:
                continue

            # Use first annotator's event stream as canonical score input and align other annotators
            base_evs = ann_event_lists[0]
            solver = DPSolver(hand=hand, neural_scorer=neural_scorer, neural_weight=neural_weight)
            bio = BiomechanicalHand(hand=hand)
            cand_in = [
                {"onset_sec": e["onset_sec"], "staff": e["staff"], "pitches": list(e["pitches"])}
                for e in base_evs
            ]
            solved = solver.solve(cand_in)

            pred_flat: List[Optional[int]] = []
            for e, fg in zip(cand_in, solved):
                tot_events += 1
                if all(f is not None for f in fg):
                    legal_events += 1
                for p, f in zip(e["pitches"], fg):
                    pred_flat.append(f)
                    if f is not None:
                        tot_solved_notes += 1
                        if f == 1 and bio.is_black_key(int(p)):
                            bt_notes += 1

            # Flatten each human annotator aligned to base_evs by (onset, pitch)
            gt_seqs: List[List[Optional[int]]] = []
            for ann_evs in ann_event_lists:
                lookup: Dict[Tuple[int, int], int] = {}
                for ae in ann_evs:
                    t_bin = int(round(float(ae["onset_sec"]) * 25.0))
                    for p, f in zip(ae["pitches"], ae["fingering"]):
                        if f is not None:
                            lookup[(t_bin, int(p))] = int(f)
                seq: List[Optional[int]] = []
                for e in base_evs:
                    t_bin = int(round(float(e["onset_sec"]) * 25.0))
                    for p in e["pitches"]:
                        val = lookup.get((t_bin, int(p)))
                        if val is None:
                            val = lookup.get((t_bin + 1, int(p))) or lookup.get((t_bin - 1, int(p)))
                        seq.append(val)
                gt_seqs.append(seq)

            pm = compute_pig_multi_annotator_metrics(pred_flat, gt_seqs)
            if pm.num_notes == 0:
                continue
            m_gen_w += pm.m_gen * pm.num_notes
            m_high_w += pm.m_high * pm.num_notes
            m_soft_w += pm.m_soft * pm.num_notes
            m_rec_w += pm.m_rec * pm.num_notes
            tot_notes += pm.num_notes
            rows.append(
                {
                    "piece_id": pid,
                    "hand": hand,
                    "annotators": pm.num_annotators,
                    "notes": pm.num_notes,
                    "m_gen": 100.0 * pm.m_gen,
                    "m_high": 100.0 * pm.m_high,
                    "m_soft": 100.0 * pm.m_soft,
                    "m_rec": 100.0 * pm.m_rec,
                }
            )

    denom = max(1, tot_notes)
    return {
        "num_pieces": len(grouped),
        "num_files": len(paths),
        "total_notes": tot_notes,
        "m_gen": 100.0 * (m_gen_w / denom),
        "m_high": 100.0 * (m_high_w / denom),
        "m_soft": 100.0 * (m_soft_w / denom),
        "m_rec": 100.0 * (m_rec_w / denom),
        "legal_pct": 100.0 * legal_events / max(1, tot_events),
        "black_thumb_pct": 100.0 * bt_notes / max(1, tot_solved_notes),
        "rows": rows,
    }


def evaluate_suite(
    pig_dir: Optional[str] = None,
    mxl_dir: Optional[str] = None,
    neural_scorer: Optional[NeuralTransitionScorer] = None,
    neural_weight: float = 1.0,
    extended: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for passage in _builtin_suite(extended=extended):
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
        rows.append(
            evaluate_events(
                passage.name,
                passage.hand,
                ref_events,
                neural_scorer=neural_scorer,
                neural_weight=neural_weight,
            )
        )

    if mxl_dir:
        mxl_paths = sorted(
            set(
                glob.glob(os.path.join(mxl_dir, "**", "*.mxl"), recursive=True)
                + glob.glob(os.path.join(mxl_dir, "**", "*.musicxml"), recursive=True)
            )
        )
        for p in mxl_paths:
            rh_e, lh_e, n_ann = load_musicxml_fingerings(p)
            if n_ann < 6:
                continue
            base = os.path.basename(p)
            if any(any(f is not None for f in e["fingering"]) for e in rh_e):
                r = evaluate_events(
                    f"MXL:{base} (RH)", "right", rh_e, neural_scorer=neural_scorer, neural_weight=neural_weight
                )
                if r["notes_total"] > 0:
                    rows.append(r)
            if any(any(f is not None for f in e["fingering"]) for e in lh_e):
                r = evaluate_events(
                    f"MXL:{base} (LH)", "left", lh_e, neural_scorer=neural_scorer, neural_weight=neural_weight
                )
                if r["notes_total"] > 0:
                    rows.append(r)

    if pig_dir:
        for p in discover_pig_files(pig_dir):
            base = os.path.basename(p)
            rh_e, lh_e = load_pig_file(p)
            if rh_e:
                rows.append(
                    evaluate_events(
                        f"PIG:{base} (RH)", "right", rh_e, neural_scorer=neural_scorer, neural_weight=neural_weight
                    )
                )
            if lh_e:
                rows.append(
                    evaluate_events(
                        f"PIG:{base} (LH)", "left", lh_e, neural_scorer=neural_scorer, neural_weight=neural_weight
                    )
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative fingering evaluation suite.")
    parser.add_argument("--pig-dir", default=None, help="Optional directory containing Nakamura PIG v1.2 .txt files.")
    parser.add_argument("--mxl-dir", default=None, help="Optional directory of MusicXML scores with human <fingering> tags.")
    parser.add_argument("--neural-model", default=None, help="Optional trained NeuralTransitionScorer checkpoint (.pt/.npz).")
    parser.add_argument("--neural-weight", type=float, default=0.8, help="Blending weight for neural transition energy.")
    parser.add_argument("--extended", action="store_true", help="Include 8 additional chromatic/Alberti/Mozart/Beethoven passages.")
    args = parser.parse_args()

    scorer = NeuralTransitionScorer.load(args.neural_model) if args.neural_model else None
    rows = evaluate_suite(
        pig_dir=None,  # PIG multi-annotator suite is summarized separately below
        mxl_dir=args.mxl_dir,
        neural_scorer=scorer,
        neural_weight=args.neural_weight,
        extended=args.extended,
    )
    print("| Passage | Hand | Exact Notes | Note Acc | Event Acc | Legal | Black Thumb |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    tot_ex = 0
    tot_n = 0
    for r in rows:
        tot_ex += r["notes_exact"]
        tot_n += r["notes_total"]
        print(
            f"| {r['name']} | {r['hand']} | {r['notes_exact']}/{r['notes_total']} | "
            f"{r['note_acc']:.1f}% | {r['event_acc']:.1f}% | "
            f"{r['legal_pct']:.1f}% | {r['black_thumb_pct']:.1f}% |"
        )
    overall = 100.0 * tot_ex / max(1, tot_n)
    mean_legal = sum(r["legal_pct"] for r in rows) / max(1, len(rows))
    mean_bt = sum(r["black_thumb_pct"] for r in rows) / max(1, len(rows))
    mode = f"Neuro-Symbolic DP ({os.path.basename(args.neural_model)}, w={args.neural_weight})" if scorer else "Symbolic Biomechanical DP"
    print(
        f"\nOVERALL [{mode}] ({len(rows)} passages): {tot_ex}/{tot_n} exact notes ({overall:.2f}%), "
        f"mean legality={mean_legal:.1f}%, mean thumb-on-black={mean_bt:.2f}%"
    )

    if args.pig_dir:
        pig_res = evaluate_pig_corpus(args.pig_dir, neural_scorer=scorer, neural_weight=args.neural_weight)
        print(
            f"\n=== Official Nakamura PIG Dataset Benchmark "
            f"({pig_res['num_pieces']} pieces, {pig_res['num_files']} annotator files, {pig_res['total_notes']} notes) ==="
        )
        print("| Method | M_gen | M_high | M_soft | M_rec | Legal |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for b in PUBLISHED_PIG_BASELINES:
            mh = f"{b['m_high']:.1f}%" if b["m_high"] is not None else "—"
            ms = f"{b['m_soft']:.1f}%" if b["m_soft"] is not None else "—"
            mr = f"{b['m_rec']:.1f}%" if b["m_rec"] is not None else "—"
            print(f"| {b['method']} | {b['m_gen']:.1f}% | {mh} | {ms} | {mr} | — |")
        print(
            f"| **{mode} (Ours)** | **{pig_res['m_gen']:.1f}%** | **{pig_res['m_high']:.1f}%** | "
            f"**{pig_res['m_soft']:.1f}%** | **{pig_res['m_rec']:.1f}%** | **{pig_res['legal_pct']:.1f}%** |"
        )


if __name__ == "__main__":
    main()
