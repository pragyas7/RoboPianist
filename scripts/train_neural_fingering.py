"""Train & benchmark the Z2-Canonical Neuro-Symbolic DP Fingering Scorer.

Compares Symbolic Biomechanical DP (`DPSolver`) against Neuro-Symbolic DP
(`DPSolver + NeuralTransitionScorer`) under strict zero-leakage held-out evaluation:
  1. When `--pig-dir` is provided (Nakamura PIG v1.2, 150 pieces):
     - Strict 80/20 piece-disjoint train/test split (no piece appears in both train and test).
     - Evaluates official Nakamura (2020) multi-annotator metrics `(M_gen, M_high, M_soft, M_rec)`
       on the unseen 20% test pieces alongside published literature baselines (Nakamura FHMM,
       DeepFingering BiLSTM, ArGNN).
  2. Built-in + MusicXML Human-Pianist Benchmark (`--mxl-dir data/raw`):
     - 5-fold passage-disjoint cross-validation across the 20-passage conservatory suite (RH & LH).
     - Strict chronological 70/30 held-out split on real published human-pianist `<fingering>`
       annotations in MusicXML editions (e.g., Chopin Revolutionary Étude's 374 annotations).
  3. Trains and saves a final deployable checkpoint (`outputs/neural_fingering.pt`) and JSON report.

Usage:
    PYTHONPATH=. python scripts/train_neural_fingering.py --mxl-dir data/raw --out outputs/neural_fingering.pt
    PYTHONPATH=. python scripts/train_neural_fingering.py --pig-dir /path/to/PianoFingeringDataset_v1.2 --out outputs/neural_fingering_pig.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.eval_fingering import (
    _builtin_suite,
    _pig_piece_id,
    discover_pig_files,
    evaluate_events,
    evaluate_pig_corpus,
    load_musicxml_fingerings,
    load_pig_file,
)
from src.eval.metrics import PUBLISHED_PIG_BASELINES
from src.fingering.neural_scorer import NeuralTransitionScorer


def _passage_to_events(passage) -> Tuple[str, List[Dict[str, Any]]]:
    staff = 1 if passage.hand == "right" else 2
    evs = [
        {
            "onset_sec": round(i * passage.dt, 4),
            "staff": staff,
            "pitches": list(ps),
            "fingering": list(fs),
        }
        for i, (ps, fs) in enumerate(zip(passage.pitches, passage.fingering))
    ]
    return passage.hand, evs


def _split_annotated_chronological(
    evs: List[Dict[str, Any]], train_frac: float = 0.70
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chronologically split an annotated score sequence into train prefix and unseen test suffix."""
    annot_idxs = [i for i, e in enumerate(evs) if any(f is not None for f in (e.get("fingering") or []))]
    if len(annot_idxs) < 8:
        return evs, []
    cut_rank = max(4, int(round(len(annot_idxs) * train_frac)))
    cut_idx = annot_idxs[min(cut_rank, len(annot_idxs) - 1)]
    return evs[:cut_idx], evs[cut_idx:]



def _passage_family(name: str) -> str:
    """Pattern family of a built-in passage. Transition features are pitch-invariant and mirror
    the LH onto the RH, so transposed or mirrored copies of a pattern are near-duplicates and
    must share a CV fold."""
    if "Chromatic" in name:
        return "chromatic"
    if "Scale" in name:
        return "diatonic_scale"
    if "Arpeggio" in name:
        return "arpeggio"
    if "Triads & Octaves" in name:
        return "triads_octaves"
    return name


def _family_folds(passages, n_folds: int) -> List[int]:
    """Assign whole pattern families to folds, largest first, balancing note counts."""
    families: Dict[str, List[int]] = {}
    for i, p in enumerate(passages):
        families.setdefault(_passage_family(p.name), []).append(i)
    fold_notes = [0] * n_folds
    fold_of = [0] * len(passages)
    size = lambda idxs: sum(len(passages[i].pitches) for i in idxs)
    for _, idxs in sorted(families.items(), key=lambda kv: (-size(kv[1]), kv[0])):
        fold = min(range(n_folds), key=lambda f: (fold_notes[f], f))
        for i in idxs:
            fold_of[i] = fold
        fold_notes[fold] += size(idxs)
    return fold_of

def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Z2 Neuro-Symbolic DP Fingering Scorer.")
    parser.add_argument("--pig-dir", default=None, help="Optional Nakamura PIG v1.2 directory.")
    parser.add_argument("--mxl-dir", default="data/raw", help="Directory of MusicXML scores with human <fingering> tags.")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight", type=float, default=0.85, help="Neural transition blending weight inside DPSolver.")
    # Regularization defaults selected ONLY on an inner chronological 70/30 split of the MusicXML
    # training prefixes (never on the held-out 30% suffix); see NeuralTransitionScorer.fit_sequences.
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--energy-scale", type=float, default=1.5, help="tanh clamp on neural energies (0 = off).")
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--bio-prior-weight", type=float, default=0.25)
    parser.add_argument("--val-frac", type=float, default=0.15, help="Per-sequence chronological early-stopping tail.")
    parser.add_argument("--seed", type=int, default=0, help="Offset added to every training seed (0 = reference run).")
    parser.add_argument("--out", default="outputs/neural_fingering.pt")
    parser.add_argument("--json-out", default="outputs/fingering_bench.json")
    args = parser.parse_args()

    def _new_scorer(seed: int) -> NeuralTransitionScorer:
        return NeuralTransitionScorer(dropout=args.dropout, energy_scale=args.energy_scale, seed=seed)

    def _fit(sc: NeuralTransitionScorer, seqs, seed: int) -> Dict[str, Any]:
        return sc.fit_sequences(
            seqs,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            bio_prior_weight=args.bio_prior_weight,
            val_frac=args.val_frac,
            seed=seed,
        )

    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "neural_weight": args.weight,
        "hparams": {
            "epochs": args.epochs,
            "lr": args.lr,
            "dropout": args.dropout,
            "energy_scale": args.energy_scale,
            "weight_decay": args.weight_decay,
            "bio_prior_weight": args.bio_prior_weight,
            "val_frac": args.val_frac,
        },
    }

    # ------------------------------------------------------------------
    # 1. 5-Fold Pattern-Family-Disjoint Cross-Validation on 20-Passage Suite
    # ------------------------------------------------------------------
    passages = _builtin_suite(extended=True)
    n_folds = 5
    sym_cv_ex = sym_cv_tot = 0
    ns_cv_ex = ns_cv_tot = 0
    ns_cv_legal: List[float] = []

    fold_of = _family_folds(passages, n_folds)
    for fold in range(n_folds):
        val_p = [p for i, p in enumerate(passages) if fold_of[i] == fold]
        trn_p = [p for i, p in enumerate(passages) if fold_of[i] != fold]
        trn_seqs = [_passage_to_events(p) for p in trn_p]
        sc_fold = _new_scorer(seed=7 + fold + args.seed)
        _fit(sc_fold, trn_seqs, seed=7 + fold + args.seed)
        for p in val_p:
            hand, ref_evs = _passage_to_events(p)
            r_sym = evaluate_events(p.name, hand, ref_evs)
            r_ns = evaluate_events(p.name, hand, ref_evs, neural_scorer=sc_fold, neural_weight=args.weight)
            sym_cv_ex += r_sym["notes_exact"]
            sym_cv_tot += r_sym["notes_total"]
            ns_cv_ex += r_ns["notes_exact"]
            ns_cv_tot += r_ns["notes_total"]
            ns_cv_legal.append(r_ns["legal_pct"])

    sym_cv_acc = 100.0 * sym_cv_ex / max(1, sym_cv_tot)
    ns_cv_acc = 100.0 * ns_cv_ex / max(1, ns_cv_tot)
    print(
        f"[5-Fold Pattern-Family-Disjoint Conservatory CV | 20 passages, {sym_cv_tot} notes]\n"
        f"  Symbolic Biomechanical DP : {sym_cv_ex}/{sym_cv_tot} ({sym_cv_acc:.2f}%), legality=100.0%\n"
        f"  Neuro-Symbolic DP (Z2)    : {ns_cv_ex}/{ns_cv_tot} ({ns_cv_acc:.2f}%), legality={np.mean(ns_cv_legal):.1f}%"
    )
    report["conservatory_5fold_cv"] = {
        "num_passages": len(passages),
        "notes_total": sym_cv_tot,
        "symbolic_exact": sym_cv_ex,
        "symbolic_acc": round(sym_cv_acc, 2),
        "neuro_symbolic_exact": ns_cv_ex,
        "neuro_symbolic_acc": round(ns_cv_acc, 2),
        "neuro_symbolic_legal_pct": round(float(np.mean(ns_cv_legal)), 2),
    }

    # ------------------------------------------------------------------
    # 2. Real Published MusicXML <fingering> Held-Out Chronological Split
    # ------------------------------------------------------------------
    mxl_train_seqs: List[Tuple[str, List[Dict[str, Any]]]] = []
    mxl_all_seqs: List[Tuple[str, List[Dict[str, Any]]]] = []
    mxl_test_items: List[Tuple[str, str, List[Dict[str, Any]]]] = []

    if args.mxl_dir and os.path.isdir(args.mxl_dir):
        mxl_paths = sorted(
            set(
                glob.glob(os.path.join(args.mxl_dir, "**", "*.mxl"), recursive=True)
                + glob.glob(os.path.join(args.mxl_dir, "**", "*.musicxml"), recursive=True)
            )
        )
        for p in mxl_paths:
            rh_e, lh_e, n_ann = load_musicxml_fingerings(p)
            if n_ann < 6:
                continue
            base = os.path.basename(p)
            for hand, evs in (("right", rh_e), ("left", lh_e)):
                if not any(any(f is not None for f in e["fingering"]) for e in evs):
                    continue
                mxl_all_seqs.append((hand, evs))
                tr_part, te_part = _split_annotated_chronological(evs, train_frac=0.70)
                if tr_part:
                    mxl_train_seqs.append((hand, tr_part))
                if te_part and any(any(f is not None for f in e["fingering"]) for e in te_part):
                    mxl_test_items.append((f"{base} ({hand[:1].upper()}H held-out 30%)", hand, te_part))

    if mxl_test_items:
        # Train Z2 scorer on conservatory suite + first 70% of annotated MusicXML scores
        sc_mxl = _new_scorer(seed=17 + args.seed)
        fit_st = _fit(sc_mxl, [_passage_to_events(p) for p in passages] + mxl_train_seqs, seed=17 + args.seed)
        mxl_sym_ex = mxl_sym_tot = mxl_ns_ex = mxl_ns_tot = 0
        mxl_rows: List[Dict[str, Any]] = []
        print("\n=== Real Published Human-Pianist MusicXML <fingering> Held-Out 30% Benchmark ===")
        print("| Unseen Score Suffix | Symbolic DP | Neuro-Symbolic DP (Z2) | Delta | Legal |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for label, hand, te_evs in mxl_test_items:
            rs = evaluate_events(label, hand, te_evs)
            rn = evaluate_events(label, hand, te_evs, neural_scorer=sc_mxl, neural_weight=args.weight)
            mxl_sym_ex += rs["notes_exact"]
            mxl_sym_tot += rs["notes_total"]
            mxl_ns_ex += rn["notes_exact"]
            mxl_ns_tot += rn["notes_total"]
            delta = rn["note_acc"] - rs["note_acc"]
            print(
                f"| {label} | {rs['notes_exact']}/{rs['notes_total']} ({rs['note_acc']:.1f}%) | "
                f"**{rn['notes_exact']}/{rn['notes_total']} ({rn['note_acc']:.1f}%)** | "
                f"{delta:+.1f}% | {rn['legal_pct']:.1f}% |"
            )
            mxl_rows.append(
                {
                    "name": label,
                    "hand": hand,
                    "notes_total": rs["notes_total"],
                    "symbolic_exact": rs["notes_exact"],
                    "symbolic_acc": round(rs["note_acc"], 2),
                    "neuro_symbolic_exact": rn["notes_exact"],
                    "neuro_symbolic_acc": round(rn["note_acc"], 2),
                    "legal_pct": round(rn["legal_pct"], 2),
                }
            )
        s_acc = 100.0 * mxl_sym_ex / max(1, mxl_sym_tot)
        n_acc = 100.0 * mxl_ns_ex / max(1, mxl_ns_tot)
        print(
            f"MXL HELD-OUT TOTAL: Symbolic={mxl_sym_ex}/{mxl_sym_tot} ({s_acc:.1f}%) -> "
            f"Neuro-Symbolic={mxl_ns_ex}/{mxl_ns_tot} ({n_acc:.1f}%, {n_acc - s_acc:+.1f}%), "
            f"train_ex={fit_st['num_examples']}, params={sc_mxl.num_parameters}"
        )
        report["mxl_human_heldout"] = {
            "notes_total": mxl_sym_tot,
            "symbolic_exact": mxl_sym_ex,
            "symbolic_acc": round(s_acc, 2),
            "neuro_symbolic_exact": mxl_ns_ex,
            "neuro_symbolic_acc": round(n_acc, 2),
            "rows": mxl_rows,
        }

    # ------------------------------------------------------------------
    # 3. Optional Official Nakamura PIG v1.2 Piece-Disjoint 80/20 Split
    # ------------------------------------------------------------------
    pig_train_seqs: List[Tuple[str, List[Dict[str, Any]]]] = []
    if args.pig_dir and os.path.isdir(args.pig_dir):
        pig_files = discover_pig_files(args.pig_dir)
        by_pid: Dict[str, List[str]] = defaultdict(list)
        for pf in pig_files:
            by_pid[_pig_piece_id(pf)].append(pf)
        pids = sorted(by_pid.keys())
        n_tr = max(1, int(round(0.80 * len(pids))))
        tr_pids = set(pids[:n_tr])
        te_pids = set(pids[n_tr:])

        for pid in sorted(tr_pids):
            for pf in by_pid[pid]:
                rh_e, lh_e = load_pig_file(pf)
                if rh_e:
                    pig_train_seqs.append(("right", rh_e))
                if lh_e:
                    pig_train_seqs.append(("left", lh_e))

        sc_pig = _new_scorer(seed=23 + args.seed)
        pig_fit = _fit(sc_pig, pig_train_seqs, seed=23 + args.seed)

        # Evaluate both Symbolic DP and Neuro-Symbolic DP on the held-out 20% PIG pieces
        import tempfile
        import shutil

        with tempfile.TemporaryDirectory() as td:
            for pid in sorted(te_pids):
                for pf in by_pid[pid]:
                    shutil.copy2(pf, os.path.join(td, os.path.basename(pf)))
            pig_sym = evaluate_pig_corpus(td)
            pig_ns = evaluate_pig_corpus(td, neural_scorer=sc_pig, neural_weight=args.weight)

        print(
            f"\n=== Nakamura PIG v1.2 Unseen 20% Test Split "
            f"({pig_ns['num_pieces']} held-out pieces, {pig_ns['total_notes']} notes) ==="
        )
        print("| Method | M_gen | M_high | M_soft | M_rec | Legal |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for b in PUBLISHED_PIG_BASELINES:
            mh = f"{b['m_high']:.1f}%" if b["m_high"] is not None else "—"
            ms = f"{b['m_soft']:.1f}%" if b["m_soft"] is not None else "—"
            mr = f"{b['m_rec']:.1f}%" if b["m_rec"] is not None else "—"
            print(f"| {b['method']} | {b['m_gen']:.1f}% | {mh} | {ms} | {mr} | — |")
        print(
            f"| Symbolic Biomechanical DP (Ours) | {pig_sym['m_gen']:.1f}% | {pig_sym['m_high']:.1f}% | "
            f"{pig_sym['m_soft']:.1f}% | {pig_sym['m_rec']:.1f}% | {pig_sym['legal_pct']:.1f}% |"
        )
        print(
            f"| **Neuro-Symbolic DP + Z2 Neural Scorer (Ours)** | **{pig_ns['m_gen']:.1f}%** | "
            f"**{pig_ns['m_high']:.1f}%** | **{pig_ns['m_soft']:.1f}%** | **{pig_ns['m_rec']:.1f}%** | "
            f"**{pig_ns['legal_pct']:.1f}%** |"
        )
        report["pig_test_20pct"] = {"symbolic": pig_sym, "neuro_symbolic": pig_ns, "fit": pig_fit}

    # ------------------------------------------------------------------
    # 4. Fit & Save Final Deployable Checkpoint on Full Available Corpus
    # ------------------------------------------------------------------
    full_seqs = [_passage_to_events(p) for p in passages] + mxl_all_seqs + pig_train_seqs
    final_scorer = _new_scorer(seed=42 + args.seed)
    final_stats = _fit(final_scorer, full_seqs, seed=42 + args.seed)
    final_scorer.save(args.out)
    wall = time.perf_counter() - t0
    print(
        f"\nSaved Z2 NeuralTransitionScorer ({final_scorer.num_parameters} params, "
        f"{final_stats['num_examples']} transitions, top1={final_stats['train_top1']:.1f}%) "
        f"-> {args.out} ({wall:.1f}s)"
    )

    report["final_model"] = {
        "path": args.out,
        "num_parameters": final_scorer.num_parameters,
        "fit": final_stats,
        "wall_sec": round(wall, 1),
    }
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved JSON report -> {args.json_out}")


if __name__ == "__main__":
    main()
