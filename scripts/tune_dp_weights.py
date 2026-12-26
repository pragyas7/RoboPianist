"""Coordinate-descent / random-search optimizer for Viterbi DP fingering weights.

Evaluates candidate cost parameters in `src/fingering/heuristics.py` on a tuning split
(the 8 extended-only passages of `scripts/eval_fingering.py`, plus the optional `--pig-dir`
Nakamura PIG corpus), keeps the highest-agreement set that maintains 100% Shadow Hand
biomechanical legality, and reports the 12-passage core pedagogy suite as a held-out check.
The tuned weights are printed, not written back.

Usage:
    PYTHONPATH=. python scripts/tune_dp_weights.py --trials 20
    PYTHONPATH=. python scripts/tune_dp_weights.py --pig-dir /path/to/PIG/FingeringFiles
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional, Set

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import src.fingering.heuristics as H
from scripts.eval_fingering import _builtin_suite, evaluate_suite


def _core_passage_names() -> Set[str]:
    return {p.name for p in _builtin_suite(extended=False)}


def _score_suite(pig_dir: Optional[str] = None, split: str = "tune") -> Dict[str, float]:
    """Score the DP on the tuning split (the 8 extended-only passages, plus PIG if given) or on
    the held-out 12-passage core pedagogy suite the README reports (`split="core"`)."""
    core = _core_passage_names()
    if split == "core":
        rows = [r for r in evaluate_suite(extended=False) if r["name"] in core]
    else:
        rows = [r for r in evaluate_suite(pig_dir=pig_dir, extended=True) if r["name"] not in core]
    tot_ex = sum(r["notes_exact"] for r in rows)
    tot_n = sum(r["notes_total"] for r in rows)
    legal_min = min(r["legal_pct"] for r in rows) if rows else 0.0
    bt_mean = float(np.mean([r["black_thumb_pct"] for r in rows])) if rows else 0.0
    return {
        "note_acc": 100.0 * tot_ex / max(1, tot_n),
        "notes_exact": tot_ex,
        "notes_total": tot_n,
        "legal_min": legal_min,
        "black_thumb_pct": bt_mean,
    }


def tune_weights(
    trials: int = 24,
    pig_dir: Optional[str] = None,
    seed: int = 7,
) -> Dict[str, float]:
    """Optimize DP heuristic penalty weights without degrading legality."""
    orig_bias = dict(H.FINGER_BIAS)
    orig_cross = dict(H.THUMB_CROSS_COST)
    base = _score_suite(pig_dir=pig_dir)
    print(
        f"[tune_dp] Baseline: {base['notes_exact']}/{base['notes_total']} "
        f"({base['note_acc']:.2f}%), legal_min={base['legal_min']:.1f}%, "
        f"black_thumb={base['black_thumb_pct']:.2f}%"
    )

    best_bias = dict(orig_bias)
    best_cross = dict(orig_cross)
    best_metrics = dict(base)
    rng = np.random.default_rng(seed)

    for tr in range(1, trials + 1):
        cand_bias = dict(best_bias)
        cand_cross = dict(best_cross)
        for f in (1, 2, 3, 4, 5):
            if rng.random() < 0.5:
                cand_bias[f] = round(float(np.clip(best_bias[f] + rng.normal(0.0, 0.04), 0.0, 0.5)), 4)
        for f in (2, 3, 4, 5):
            if rng.random() < 0.5:
                cand_cross[f] = round(float(np.clip(best_cross[f] * np.exp(rng.normal(0.0, 0.2)), 0.3, 4.0)), 4)
        H.FINGER_BIAS.update(cand_bias)
        H.THUMB_CROSS_COST.update(cand_cross)
        m = _score_suite(pig_dir=pig_dir)
        min_legal_req = 100.0 if pig_dir is None else max(0.0, base["legal_min"] - 0.1)
        if m["legal_min"] >= min_legal_req and (
            m["note_acc"] > best_metrics["note_acc"] + 1e-6
            or (
                abs(m["note_acc"] - best_metrics["note_acc"]) <= 1e-6
                and m["black_thumb_pct"] < best_metrics["black_thumb_pct"] - 1e-6
            )
        ):
            best_bias = dict(cand_bias)
            best_cross = dict(cand_cross)
            best_metrics = dict(m)
            print(
                f"[tune_dp] trial {tr:02d}: IMPROVED -> "
                f"{m['notes_exact']}/{m['notes_total']} ({m['note_acc']:.2f}%) | "
                f"bias={best_bias} cross={best_cross}"
            )

    # Restore original module globals (non-destructive unless caller writes them)
    H.FINGER_BIAS.update(orig_bias)
    H.THUMB_CROSS_COST.update(orig_cross)

    print(
        f"[tune_dp] Best on tuning split: {best_metrics['notes_exact']}/{best_metrics['notes_total']} "
        f"({best_metrics['note_acc']:.2f}%) | bias={best_bias} cross={best_cross}"
    )
    # Report the held-out core suite under the best weights (then restore the originals)
    core_base = _score_suite(split="core")
    H.FINGER_BIAS.update(best_bias)
    H.THUMB_CROSS_COST.update(best_cross)
    core_best = _score_suite(split="core")
    H.FINGER_BIAS.update(orig_bias)
    H.THUMB_CROSS_COST.update(orig_cross)
    print(
        f"[tune_dp] Held-out core suite: {core_base['notes_exact']}/{core_base['notes_total']} "
        f"({core_base['note_acc']:.2f}%) with current weights -> {core_best['notes_exact']}/"
        f"{core_best['notes_total']} ({core_best['note_acc']:.2f}%) with best weights"
    )
    best_metrics["core_heldout_note_acc"] = core_best["note_acc"]
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize Viterbi DP fingering weights.")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--pig-dir", default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    tune_weights(trials=args.trials, pig_dir=args.pig_dir, seed=args.seed)


if __name__ == "__main__":
    main()
