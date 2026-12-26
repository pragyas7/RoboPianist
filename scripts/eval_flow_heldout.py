"""Zero-shot evaluation of the flow policy on music21-corpus pieces absent from its training data.

The checkpoint's own held-out split has only 3 pieces. This script draws further pieces from
`music21.corpus` that do not appear in the training dataset (compared by corpus-relative path),
plays each excerpt with both the classical controller and the flow policy, and reports per-piece
results plus means with bootstrap 95% confidence intervals.

    python scripts/eval_flow_heldout.py --count 30 --workers 6
    robopianist report --section flow-heldout
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.paths import REPO_ROOT

COMPOSERS = ("mozart", "beethoven", "haydn", "schumann", "bach")


def _corpus_key(path: str) -> str:
    """Path relative to the music21 corpus root (machine-independent)."""
    norm = path.replace(os.sep, "/")
    return norm.split("/corpus/", 1)[1] if "/corpus/" in norm else norm


# Corpus works that are the same music as a built-in score in data/raw (trained on under another path)
BUILTIN_ALIASES = ("mozart/k545", "mozart/k331")


def _work_key(path: str) -> str:
    """Corpus key without extension: the same movement as .krn and .mxl is one work."""
    return os.path.splitext(_corpus_key(path))[0]


def heldout_corpus_paths(dataset_path: str, count: int) -> List[str]:
    import music21 as m21

    data = np.load(dataset_path, mmap_mode="r")
    # Every dataset piece (train, validation and test) is excluded, compared as a musical work
    used = {_work_key(str(p)) for p in data["score_paths"]}
    picks: List[str] = []
    for comp in COMPOSERS:
        paths = sorted(
            str(p) for p in m21.corpus.getComposer(comp) if str(p).endswith((".mxl", ".xml", ".krn", ".mid"))
        )
        fresh: List[str] = []
        for p in paths:
            work = _work_key(p)
            if work in used or any(work.startswith(a) for a in BUILTIN_ALIASES):
                continue
            used.add(work)  # one file per work
            fresh.append(p)
        if comp == "bach":  # hundreds of chorales: take an even spread for what is left
            need = max(0, count - len(picks))
            if len(fresh) > need > 0:
                fresh = [fresh[i] for i in np.linspace(0, len(fresh) - 1, need, dtype=int)]
        picks.extend(fresh)
        if len(picks) >= count:
            break
    return picks[:count]


def _eval_piece(args) -> Optional[Dict[str, object]]:
    path, checkpoint, window_sec = args
    import torch

    torch.set_num_threads(1)
    from scripts.benchmark_ladder import LadderEntry, run_entry
    from scripts.train_flow_generalist import rollout_mirror_policy_in_mujoco
    from src.rl.flow_policy import ActionChunkFlowTransformer

    title = _corpus_key(path)
    entry = LadderEntry("Held-out corpus", title, path, "both", (0.0, window_sec))
    try:
        ctrl = run_entry(entry)
        pol = ActionChunkFlowTransformer.load(checkpoint, device="cpu")
        meta = getattr(pol, "meta", {}) or {}
        rm, _ = rollout_mirror_policy_in_mujoco(
            pol,
            entry,
            sample_hz=float(meta.get("sample_hz", 40.0)),
            exec_steps=1,
            temporal_ensemble=True,
            ensemble_k=1.2,
            drop_proprio=bool(meta.get("drop_proprio", False)),
            obs_version=str(meta.get("obs_version", "v2")),
        )
    except Exception as exc:  # unplayable score (e.g. no notes in range): report and skip
        return {"title": title, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "title": title,
        "planned": int(ctrl["planned"]),
        "controller": {
            "matched": int(ctrl["matched"]), "frame_f1": float(ctrl["frame_f1"]),
            "onset_f1": float(ctrl["onset_f1"]), "strays": int(ctrl["strays"]),
        },
        "flow": {
            "matched": int(rm["hits"]), "planned": int(rm["planned"]), "frame_f1": float(rm["frame_f1"]),
            "onset_f1": float(rm["onset_f1"]), "strays": int(rm["strays"]),
        },
    }


def bootstrap_ci(values: List[float], n: int = 10000, seed: int = 0) -> List[float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot flow-policy evaluation on held-out corpus pieces.")
    parser.add_argument("--checkpoint", default="outputs/flow_mirror_v2.pt")
    parser.add_argument("--dataset", default="outputs/mirror_v2_dataset.npz", help="The checkpoint's training dataset.")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--window", type=float, default=20.0, help="Excerpt length in seconds.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--json-out", default="outputs/flow_heldout_corpus.json")
    args = parser.parse_args(argv)

    paths = heldout_corpus_paths(os.path.join(REPO_ROOT, args.dataset), args.count)
    print(f"{len(paths)} held-out corpus pieces (absent from {args.dataset})", flush=True)
    ckpt = os.path.join(REPO_ROOT, args.checkpoint)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_eval_piece, [(p, ckpt, args.window) for p in paths]))
    ok = [r for r in rows if r and "error" not in r and r["planned"] > 0]
    for r in rows:
        if r and "error" in r:
            print(f"skipped {r['title']}: {r['error']}")
    summary: Dict[str, object] = {"checkpoint": args.checkpoint, "dataset": args.dataset,
                                  "window_sec": args.window, "num_pieces": len(ok), "pieces": ok}
    for who in ("controller", "flow"):
        f1 = [r[who]["frame_f1"] for r in ok]
        on = [r[who]["onset_f1"] for r in ok]
        summary[who] = {
            "mean_frame_f1": float(np.mean(f1)), "frame_f1_ci95": bootstrap_ci(f1),
            "mean_onset_f1": float(np.mean(on)), "onset_f1_ci95": bootstrap_ci(on),
            "total_matched": int(sum(r[who]["matched"] for r in ok)),
            "total_planned": int(sum(r["planned"] for r in ok)),
            "total_strays": int(sum(r[who]["strays"] for r in ok)),
        }
        print(f"{who}: frame F1 {summary[who]['mean_frame_f1']:.3f} {summary[who]['frame_f1_ci95']}, "
              f"onset F1 {summary[who]['mean_onset_f1']:.3f}, strays {summary[who]['total_strays']}")
    out = os.path.join(REPO_ROOT, args.json_out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
