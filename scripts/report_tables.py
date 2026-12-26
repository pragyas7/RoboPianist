"""Render the README benchmark tables from the result JSONs in `outputs/`.

Every number in the README's benchmark tables comes from this script, so they can be checked
against (and regenerated from) the JSONs the benchmark commands write:

    python scripts/report_tables.py                # all sections that have results
    python scripts/report_tables.py --section dual-arm

Missing JSONs are skipped with a note instead of failing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Callable, Dict, List, Optional

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.paths import REPO_ROOT


def _load(rel: str) -> Optional[dict]:
    path = os.path.join(REPO_ROOT, rel)
    if not os.path.exists(path):
        print(f"*({rel} not found: run the benchmark that writes it)*\n")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _f(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{float(x):.{d}f}"


def _bold_if(text: str, cond: bool) -> str:
    return f"**{text}**" if cond else text


def conservatory() -> None:
    d = _load("outputs/conservatory_bench.json")
    if not d:
        return
    print("| Tier | Piece | Matched | Hit % | 20 Hz F1 (finger) | 20 Hz F1 (with pedal) | ±50 ms onset F1 | Strays | Median latency |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in d["pieces"]:
        hit = _bold_if(f"{p['pct']:.1f}%", p["matched"] == p["planned"])
        print(
            f"| {p['tier']} | {p['title']} | {p['matched']}/{p['planned']} | {hit} | "
            f"{_f(p['frame_f1'])} | {_f(p['sounding_f1'])} | {_f(p['onset_f1'])} | {p['strays']} | "
            f"{p['median_ms']:.0f} ms |"
        )
    pieces = d["pieces"]
    print(
        f"\n**Total ({len(pieces)} pieces):** {d['total_matched']:,}/{d['total_planned']:,} notes "
        f"({d['overall_hit_pct']:.2f}%, {sum(p['matched'] == p['planned'] for p in pieces)}/{len(pieces)} pieces at 100%), "
        f"mean 20 Hz F1 {_f(d['mean_frame_f1_20hz'])} finger-only / {_f(d['mean_sounding_f1_20hz'])} with pedal, "
        f"mean ±50 ms onset F1 {_f(d['mean_onset_f1_50ms'])}, {d['total_omitted']} omitted, "
        f"{d['total_strays']} strays, {sum(p.get('collisions', 0) for p in pieces)} palm collisions.\n"
    )
    leg = _load("outputs/legacy_bench.json")
    if leg:
        print(
            f"Legacy {len(leg['pieces'])}-piece suite (`--suite legacy`): {leg['total_matched']:,}/{leg['total_planned']:,} "
            f"({leg['overall_hit_pct']:.2f}%), 20 Hz F1 {_f(leg['mean_frame_f1_20hz'])}, "
            f"±50 ms onset F1 {_f(leg['mean_onset_f1_50ms'])}, {leg['total_omitted']} omitted, {leg['total_strays']} strays.\n"
        )


def full_length() -> None:
    d = _load("outputs/full_length_bench.json")
    if not d:
        return
    print("| Piece (full length) | Matched | Hit % | 20 Hz F1 (finger) | 20 Hz F1 (with pedal) | ±50 ms onset F1 | Strays | Median latency |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in d["pieces"]:
        print(
            f"| {p['title']} | {p['matched']:,}/{p['planned']:,} | {p['pct']:.1f}% | {_f(p['frame_f1'])} | "
            f"{_f(p['sounding_f1'])} | {_f(p['onset_f1'])} | {p['strays']} | {p['median_ms']:.0f} ms |"
        )
    print(
        f"\n**Total:** {d['total_matched']:,}/{d['total_planned']:,} notes ({d['overall_hit_pct']:.2f}%), "
        f"mean 20 Hz F1 {_f(d['mean_frame_f1_20hz'])} finger-only / {_f(d['mean_sounding_f1_20hz'])} with pedal, "
        f"±50 ms onset F1 {_f(d['mean_onset_f1_50ms'])}, {d['total_omitted']} omitted, {d['total_strays']} strays, "
        f"{sum(p.get('collisions', 0) for p in d['pieces'])} palm-contact steps.\n"
    )


def _dual_arm_table(rel: str, label: str) -> None:
    d = _load(rel)
    if not d:
        return
    print(f"| {label} | Matched | 20 Hz F1 | ±50 ms onset F1 | Strays | Wrist RMS R/L | Min wrist / elbow sep | Palm col. / limit viol. |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in d["pieces"]:
        print(
            f"| {p['title']} | {p['matched']}/{p['planned']} | {_f(p['frame_f1_20hz'])} | {_f(p['onset_f1_50ms'])} | "
            f"{p['strays']} | {p['rh_wrist_rms_mm']:.1f} / {p['lh_wrist_rms_mm']:.1f} mm | "
            f"{p['min_wrist_sep_mm']:.0f} / {p['min_elbow_sep_mm']:.0f} mm | "
            f"{p['palm_collisions']} / {p['joint_limit_violations']} |"
        )
    print(f"\n{_dual_arm_total(d)}\n")


def _dual_arm_total(d: dict) -> str:
    return (
        f"**Total:** {d['total_matched']}/{d['total_planned']} notes ({d['overall_hit_pct']:.2f}%), "
        f"mean 20 Hz F1 {_f(d['mean_frame_f1_20hz'])} (with pedal {_f(d.get('mean_pedal_f1_20hz'))}), "
        f"±50 ms onset F1 {_f(d['mean_onset_f1_50ms'])}, {d['total_strays']} strays, "
        f"{d['total_palm_collisions']} palm collisions, {d['total_joint_limit_violations']} joint-limit violations."
    )


def dual_arm() -> None:
    _dual_arm_table("outputs/dual_arm_bench.json", "62-DOF dual-arm (28 rad/s joints)")
    _dual_arm_table("outputs/dual_arm_kuka31_bench.json", "62-DOF dual-arm (KUKA iiwa 3.1 rad/s)")
    for rel, label in (
        ("outputs/dual_arm_tier3_bench.json", "10 pieces incl. 4 Tier 3 (prismatic keys)"),
        ("outputs/dual_arm_hinged_bench.json", "6 pieces on hinged keys"),
    ):
        d = _load(rel)
        if d:
            print(f"- {label}: {_dual_arm_total(d)}")
    print()


def dynamics() -> None:
    d = _load("outputs/dynamics_bench.json")
    if not d:
        return
    st = d["staircase"]
    print(
        f"Staircase ({len(st['steps'])} levels, white and black key): {st['matched']}/{st['total']} matched, "
        f"physical r = {_f(st['phys_pearson_r'])} (MAE {st['phys_vel_mae']:.1f}), "
        f"blended r = {_f(st['blended_pearson_r'])} (MAE {st['blended_vel_mae']:.1f}), "
        f"range {st['phys_vel_range']:.0f}/{st['score_vel_range']:.0f}.\n"
    )
    print("| Piece | Matched | Score velocity range | Physical r (MAE) | Blended r (MAE) | Pedal IoU |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in d["repertoire"]:
        print(
            f"| {r['title']} | {r['matched']}/{r['planned']} | {r['score_vel_range']:.0f} | "
            f"{_f(r['phys_pearson_r'])} ({r['phys_vel_mae']:.1f}) | {_f(r['blended_pearson_r'])} ({r['blended_vel_mae']:.1f}) | "
            f"{_f(r['pedal_iou'])} |"
        )
    n_r = d.get("num_pieces_with_r", len(d["repertoire"]))
    print(
        f"\n**Mean:** physical r {_f(d['mean_phys_pearson_r'])}, blended r {_f(d['mean_blended_pearson_r'])} "
        f"(over the {n_r} pieces whose score velocity varies), pedal IoU {_f(d['mean_pedal_iou'])}.\n"
    )


def fingering() -> None:
    runs = []
    ref = _load("outputs/fingering_bench.json")
    if not ref:
        return
    runs.append(ref)
    runs.extend(json.load(open(p)) for p in sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "fingering_bench_seed*.json"))))
    m = ref["mxl_human_heldout"]
    # legal_pct = share of events in which every note received a finger (wide chords can drop notes)
    print("| Held-out 30% suffix (human fingerings) | Notes | Symbolic DP | Neuro-symbolic DP (seed 0) | Events fully fingered |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for r in m["rows"]:
        print(
            f"| {r['name'].replace('.mxl', '')} | {r['notes_total']} | {r['symbolic_exact']} | "
            f"{r['neuro_symbolic_exact']} | {r['legal_pct']:.1f}% |"
        )
    print(f"| **Total** | {m['notes_total']} | {m['symbolic_exact']} ({m['symbolic_acc']:.1f}%) | "
          f"{m['neuro_symbolic_exact']} ({m['neuro_symbolic_acc']:.1f}%) | |")
    if len(runs) > 1:
        ns = [r["mxl_human_heldout"]["neuro_symbolic_exact"] for r in runs]
        cv = [r["conservatory_5fold_cv"]["neuro_symbolic_exact"] for r in runs]
        c = ref["conservatory_5fold_cv"]
        print(
            f"\nAcross {len(runs)} training seeds: held-out {np.mean(ns):.1f}/{m['notes_total']} on average "
            f"(range {min(ns)}–{max(ns)}; symbolic DP {m['symbolic_exact']}); pattern-family-disjoint 5-fold CV on the "
            f"{c['num_passages']} built-in passages {np.mean(cv):.1f}/{c['notes_total']} (range {min(cv)}–{max(cv)}; "
            f"symbolic DP {c['symbolic_exact']}).\n"
        )


def tdmpc2() -> None:
    paths = sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "tactile_tdmpc2_bench_seed*.json")))
    if not paths:
        _load("outputs/tactile_tdmpc2_bench_seed0.json")
        return
    runs = [json.load(open(p)) for p in paths]
    n = len(runs)

    def agg(get: Callable[[dict], float], digits: int = 1) -> str:
        v = [float(get(r)) for r in runs]
        is_int = digits == 1 and all(x == int(x) for x in v)  # counts (hits, strays), not F1s
        rng = f"{int(min(v))}–{int(max(v))}" if is_int else f"{min(v):.{digits}f}–{max(v):.{digits}f}"
        if max(v) - min(v) < 1e-9:
            return f"{int(v[0])}" if is_int else f"{v[0]:.{digits}f}"
        return f"{np.mean(v):.{digits}f} ({rng})"

    pr = runs[0]["primary"]
    planned = pr["base"]["planned"]
    print(f"Primary regime (Revolutionary excerpt, +65% key stiffness, −45% actuator gain, +7 mm drift), {n} seeds, mean (min–max):\n")
    print("| Method | Hits / " + str(planned) + " | Strays | 20 Hz F1 | ±60 ms onset F1 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for key, label in (("base", "Nominal controller (action = 0)"), ("model_free_rl", "Model-free residual ES, same rollout budget"),
                       ("tdmpc2", "Tactile-context TD-MPC2, 6 adaptation rollouts")):
        print(
            f"| {label} | {agg(lambda r: r['primary'][key]['hits'])} | {agg(lambda r: r['primary'][key]['strays'])} | "
            f"{agg(lambda r: r['primary'][key]['frame_f1'], 3)} | {agg(lambda r: r['primary'][key]['onset_f1'], 3)} |"
        )
    if all("unseen_suite" in r for r in runs):
        print("\n| Held-out condition | Nominal hits | Adapted hits | Adapted strays | Nominal 20 Hz F1 | Adapted 20 Hz F1 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for i, u in enumerate(runs[0]["unseen_suite"]):
            pl = u["base"]["planned"]
            rng = "" if "in_pretraining_range" not in u else (
                " *(inside pretraining ranges)*" if u["in_pretraining_range"] else " **(outside pretraining ranges)**"
            )
            print(
                f"| {u['regime']}{rng} | {agg(lambda r: r['unseen_suite'][i]['base']['hits'])} / {pl} | "
                f"{agg(lambda r: r['unseen_suite'][i]['adapted']['hits'])} / {pl} | "
                f"{agg(lambda r: r['unseen_suite'][i]['adapted']['strays'])} | "
                f"{agg(lambda r: r['unseen_suite'][i]['base']['frame_f1'], 3)} | "
                f"{agg(lambda r: r['unseen_suite'][i]['adapted']['frame_f1'], 3)} |"
            )
    print()


FLOW_EMBODIMENTS = (("Gantry, prismatic keys", ""), ("Gantry, hinged keys", "_hinged"), ("62-DOF dual-arm", "_dual_arm"))


def flow_test() -> None:
    """The checkpoint's own split (2 training + 3 held-out pieces) on three embodiments, seed-averaged."""
    per_emb = []
    for label, suffix in FLOW_EMBODIMENTS:
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", f"flow_v2b_seed*_eval{suffix}.json")))]
        per_emb.append((label, runs))
    if not per_emb[0][1]:
        _load("outputs/flow_v2b_seed0_eval.json")
        return
    pieces = [(p["split"], p["title"]) for p in per_emb[0][1][0]["pieces"]]
    head = " | ".join(f"{label} ({len(runs)} seed{'s' if len(runs) != 1 else ''})" if runs else label for label, runs in per_emb)
    print(f"| Split | Piece | {head} | Dual-arm ±50 ms onset F1 |")
    print("| --- | --- | " + " | ".join("---:" for _ in per_emb) + " | ---: |")

    def mean_of(runs, title, key):
        vals = [p[key] for r in runs for p in r["pieces"] if p["title"] == title]
        return float(np.mean(vals)) if vals else None

    for split, title in pieces:
        held = "Unseen" in split
        cells = [_f(mean_of(runs, title, "frame_f1")) for _, runs in per_emb]
        onset = _f(mean_of(per_emb[2][1], title, "onset_f1"))
        name = "**Held out**" if held else "Training piece"
        print(f"| {name} | {title} | " + " | ".join(cells) + f" | {onset} |")
    means = []
    for _, runs in per_emb:
        vals = [r["mean_unseen_frame_f1"] for r in runs if r.get("mean_unseen_frame_f1") is not None]
        means.append(_f(float(np.mean(vals)) if vals else None))
    on_vals = [r["mean_unseen_onset_f1"] for r in per_emb[2][1] if r.get("mean_unseen_onset_f1") is not None]
    print("| **Mean of held-out pieces** | | " + " | ".join(f"**{m}**" for m in means) +
          f" | {_f(float(np.mean(on_vals)) if on_vals else None)} |")
    print()


def flow_heldout() -> None:
    from scripts.make_figures import flow_heldout_runs, flow_heldout_summary

    runs = flow_heldout_runs()
    if not runs:
        _load("outputs/flow_heldout_corpus_seed0.json")
        return
    h = flow_heldout_summary(runs)
    seeds = f", policy averaged over {h['n_seeds']} training seeds" if h["n_seeds"] > 1 else ""
    print(f"{h['n_works']} music21-corpus works absent from the training data, 20 s excerpts{seeds}; "
          "mean with bootstrap 95% CI over works:\n")
    print("| Player | Notes hit | 20 Hz F1 | ±50 ms onset F1 |")
    print("| --- | ---: | ---: | ---: |")
    print(f"| Classical controller | {h['ctrl_hit_pct']:.0f}% | {h['ctrl']:.3f} | {h['ctrl_onset']:.3f} |")
    spread = f"; seed means {h['seed_min']:.3f}–{h['seed_max']:.3f}" if h["n_seeds"] > 1 else ""
    print(f"| Flow policy (zero-shot) | {h['hit_pct']:.0f}% | {h['mean']:.3f} ({h['lo']:.3f}–{h['hi']:.3f}{spread}) | "
          f"{h['onset']:.3f} |")
    print()


ABLATION_LABELS = {
    "full": "Full system",
    "no_predictive": "No predictive fast-passage trigger",
    "no_lead_adaptation": "No online strike-lead adaptation",
    "no_shield": "No QP palm-separation shield",
    "no_hover": "No crossing hover",
    "no_bimanual_safety": "Neither shield nor hover",
    "no_chord_sharing": "No two-staff chord sharing",
    "no_chord_rolling": "No chord rolling",
}


def ablations() -> None:
    rows = []
    for name, label in ABLATION_LABELS.items():
        path = os.path.join(REPO_ROOT, "outputs", "ablations", f"{name}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                rows.append((label, json.load(f)))
    if not rows:
        _load("outputs/ablations/full.json")
        return
    print("| Configuration (16-piece suite) | Notes hit | Omitted | 20 Hz F1 | ±50 ms onset F1 | Strays | Palm-contact steps |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, d in rows:
        col = sum(p.get("collisions", 0) for p in d["pieces"])
        print(
            f"| {label} | {d['total_matched']:,}/{d['total_planned']:,} | {d['total_omitted']} | "
            f"{_f(d['mean_frame_f1_20hz'])} | {_f(d['mean_onset_f1_50ms'])} | {d['total_strays']} | {col:,} |"
        )
    dyn = _load("outputs/ablations/dynamics_no_velocity_calibration.json")
    ref = _load("outputs/dynamics_bench.json")
    if dyn and ref:
        print(
            f"\nOnline velocity calibration (`bench-dynamics`): repertoire physical r {_f(ref['mean_phys_pearson_r'])} "
            f"with, {_f(dyn['mean_phys_pearson_r'])} without; staircase r {_f(ref['staircase']['phys_pearson_r'])} "
            f"with, {_f(dyn['staircase']['phys_pearson_r'])} without."
        )
    print()


SECTIONS: Dict[str, Callable[[], None]] = {
    "conservatory": conservatory,
    "full-length": full_length,
    "dual-arm": dual_arm,
    "dynamics": dynamics,
    "fingering": fingering,
    "tdmpc2": tdmpc2,
    "ablations": ablations,
    "flow-heldout": flow_heldout,
    "flow-test": flow_test,
}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render README benchmark tables from outputs/*.json.")
    parser.add_argument("--section", choices=sorted(SECTIONS), action="append", help="Only these sections.")
    args = parser.parse_args(argv)
    for name in args.section or list(SECTIONS):
        print(f"<!-- {name} -->\n")
        SECTIONS[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
