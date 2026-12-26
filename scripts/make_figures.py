"""Paper figures from the result JSONs in outputs/ (written to docs/paper/figures/).

    python scripts/make_figures.py

Figures: per-piece benchmark, ablation forest plot (paired bootstrap CIs over pieces), zero-shot
controller-vs-policy scatter, and adaptation per condition with per-seed points.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from typing import List, Sequence, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.paths import REPO_ROOT  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, "docs", "paper", "figures")
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def _load(rel: str):
    path = os.path.join(REPO_ROOT, rel)
    if not os.path.exists(path):
        print(f"skip: {rel} not found")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flow_heldout_runs() -> List[dict]:
    """Per-seed held-out evaluations of the retrained policy (falls back to the single legacy run)."""
    paths = sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "flow_heldout_corpus_seed*.json")))
    if not paths:
        paths = [p for p in [os.path.join(REPO_ROOT, "outputs", "flow_heldout_corpus.json")] if os.path.exists(p)]
    return [json.load(open(p)) for p in paths]


def flow_heldout_summary(runs: List[dict]) -> dict:
    """Seed-averaged per-work F1 with a bootstrap CI over works, and the across-seed range of the mean."""
    titles = [p["title"] for p in runs[0]["pieces"]]
    per = {t: [] for t in titles}
    per_on = {t: [] for t in titles}
    hits = planned = 0
    for r in runs:
        for p in r["pieces"]:
            if p["title"] in per:
                per[p["title"]].append(p["flow"]["frame_f1"])
                per_on[p["title"]].append(p["flow"]["onset_f1"])
                hits += p["flow"]["matched"]
                planned += p["planned"]
    common = [t for t in titles if len(per[t]) == len(runs)]
    work_mean = [float(np.mean(per[t])) for t in common]
    mean, lo, hi = paired_bootstrap(work_mean)
    seed_means = [float(np.mean([p["flow"]["frame_f1"] for p in r["pieces"] if p["title"] in common])) for r in runs]
    ctrl = {p["title"]: p["controller"] for p in runs[0]["pieces"]}
    return {
        "n_works": len(common), "n_seeds": len(runs), "mean": mean, "lo": lo, "hi": hi,
        "seed_min": min(seed_means), "seed_max": max(seed_means),
        "onset": float(np.mean([np.mean(per_on[t]) for t in common])),
        "hit_pct": 100.0 * hits / max(1, planned),
        "ctrl": float(np.mean([ctrl[t]["frame_f1"] for t in common])),
        "ctrl_onset": float(np.mean([ctrl[t]["onset_f1"] for t in common])),
        "ctrl_hit_pct": 100.0 * sum(ctrl[t]["matched"] for t in common)
        / max(1, sum(p["planned"] for p in runs[0]["pieces"] if p["title"] in common)),
        "points": [(ctrl[t]["frame_f1"], float(np.mean(per[t]))) for t in common],
    }


def paired_bootstrap(deltas: Sequence[float], n: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean of paired per-piece differences with a bootstrap 95% CI over pieces."""
    d = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _save(fig, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"wrote {name}.pdf")


SHORT = {
    "Bach WTC I Prelude No. 1 (BWV 846)": "Bach, Prelude BWV 846",
    "Bach Minuet in G (BWV Anh. 114)": "Bach, Minuet in G",
    "Mozart Sonata in C (K. 545, mvt 1)": "Mozart, K. 545",
    "Beethoven Fur Elise (WoO 59)": "Beethoven, Für Elise",
    "RoboPianist Official: Twinkle (Rousseau)": "Twinkle (RoboPianist)",
    "RoboPianist Official: Nocturne Op.9/2": "Chopin, Nocturne 9/2 (RoboPianist)",
    "Beethoven Moonlight Sonata (mvt 1)": "Beethoven, Moonlight",
    "Mozart Rondo alla Turca (K. 331)": "Mozart, Rondo alla Turca",
    "Debussy Clair de Lune": "Debussy, Clair de lune",
    "Scott Joplin Maple Leaf Rag (stride)": "Joplin, Maple Leaf Rag",
    "Liszt Liebestraum No. 3": "Liszt, Liebestraum",
    "Chopin Ballade No. 1 in G minor": "Chopin, Ballade No. 1",
    "Chopin Revolutionary Etude Op. 10/12": "Chopin, Revolutionary",
    "Chopin Winter Wind Op. 25/11 (storm)": "Chopin, Winter Wind",
    "Liszt La Campanella (Paganini No. 3)": "Liszt, La Campanella",
    "Tchaikovsky/Pletnev Pas de Deux (3-st)": "Tchaikovsky, Pas de deux",
}


def fig_per_piece() -> None:
    d = _load("outputs/conservatory_bench.json")
    if not d:
        return
    pieces = d["pieces"][::-1]
    y = np.arange(len(pieces))
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    h = 0.36
    ax.barh(y + h / 2, [p["onset_f1"] for p in pieces], height=h, color=BLUE, label="Onset F1 (±50 ms)")
    ax.barh(y - h / 2, [p["frame_f1"] for p in pieces], height=h, color=ORANGE, label="Frame F1 (20 Hz)")
    ax.set_yticks(y, [SHORT.get(p["title"], p["title"]) for p in pieces])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.2)
    _save(fig, "per_piece")


ABLATIONS = [
    ("no_predictive", "No predictive trigger"),
    ("no_lead_adaptation", "No strike-lead adaptation"),
    ("no_hover", "No crossing hover"),
    ("no_shield", "No QP shield"),
    ("no_bimanual_safety", "No shield, no hover"),
    ("no_chord_sharing", "No chord sharing"),
    ("no_chord_rolling", "No chord rolling"),
]


def ablation_deltas(metric: str) -> List[Tuple[str, float, float, float]]:
    full = _load("outputs/ablations/full.json")
    if not full:
        return []
    ref = {p["title"]: p for p in full["pieces"]}
    rows = []
    for name, label in ABLATIONS:
        d = _load(f"outputs/ablations/{name}.json")
        if not d:
            continue
        deltas = [p[metric] - ref[p["title"]][metric] for p in d["pieces"] if p["title"] in ref and metric in p]
        if deltas:
            rows.append((label, *paired_bootstrap(deltas)))
    return rows


def fig_ablations() -> None:
    metrics = [("onset_f1", "Δ onset F1 vs full system"), ("raw_onset_f1", "Δ onset F1 vs written score")]
    panels = [(m, t, ablation_deltas(m)) for m, t in metrics]
    panels = [p for p in panels if p[2]]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) / 1.4, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (_, title, rows) in zip(axes, panels):
        y = np.arange(len(rows))[::-1]
        means = [r[1] for r in rows]
        lo = [r[1] - r[2] for r in rows]
        hi = [r[3] - r[1] for r in rows]
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.errorbar(means, y, xerr=[lo, hi], fmt="o", color=BLUE, ms=4, lw=1.2, capsize=0)
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    fig.text(0.5, -0.04, "Mean paired per-piece difference over 16 pieces, bootstrap 95% CI", ha="center",
             color=INK_2, fontsize=7)
    _save(fig, "ablations")


def fig_zero_shot() -> None:
    runs = flow_heldout_runs()
    if not runs:
        return
    h = flow_heldout_summary(runs)
    x = [a for a, _ in h["points"]]
    y = [b for _, b in h["points"]]
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.plot([0.3, 1.0], [0.3, 1.0], color=GRAY, lw=1, ls="--")
    ax.scatter(x, y, s=18, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("Classical controller, frame F1")
    ax.set_ylabel("Flow policy (zero-shot), frame F1")
    seeds = f", mean of {h['n_seeds']} seeds" if h["n_seeds"] > 1 else ""
    ax.text(0.98, 0.33, f"{h['n_works']} held-out works{seeds}", ha="right", va="bottom", color=INK_2, fontsize=7)
    ax.text(0.62, 0.66, "y = x", color=INK_2, fontsize=7, rotation=45)
    _save(fig, "zero_shot")


def adaptation_conditions(runs: List[dict]) -> List[Tuple[dict, List[dict]]]:
    """(condition, per-seed entries) matched by name, so runs with different suites can be mixed."""
    ref = max(runs, key=lambda r: len(r.get("unseen_suite", [])))
    out = []
    for u in ref.get("unseen_suite", []):
        per_seed = [v for r in runs for v in r.get("unseen_suite", []) if v["regime"] == u["regime"]]
        out.append((u, per_seed))
    return out


def _condition_label(u: dict) -> str:
    """Short, distinct label for an adaptation condition from its true physics parameters."""
    k = u.get("true_params", {})
    piece = "Twinkle" if "Twinkle" in u["regime"] else ("Bach" if "Bach" in u["regime"] else "Revolutionary")
    parts = []
    if abs(k.get("key_stiff_scale", 1.0) - 1.0) > 1e-6:
        parts.append(f"stiff ×{k['key_stiff_scale']:g}")
    if abs(k.get("act_gain_scale", 1.0) - 1.0) > 1e-6:
        parts.append(f"gain ×{k['act_gain_scale']:g}")
    if abs(k.get("key_damp_scale", 1.0) - 1.0) > 1e-6:
        parts.append(f"damp ×{k['key_damp_scale']:g}")
    rh, lh = 1000 * k.get("rh_drift_m", 0.0), 1000 * k.get("lh_drift_m", 0.0)
    parts.append(f"drift {rh:+g} mm" if abs(rh - lh) < 1e-6 else f"drift {rh:+g}/{lh:+g} mm")
    tag = "" if u.get("in_pretraining_range", True) else " (out of range)"
    return f"{piece}: {', '.join(parts)}{tag}"


def fig_adaptation() -> None:
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "tactile_tdmpc2_bench_seed*.json")))]
    if not runs:
        print("skip: no TD-MPC2 results")
        return
    labels: List[str] = ["Revolutionary: stiff ×1.65, gain ×0.55, drift +7 mm (primary)"]
    base: List[float] = [runs[0]["primary"]["base"]["hits"] / runs[0]["primary"]["base"]["planned"]]
    adapted: List[List[float]] = [[r["primary"]["tdmpc2"]["hits"] / r["primary"]["tdmpc2"]["planned"] for r in runs]]
    es: List[List[float]] = [[r["primary"]["model_free_rl"]["hits"] / r["primary"]["model_free_rl"]["planned"] for r in runs]]
    for u, per_seed in adaptation_conditions(runs):
        labels.append(_condition_label(u))
        base.append(u["base"]["hits"] / u["base"]["planned"])
        adapted.append([v["adapted"]["hits"] / v["adapted"]["planned"] for v in per_seed])
        es.append([])
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(4.2, 0.3 * len(labels) + 0.9))
    for yi, b, a, e in zip(y, base, adapted, es):
        ax.plot([b, np.mean(a)], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.scatter([b], [yi], s=22, color=GRAY, zorder=2)
        ax.scatter(a, [yi] * len(a), s=12, color=BLUE, alpha=0.6, zorder=3, edgecolor="none")
        ax.scatter([np.mean(a)], [yi], s=30, color=BLUE, zorder=4, edgecolor="white", linewidth=0.8)
        if e:
            ax.scatter([np.mean(e)], [yi], s=22, marker="D", color=ORANGE, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Fraction of notes hit")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", ls="", color=GRAY, ms=4, label="Nominal controller"),
        Line2D([], [], marker="D", ls="", color=ORANGE, ms=4, label="Model-free ES"),
        Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label=f"TD-MPC2, mean of {len(runs)} seeds (dots: seeds)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False)
    _save(fig, "adaptation")


def write_numbers(path: str) -> None:
    """LaTeX macros for every number the paper quotes, computed from the result JSONs."""
    m: dict = {}

    def put(name: str, value) -> None:
        m[name] = value

    def fmt_count(a: int, b: int) -> str:
        return f"{a:,}/{b:,}".replace(",", "{,}")

    c = _load("outputs/conservatory_bench.json")
    if c:
        put("consHit", fmt_count(c["total_matched"], c["total_planned"]))
        put("consPct", f"{c['overall_hit_pct']:.1f}")
        put("consFrame", f"{c['mean_frame_f1_20hz']:.3f}")
        put("consPedal", f"{c['mean_sounding_f1_20hz']:.3f}")
        put("consOnset", f"{c['mean_onset_f1_50ms']:.3f}")
        put("consStrays", str(c["total_strays"]))
        put("consFull", str(sum(p["matched"] == p["planned"] for p in c["pieces"])))
        if "mean_raw_frame_f1_20hz" in c:
            put("consRawFrame", f"{c['mean_raw_frame_f1_20hz']:.3f}")
            put("consRawOnset", f"{c['mean_raw_onset_f1_50ms']:.3f}")
    f = _load("outputs/full_length_bench.json")
    if f:
        put("fullHit", fmt_count(f["total_matched"], f["total_planned"]))
        put("fullPct", f"{f['overall_hit_pct']:.1f}")
        put("fullFrame", f"{f['mean_frame_f1_20hz']:.3f}")
        put("fullPedal", f"{f['mean_sounding_f1_20hz']:.3f}")
        put("fullOnset", f"{f['mean_onset_f1_50ms']:.3f}")
        put("fullStrays", str(f["total_strays"]))
        put("fullNotes", f"{f['total_planned']:,}".replace(",", "{,}"))
    for key, rel in (("da", "dual_arm_bench"), ("kuka", "dual_arm_kuka31_bench"), ("tier", "dual_arm_tier3_bench"),
                     ("hinged", "dual_arm_hinged_bench")):
        d = _load(f"outputs/{rel}.json")
        if d:
            put(f"{key}Pct", f"{d['overall_hit_pct']:.1f}")
            put(f"{key}Hit", fmt_count(d["total_matched"], d["total_planned"]))
            put(f"{key}Frame", f"{d['mean_frame_f1_20hz']:.3f}")
            put(f"{key}Onset", f"{d['mean_onset_f1_50ms']:.3f}")
            put(f"{key}Strays", str(d["total_strays"]))
    abl = {}
    for name in ("full", "no_shield", "no_hover", "no_bimanual_safety", "no_chord_sharing", "no_chord_rolling",
                 "no_predictive", "no_lead_adaptation"):
        d = _load(f"outputs/ablations/{name}.json")
        if d:
            abl[name] = d
    words = {"no_shield": "NoShield", "no_hover": "NoHover", "no_bimanual_safety": "NoSafety",
             "no_chord_sharing": "NoSharing", "no_chord_rolling": "NoRolling", "no_predictive": "NoPredictive",
             "no_lead_adaptation": "NoLead", "full": "Full"}
    for name, d in abl.items():
        w = words[name]
        put(f"abl{w}Contacts", f"{sum(p.get('collisions', 0) for p in d['pieces']):,}".replace(",", "{,}"))
        put(f"abl{w}Frame", f"{d['mean_frame_f1_20hz']:.3f}")
        put(f"abl{w}Onset", f"{d['mean_onset_f1_50ms']:.3f}")
        put(f"abl{w}Omitted", str(d["total_omitted"]))
        if "mean_raw_frame_f1_20hz" in d:
            put(f"abl{w}RawFrame", f"{d['mean_raw_frame_f1_20hz']:.3f}")
            put(f"abl{w}RawOnset", f"{d['mean_raw_onset_f1_50ms']:.3f}")
    if "full" in abl and "no_predictive" in abl:
        get = lambda d, t: next(p for p in d["pieces"] if t in p["title"])  # noqa: E731
        put("predRevOn", f"{get(abl['full'], 'Revolutionary')['onset_f1']:.3f}")
        put("predRevOff", f"{get(abl['no_predictive'], 'Revolutionary')['onset_f1']:.3f}")
    hr = flow_heldout_runs()
    if hr:
        h = flow_heldout_summary(hr)
        put("heldN", str(h["n_works"]))
        put("heldSeeds", str(h["n_seeds"]))
        put("heldFlow", f"{h['mean']:.3f}")
        put("heldFlowLo", f"{h['lo']:.3f}")
        put("heldFlowHi", f"{h['hi']:.3f}")
        put("heldSeedMin", f"{h['seed_min']:.3f}")
        put("heldSeedMax", f"{h['seed_max']:.3f}")
        put("heldFlowOnset", f"{h['onset']:.3f}")
        put("heldCtrl", f"{h['ctrl']:.3f}")
        put("heldCtrlOnset", f"{h['ctrl_onset']:.3f}")
        put("heldFlowHitPct", f"{h['hit_pct']:.0f}")
        put("heldCtrlHitPct", f"{h['ctrl_hit_pct']:.0f}")
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "tactile_tdmpc2_bench_seed*.json")))]
    if runs:
        pr = [r["primary"] for r in runs]
        put("wmSeeds", str(len(runs)))
        put("wmPlanned", str(pr[0]["base"]["planned"]))
        put("wmBase", str(pr[0]["base"]["hits"]))
        put("wmES", f"{np.mean([p['model_free_rl']['hits'] for p in pr]):.1f}")
        put("wmMean", f"{np.mean([p['tdmpc2']['hits'] for p in pr]):.1f}")
        put("wmMin", str(min(p["tdmpc2"]["hits"] for p in pr)))
        put("wmMax", str(max(p["tdmpc2"]["hits"] for p in pr)))
        names = "ABCDEFGH"
        for i, (u, per_seed) in enumerate(adaptation_conditions(runs)):
            a = [v["adapted"]["hits"] for v in per_seed]
            put(f"wmCond{names[i]}Base", str(u["base"]["hits"]))
            put(f"wmCond{names[i]}Mean", f"{np.mean(a):.1f}")
            put(f"wmCond{names[i]}Planned", str(u["base"]["planned"]))
            put(f"wmCond{names[i]}Seeds", str(len(a)))
    dy = _load("outputs/dynamics_bench.json")
    if dy:
        put("dynStair", f"{dy['staircase']['phys_pearson_r']:.3f}")
        put("dynRep", f"{dy['mean_phys_pearson_r']:.2f}")
    fg = [json.load(open(p)) for p in [os.path.join(REPO_ROOT, "outputs", "fingering_bench.json")] +
          sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", "fingering_bench_seed*.json"))) if os.path.exists(p)]
    if fg:
        ho = fg[0]["mxl_human_heldout"]
        put("fgNotes", str(ho["notes_total"]))
        put("fgSym", str(ho["symbolic_exact"]))
        put("fgNeural", f"{np.mean([r['mxl_human_heldout']['neuro_symbolic_exact'] for r in fg]):.1f}")
        put("fgSeeds", str(len(fg)))
        put("fgCvSym", str(fg[0]["conservatory_5fold_cv"]["symbolic_exact"]))
        put("fgCvNeural", f"{np.mean([r['conservatory_5fold_cv']['neuro_symbolic_exact'] for r in fg]):.1f}")
        put("fgCvNotes", str(fg[0]["conservatory_5fold_cv"]["notes_total"]))
    for key, suffix in (("Prismatic", ""), ("Hinged", "_hinged"), ("Dual", "_dual_arm")):
        vals = [json.load(open(p))["mean_unseen_frame_f1"]
                for p in sorted(glob.glob(os.path.join(REPO_ROOT, "outputs", f"flow_v2b_seed*_eval{suffix}.json")))]
        if vals:
            put(f"flowTest{key}", f"{np.mean(vals):.3f}")
            put(f"flowTest{key}Seeds", str(len(vals)))
    # Macros the paper uses whose results may not exist yet: a visible placeholder, not a build error
    expected = ["consRawFrame", "consRawOnset", "ablFullRawFrame", "ablNoRollingRawFrame"]
    for name in expected:
        m.setdefault(name, "\\textbf{??}")
    lines = ["% Generated by scripts/make_figures.py from outputs/*.json. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(m)} macros -> {path}")


def main() -> int:
    write_numbers(os.path.join(REPO_ROOT, "docs", "paper", "numbers.tex"))
    fig_per_piece()
    fig_ablations()
    fig_zero_shot()
    fig_adaptation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
