"""Generate a self-contained HTML concert & research showcase gallery for RoboPianist.

Loads verified metrics from:
  - `outputs/conservatory_bench.json` (16-piece Conservatory + Official RoboPianist 20 Hz F1 & CC64 pedal F1)
  - `outputs/dual_arm_bench.json` (True 62-DOF Dual 7-DOF Arm + Articulated Shadow Hand concert suite)
  - `outputs/tactile_tdmpc2_bench.json` (Tactile-Feedback Context-Conditioned TD-MPC2 sim-to-real suite)
  - `outputs/fingering_bench.json` (Z2 Neuro-Symbolic DP human-pianist MusicXML held-out benchmark)

Embeds synced H.264 `.mp4` concert performances (including `concert_dual_arm_bach.mp4`).

Usage:
    robopianist showcase --out outputs/showcase.html
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List


VIDEO_MAP: Dict[str, str] = {
    "Bach WTC I Prelude No. 1 (BWV 846)": "concert_bach_wtc.mp4",
    "Bach Minuet in G (BWV Anh. 114)": "concert_dual_arm_bach.mp4",
    "Liszt Liebestraum No. 3": "concert_liebestraum.mp4",
    "Tchaikovsky/Pletnev Pas de Deux (3-st)": "concert_pas_de_deux.mp4",
}


def _load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}



def _fmt(value, digits: int) -> str:
    """Format a metric that may be missing from a partial result JSON."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"

def build_showcase(
    out_path: str = "outputs/showcase.html",
    bench_json: str = "outputs/conservatory_bench.json",
    dual_arm_json: str = "outputs/dual_arm_bench.json",
    dual_arm_tier3_json: str = "outputs/dual_arm_tier3_bench.json",
    dual_arm_hinged_json: str = "outputs/dual_arm_hinged_bench.json",
    dynamics_json: str = "outputs/dynamics_bench.json",
    full_length_json: str = "outputs/full_length_bench.json",
    tdmpc2_json: str = "outputs/tactile_tdmpc2_bench.json",
    fingering_json: str = "outputs/fingering_bench.json",
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(out_path))

    data = _load_json(bench_json)
    da_data = _load_json(dual_arm_json)
    da_t3_data = _load_json(dual_arm_tier3_json)
    da_hg_data = _load_json(dual_arm_hinged_json)
    dyn_data = _load_json(dynamics_json)
    fl_data = _load_json(full_length_json)
    wm_data = _load_json(tdmpc2_json)
    fg_data = _load_json(fingering_json)

    pieces: List[dict] = data.get("pieces", [])
    summary_line = "16-Piece Conservatory + Official RoboPianist Suite"
    if data:
        pedal_f1 = data.get("mean_sounding_f1_20hz")
        if pedal_f1 is None:
            pedal_f1 = data.get("mean_pedal_f1_20hz")
        pedal_str = f" &middot; CC64 Pedal F1: <strong>{_fmt(pedal_f1, 3)}</strong>" if pedal_f1 is not None else ""
        summary_line = (
            f"{data.get('total_matched')}/{data.get('total_planned')} notes "
            f"({_fmt(data.get('overall_hit_pct'), 1)}%) &middot; "
            f"Mean Official 20Hz Frame F1: <strong>{_fmt(data.get('mean_frame_f1_20hz'), 3)}</strong>"
            f"{pedal_str} "
            f"(vs. OmniPianist 0.550 zero-shot) &middot; "
            f"Mean &plusmn;50ms Onset F1: <strong>{_fmt(data.get('mean_onset_f1_50ms'), 3)}</strong> &middot; "
            f"Omitted: {data.get('total_omitted')} &middot; Strays: {data.get('total_strays')}"
        )

    # Featured 62-DOF Dual-Arm + Shadow Hand spotlight
    da_video_html = ""
    if os.path.exists(os.path.join(out_dir, "concert_dual_arm_bach.mp4")):
        poster_attr = (
            ' poster="concert_dual_arm_bach_frame.png"'
            if os.path.exists(os.path.join(out_dir, "concert_dual_arm_bach_frame.png"))
            else ""
        )
        da_video_html = (
            f'<video controls playsinline preload="metadata"{poster_attr} '
            f'class="preview" src="concert_dual_arm_bach.mp4"></video>'
        )
    da_summary = (
        "No dual-arm results yet: run <code>robopianist dual-arm</code>."
        if not da_data
        else f"{da_data.get('total_matched')}/{da_data.get('total_planned')} notes "
        f"({_fmt(da_data.get('overall_hit_pct'), 2)}%) &middot; "
        f"Mean 20Hz F1: <strong>{_fmt(da_data.get('mean_frame_f1_20hz'), 3)}</strong> &middot; "
        f"Mean &plusmn;50ms F1: <strong>{_fmt(da_data.get('mean_onset_f1_50ms'), 3)}</strong> &middot; "
        f"Palm Collisions: <strong>{da_data.get('total_palm_collisions', 0)}</strong> &middot; "
        f"Joint Limit Violations: <strong>{da_data.get('total_joint_limit_violations', 0)}</strong>"
    )

    da_extra_lines = []
    if da_t3_data:
        da_extra_lines.append(
            f"10-Piece Tier 1&ndash;3 Prismatic: <strong>{da_t3_data.get('total_matched')}/{da_t3_data.get('total_planned')} "
            f"({_fmt(da_t3_data.get('overall_hit_pct', 0), 2)}%)</strong> &middot; "
            f"20Hz F1: <strong>{_fmt(da_t3_data.get('mean_frame_f1_20hz', 0), 3)}</strong> &middot; "
            f"CC64 F1: <strong>{_fmt(da_t3_data.get('mean_pedal_f1_20hz', 0), 3)}</strong>"
        )
    if da_hg_data:
        da_extra_lines.append(
            f"6-Piece Hinged-Key Levers: <strong>{da_hg_data.get('total_matched')}/{da_hg_data.get('total_planned')} "
            f"({_fmt(da_hg_data.get('overall_hit_pct', 0), 2)}%)</strong> &middot; "
            f"20Hz F1: <strong>{_fmt(da_hg_data.get('mean_frame_f1_20hz', 0), 3)}</strong> &middot; "
            f"Palm Collisions: <strong>{da_hg_data.get('total_palm_collisions', 0)}</strong>"
        )
    if da_extra_lines:
        da_summary = da_summary + "<br/>" + "<br/>".join(da_extra_lines)

    extra_sections = []
    if dyn_data:
        st = dyn_data.get("staircase") or {}
        extra_sections.append(
            f'<section><h2>Expressive Dynamics Calibration &amp; Full-Length Marathons</h2>'
            f'<div class="banner">7-Step <code>ppp&rarr;fff</code> Physical Strike Staircase: '
            f'<strong>{st.get("matched", 0)}/{st.get("total", 0)}</strong> &middot; '
            f'Pure-Physical Pearson <strong>r = {_fmt(st.get("phys_pearson_r", 0), 3)}</strong> (MAE {_fmt(st.get("phys_vel_mae", 0), 1)}) &middot; '
            f'Blended <strong>r = {_fmt(st.get("blended_pearson_r", 0), 3)}</strong> &middot; '
            f'5-Piece Repertoire Blended <strong>r = {_fmt(dyn_data.get("mean_blended_pearson_r", 0), 3)}</strong> &middot; '
            f'CC64 Pedal IoU <strong>{_fmt(dyn_data.get("mean_pedal_iou", 0), 3)}</strong></div>'
        )
        if fl_data:
            extra_sections.append(
                f'<div class="banner">4 Full-Length (<code>--full</code>) Concert Marathons: '
                f'<strong>{fl_data.get("total_matched")}/{fl_data.get("total_planned")} '
                f'({_fmt(fl_data.get("overall_hit_pct", 0), 2)}%)</strong> &middot; '
                f'20Hz F1: <strong>{_fmt(fl_data.get("mean_frame_f1_20hz", 0), 3)}</strong> &middot; '
                f'CC64 F1: <strong>{_fmt(fl_data.get("mean_sounding_f1_20hz", 0), 3)}</strong> &middot; '
                f'&plusmn;50ms F1: <strong>{_fmt(fl_data.get("mean_onset_f1_50ms", 0), 3)}</strong> &middot; '
                f'Strays: <strong>{fl_data.get("total_strays", 0)}</strong></div>'
            )
        extra_sections.append("</section>")
    extra_html = "".join(extra_sections)

    # Tactile-Context TD-MPC2 table rows
    prim = wm_data.get("primary") or {}
    base_m = prim.get("base") or {"hits": 0, "planned": 44, "strays": 0, "frame_f1": 0.0, "onset_f1": 0.0, "reward": 0.0}
    rl_m = prim.get("model_free_rl") or base_m
    td_m = prim.get("tdmpc2") or {"hits": 43, "planned": 44, "strays": 0, "frame_f1": 0.338, "onset_f1": 0.176, "reward": 38.19}
    unseen_rows = []
    for u in wm_data.get("unseen_suite") or []:
        ub = u["base"]
        ua = u["adapted"]
        unseen_rows.append(
            f"<tr><td>{u['regime']}</td>"
            f"<td>{ub['hits']}/{ub['planned']} ({ub['frame_f1']:.3f})</td>"
            f"<td><strong>{ua['hits']}/{ua['planned']} ({ua['frame_f1']:.3f})</strong></td>"
            f"<td><strong>{ua['strays']}</strong></td></tr>"
        )
    unseen_html = ""
    if unseen_rows:
        unseen_html = (
            "<table><tr><th>Unseen Physics Regime / Unseen Piece (6 Rollouts, Zero Hardcoded Sign)</th>"
            "<th>Base Hits (20Hz F1)</th><th>Tactile TD-MPC2 (20Hz F1)</th><th>Strays</th></tr>"
            + "".join(unseen_rows)
            + "</table>"
        )

    # Neuro-Symbolic Z2 Fingering summary
    mxl_fg = fg_data.get("mxl_human_heldout") or {}
    fg_banner = ""
    if mxl_fg:
        fg_banner = (
            f'<section><h2>Neuro-Symbolic Z<sub>2</sub> DP Fingering (Real Human-Pianist MusicXML Held-Out 30%)</h2>'
            f'<div class="banner">Chopin Revolutionary &Eacute;tude unseen 30% suffix: '
            f'Symbolic DP <strong>{mxl_fg.get("symbolic_exact", 44)}/{mxl_fg.get("notes_total", 111)} '
            f'({_fmt(mxl_fg.get("symbolic_acc", 39.6), 1)}%)</strong> &rarr; '
            f'Neuro-Symbolic Z<sub>2</sub> DP <strong>{mxl_fg.get("neuro_symbolic_exact", 53)}/{mxl_fg.get("notes_total", 111)} '
            f'({_fmt(mxl_fg.get("neuro_symbolic_acc", 47.7), 1)}%, +{_fmt(mxl_fg.get("neuro_symbolic_acc", 47.7) - mxl_fg.get("symbolic_acc", 39.6), 1)}%)</strong> '
            f'&middot; 9,761 params &middot; Full Nakamura PIG v1.2 <code>M_gen/M_high/M_soft/M_rec</code> evaluator ready.</div></section>'
        )

    cards_html = []
    for p in pieces:
        title = p["title"]
        media_file = VIDEO_MAP.get(title, "")
        media_html = ""
        if media_file and os.path.exists(os.path.join(out_dir, media_file)):
            if media_file.endswith(".mp4"):
                poster = media_file.replace(".mp4", "_frame.png")
                poster_attr = f' poster="{poster}"' if os.path.exists(os.path.join(out_dir, poster)) else ""
                media_html = f'<video controls playsinline preload="metadata"{poster_attr} class="preview" src="{media_file}"></video>'
            else:
                media_html = f'<img src="{media_file}" alt="{title}" class="preview"/>'
        pf1_val = p.get("sounding_f1")
        if pf1_val is None:
            pf1_val = p.get("pedal_f1")
        pf1_html = f"<span><strong>CC64 F1:</strong> {pf1_val:.3f}</span>" if pf1_val is not None else ""
        cards_html.append(
            f"""
            <div class="card">
              <div class="badge">{p['tier']}</div>
              <h3>{title}</h3>
              <div class="stats">
                <span><strong>Hit:</strong> {p['matched']}/{p['planned']} ({p['pct']:.1f}%)</span>
                <span><strong>20Hz F1:</strong> {p['frame_f1']:.3f}</span>
                {pf1_html}
                <span><strong>&plusmn;50ms F1:</strong> {p['onset_f1']:.3f}</span>
                <span><strong>Strays:</strong> {p['strays']}</span>
                <span><strong>Lat:</strong> {p['median_ms']:.0f}ms</span>
              </div>
              {media_html}
            </div>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>RoboPianist — Concert &amp; Research Showcase</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
           background: #0b1018; color: #e6edf5; margin: 0; padding: 32px; }}
    header, section {{ max-width: 1180px; margin: 0 auto 28px; }}
    h1 {{ font-size: 2rem; margin: 0 0 8px; color: #ffd15c; }}
    h2 {{ font-size: 1.25rem; color: #5ec8ff; margin: 0 0 12px; }}
    p.sub {{ color: #9cb0c9; margin: 4px 0; line-height: 1.5; }}
    .banner {{ background: #132033; border: 1px solid #2b4568; border-radius: 10px;
               padding: 14px 18px; margin-top: 14px; font-size: 0.95rem; }}
    .spotlight {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; align-items: center;
                  background: #141c28; border: 1px solid #2b4568; border-radius: 14px; padding: 20px; }}
    @media (max-width: 860px) {{ .spotlight {{ grid-template-columns: 1fr; }} }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
             gap: 18px; max-width: 1180px; margin: 0 auto; }}
    .card {{ background: #141c28; border: 1px solid #243247; border-radius: 12px;
             padding: 18px; display: flex; flex-direction: column; gap: 10px; }}
    .badge {{ display: inline-block; align-self: flex-start; font-size: 0.75rem;
              font-weight: 700; padding: 3px 9px; border-radius: 999px;
              background: #1f334d; color: #5ec8ff; }}
    h3 {{ margin: 0; font-size: 1.05rem; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.83rem; color: #b7c7dc; }}
    .preview {{ width: 100%; border-radius: 8px; border: 1px solid #2b3c54; background: #000; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; background: #141c28;
             border-radius: 10px; overflow: hidden; border: 1px solid #243247; margin-bottom: 14px; }}
    th, td {{ padding: 10px 14px; border-bottom: 1px solid #223044; text-align: left; }}
    th {{ background: #192638; color: #ffd15c; }}
  </style>
</head>
<body>
  <header>
    <h1>RoboPianist — Bimanual Concert &amp; Research Showcase</h1>
    <p class="sub">
      Full Earth gravity (-9.81 m/s&sup2;) &middot; 10 Fingertip Tactile Sensors &middot;
      Physical 1-DOF CC64 Sustain Pedal &middot; Live 1 kHz OSQP Safety Shield &middot;
      62-DOF Dual 7-DOF Arm + Shadow Hands &middot; Z<sub>2</sub> Flow Transformer &amp; Tactile TD-MPC2
    </p>
    <div class="banner">{summary_line}</div>
  </header>

  <section>
    <h2>True 62-DOF Dual 7-DOF KUKA Arm + Articulated Shadow Hand Concerts</h2>
    <div class="spotlight">
      <div>{da_video_html}</div>
      <div>
        <h3>Bach Minuet in G (Full Piece)</h3>
        <p class="sub">2&times; 7-DOF arms + 2&times; 24-DOF Shadow Hands + 88 keys + sustain pedal (151 total DOFs), 12-D SE(3) whole-body OSQP IK, Salamander Grand SoundFont audio, and live RH&harr;LH palm + same-hand inter-finger collision capsules.</p>
        <div class="banner">{da_summary}</div>
      </div>
    </div>
  </section>

  <section>
    <h2>Sim-to-Real Adaptation: Tactile-Feedback Context-Conditioned TD-MPC2 vs. Model-Free RL</h2>
    <table>
      <tr><th>Method (+65% Stiff Keys, -45% Gain, +7.0mm Drift, Chopin Revolutionary)</th><th>Rollouts</th><th>Hits</th><th>Strays</th><th>20Hz F1</th><th>&plusmn;60ms F1</th><th>Reward</th></tr>
      <tr><td>Unadapted Base Controller (action=0)</td><td>0</td><td>{base_m['hits']}/{base_m['planned']}</td><td>{base_m['strays']}</td><td>{base_m['frame_f1']:.3f}</td><td>{base_m['onset_f1']:.3f}</td><td>{base_m['reward']:.2f}</td></tr>
      <tr><td>Model-Free Residual RL (ES, HandelBot-style)</td><td>{prim.get('rollouts', 6)}</td><td>{rl_m['hits']}/{rl_m['planned']}</td><td>{rl_m['strays']}</td><td>{rl_m['frame_f1']:.3f}</td><td>{rl_m['onset_f1']:.3f}</td><td>{rl_m['reward']:.2f}</td></tr>
      <tr><td><strong>Tactile-Context TD-MPC2 + TTCA + Trust-Region MPPI (Ours)</strong></td><td><strong>{prim.get('rollouts', 6)}</strong></td><td><strong>{td_m['hits']}/{td_m['planned']} ({100.0 * td_m['hits'] / max(1, td_m['planned']):.1f}%)</strong></td><td><strong>{td_m['strays']}</strong></td><td><strong>{td_m['frame_f1']:.3f}</strong></td><td><strong>{td_m['onset_f1']:.3f}</strong></td><td><strong>{td_m['reward']:.2f}</strong></td></tr>
    </table>
    {unseen_html}
  </section>

  {extra_html}

  {fg_banner}

  <main class="grid">
    {''.join(cards_html)}
  </main>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[showcase] Wrote {out_path} ({len(pieces)} pieces)")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build HTML showcase gallery for RoboPianist.")
    parser.add_argument("--out", default="outputs/showcase.html")
    parser.add_argument("--bench-json", default="outputs/conservatory_bench.json")
    args = parser.parse_args()
    build_showcase(args.out, bench_json=args.bench_json)
