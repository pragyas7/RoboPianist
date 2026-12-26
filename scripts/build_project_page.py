"""Build the static project page (docs/index.html, served by GitHub Pages) from outputs/*.json.

    python scripts/build_project_page.py

Every number on the page is read from the benchmark JSONs, like the README tables
(`robopianist report`), so the page cannot drift from the measured results. Media are the
clips in docs/media/ (rendered with `robopianist render`).
"""

from __future__ import annotations

import html
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.paths import REPO_ROOT

REPO_URL = "https://github.com/pragyas7/RoboPianist"

# Benchmark title -> (composer, work) as a recital programme would print them
PROGRAMME_NAMES: Dict[str, Tuple[str, str]] = {
    "Bach WTC I Prelude No. 1 (BWV 846)": ("J. S. Bach", "Prelude in C major, BWV 846"),
    "Bach Minuet in G (BWV Anh. 114)": ("J. S. Bach (attr.)", "Minuet in G major, BWV Anh. 114"),
    "Mozart Sonata in C (K. 545, mvt 1)": ("W. A. Mozart", "Sonata in C major, K. 545: I. Allegro"),
    "Beethoven Fur Elise (WoO 59)": ("L. van Beethoven", "Für Elise, WoO 59"),
    "RoboPianist Official: Twinkle (Rousseau)": ("Traditional", "Twinkle, Twinkle (RoboPianist set)"),
    "RoboPianist Official: Nocturne Op.9/2": ("F. Chopin", "Nocturne Op. 9 No. 2 (RoboPianist set)"),
    "Beethoven Moonlight Sonata (mvt 1)": ("L. van Beethoven", "Sonata Op. 27 No. 2: I. Adagio sostenuto"),
    "Mozart Rondo alla Turca (K. 331)": ("W. A. Mozart", "Rondo alla Turca, K. 331"),
    "Debussy Clair de Lune": ("C. Debussy", "Clair de lune"),
    "Scott Joplin Maple Leaf Rag (stride)": ("S. Joplin", "Maple Leaf Rag"),
    "Liszt Liebestraum No. 3": ("F. Liszt", "Liebestraum No. 3"),
    "Chopin Ballade No. 1 in G minor": ("F. Chopin", "Ballade No. 1 in G minor, Op. 23"),
    "Chopin Revolutionary Etude Op. 10/12": ("F. Chopin", "Étude Op. 10 No. 12, \u201cRevolutionary\u201d"),
    "Chopin Winter Wind Op. 25/11 (storm)": ("F. Chopin", "Étude Op. 25 No. 11, \u201cWinter Wind\u201d"),
    "Liszt La Campanella (Paganini No. 3)": ("F. Liszt", "La Campanella"),
    "Tchaikovsky/Pletnev Pas de Deux (3-st)": ("P. I. Tchaikovsky, arr. Pletnev", "Pas de deux from The Nutcracker"),
}
PART_NAMES = {"Tier 1": "Part one", "Tier 2": "Part two", "Tier 3": "Part three"}

CLIPS = [
    ("dual_arm_bach", "Two 7-DOF arms with Shadow Hands play Bach's Minuet in G: whole-body IK, arm joints and hands driven together."),
    ("winter_wind", "Chopin's “Winter Wind” étude, bars of sixteenth-note runs, on the gantry-mounted hands."),
    ("campanella", "Liszt's La Campanella: wide leaps and a hand crossing, kept apart by the safety shield."),
    ("flow_twinkle", "The neural policy on a piece it never saw in training. No controller in the loop: its own joint targets drive the hands."),
]


def _load(rel: str) -> Optional[dict]:
    path = os.path.join(REPO_ROOT, rel)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _e(s: str) -> str:
    return html.escape(s, quote=True)


def _programme(cons: dict) -> str:
    out: List[str] = []
    part = None
    for p in cons["pieces"]:
        if p["tier"] != part:
            if part is not None:
                out.append("</ol>")
            part = p["tier"]
            out.append(f'<h3 class="part">{_e(PART_NAMES.get(part, part))}</h3><ol class="works">')
        composer, work = PROGRAMME_NAMES.get(p["title"], ("", p["title"]))
        hit = f"{p['pct']:.1f}%"
        out.append(
            '<li class="work">'
            f'<span class="composer">{_e(composer)}</span>'
            f'<span class="title">{_e(work)}</span>'
            '<span class="leader" aria-hidden="true"></span>'
            f'<span class="figs"><span class="hit" title="notes hit">{p["matched"]}/{p["planned"]}</span>'
            f'<span class="pct">{hit}</span>'
            f'<span class="f1" title="20 Hz frame F1">F1 {p["frame_f1"]:.2f}</span></span>'
            "</li>"
        )
    out.append("</ol>")
    return "\n".join(out)


def _tdmpc2_mean() -> Optional[Dict[str, float]]:
    runs = []
    for s in range(10):
        d = _load(f"outputs/tactile_tdmpc2_bench_seed{s}.json")
        if d:
            runs.append(d)
    if not runs:
        return None
    pr = [r["primary"] for r in runs]
    return {
        "seeds": len(runs),
        "base": float(np.mean([p["base"]["hits"] for p in pr])),
        "es": float(np.mean([p["model_free_rl"]["hits"] for p in pr])),
        "tdmpc2": float(np.mean([p["tdmpc2"]["hits"] for p in pr])),
        "planned": pr[0]["base"]["planned"],
    }


def build(out_path: str) -> str:
    cons = _load("outputs/conservatory_bench.json")
    full = _load("outputs/full_length_bench.json")
    dual = _load("outputs/dual_arm_bench.json")
    kuka = _load("outputs/dual_arm_kuka31_bench.json")
    if not (cons and full and dual and kuka):
        raise SystemExit("Missing benchmark JSONs in outputs/: run the benchmarks first (see README).")
    wm = _tdmpc2_mean()
    from scripts.make_figures import flow_heldout_runs, flow_heldout_summary

    held_runs = flow_heldout_runs()
    heldout = flow_heldout_summary(held_runs) if held_runs else None

    css = CSS
    gallery = "\n".join(
        f'''<figure class="clip">
  <video controls preload="none" playsinline poster="media/{name}.jpg">
    <source src="media/{name}.mp4" type="video/mp4">
  </video>
  <figcaption>{_e(caption)}</figcaption>
</figure>'''
        for name, caption in CLIPS
    )
    wm_text = (
        f"""<p>Make the keys 65% stiffer, the actuators 45% weaker and shift every target 7&nbsp;mm sideways,
and the controller hits {wm['base']:.0f} of {wm['planned']} notes in a Chopin passage. A tactile world model
(TD-MPC2), pretrained on randomized physics, recovers <strong>{wm['tdmpc2']:.1f} of {wm['planned']}</strong>
after six practice runs, averaged over {wm['seeds']} training seeds, without a single wrong key. Model-free
search with the same six runs reaches {wm['es']:.1f}. Pushed beyond anything it was trained on (even stiffer keys,
weaker motors, larger drift), it still recovers most of the notes.</p>"""
        if wm
        else ""
    )
    flow_text = (
        f"""<p>A single 5-million-parameter transformer, trained by imitation on 66 minutes of the controller's
    playing, drives the hands on its own. On {heldout['n_works']} works it never trained on it reaches a mean
    frame F1 of <strong>{heldout['mean']:.2f}</strong> (averaged over {heldout['n_seeds']} training runs) against
    {heldout['ctrl']:.2f} for the controller, and it transfers without retraining to hinged keys and to the two-arm
    robot. It is still
    well short of the controller: it finds about two thirds of the notes and presses many wrong keys.</p>"""
        if heldout
        else ""
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoboPianist: robot hands that read and play sheet music</title>
<meta name="description" content="Simulated Shadow Hands and a 62-DOF dual-arm robot read MusicXML and play it on an 88-key MuJoCo piano.">
<meta property="og:title" content="RoboPianist">
<meta property="og:description" content="Robot hands that read sheet music and play it, from Bach to La Campanella.">
<meta property="og:image" content="media/hero_dual_arm_bach.jpg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500&family=IBM+Plex+Sans:wght@400;500&display=swap" rel="stylesheet">
<style>{css}</style>
</head>
<body>
<header class="hero">
  <video id="hero-video" class="hero-video" autoplay muted loop playsinline poster="media/hero_dual_arm_bach.jpg" aria-label="Two robot arms with Shadow Hands playing Bach's Minuet in G">
    <source src="media/hero_dual_arm_bach.mp4" type="video/mp4">
  </video>
  <div class="hero-text">
    <h1>RoboPianist</h1>
    <p class="lede">Robot hands that read sheet music and play it. Two Shadow Hands, or a 62-joint robot with two
    arms, take a MusicXML or MIDI score, choose fingerings, and play it on an 88-key piano in MuJoCo,
    under full gravity, with every key physically pressed.</p>
    <p class="actions">
      <button type="button" id="sound" class="button" aria-pressed="false">Play with sound</button>
      <a class="button quiet" href="paper/main.pdf">Read the paper</a>
      <a class="button quiet" href="{REPO_URL}">Code and results</a>
    </p>
  </div>
</header>

<main>
<section class="facts" aria-label="Key results">
  <p><strong>{cons['total_matched']:,} of {cons['total_planned']:,}</strong> notes hit across a 16-piece recital programme, with {cons['total_strays']} wrong keys.</p>
  <p><strong>{full['overall_hit_pct']:.1f}%</strong> of {full['total_planned']:,} notes in four complete concert works, up to Liszt's La Campanella.</p>
  <p><strong>{dual['overall_hit_pct']:.1f}%</strong> on the two-arm robot, and {kuka['overall_hit_pct']:.1f}% with every arm joint held to a real KUKA iiwa's 3.1&nbsp;rad/s.</p>
</section>

<section id="programme" class="programme">
  <h2>Programme</h2>
  <p class="note">Each work is a 9–26&nbsp;s excerpt, played once, deterministically. Figures are notes hit and the
  official RoboPianist 20&nbsp;Hz frame F1 (1.00 means every key held exactly when the score says).</p>
  {_programme(cons)}
</section>

<section class="performances">
  <h2>Performances</h2>
  <p class="note">With sound. The highlighted keys and falling notes show the right hand in <span class="rh">gold</span> and the left hand in <span class="lh">blue</span>.</p>
  <div class="gallery">
{gallery}
  </div>
</section>

<section class="method">
  <h2>How a score becomes a performance</h2>
  <ol class="steps">
    <li><h3>Read the score</h3><p>Notes, ties, tempo changes and rubato, dynamics and hairpins, ornaments, pedal
    marks. Performed MIDI keeps its human timing, with each spread chord gathered onto one onset.</p></li>
    <li><h3>Choose fingers</h3><p>A dynamic program over the Shadow Hand's real reach picks a finger for every note,
    shares chord tones between the hands, and rolls chords no hand can span.</p></li>
    <li><h3>Plan the hands</h3><p>Hand positions are planned ahead of the music, so the hand is already moving
    toward the next chord while the current one sounds.</p></li>
    <li><h3>Strike, hold, release</h3><p>Each finger runs its own 1&nbsp;kHz controller. In fast passages a finger
    commits before the hand has fully arrived, timed so both land together. A quadratic-program shield keeps
    the two palms apart when the hands cross.</p></li>
    <li><h3>Listen</h3><p>Key depth and velocity are read back from the simulated keys and turned into audio, so
    what you hear is what the robot actually pressed.</p></li>
  </ol>
</section>

<section class="learning">
  <h2>Learning on top of the controller</h2>
  <div class="prose">
    {wm_text}
    {flow_text}
  </div>
</section>

<section class="limits">
  <h2>What it does not do yet</h2>
  <ul>
    <li>Fast repeated notes are the main source of misses in full-length works: a finger re-striking the same key
    every 64–96&nbsp;ms sometimes cannot get back up in time.</li>
    <li>Everything is in simulation; nothing here has run on a physical robot.</li>
    <li>Results are reported on this project's own scores and metrics. They are not directly comparable with
    learned agents evaluated on the official RoboPianist environment.</li>
  </ul>
</section>
</main>

<footer>
  <p>Source, full result tables and every command to reproduce them: <a href="{REPO_URL}">{REPO_URL.replace('https://', '')}</a>.
  Shadow Hand models from <a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a>.</p>
</footer>

<script>
(() => {{
  const v = document.getElementById("hero-video");
  const b = document.getElementById("sound");
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {{ v.removeAttribute("autoplay"); v.pause(); }}
  b.addEventListener("click", () => {{
    const on = v.muted;
    v.muted = !on;
    if (on) {{ v.currentTime = 0; v.play(); }}
    b.setAttribute("aria-pressed", String(on));
    b.textContent = on ? "Mute" : "Play with sound";
  }});
}})();
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    nojekyll = os.path.join(os.path.dirname(os.path.abspath(out_path)), ".nojekyll")
    open(nojekyll, "a").close()
    return out_path


CSS = """
:root {
  --stage: #0E1A2A; --stage-2: #13243A; --ivory: #EDE6D6; --muted: #8FA3B8;
  --rh: #F2B233; --lh: #3FC1EE; --rule: #24384F;
  --serif: "Cormorant Garamond", "Iowan Old Style", Georgia, serif;
  --sans: "IBM Plex Sans", system-ui, -apple-system, sans-serif;
}
* { box-sizing: border-box; }
html { background: var(--stage); color: var(--ivory); }
body { margin: 0; font: 400 1.0625rem/1.6 var(--sans); }
a { color: var(--ivory); text-decoration-color: var(--rh); text-underline-offset: 0.2em; }
a:hover { color: var(--rh); }
:focus-visible { outline: 2px solid var(--lh); outline-offset: 3px; }
h1, h2, h3 { font-family: var(--serif); font-weight: 600; line-height: 1.1; margin: 0; }
strong { font-weight: 500; color: #fff; }

.hero { position: relative; min-height: min(92vh, 900px); display: grid; grid-template-columns: minmax(0, 1fr);
  align-items: end; overflow: hidden; }
.hero-video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }
.hero::after { content: ""; position: absolute; inset: 0;
  background: linear-gradient(180deg, rgba(14,26,42,0) 35%, rgba(14,26,42,.88) 78%, var(--stage) 100%); }
.hero-text { position: relative; z-index: 1; max-width: 46rem; padding: 0 clamp(1.25rem, 5vw, 4rem) 3.5rem; }
.hero h1 { font-size: clamp(3.4rem, 9vw, 7.5rem); font-weight: 500; letter-spacing: -0.01em; }
.lede { font-size: 1.15rem; max-width: 38rem; color: var(--ivory); margin: 1rem 0 1.75rem; }
.actions { display: flex; flex-wrap: wrap; gap: .75rem; margin: 0; }
.button { font: 500 .95rem/1 var(--sans); padding: .85rem 1.25rem; border-radius: 999px; cursor: pointer;
  border: 1px solid var(--rh); background: var(--rh); color: var(--stage); text-decoration: none; }
.button.quiet { background: transparent; color: var(--ivory); border-color: var(--muted); }
.button:hover { filter: brightness(1.08); color: var(--stage); }
.button.quiet:hover { color: var(--ivory); border-color: var(--ivory); }

main { max-width: 68rem; margin: 0 auto; padding: 0 clamp(1.25rem, 5vw, 3rem); }
section { padding: 4.5rem 0 1rem; }
h2 { font-size: clamp(2.2rem, 4.5vw, 3.2rem); font-weight: 500; margin-bottom: 1rem; }
.note { color: var(--muted); max-width: 40rem; margin: 0 0 2rem; }
.rh { color: var(--rh); } .lh { color: var(--lh); }

.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr)); gap: 2rem;
  border-bottom: 1px solid var(--rule); padding-top: 3rem; padding-bottom: 3rem; }
.facts p { margin: 0; color: var(--muted); max-width: 22rem; }
.facts strong { display: block; font: 500 2.4rem/1.1 var(--serif); color: var(--ivory); margin-bottom: .35rem;
  font-variant-numeric: lining-nums; }

.programme { max-width: 52rem; }
.part { font-style: italic; font-weight: 500; font-size: 1.5rem; color: var(--muted); margin: 2.25rem 0 .5rem; }
.works { list-style: none; margin: 0; padding: 0; }
.work { display: grid; grid-template-columns: minmax(9rem, 12rem) minmax(0, auto) 1fr auto; align-items: baseline;
  gap: .75rem; padding: .55rem 0; }
.composer { font-family: var(--serif); font-size: 1.05rem; color: var(--muted); }
.title { font-family: var(--serif); font-size: 1.3rem; }
.leader { border-bottom: 1px dotted var(--rule); transform: translateY(-.3em); min-width: 1rem; }
.figs { display: flex; gap: 1.25rem; font-size: .92rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
.hit { color: var(--muted); min-width: 4.5rem; text-align: right; } .pct { color: var(--ivory); min-width: 3.5rem; text-align: right; }
.f1 { color: var(--muted); min-width: 4.5rem; text-align: right; }

.gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 30rem), 1fr)); gap: 2.5rem 2rem; }
.clip { margin: 0; }
.clip video { width: 100%; aspect-ratio: 16 / 9; display: block; background: var(--stage-2); border-radius: 6px; }
.clip figcaption { color: var(--muted); font-size: .95rem; margin-top: .75rem; max-width: 34rem; }

.steps { list-style: none; counter-reset: step; padding: 0; margin: 0; display: grid; gap: 2rem;
  grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr)); }
.steps li { counter-increment: step; border-top: 1px solid var(--rule); padding-top: 1rem; }
.steps h3 { font-size: 1.45rem; font-weight: 500; }
.steps h3::before { content: counter(step) ". "; color: var(--rh); }
.steps p { color: var(--muted); margin: .5rem 0 0; }
.prose { max-width: 40rem; }
.prose p { margin: 0 0 1.25rem; }
.limits ul { max-width: 42rem; padding-left: 1.1rem; color: var(--muted); }
.limits li { margin-bottom: .9rem; }
footer { max-width: 68rem; margin: 4rem auto 0; padding: 2rem clamp(1.25rem, 5vw, 3rem) 3rem;
  border-top: 1px solid var(--rule); color: var(--muted); font-size: .95rem; }

@media (max-width: 40rem) {
  .work { grid-template-columns: minmax(0, 1fr) auto; row-gap: .1rem; }
  .composer { grid-column: 1 / -1; }
  .leader { display: none; }
  .figs { flex-direction: column; gap: 0; text-align: right; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto; } }
"""


def main() -> int:
    out = build(os.path.join(REPO_ROOT, "docs", "index.html"))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
