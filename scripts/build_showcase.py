"""Generate a self-contained HTML showcase gallery for RoboPianist performances.

Combines rendered video/WebP previews, hero snapshots, stereo WAV concert-grand
audio players, and benchmark metrics into a sleek single-page `outputs/showcase.html`.

Usage:
    PYTHONPATH=. python scripts/build_showcase.py --out outputs/showcase.html
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List


DEFAULT_PIECES: List[Dict[str, str]] = [
    {"tier": "Tier 1", "title": "Bach Minuet in G (BWV Anh. 114)", "hit": "100.0% (204/204)", "strays": "0", "lat": "12ms", "media": "bach_bimanual_demo.webp", "wav": "bach_bimanual_demo.wav"},
    {"tier": "Tier 1", "title": "Tchaikovsky Swan Lake Theme", "hit": "100.0% (326/326)", "strays": "0", "lat": "12ms", "media": "", "wav": "../data/processed/swan_both_played.wav"},
    {"tier": "Tier 1", "title": "Burgmüller Arabesque Op. 100", "hit": "100.0% (353/353)", "strays": "0", "lat": "12ms", "media": "", "wav": "../data/processed/burgmuller_both_played.wav"},
    {"tier": "Tier 1", "title": "Satie Gymnopédie No. 1", "hit": "96.9% (94/97)", "strays": "0", "lat": "46ms", "media": "", "wav": "../data/processed/gymnopedie_played.wav"},
    {"tier": "Tier 2", "title": "Clementi Sonatina Op. 36 No. 1", "hit": "100.0% (137/137)", "strays": "0", "lat": "12ms", "media": "", "wav": ""},
    {"tier": "Tier 2", "title": "Debussy Arabesque No. 1 (L. 66)", "hit": "98.7% (150/152)", "strays": "1", "lat": "24ms", "media": "", "wav": ""},
    {"tier": "Tier 2", "title": "Chopin Nocturne in C# minor", "hit": "97.0% (64/66)", "strays": "0", "lat": "41ms", "media": "", "wav": ""},
    {"tier": "Tier 3", "title": "Liszt Liebestraum No. 3", "hit": "100.0% (104/104)", "strays": "0", "lat": "24ms", "media": "", "wav": ""},
    {"tier": "Tier 3", "title": "Chopin Revolutionary Étude Op. 10/12", "hit": "91.6% (207/226) · 97.7% w/ RL", "strays": "2", "lat": "48ms", "media": "", "wav": ""},
    {"tier": "Tier 3", "title": "Chopin Winter Wind Op. 25/11 (storm)", "hit": "95.6% (86/90)", "strays": "0", "lat": "60ms", "media": "", "wav": ""},
    {"tier": "Tier 3", "title": "Tchaikovsky/Pletnev Pas de Deux (3-st)", "hit": "96.9% (189/195)", "strays": "0", "lat": "27ms", "media": "", "wav": ""},
]


def build_showcase(out_path: str = "outputs/showcase.html") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(out_path))

    cards_html = []
    for p in DEFAULT_PIECES:
        media_html = ""
        if p["media"] and os.path.exists(os.path.join(out_dir, p["media"])):
            media_html = f'<img src="{p["media"]}" alt="{p["title"]}" class="preview"/>'
        audio_html = ""
        if p["wav"] and os.path.exists(os.path.normpath(os.path.join(out_dir, p["wav"]))):
            audio_html = f'<audio controls preload="none" src="{p["wav"]}"></audio>'
        cards_html.append(
            f"""
            <div class="card">
              <div class="badge">{p['tier']}</div>
              <h3>{p['title']}</h3>
              <div class="stats">
                <span><strong>Accuracy:</strong> {p['hit']}</span>
                <span><strong>Strays:</strong> {p['strays']}</span>
                <span><strong>Median Latency:</strong> {p['lat']}</span>
              </div>
              {media_html}
              {audio_html}
            </div>
            """
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>RoboPianist — Bimanual Shadow Hand Concert Showcase</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
           background: #0b1018; color: #e6edf5; margin: 0; padding: 32px; }}
    header {{ max-width: 1120px; margin: 0 auto 28px; }}
    h1 {{ font-size: 2rem; margin: 0 0 8px; color: #ffd15c; }}
    p.sub {{ color: #9cb0c9; margin: 0; line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
             gap: 18px; max-width: 1120px; margin: 0 auto; }}
    .card {{ background: #141c28; border: 1px solid #243247; border-radius: 12px;
             padding: 18px; display: flex; flex-direction: column; gap: 10px; }}
    .badge {{ display: inline-block; align-self: flex-start; font-size: 0.75rem;
              font-weight: 700; padding: 3px 9px; border-radius: 999px;
              background: #1f334d; color: #5ec8ff; }}
    h3 {{ margin: 0; font-size: 1.08rem; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.85rem; color: #b7c7dc; }}
    .preview {{ width: 100%; border-radius: 8px; border: 1px solid #2b3c54; }}
    audio {{ width: 100%; margin-top: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>RoboPianist — Bimanual Concert Showcase</h1>
    <p class="sub">
      Full Earth gravity (-9.81 m/s&sup2;) &middot; X-mirrored Shadow Hands &middot;
      Live 1 kHz OSQP Safety Shield &middot; Hinged-Key &amp; Dual 7-DOF Arm IK &middot;
      Residual RL Policy &middot; 44.1 kHz Concert Grand Synthesis
    </p>
  </header>
  <main class="grid">
    {''.join(cards_html)}
  </main>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[showcase] Wrote {out_path} ({len(DEFAULT_PIECES)} pieces)")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build HTML showcase gallery for RoboPianist.")
    parser.add_argument("--out", default="outputs/showcase.html")
    args = parser.parse_args()
    build_showcase(args.out)
