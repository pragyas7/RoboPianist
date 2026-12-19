"""Full-length (--full) virtuoso concert stress benchmark.

Runs complete, un-windowed end-to-end MuJoCo performances under full Earth
gravity (-9.81 m/s^2) on the 4 marathon Tier 3 concert pieces:
  - Chopin Winter Wind Op. 25/11
  - Tchaikovsky/Pletnev Pas de Deux (3-staff)
  - Liszt La Campanella (Paganini No. 3)
  - Chopin Ballade No. 1 in G minor

Usage:
    PYTHONPATH=. python scripts/bench_full_length.py --json-out outputs/full_length_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, run_entry

STRESS_TITLES = [
    "Chopin Winter Wind Op. 25/11 (storm)",
    "Tchaikovsky/Pletnev Pas de Deux (3-st)",
    "Liszt La Campanella (Paganini No. 3)",
    "Chopin Ballade No. 1 in G minor",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-length (--full) concert stress benchmarks.")
    parser.add_argument("--json-out", default="outputs/full_length_bench.json")
    args = parser.parse_args()

    entries = [e for e in CONSERVATORY_SUITE if e.title in STRESS_TITLES]
    results: List[dict] = []
    t_start = time.perf_counter()

    print("| Piece (Full-Length) | Matched | Hit % | 20Hz F1 | CC64 F1 | ±50ms F1 | Omitted | Strays | Med Lat | Wall |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for entry in entries:
        r = run_entry(entry, full=True)
        results.append(r)
        print(
            f"| {r['title']} | {r['matched']}/{r['planned']} | {r['pct']:.1f}% | "
            f"{r['frame_f1']:.3f} | {r['sounding_f1']:.3f} | {r['onset_f1']:.3f} | {r['omitted']} | {r['strays']} | "
            f"{r['median_ms']:.0f}ms | {r['elapsed']:.1f}s |",
            flush=True,
        )

    tot_m = sum(r["matched"] for r in results)
    tot_p = sum(r["planned"] for r in results)
    tot_o = sum(r["omitted"] for r in results)
    tot_s = sum(r["strays"] for r in results)
    mean_f1 = sum(r["frame_f1"] for r in results) / max(1, len(results))
    mean_sf1 = sum(r["sounding_f1"] for r in results) / max(1, len(results))
    mean_of1 = sum(r["onset_f1"] for r in results) / max(1, len(results))
    wall = time.perf_counter() - t_start
    print(
        f"\nFULL-LENGTH TOTAL across {len(results)} concert pieces: "
        f"{tot_m}/{tot_p} notes ({100.0 * tot_m / max(1, tot_p):.2f}%), "
        f"Mean 20Hz F1={mean_f1:.3f}, Mean CC64 Sounding F1={mean_sf1:.3f}, Mean ±50ms F1={mean_of1:.3f}, "
        f"omitted={tot_o}, strays={tot_s} (wall={wall:.1f}s)"
    )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        payload = {
            "total_matched": tot_m,
            "total_planned": tot_p,
            "overall_hit_pct": round(100.0 * tot_m / max(1, tot_p), 2),
            "mean_frame_f1_20hz": round(mean_f1, 4),
            "mean_sounding_f1_20hz": round(mean_sf1, 4),
            "mean_onset_f1_50ms": round(mean_of1, 4),
            "total_omitted": tot_o,
            "total_strays": tot_s,
            "wall_sec": round(wall, 1),
            "pieces": results,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON -> {args.json_out}")


if __name__ == "__main__":
    main()
