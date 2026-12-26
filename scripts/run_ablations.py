"""Component ablations of the classical controller on the 16-piece benchmark.

Each ablation disables one component in this process, then runs the standard benchmark
(`scripts/benchmark_ladder.py`) and writes `outputs/ablations/<name>.json`:

    full                 nothing disabled (reference)
    no_predictive        fast passages wait for the gantry to finish each move before striking
    no_lead_adaptation   fixed strike lead (no online timing adaptation from key-down residuals)
    no_shield            no OSQP palm-separation barrier / stacked-hands rule
    no_hover             no crossing hover (the idle hand is not lifted when hands cross)
    no_bimanual_safety   neither shield nor hover
    no_chord_sharing     no two-staff chord sharing (unreachable chord tones are not handed over)
    no_chord_rolling     wide chords are not rolled

    python scripts/run_ablations.py no_shield            # one ablation
    python scripts/run_ablations.py --all --workers 4    # all of them in parallel
    robopianist report --section ablations               # table
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.paths import REPO_ROOT


def _no_predictive() -> None:
    import src.control.finger_fsm as fsm

    fsm.PREDICTIVE_TRIGGER = False


def _no_lead_adaptation() -> None:
    import src.control.finger_fsm as fsm

    fsm.AdaptiveLeadController.record = lambda self, onset, key_down_time: None


def _no_shield() -> None:
    import src.control.player as player

    player.apply_layer_a_shield = lambda *a, **k: False


def _no_hover() -> None:
    import src.control.player as player

    player.compute_bimanual_hover = lambda *a, **k: (False, False)


def _no_bimanual_safety() -> None:
    _no_shield()
    _no_hover()


def _no_chord_sharing() -> None:
    import scripts.benchmark_ladder as ladder

    ladder.redistribute_two_staff_chords = lambda rh, lh, *a, **k: (rh, lh, 0)


def _no_chord_rolling() -> None:
    import scripts.benchmark_ladder as ladder

    ladder.expand_rolled_chords = lambda events, *a, **k: events


ABLATIONS: Dict[str, Callable[[], None]] = {
    "full": lambda: None,
    "no_predictive": _no_predictive,
    "no_lead_adaptation": _no_lead_adaptation,
    "no_shield": _no_shield,
    "no_hover": _no_hover,
    "no_bimanual_safety": _no_bimanual_safety,
    "no_chord_sharing": _no_chord_sharing,
    "no_chord_rolling": _no_chord_rolling,
}


def run_one(name: str, suite: str = "conservatory") -> str:
    ABLATIONS[name]()
    import scripts.benchmark_ladder as ladder

    out = os.path.join(REPO_ROOT, "outputs", "ablations", f"{name}.json")
    sys.argv = ["benchmark_ladder.py", "--suite", suite, "--tier", "all", "--json-out", out]
    ladder.main()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run controller component ablations on the benchmark suite.")
    parser.add_argument("names", nargs="*", help=f"Ablations to run: {', '.join(ABLATIONS)}.")
    parser.add_argument("--all", action="store_true", help="Run every ablation (separate processes).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suite", choices=("conservatory", "legacy"), default="conservatory")
    args = parser.parse_args(argv)
    names = sorted(ABLATIONS) if args.all else args.names
    if not names:
        parser.error("name at least one ablation, or pass --all")
    unknown = [n for n in names if n not in ABLATIONS]
    if unknown:
        parser.error(f"unknown ablation(s) {unknown}; choose from {sorted(ABLATIONS)}")
    if len(names) == 1:
        run_one(names[0], args.suite)
        return 0
    # Patches are process-global, so each ablation runs in its own interpreter.
    log_dir = os.path.join(REPO_ROOT, "outputs", "ablations")
    os.makedirs(log_dir, exist_ok=True)

    def _spawn(name: str) -> int:
        with open(os.path.join(log_dir, f"{name}.log"), "w") as log:
            return subprocess.call(
                [sys.executable, os.path.abspath(__file__), name, "--suite", args.suite],
                stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes = dict(zip(names, pool.map(_spawn, names)))
    for name, code in codes.items():
        print(f"{name}: {'ok' if code == 0 else f'FAILED (exit {code})'}")
    return int(any(codes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
