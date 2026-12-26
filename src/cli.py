"""Unified `robopianist` command-line interface.

Run `robopianist --help` for every subcommand. The main ones:

    plan        Score (.mxl/.musicxml/.mid) -> fingered, contact-annotated bimanual plan JSON
    confirm     Headless key-by-key check of a plan + score/played WAVs
    play        Play a plan in MuJoCo (viewer or headless; gantry, hinged or 62-DOF dual-arm)
    render      Offscreen video with HUD + audio
    bench / bench-full / dual-arm / bench-dynamics    Benchmarks writing outputs/*.json
    report      Render the README benchmark tables from outputs/*.json
    eval / train-fingering / tune-dp                  Fingering evaluation and training
    dataset / train-flow / bench-wm / train-rl        Learning tracks
    teleop / demo / showcase / export-pdf / compare / download-assets

Example:
    robopianist plan data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl --out data/processed/bach_plan.json --roll-chords
    robopianist confirm data/processed/bach_plan.json --hands both
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robopianist",
        description="Bimanual Shadow Hand piano planning, MuJoCo execution, and evaluation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Parse MusicXML/MIDI and generate an annotated bimanual plan JSON.")
    p_plan.add_argument("infile", help="Input .mxl / .musicxml / .mid score path")
    p_plan.add_argument("--out", required=True, help="Output plan JSON path")
    p_plan.add_argument("--roll-chords", action="store_true", help="Roll wide chords & explicit arpeggios.")
    p_plan.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint.")
    p_plan.add_argument("--neural-weight", type=float, default=0.85)

    p_play = sub.add_parser("play", help="Play a plan JSON in MuJoCo.")
    p_play.add_argument("plan", help="Input plan JSON path")
    p_play.add_argument("--hands", choices=("right", "left", "both"), default="both")
    p_play.add_argument("--policy", choices=("nominal", "flow"), default="nominal")
    p_play.add_argument("--policy-path", default="outputs/flow_mirror_v2.pt")
    p_play.add_argument("--dual-arm", action="store_true")
    p_play.add_argument("--hinged", action="store_true")
    p_play.add_argument("--realtime", action="store_true", help="Pace playback to wall-clock time.")
    p_play.add_argument("--max-qdot", type=float, default=28.0, help="Arm joint velocity limit (rad/s) for --dual-arm.")
    p_play.add_argument("--hardware-realistic", action="store_true", help="Use KUKA iiwa 3.1 rad/s velocity limits with --dual-arm (overrides --max-qdot).")
    p_play.add_argument("--no-viewer", action="store_true", help="Run headless without opening MuJoCo viewer.")

    p_conf = sub.add_parser("confirm", help="Confirm key-by-key accuracy and export score/played WAVs.")
    p_conf.add_argument("plan", help="Input plan JSON path")
    p_conf.add_argument("--hands", choices=("right", "left", "both"), default="both")

    p_ren = sub.add_parser("render", help="Render offscreen 3D Shadow Hand video with HUD + stereo WAV.")
    p_ren.add_argument("plan", help="Input plan JSON, MusicXML, or MIDI path")
    p_ren.add_argument("--out", required=True, help="Output video path (.mp4 or .webp)")
    p_ren.add_argument("--hands", choices=("right", "left", "both"), default="both")
    p_ren.add_argument("--fps", type=int, default=30)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=540)
    p_ren.add_argument("--max-seconds", type=float, default=None)
    p_ren.add_argument("--window", nargs=2, type=float, default=None, metavar=("START", "END"),
                       help="Render only this excerpt of a score (seconds).")
    p_ren.add_argument("--dual-arm", action="store_true", help="Render on true 62-DOF dual 7-DOF arms + Shadow Hands.")
    p_ren.add_argument("--hinged", action="store_true", help="Use back-pivoted hinged piano keys scene.")
    p_ren.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint.")
    p_ren.add_argument("--neural-weight", type=float, default=0.85)
    p_ren.add_argument("--policy", choices=("nominal", "flow"), default="nominal")
    p_ren.add_argument("--policy-path", default=None, help="Flow checkpoint path when --policy flow.")
    p_ren.add_argument("--camera", choices=("player", "overhead", "side"), default="player", help="Camera preset.")
    p_ren.add_argument("--no-hud", action="store_true", help="Plain 3D view without the falling-notes HUD.")

    p_da = sub.add_parser("dual-arm", help="Benchmark full concert pieces on the true 62-DOF dual-arm robot.")
    p_da.add_argument(
        "--json-out",
        default=None,
        help="Results JSON (default: outputs/dual_arm{_tier3,_hinged,_kuka31}_bench.json by flags).",
    )
    p_da.add_argument("--tier3", action="store_true", help="Include 4 Tier 3 virtuoso concert pieces.")
    p_da.add_argument("--hinged", action="store_true", help="Use 62-DOF back-pivoted hinged-key piano scene.")
    p_da.add_argument("--max-qdot", type=float, default=28.0, help="Arm joint velocity cap (rad/s).")
    p_da.add_argument("--hardware-realistic", action="store_true", help="Cap arm joints at KUKA iiwa 3.1 rad/s spec (overrides --max-qdot).")

    p_dyn = sub.add_parser("bench-dynamics", help="Benchmark physical key-strike velocity calibration (ppp-fff) & CC64 pedaling.")
    p_dyn.add_argument("--json-out", default="outputs/dynamics_bench.json")

    p_tel = sub.add_parser("teleop", help="Zero-lookahead streaming MIDI / QWERTY keyboard teleop in MuJoCo.")
    p_tel.add_argument("--midi-file", default=None, help="Stream a .mid/.mxl file online (zero lookahead).")
    p_tel.add_argument("--midi-port", default=None, help="Live USB/virtual MIDI input port (requires mido).")
    p_tel.add_argument("--keyboard", action="store_true", help="Interactive QWERTY piano mode.")
    p_tel.add_argument("--split", type=int, default=60)
    p_tel.add_argument("--max-seconds", type=float, default=12.0)
    p_tel.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo viewer (use mjpython on macOS).")
    p_tel.add_argument("--realtime", action="store_true")

    p_bench = sub.add_parser("bench", help="Run the progressive RoboPianist benchmark ladder with 20Hz F1.")
    p_bench.add_argument("--suite", choices=("conservatory", "legacy"), default="conservatory")
    p_bench.add_argument("--tier", choices=("1", "2", "3", "all"), default="all")
    p_bench.add_argument("--full", action="store_true", help="Run full-length pieces instead of excerpts.")
    p_bench.add_argument("--model", default=None, help="Optional MuJoCo scene XML (e.g. assets/scene_shadow_hinged.xml).")
    p_bench.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint.")
    p_bench.add_argument("--neural-weight", type=float, default=0.85)
    p_bench.add_argument("--json-out", default=None, help="Optional JSON output path.")

    p_bfull = sub.add_parser("bench-full", help="Run full-length (--full) concert marathon stress tests.")
    p_bfull.add_argument("--json-out", default="outputs/full_length_bench.json")

    p_eval = sub.add_parser("eval", help="Run quantitative fingering accuracy evaluation (pedagogy, MusicXML & PIG v1.2).")
    p_eval.add_argument("--pig-dir", default=None, help="Optional directory of Nakamura PIG v1.2 dataset .txt files.")
    p_eval.add_argument("--mxl-dir", default=None, help="Optional directory of MusicXML scores with human <fingering> tags.")
    p_eval.add_argument("--neural-model", default=None, help="Optional NeuralTransitionScorer checkpoint (.pt/.npz).")
    p_eval.add_argument("--neural-weight", type=float, default=0.85)
    p_eval.add_argument("--extended", action="store_true", help="Include extended 20-passage conservatory suite.")

    p_nf = sub.add_parser("train-fingering", help="Train & benchmark Z2 Neuro-Symbolic DP fingering transition scorer.")
    p_nf.add_argument("--pig-dir", default=None, help="Optional Nakamura PIG v1.2 directory (80/20 piece-disjoint split).")
    p_nf.add_argument("--mxl-dir", default="data/raw", help="Directory of MusicXML scores with human <fingering> tags.")
    p_nf.add_argument("--epochs", type=int, default=45)
    p_nf.add_argument("--lr", type=float, default=2e-3)
    p_nf.add_argument("--weight", type=float, default=0.85)
    p_nf.add_argument("--seed", type=int, default=0, help="Offset added to every training seed.")
    p_nf.add_argument("--out", default="outputs/neural_fingering.pt")
    p_nf.add_argument("--json-out", default="outputs/fingering_bench.json")

    p_train = sub.add_parser("train-rl", help="Train a residual RL policy on BimanualPianoResidualEnv.")
    p_train.add_argument("--mxl", default="data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl")
    p_train.add_argument("--window", nargs=2, type=float, default=[8.8, 10.8])
    p_train.add_argument("--hands", choices=("right", "left", "both"), default="both")
    p_train.add_argument("--iters", type=int, default=6)
    p_train.add_argument("--pop", type=int, default=4)
    p_train.add_argument("--sigma", type=float, default=0.04)
    p_train.add_argument("--lr", type=float, default=0.015)
    p_train.add_argument("--no-dr", action="store_true", help="Disable physics domain randomization.")
    p_train.add_argument("--backend", choices=("es", "sb3"), default="es")
    p_train.add_argument("--out", default="outputs/residual_policy.npz")

    p_tune = sub.add_parser("tune-dp", help="Optimize Viterbi DP fingering cost weights.")
    p_tune.add_argument("--trials", type=int, default=20)
    p_tune.add_argument("--pig-dir", default=None)

    p_show = sub.add_parser("showcase", help="Generate interactive HTML concert showcase gallery.")
    p_show.add_argument("--out", default="outputs/showcase.html")

    p_demo = sub.add_parser("demo", help="Launch interactive web studio (drop .mxl/.mid -> 3D video + 20 Hz F1).")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=7860)
    p_demo.add_argument("--backend", choices=("auto", "gradio", "http"), default="auto")
    p_demo.add_argument("--share", action="store_true", help="Enable public Gradio share link.")

    p_ds = sub.add_parser("dataset", help="Generate RP1M-style multi-song trajectories via zero-shot kinematic teacher.")
    p_ds.add_argument("--mode", choices=("mirror", "bimanual"), default="mirror")
    p_ds.add_argument("--max-pieces", type=int, default=22)
    p_ds.add_argument("--all-builtin", action="store_true", help="Include all 22 unique Conservatory + Legacy scores.")
    p_ds.add_argument("--full", action="store_true", help="Record full-length pieces instead of excerpts.")
    p_ds.add_argument("--max-sec", type=float, default=None, help="Optional per-piece cap in seconds (mirror mode).")
    p_ds.add_argument("--hz", type=float, default=None, help="Sampling Hz (default 40 mirror, 20 bimanual).")
    p_ds.add_argument("--workers", type=int, default=1, help="Parallel worker processes (mirror mode).")
    p_ds.add_argument("--extra-dir", default=None, help="Optional directory of extra .mid/.mxl scores (e.g. GiantMIDI).")
    p_ds.add_argument("--music21-corpus", type=int, default=0, help="Include up to N classical scores from music21.corpus.")
    p_ds.add_argument("--obs-version", choices=("v1", "v2"), default="v2", help="Mirror obs layout (v2=120-D finger-aligned+leap).")
    p_ds.add_argument("--out", default=None)

    p_flow = sub.add_parser("train-flow", help="Train Action-Chunking Flow Matching Transformer (PyTorch) or NumPy OT-CFM.")
    p_flow.add_argument("--dataset", default="outputs/mirror_teacher_dataset.npz")
    p_flow.add_argument("--backend", choices=("torch", "numpy"), default=None)
    p_flow.add_argument("--chunk-size", type=int, default=8)
    p_flow.add_argument("--chunk-stride", type=int, default=2)
    p_flow.add_argument("--exec-steps", type=int, default=1)
    p_flow.add_argument("--d-model", type=int, default=256)
    p_flow.add_argument("--layers", type=int, default=4)
    p_flow.add_argument("--heads", type=int, default=4)
    p_flow.add_argument("--gantry-weight", type=float, default=3.5)
    p_flow.add_argument("--ensemble-k", type=float, default=1.2)
    p_flow.add_argument("--epochs", type=int, default=30)
    p_flow.add_argument("--dagger-rounds", type=int, default=1)
    p_flow.add_argument("--dagger-pieces", type=int, default=6)
    p_flow.add_argument("--dagger-epochs", type=int, default=12)
    p_flow.add_argument("--dropout", type=float, default=0.0)
    p_flow.add_argument("--obs-noise", type=float, default=0.02)
    p_flow.add_argument("--batch-size", type=int, default=None)
    p_flow.add_argument("--lr", type=float, default=None)
    p_flow.add_argument("--device", default=None)
    p_flow.add_argument("--no-ensemble", action="store_true")
    p_flow.add_argument("--streaming", action="store_true", help="Stream mini-batches from CPU RAM to GPU/MPS.")
    p_flow.add_argument("--keep-proprio", action="store_true")
    p_flow.add_argument("--eval-only", action="store_true")
    p_flow.add_argument("--checkpoint", default=None)
    p_flow.add_argument("--hinged", action="store_true")
    p_flow.add_argument("--dual-arm", action="store_true")
    p_flow.add_argument("--holdout", default=None)
    p_flow.add_argument("--val-holdout", default="auto", help="Validation pieces for checkpoint selection (auto|pid list|none|test).")
    p_flow.add_argument("--val-count", type=int, default=4)
    p_flow.add_argument("--val-seed", type=int, default=0)
    p_flow.add_argument("--overwrite", action="store_true", help="Allow --out to replace an existing checkpoint.")
    p_flow.add_argument(
        "--fingering-free", "--v3", dest="fingering_free", action="store_true",
        help="Flow v3: score-only policy with no DP fingering input (train converts v2 dataset; eval never calls DPSolver).",
    )
    p_flow.add_argument("--seed", type=int, default=0, help="Offset for model-init, training and DAgger seeds.")
    p_flow.add_argument("--json-out", default=None, help="With --eval-only: save the results table as JSON.")
    p_flow.add_argument("--out", default=None)

    p_wm = sub.add_parser("bench-wm", help="Benchmark Base vs Model-Free RL vs Tactile-Context TD-MPC2.")
    p_wm.add_argument("--mxl", default=None)
    p_wm.add_argument("--window", nargs=2, type=float, default=None)
    p_wm.add_argument("--stiff", type=float, default=None)
    p_wm.add_argument("--gain", type=float, default=None)
    p_wm.add_argument("--damp", type=float, default=None)
    p_wm.add_argument("--drift", type=float, default=None)
    p_wm.add_argument("--device", default=None)
    p_wm.add_argument("--rollouts", type=int, default=6)
    p_wm.add_argument("--backend", choices=("torch", "numpy"), default=None)
    p_wm.add_argument("--multi-piece", action="store_true", help="Pretrain Tactile TD-MPC2 across multi-piece domain randomization.")
    p_wm.add_argument("--unseen-suite", action="store_true", help="Also benchmark 3 unseen perturbation regimes & unseen piece.")
    p_wm.add_argument("--seed", type=int, default=0, help="Random-source offset (0 = reference run).")
    p_wm.add_argument("--hold-reward", type=float, default=0.0, help="Dense frame-hold reward ablation (0 = strike-only).")
    p_wm.add_argument("--unintended-hold-penalty", type=float, default=0.0)
    p_wm.add_argument("--out", default="outputs/tdmpc2_world_model.pt")
    p_wm.add_argument("--json-out", default="outputs/tactile_tdmpc2_bench.json")

    p_cmp = sub.add_parser("compare", help="Compare a generated plan JSON against a reference JSON.")
    p_cmp.add_argument("--reference", required=True, help="Path to reference plan JSON.")
    p_cmp.add_argument("--candidate", required=True, help="Path to candidate plan JSON.")
    p_cmp.add_argument("--onset-tolerance", type=float, default=0.03)

    p_pdf = sub.add_parser("export-pdf", help="Export a plan JSON to a publication-ready PDF (piano roll + wrist trajectories).")
    p_pdf.add_argument("plan", help="Input plan JSON path.")
    p_pdf.add_argument("--out", default=None, help="Output PDF path (defaults to <plan>_plan.pdf).")
    p_pdf.add_argument("--title", default=None, help="Optional custom figure title.")

    p_rep = sub.add_parser("report", help="Render the README benchmark tables from outputs/*.json.")
    p_rep.add_argument("--section", action="append", default=None, help="Only this section (repeatable).")

    p_dl = sub.add_parser("download-assets", help="Check or download optional pretrained checkpoints and SoundFont.")
    p_dl.add_argument("--check", action="store_true", help="Show local presence and sizes of optional assets.")
    p_dl.add_argument("--release-url", default=None, help="Base URL hosting asset files (GitHub Releases / HuggingFace).")
    p_dl.add_argument("--only", nargs="+", default=None, help="Subset of asset names to download.")
    p_dl.add_argument("--force", action="store_true", help="Overwrite existing local files.")

    return parser


def _plan_pedal_intervals(plan_path: str):
    """Explicit sustain-pedal intervals stored in a plan JSON (as `confirm` uses), if any."""
    import json

    if not plan_path.lower().endswith(".json"):
        return None
    try:
        with open(plan_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and raw.get("pedal_intervals"):
        return [(float(a), float(b)) for a, b in raw["pedal_intervals"]]
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "plan":
        from scripts.run_pipeline import run as run_pipeline

        run_pipeline(
            args.infile,
            args.out,
            roll_chords=args.roll_chords,
            neural_model=args.neural_model,
            neural_weight=args.neural_weight,
        )
        return 0

    if args.command == "play":
        from src.control.player import HandPlayer, load_events

        events = load_events(args.plan)
        pedal_intervals = _plan_pedal_intervals(args.plan)
        if args.policy == "flow":
            from scripts.train_flow_generalist import play_with_flow_policy

            ignored = [
                flag for flag, on in (
                    ("--realtime", args.realtime),
                    ("--hardware-realistic", args.hardware_realistic),
                    ("--max-qdot", args.max_qdot != 28.0),
                ) if on
            ]
            if ignored:
                print(f"Note: {', '.join(ignored)} not supported with --policy flow; ignoring.")

            res = play_with_flow_policy(
                events,
                args.policy_path,
                hands=args.hands,
                dual_arm=args.dual_arm,
                hinged=args.hinged,
                viewer=not args.no_viewer,
            )
        elif args.dual_arm:
            from src.control.dual_arm_ik import DualArmConcertPlayer

            qdot = 3.1 if args.hardware_realistic else args.max_qdot
            res = DualArmConcertPlayer(hinged=args.hinged).play(
                events,
                hands=args.hands,
                viewer=not args.no_viewer,
                realtime=args.realtime,
                max_qdot=qdot,
                pedal_intervals=pedal_intervals,
            ).play
        else:
            import os

            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            model_path = os.path.join(repo_root, "assets", "scene_shadow_hinged.xml") if args.hinged else None
            res = HandPlayer(model_path=model_path).play(
                events,
                viewer=not args.no_viewer,
                realtime=args.realtime,
                hands=args.hands,
                pedal_intervals=pedal_intervals,
            )
        print(
            f"Played {res.duration:.2f}s | strikes={len(res.strikes)} | "
            f"strays={len(res.strays)} | hand_collisions={res.hand_collisions} | "
            f"layer_a_qp_steps={res.layer_a_qp_steps}"
        )
        return 0

    if args.command == "confirm":
        from scripts.confirm_play import confirm

        return confirm(args.plan, hands=args.hands)

    if args.command == "render":
        from scripts.render_video import render_plan_video

        render_plan_video(
            args.plan,
            args.out,
            hands=args.hands,
            fps=args.fps,
            width=args.width,
            height=args.height,
            max_seconds=args.max_seconds,
            window=tuple(args.window) if args.window else None,
            dual_arm=args.dual_arm,
            hinged=args.hinged,
            neural_model=args.neural_model,
            neural_weight=args.neural_weight,
            policy=args.policy,
            policy_path=args.policy_path,
            camera=args.camera,
            hud=not args.no_hud,
        )
        return 0

    if args.command == "dual-arm":
        from scripts.bench_dual_arm import run_dual_arm_benchmark

        qdot = 3.1 if args.hardware_realistic else args.max_qdot
        custom_qdot = not args.hardware_realistic and args.max_qdot != 28.0
        suffix = "".join(
            tag for tag, on in (
                ("_tier3", args.tier3),
                ("_hinged", args.hinged),
                ("_kuka31", args.hardware_realistic),
                (f"_qdot{args.max_qdot:g}", custom_qdot),
            ) if on
        )
        run_dual_arm_benchmark(
            json_out=args.json_out or f"outputs/dual_arm{suffix}_bench.json",
            include_tier3=args.tier3,
            hinged=args.hinged,
            max_qdot=qdot,
        )
        return 0

    if args.command == "bench-dynamics":
        from scripts.bench_dynamics import run_repertoire_dynamics

        run_repertoire_dynamics(json_out=args.json_out)
        return 0

    if args.command == "teleop":
        from src.control.midi_teleop import main as teleop_main

        tel_argv = ["--split", str(args.split), "--max-seconds", str(args.max_seconds)]
        if args.midi_file:
            tel_argv.extend(["--midi-file", args.midi_file])
        if args.midi_port:
            tel_argv.extend(["--midi-port", args.midi_port])
        if args.keyboard:
            tel_argv.append("--keyboard")
        if args.viewer:
            tel_argv.append("--viewer")
        if args.realtime:
            tel_argv.append("--realtime")
        teleop_main(tel_argv)
        return 0

    if args.command == "bench":
        from scripts.benchmark_ladder import main as bench_main

        bench_argv = ["--suite", args.suite, "--tier", args.tier]
        if args.full:
            bench_argv.append("--full")
        if args.model:
            bench_argv.extend(["--model", args.model])
        if args.neural_model:
            bench_argv.extend(["--neural-model", args.neural_model, "--neural-weight", str(args.neural_weight)])
        if args.json_out:
            bench_argv.extend(["--json-out", args.json_out])
        sys.argv = ["benchmark_ladder.py"] + bench_argv
        bench_main()
        return 0

    if args.command == "bench-full":
        from scripts.bench_full_length import main as bfull_main

        sys.argv = ["bench_full_length.py", "--json-out", args.json_out]
        bfull_main()
        return 0

    if args.command == "eval":
        from scripts.eval_fingering import main as eval_main

        eval_argv: List[str] = []
        if args.pig_dir:
            eval_argv.extend(["--pig-dir", args.pig_dir])
        if args.mxl_dir:
            eval_argv.extend(["--mxl-dir", args.mxl_dir])
        if args.neural_model:
            eval_argv.extend(["--neural-model", args.neural_model, "--neural-weight", str(args.neural_weight)])
        if args.extended:
            eval_argv.append("--extended")
        sys.argv = ["eval_fingering.py"] + eval_argv
        eval_main()
        return 0

    if args.command == "train-fingering":
        from scripts.train_neural_fingering import main as nf_main

        nf_argv = [
            "train_neural_fingering.py",
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--weight", str(args.weight),
            "--out", args.out,
            "--json-out", args.json_out,
            "--seed", str(args.seed),
        ]
        if args.pig_dir:
            nf_argv.extend(["--pig-dir", args.pig_dir])
        if args.mxl_dir:
            nf_argv.extend(["--mxl-dir", args.mxl_dir])
        sys.argv = nf_argv
        nf_main()
        return 0

    if args.command == "train-rl":
        from scripts.train_residual_rl import main as rl_main

        rl_argv = [
            "train_residual_rl.py",
            "--mxl", args.mxl,
            "--window", str(args.window[0]), str(args.window[1]),
            "--hands", args.hands,
            "--iters", str(args.iters),
            "--pop", str(args.pop),
            "--sigma", str(args.sigma),
            "--lr", str(args.lr),
            "--backend", args.backend,
            "--out", args.out,
        ]
        if args.no_dr:
            rl_argv.append("--no-dr")
        sys.argv = rl_argv
        rl_main()
        return 0

    if args.command == "tune-dp":
        from scripts.tune_dp_weights import tune_weights

        tune_weights(trials=args.trials, pig_dir=args.pig_dir)
        return 0

    if args.command == "showcase":
        from scripts.build_showcase import build_showcase

        build_showcase(args.out)
        return 0

    if args.command == "demo":
        from scripts.app_demo import main as demo_main

        demo_argv = ["--host", args.host, "--port", str(args.port), "--backend", args.backend]
        if args.share:
            demo_argv.append("--share")
        demo_main(demo_argv)
        return 0

    if args.command == "dataset":
        from scripts.generate_dataset import (
            collect_score_entries,
            generate_dataset,
            generate_mirror_dataset,
        )

        entries = collect_score_entries(
            max_pieces=args.max_pieces,
            all_builtin=args.all_builtin,
            extra_dir=args.extra_dir,
            music21_corpus=args.music21_corpus,
        )
        if args.mode == "mirror":
            out = args.out or "outputs/mirror_teacher_dataset.npz"
            hz = args.hz if args.hz is not None else 40.0
            generate_mirror_dataset(
                entries,
                out_path=out,
                sample_hz=hz,
                full=args.full,
                max_sec=args.max_sec,
                workers=args.workers,
                obs_version=args.obs_version,
            )
        else:
            out = args.out or "outputs/kinematic_teacher_dataset.npz"
            hz = args.hz if args.hz is not None else 20.0
            generate_dataset(entries, out_path=out, sample_hz=hz, full=args.full)
        return 0

    if args.command == "train-flow":
        from scripts.train_flow_generalist import main as flow_main

        flow_argv = [
            "train_flow_generalist.py",
            "--dataset", args.dataset,
            "--chunk-size", str(args.chunk_size),
            "--chunk-stride", str(args.chunk_stride),
            "--exec-steps", str(args.exec_steps),
            "--d-model", str(args.d_model),
            "--layers", str(args.layers),
            "--heads", str(args.heads),
            "--gantry-weight", str(args.gantry_weight),
            "--ensemble-k", str(args.ensemble_k),
            "--epochs", str(args.epochs),
            "--dagger-rounds", str(args.dagger_rounds),
            "--dagger-pieces", str(args.dagger_pieces),
            "--dagger-epochs", str(args.dagger_epochs),
            "--dropout", str(args.dropout),
            "--obs-noise", str(args.obs_noise),
        ]
        if args.backend:
            flow_argv.extend(["--backend", args.backend])
        if args.batch_size is not None:
            flow_argv.extend(["--batch-size", str(args.batch_size)])
        if args.lr is not None:
            flow_argv.extend(["--lr", str(args.lr)])
        if args.device:
            flow_argv.extend(["--device", args.device])
        if args.no_ensemble:
            flow_argv.append("--no-ensemble")
        if args.streaming:
            flow_argv.append("--streaming")
        if args.keep_proprio:
            flow_argv.append("--keep-proprio")
        if args.eval_only:
            flow_argv.append("--eval-only")
        if args.checkpoint:
            flow_argv.extend(["--checkpoint", args.checkpoint])
        if args.hinged:
            flow_argv.append("--hinged")
        if args.dual_arm:
            flow_argv.append("--dual-arm")
        if args.holdout:
            flow_argv.extend(["--holdout", args.holdout])
        flow_argv.extend(
            ["--val-holdout", args.val_holdout, "--val-count", str(args.val_count), "--val-seed", str(args.val_seed)]
        )
        if args.overwrite:
            flow_argv.append("--overwrite")
        if args.fingering_free:
            flow_argv.append("--fingering-free")
        flow_argv.extend(["--seed", str(args.seed)])
        if args.json_out:
            flow_argv.extend(["--json-out", args.json_out])
        if args.out:
            flow_argv.extend(["--out", args.out])
        sys.argv = flow_argv
        flow_main()
        return 0

    if args.command == "bench-wm":
        from scripts.benchmark_world_model import main as wm_main

        wm_argv = [
            "benchmark_world_model.py",
            "--rollouts", str(args.rollouts),
            "--out", args.out,
            "--json-out", args.json_out,
            "--seed", str(args.seed),
            "--hold-reward", str(args.hold_reward),
            "--unintended-hold-penalty", str(args.unintended_hold_penalty),
        ]
        if args.mxl:
            wm_argv.extend(["--mxl", args.mxl])
        if args.window is not None:
            wm_argv.extend(["--window", str(args.window[0]), str(args.window[1])])
        if args.stiff is not None:
            wm_argv.extend(["--stiff", str(args.stiff)])
        if args.gain is not None:
            wm_argv.extend(["--gain", str(args.gain)])
        if args.damp is not None:
            wm_argv.extend(["--damp", str(args.damp)])
        if args.drift is not None:
            wm_argv.extend(["--drift", str(args.drift)])
        if args.device:
            wm_argv.extend(["--device", args.device])
        if args.backend:
            wm_argv.extend(["--backend", args.backend])
        if args.multi_piece:
            wm_argv.append("--multi-piece")
        if args.unseen_suite:
            wm_argv.append("--unseen-suite")
        sys.argv = wm_argv
        wm_main()
        return 0

    if args.command == "compare":
        from src.eval.compare_to_reference import load_events as load_cmp_events, pretty_print_metrics
        from src.eval.metrics import compute_all_metrics

        m = compute_all_metrics(
            load_cmp_events(args.reference),
            load_cmp_events(args.candidate),
            onset_tolerance=args.onset_tolerance,
        )
        pretty_print_metrics(m, onset_tolerance=args.onset_tolerance)
        return 0

    if args.command == "export-pdf":
        import os
        from src.render.export_pdf import plot_plan_to_pdf

        pdf_out = args.out or (os.path.splitext(args.plan)[0] + "_plan.pdf")
        plot_plan_to_pdf(args.plan, pdf_out, title=args.title)
        return 0

    if args.command == "report":
        from scripts.report_tables import main as report_main

        rep_argv: List[str] = []
        for sec in args.section or []:
            rep_argv.extend(["--section", sec])
        return report_main(rep_argv)

    if args.command == "download-assets":
        from src.assets_cli import main as assets_main

        dl_argv: List[str] = []
        if args.check:
            dl_argv.append("--check")
        if args.release_url:
            dl_argv.extend(["--release-url", args.release_url])
        if args.only:
            dl_argv.extend(["--only"] + list(args.only))
        if args.force:
            dl_argv.append("--force")
        return assets_main(dl_argv)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
