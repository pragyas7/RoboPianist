"""Train a residual RL policy on `BimanualPianoResidualEnv`.

Uses antithetic Augmented Random Search / OpenAI Evolution Strategies (ARS/ES)
with Adam updates in pure NumPy (zero PyTorch/Gymnasium dependency required),
starting from exact zero-action nominal DP+IK performance and optimizing dense
hit-rate, stray-free, collision-free residual corrections under optional physics
domain randomization.

If `stable_baselines3` + `gymnasium` are installed, `--backend sb3` is also
supported for PPO training.

Example:
    PYTHONPATH=. python scripts/train_residual_rl.py \
        --mxl data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl \
        --window 8.5 11.5 --iters 15 --pop 8 --out outputs/residual_policy.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Tuple

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.fingering.dp_solver import DPSolver, expand_rolled_chords, redistribute_two_staff_chords
from src.ingest.parse_musicxml import extract_note_table, notes_to_events, parse_score
from src.rl.env import BimanualPianoResidualEnv, _HAS_GYM
from src.rl.policy import ResidualMLPPolicy, evaluate_policy


def build_excerpt_events(
    mxl_path: str,
    window: Tuple[float, float],
    roll_chords: bool = True,
) -> List[dict]:
    score = parse_score(mxl_path)
    evs = [vars(e) for e in notes_to_events(extract_note_table(score))]
    t_lo, t_hi = window
    evs = [e for e in evs if t_lo <= e["onset_sec"] <= t_hi]
    if not evs:
        raise ValueError(f"No events in window {window} for {mxl_path}")
    t0 = min(e["onset_sec"] for e in evs)
    for e in evs:
        e["onset_sec"] = e["onset_sec"] - t0 + 0.35

    rh = [dict(e) for e in evs if e["staff"] == 1]
    lh = [dict(e) for e in evs if e["staff"] == 2]
    rh, lh, _ = redistribute_two_staff_chords(rh, lh)
    if roll_chords:
        rh = expand_rolled_chords(rh, "right")
        lh = expand_rolled_chords(lh, "left")
    for e, f in zip(rh, DPSolver("right").solve(rh)):
        e["fingering"] = f
    for e, f in zip(lh, DPSolver("left").solve(lh)):
        e["fingering"] = f
    return sorted(rh + lh, key=lambda x: (x["onset_sec"], x["staff"]))


def train_es(
    events: List[dict],
    hands: str = "both",
    iters: int = 12,
    pop_size: int = 6,
    sigma: float = 0.04,
    lr: float = 0.015,
    hidden_dim: int = 64,
    control_hz: float = 25.0,
    randomize_physics: bool = True,
    seed: int = 42,
    out_path: str = "outputs/residual_policy.npz",
) -> dict:
    env = BimanualPianoResidualEnv(
        events=events,
        hands=hands,
        control_hz=control_hz,
        randomize_physics=randomize_physics,
    )
    eval_env = BimanualPianoResidualEnv(
        events=events,
        hands=hands,
        control_hz=control_hz,
        randomize_physics=False,
    )

    policy = ResidualMLPPolicy(
        obs_dim=env.OBS_DIM,
        act_dim=env.ACT_DIM,
        hidden_dim=hidden_dim,
        seed=seed,
    )
    base_reward, base_info = evaluate_policy(eval_env, policy, seed=0)
    print(
        f"[ES] Nominal baseline (action=0): reward={base_reward:.2f} "
        f"hits={base_info['hits']}/{base_info['planned']} strays={base_info['strays']} "
        f"collisions={base_info['hand_collisions']}",
        flush=True,
    )

    theta = policy.get_params().copy()
    best_theta = theta.copy()
    best_reward = base_reward
    best_info = dict(base_info)

    # Adam state
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()

    for it in range(1, iters + 1):
        eps_list = [rng.normal(0.0, 1.0, size=theta.shape).astype(np.float32) for _ in range(pop_size)]
        r_plus = np.zeros(pop_size, dtype=np.float64)
        r_minus = np.zeros(pop_size, dtype=np.float64)

        for k, eps in enumerate(eps_list):
            ep_seed = seed * 1000 + it * 100 + k
            policy.set_params(theta + sigma * eps)
            r_plus[k], _ = evaluate_policy(env, policy, seed=ep_seed)
            policy.set_params(theta - sigma * eps)
            r_minus[k], _ = evaluate_policy(env, policy, seed=ep_seed)

        # Antithetic ES gradient estimate, reward differences scaled by their std (as in ARS)
        diffs = r_plus - r_minus
        std = float(np.std(diffs))
        if std > 1e-6:
            norm_diffs = diffs / std
        else:
            norm_diffs = diffs
        grad = np.zeros_like(theta)
        for k, eps in enumerate(eps_list):
            grad += norm_diffs[k] * eps
        grad /= max(1, pop_size)

        # Adam ascent step
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**it)
        v_hat = v / (1.0 - beta2**it)
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + eps_adam)

        policy.set_params(theta)
        # Note: the best iterate is chosen on, and reported for, this same deterministic episode,
        # so "best" is a training-set number and is never below the baseline by construction.
        val_r, val_info = evaluate_policy(eval_env, policy, seed=0)
        if val_r >= best_reward:
            best_reward = val_r
            best_theta = theta.copy()
            best_info = dict(val_info)

        print(
            f"[ES] iter {it:02d}/{iters:02d} | val_r={val_r:6.2f} "
            f"(hits={val_info['hits']}/{val_info['planned']}, strays={val_info['strays']}) "
            f"| best_r={best_reward:6.2f} | {time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

    policy.set_params(best_theta)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    policy.save(out_path)
    print(
        f"[ES] Saved best residual policy -> {out_path}\n"
        f"     Baseline: reward={base_reward:.2f} hits={base_info['hits']}/{base_info['planned']} strays={base_info['strays']}\n"
        f"     Best RL:  reward={best_reward:.2f} hits={best_info['hits']}/{best_info['planned']} strays={best_info['strays']}"
    )
    return {
        "baseline_reward": base_reward,
        "baseline_info": base_info,
        "best_reward": best_reward,
        "best_info": best_info,
        "checkpoint": out_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train residual RL policy for RoboPianist.")
    parser.add_argument(
        "--mxl",
        default="data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl",
        help="Input MusicXML score for training excerpt.",
    )
    parser.add_argument("--window", nargs=2, type=float, default=[8.8, 11.2], help="Excerpt [start, end] sec.")
    parser.add_argument("--hands", choices=("right", "left", "both"), default="both")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--pop", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=0.015)
    parser.add_argument("--no-dr", action="store_true", help="Disable physics domain randomization.")
    parser.add_argument("--out", default="outputs/residual_policy.npz")
    parser.add_argument("--backend", choices=("es", "sb3"), default="es")
    args = parser.parse_args()

    events = build_excerpt_events(args.mxl, (args.window[0], args.window[1]))
    if args.backend == "sb3":
        if not _HAS_GYM:
            raise SystemExit(
                "gymnasium is required for `--backend sb3`. Install `pip install -e '.[rl]'`."
            )
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise SystemExit(
                "stable_baselines3 is not installed in this environment. "
                "Use default `--backend es` (pure NumPy) or install `stable-baselines3 gymnasium`."
            ) from exc
        env = BimanualPianoResidualEnv(events=events, hands=args.hands, randomize_physics=not args.no_dr)
        model = PPO("MlpPolicy", env, verbose=1)
        model.learn(total_timesteps=args.iters * 500)
        model.save(args.out)
        return

    train_es(
        events=events,
        hands=args.hands,
        iters=args.iters,
        pop_size=args.pop,
        sigma=args.sigma,
        lr=args.lr,
        randomize_physics=not args.no_dr,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
