"""Sim-to-Real Robustness Benchmark: Base vs. Model-Free Residual RL vs. TD-MPC2 World-Model MPC.

Simulates a harsh unmodeled sim-to-real physics mismatch (stiffer keys, weaker
finger servos, and lateral hand-to-keyboard calibration drift) and compares
adaptation from a tiny budget of physical rollouts:
  1. Unadapted Base Controller (`action = 0`)
  2. Model-Free Residual RL (ES, same rollout budget)
  3. Contact-Aware Latent World Model + Online MPPI MPC:
     - `--backend torch` (default when PyTorch is installed): Full PyTorch
       `TDMPC2WorldModel` (SimNorm encoder + multi-step latent dynamics +
       Two-Hot SymLog distributional reward & 5-head Q-value ensemble +
       10-D fingertip tactile force prediction head + learned policy prior +
       multi-iteration MPPI with terminal Q bootstrapping), with optional
       `--multi-piece` domain-randomized pretraining across conservatory pieces!
     - `--backend numpy`: Compact pure-NumPy `ResidualLatentWorldModel`.

Reports official RoboPianist 20 Hz Frame F1, ±60ms Onset F1, Hits, Strays,
Reward, and Tactile Force Prediction MAE.

Usage:
    PYTHONPATH=. python scripts/benchmark_world_model.py --backend torch --multi-piece
    PYTHONPATH=. python scripts/benchmark_world_model.py --backend numpy --rollouts 6
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, prepare_entry_events
from scripts.generate_dataset import extract_tactile_forces
from scripts.train_residual_rl import build_excerpt_events
from src.eval.metrics import compute_robopianist_f1
from src.rl.env import BimanualPianoResidualEnv
from src.rl.flow_policy import HAS_TORCH
from src.rl.policy import ResidualMLPPolicy
from src.rl.world_model import (
    LatentMPPIPlanner,
    ResidualLatentWorldModel,
    TDMPC2Planner,
    TDMPC2WorldModel,
)


class PerturbedPianoEnv(BimanualPianoResidualEnv):
    """Sim-to-real perturbed environment: stiff keys + weak actuators + lateral drift."""

    def __init__(
        self,
        events,
        key_stiff_scale: float = 1.65,
        act_gain_scale: float = 0.55,
        lateral_drift_m: float = 0.0070,
        **kwargs,
    ) -> None:
        super().__init__(events=events, randomize_physics=False, **kwargs)
        self.key_stiff_scale = float(key_stiff_scale)
        self.act_gain_scale = float(act_gain_scale)
        self.lateral_drift_m = float(lateral_drift_m)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        for midi, base_k in self._base_key_stiff.items():
            jid = mujoco.mj_name2id(self.player.model, mujoco.mjtObj.mjOBJ_JOINT, f"k{midi}")
            if jid >= 0:
                self.player.model.jnt_stiffness[jid] = base_k * self.key_stiff_scale
        self.player._counterweight_keys_for_gravity()
        for aid in range(self.player.model.nu):
            name = mujoco.mj_id2name(self.player.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if name.startswith(("rh_A_", "lh_A_")):
                g = float(self._base_act_gain[aid]) * self.act_gain_scale
                self.player.model.actuator_gainprm[aid, 0] = g
                self.player.model.actuator_biasprm[aid, 1] = -g
        # Sync arm flexion gain snapshots so active-strike impedance scales down proportionally
        for arm in self._active_arms:
            for aids in arm._flex_acts.values():
                for aid in aids:
                    arm._base_flex_kp[aid] = float(self.player.model.actuator_gainprm[aid, 0])
        return obs, info

    def _apply_residual(self, arm, act_slice: np.ndarray) -> None:
        drifted = act_slice.copy()
        drifted[0] = float(
            np.clip(drifted[0] + self.lateral_drift_m / max(self.gantry_residual_m, 1e-6), -2.5, 2.5)
        )
        super()._apply_residual(arm, drifted)

    def step(self, action: np.ndarray):
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.ACT_DIM), -1.0, 1.0).copy()
        # Ensure BOTH right-hand and left-hand slices trigger _apply_residual so
        # lateral_drift_m is authentically applied to both hands even when action == 0!
        if not np.any(act[:8]):
            act[0] = 1e-7
        if not np.any(act[8:16]):
            act[8] = 1e-7
        obs, r, terminated, truncated, info = super().step(act)
        info["tactile"] = np.tanh(extract_tactile_forces(self.player) * 0.2)
        return obs, r, terminated, truncated, info


def run_eval_with_f1(env: PerturbedPianoEnv, act_fn, seed: int = 0) -> Dict[str, float]:
    obs, info = env.reset(seed=seed)
    total_r = 0.0
    key_frames = []
    strikes = []
    held = set()
    terminated = False
    while not terminated:
        action = act_fn(obs)
        obs, r, terminated, truncated, info = env.step(action)
        total_r += float(r)
        k_row = obs[22:110] >= 1.0
        key_frames.append(k_row)
        for col in np.where(k_row)[0]:
            m = int(col) + 21
            if m not in held:
                held.add(m)
                strikes.append((info["time"], m))
        for m in list(held):
            if obs[22 + (m - 21)] < 0.45:
                held.discard(m)
        if truncated:
            break

    planned = [(n.pitch, n.onset, n.release) for n in env._intended_notes]
    f1m = compute_robopianist_f1(
        planned, np.asarray(key_frames, dtype=bool), strikes, fps=env.control_hz, onset_tol=0.060
    )
    return {
        "reward": total_r,
        "hits": info["hits"],
        "planned": info["planned"],
        "strays": info["strays"],
        "frame_f1": f1m.frame_f1,
        "onset_f1": f1m.onset_f1,
    }


def collect_multi_piece_dr_buffer(
    piece_indices: Tuple[int, ...] = (0, 3, 9, 12),
    episodes_per_piece: int = 2,
    seed: int = 11,
) -> Dict[str, np.ndarray]:
    """Collect multi-piece domain-randomized transitions + 10-D tactile forces for TD-MPC2."""
    rng = np.random.default_rng(seed)
    obs_l, act_l, next_l, rew_l, tac_l, done_l, ep_l = [], [], [], [], [], [], []
    ep_counter = 0
    for pidx in piece_indices:
        if pidx >= len(CONSERVATORY_SUITE):
            continue
        entry = CONSERVATORY_SUITE[pidx]
        all_ev, hands = prepare_entry_events(entry, full=False)
        # Keep fast 2.5s dense window per piece for rapid multi-piece DR pretraining
        ev_win = [dict(e) for e in all_ev if 0.0 <= e["onset_sec"] <= 3.0]
        if len(ev_win) < 4:
            continue
        for k in range(episodes_per_piece):
            stiff = float(rng.uniform(0.75, 1.55))
            gain = float(rng.uniform(0.55, 1.15))
            drift = float(rng.uniform(-0.006, 0.006))
            p_env = PerturbedPianoEnv(
                events=ev_win,
                hands=hands,
                control_hz=20.0,
                gantry_residual_m=0.010,
                key_stiff_scale=stiff,
                act_gain_scale=gain,
                lateral_drift_m=drift,
            )
            o, _ = p_env.reset(seed=ep_counter)
            bias = np.zeros(p_env.ACT_DIM, dtype=np.float32)
            # Mix zero and counter-drift exploratory actions
            if k % 2 == 1:
                cx = float(np.clip(-drift / 0.010, -0.8, 0.8))
                bias[[0, 8]] = cx
                bias[[3, 4, 5, 6, 7, 11, 12, 13, 14, 15]] = float(np.clip((1.0 - gain) * 0.6, -0.3, 0.4))
            done = False
            while not done:
                a = np.clip(bias + rng.normal(0.0, 0.12, size=p_env.ACT_DIM), -1.0, 1.0).astype(np.float32)
                no, r, done, trunc, info = p_env.step(a)
                obs_l.append(o)
                act_l.append(a)
                next_l.append(no)
                rew_l.append(r)
                tac_l.append(info["tactile"])
                done_l.append(1.0 if done else 0.0)
                ep_l.append(ep_counter)
                o = no
                if trunc:
                    break
            ep_counter += 1

    return {
        "obs": np.stack(obs_l),
        "act": np.stack(act_l),
        "next_obs": np.stack(next_l),
        "reward": np.asarray(rew_l, dtype=np.float32),
        "tactile": np.stack(tac_l),
        "done": np.asarray(done_l, dtype=np.float32),
        "episode_id": np.asarray(ep_l, dtype=np.int32),
        "episodes": ep_counter,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Base vs Model-Free RL vs TD-MPC2 World-Model MPC.")
    parser.add_argument("--mxl", default="data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl")
    parser.add_argument("--window", nargs=2, type=float, default=[8.8, 10.8])
    parser.add_argument("--rollouts", type=int, default=6, help="Real-world interaction rollout budget.")
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy"),
        default="torch" if HAS_TORCH else "numpy",
    )
    parser.add_argument("--multi-piece", action="store_true", help="Pretrain TD-MPC2 on multi-piece DR buffer.")
    parser.add_argument("--stiff", type=float, default=1.65)
    parser.add_argument("--gain", type=float, default=0.55)
    parser.add_argument("--drift", type=float, default=0.0070)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="outputs/tdmpc2_world_model.pt")
    args = parser.parse_args()

    events = build_excerpt_events(args.mxl, (args.window[0], args.window[1]))
    env = PerturbedPianoEnv(
        events=events,
        hands="both",
        control_hz=20.0,
        gantry_residual_m=0.010,
        key_stiff_scale=args.stiff,
        act_gain_scale=args.gain,
        lateral_drift_m=args.drift,
    )

    # 1. Unadapted Base Controller (action = 0)
    r_base = run_eval_with_f1(env, lambda o: np.zeros(env.ACT_DIM, dtype=np.float32))

    # 2. Model-Free Residual RL (same rollout budget)
    t_mf = time.perf_counter()
    mf_pol = ResidualMLPPolicy(obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, hidden_dim=48, seed=1)
    rng = np.random.default_rng(1)
    theta = mf_pol.get_params()
    best_mf_r = r_base["reward"]
    best_mf_theta = theta.copy()
    for _ in range(args.rollouts // 2):
        eps = rng.normal(0.0, 1.0, size=theta.shape).astype(np.float32)
        mf_pol.set_params(theta + 0.08 * eps)
        rp = run_eval_with_f1(env, mf_pol.act)["reward"]
        mf_pol.set_params(theta - 0.08 * eps)
        rm = run_eval_with_f1(env, mf_pol.act)["reward"]
        theta = theta + 0.03 * np.sign(rp - rm) * eps
        for cand_r, cand_t in ((rp, theta + 0.08 * eps), (rm, theta - 0.08 * eps)):
            if cand_r > best_mf_r:
                best_mf_r = cand_r
                best_mf_theta = cand_t.copy()
    mf_pol.set_params(best_mf_theta)
    r_mf = run_eval_with_f1(env, mf_pol.act)
    mf_sec = time.perf_counter() - t_mf

    # 3. Contact-Aware World Model + Online MPPI MPC (same rollout budget!)
    t_wm = time.perf_counter()
    obs_l: List[np.ndarray] = []
    act_l: List[np.ndarray] = []
    next_l: List[np.ndarray] = []
    rew_l: List[float] = []
    tac_l: List[np.ndarray] = []
    done_l: List[float] = []
    ep_l: List[int] = []
    ep_id = 0

    if args.backend == "torch":
        wm = TDMPC2WorldModel(
            obs_dim=env.OBS_DIM,
            act_dim=env.ACT_DIM,
            latent_dim=128,
            hidden_dim=256,
            tactile_dim=10,
            num_q=5,
            num_bins=51,
            device=args.device,
        )
        if args.multi_piece:
            dr_buf = collect_multi_piece_dr_buffer(episodes_per_piece=2, seed=11)
            pre_stats = wm.fit(
                dr_buf["obs"],
                dr_buf["act"],
                dr_buf["next_obs"],
                dr_buf["reward"],
                tactile=dr_buf["tactile"],
                done=dr_buf["done"],
                episode_id=dr_buf["episode_id"],
                horizon=3,
                epochs=35,
                batch_size=128,
            )
            print(
                f"[TD-MPC2 Multi-Piece DR Pretrain | {wm.device} | {wm.num_parameters/1e6:.2f}M params] "
                f"{len(dr_buf['obs'])} transitions ({dr_buf['episodes']} DR episodes) | "
                f"dyn_mse={pre_stats['dyn_mse']:.5f} rew_mse={pre_stats['rew_mse']:.4f} "
                f"q_ce={pre_stats['q_ce']:.3f} tactile_l1={pre_stats['tactile_loss']:.4f}"
            )
    else:
        wm = ResidualLatentWorldModel(
            obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, latent_dim=48, hidden_dim=96
        )

    # Phase A: Exploratory rollouts spanning lateral/depth compensation
    explore_biases = [
        np.zeros(env.ACT_DIM, dtype=np.float32),
        np.array([-0.55, 0, 0, 0.25, 0.25, 0.25, 0.25, 0.25, -0.55, 0, 0, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32),
        np.array([-0.75, 0, -0.10, 0.35, 0.35, 0.35, 0.35, 0.35, -0.75, 0, -0.10, 0.35, 0.35, 0.35, 0.35, 0.35], dtype=np.float32),
        np.array([0.35, 0, 0, -0.2, -0.2, -0.2, -0.2, -0.2, 0.35, 0, 0, -0.2, -0.2, -0.2, -0.2, -0.2], dtype=np.float32),
    ]
    n_init = min(len(explore_biases), max(2, args.rollouts - 2))
    best_bias = np.zeros(env.ACT_DIM, dtype=np.float32)
    best_ep_r = -1e9
    for ep in range(n_init):
        o, _ = env.reset(seed=ep)
        bias = explore_biases[ep]
        ep_r = 0.0
        done = False
        while not done:
            a = np.clip(bias + rng.normal(0.0, 0.06, size=env.ACT_DIM), -1.0, 1.0).astype(np.float32)
            no, r, done, trunc, info = env.step(a)
            obs_l.append(o); act_l.append(a); next_l.append(no); rew_l.append(r)
            tac_l.append(info["tactile"]); done_l.append(1.0 if done else 0.0); ep_l.append(ep_id)
            ep_r += float(r)
            o = no
            if trunc:
                break
        ep_id += 1
        if ep_r > best_ep_r:
            best_ep_r = ep_r
            best_bias = bias.copy()

    def _fit_wm(n_epochs: int) -> Dict[str, float]:
        if args.backend == "torch":
            return wm.fit(
                np.stack(obs_l),
                np.stack(act_l),
                np.stack(next_l),
                np.array(rew_l, dtype=np.float32),
                tactile=np.stack(tac_l),
                done=np.array(done_l, dtype=np.float32),
                episode_id=np.array(ep_l, dtype=np.int32),
                horizon=3,
                epochs=n_epochs,
                batch_size=64,
            )
        return wm.fit(
            np.stack(obs_l), np.stack(act_l), np.stack(next_l), np.array(rew_l), epochs=n_epochs
        )

    wm_stats = _fit_wm(55 if args.backend == "torch" else 65)
    if args.backend == "torch":
        planner = TDMPC2Planner(
            wm,
            horizon=4,
            num_samples=128,
            num_pi_trajs=16,
            num_iters=3,
            temperature=3.0,
            action_std=0.14,
            seed=7,
        )
    else:
        planner = LatentMPPIPlanner(
            wm, horizon=4, num_samples=80, temperature=3.0, action_std=0.18, seed=7
        )

    # Phase B: On-policy Dyna/MPPI rollouts + online world-model refit
    for ep in range(n_init, args.rollouts):
        o, _ = env.reset(seed=ep)
        planner.mean_plan[:] = best_bias[None, :]
        ep_r = 0.0
        done = False
        while not done:
            a = np.clip(planner.plan(o) + rng.normal(0.0, 0.04, size=env.ACT_DIM), -1.0, 1.0).astype(np.float32)
            no, r, done, trunc, info = env.step(a)
            obs_l.append(o); act_l.append(a); next_l.append(no); rew_l.append(r)
            tac_l.append(info["tactile"]); done_l.append(1.0 if done else 0.0); ep_l.append(ep_id)
            ep_r += float(r)
            o = no
            if trunc:
                break
        ep_id += 1
        wm_stats = _fit_wm(30 if args.backend == "torch" else 35)

    if args.backend == "torch" and args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        wm.save(args.out)

    planner.mean_plan[:] = best_bias[None, :]
    r_wm = run_eval_with_f1(env, planner.plan)
    wm_sec = time.perf_counter() - t_wm

    label = "PyTorch TD-MPC2 World-Model MPC" if args.backend == "torch" else "NumPy Residual World-Model MPC"
    print(
        f"\n=== Sim-to-Real Perturbation Benchmark "
        f"(+{int((args.stiff - 1)*100)}% Stiff Keys, -{int((1 - args.gain)*100)}% Gain, +{args.drift*1000:.1f}mm Drift) ==="
    )
    print("| Method | Rollouts | Hits | Strays | 20Hz F1 | ±60ms F1 | Reward |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, n_r, res in [
        ("Unadapted Base (action=0)", 0, r_base),
        (f"Model-Free Residual RL ({mf_sec:.1f}s)", args.rollouts, r_mf),
        (f"{label} ({wm_sec:.1f}s)", args.rollouts, r_wm),
    ]:
        print(
            f"| {name} | {n_r} | {res['hits']}/{res['planned']} | {res['strays']} | "
            f"{res['frame_f1']:.3f} | {res['onset_f1']:.3f} | {res['reward']:.2f} |"
        )
    if args.backend == "torch":
        tac_pred = wm.predict_tactile(np.stack(obs_l), np.stack(act_l))
        tac_mae = float(np.mean(np.abs(tac_pred - np.stack(tac_l))))
        print(
            f"TD-MPC2 fit ({wm.device}): dyn_mse={wm_stats['dyn_mse']:.5f}, "
            f"rew_mse={wm_stats['rew_mse']:.4f}, q_ce={wm_stats['q_ce']:.3f}, "
            f"tactile_mae={tac_mae:.4f} -> {args.out}"
        )
    else:
        print(f"World-Model fit: dyn_mse={wm_stats['dyn_mse']:.5f}, rew_mse={wm_stats['rew_mse']:.5f}")


if __name__ == "__main__":
    main()
