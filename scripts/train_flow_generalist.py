"""Train and evaluate a multi-song Flow Matching Generalist distilled from our
zero-shot kinematic teacher dataset.

Supports two backends:
  - `--backend torch` (default when PyTorch is installed):
    PyTorch Action-Chunking Flow Matching Transformer (`ActionChunkFlowTransformer`)
    with DiT AdaLN-Zero blocks, H-step action chunking, EMA weights, MPS/CUDA/CPU
    acceleration, and ACT-style receding-horizon temporal ensembling to eliminate
    1-step covariate shift.
  - `--backend numpy`:
    Zero-dependency pure-NumPy 1-step OT-CFM baseline (`ConditionalFlowMatchingPolicy`).

Evaluates:
  1. Held-out action prediction MSE (in-distribution vs unseen songs).
  2. Closed-loop MuJoCo rollout measuring exact official RoboPianist 20 Hz Frame F1
     and ±50ms Onset F1 without calling the teacher FSM at test time.

Usage:
    PYTHONPATH=. python scripts/train_flow_generalist.py \
        --dataset outputs/kinematic_teacher_dataset.npz \
        --backend torch --chunk-size 8 --epochs 120 --out outputs/flow_transformer.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Optional, Union

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LEGACY_SUITE, LadderEntry, prepare_entry_events
from scripts.confirm_play import _planned_notes
from scripts.generate_dataset import (
    apply_teacher_action,
    extract_teacher_action,
    extract_teacher_obs,
)
from src.control.player import KEY_DOWN, HandPlayer, schedule_notes
from src.eval.metrics import compute_robopianist_f1
from src.rl.flow_policy import (
    HAS_TORCH,
    ActionChunkController,
    ActionChunkFlowTransformer,
    ConditionalFlowMatchingPolicy,
)


def rollout_flow_policy_in_mujoco(
    policy: Union[ActionChunkFlowTransformer, ConditionalFlowMatchingPolicy],
    entry: LadderEntry,
    ode_steps: int = 8,
    exec_steps: int = 2,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.25,
) -> Dict[str, float]:
    """Closed-loop MuJoCo evaluation of the distilled Flow Matching Generalist."""
    all_ev, hands = prepare_entry_events(entry, full=False)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)
    planned, _ = _planned_notes(all_ev, hands=hands)

    player = HandPlayer()
    mujoco.mj_resetData(player.model, player.data)
    durs = []
    active_arms = []
    if rh_notes:
        _, dr = player.rh.init_run(rh_notes)
        player.rh.write_initial_state()
        durs.append(dr)
        active_arms.append(player.rh)
    if lh_notes and player.lh is not None:
        _, dl = player.lh.init_run(lh_notes)
        player.lh.write_initial_state()
        durs.append(dl)
        active_arms.append(player.lh)
    mujoco.mj_forward(player.model, player.data)

    # Match teacher's crisp flexion tracking impedance so distilled trajectories
    # press keys cleanly past KEY_DOWN=9mm without bounce.
    for arm in active_arms:
        for aids in arm._flex_acts.values():
            for aid in aids:
                kp = arm._base_flex_kp[aid] * 1.80
                kv = arm._base_flex_kv[aid] * 1.25
                player.model.actuator_gainprm[aid, 0] = kp
                player.model.actuator_biasprm[aid, 1] = -kp
                player.model.actuator_biasprm[aid, 2] = -kv

    duration = max(durs) if durs else 1.0
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(0.05 / dt)))  # 20 Hz control & evaluation grid
    has_gravity = abs(float(player.model.opt.gravity[2])) > 1e-6

    controller: Optional[ActionChunkController] = None
    if isinstance(policy, ActionChunkFlowTransformer):
        controller = ActionChunkController(
            policy,
            exec_steps=exec_steps,
            ode_steps=ode_steps,
            temporal_ensemble=temporal_ensemble,
            ensemble_k=ensemble_k,
        )

    held_down = set()
    strikes = []
    key_roll = []

    prev_act = extract_teacher_action(player, 0.0, rh_notes, lh_notes)
    curr_act = prev_act.copy()

    step = 0
    t = 0.0
    while t <= duration:
        sub = step % stride
        if sub == 0:
            obs = extract_teacher_obs(player, t, rh_notes, lh_notes)
            prev_act = curr_act
            if controller is not None:
                curr_act = controller.act(obs)
            else:
                curr_act = policy.sample_action(obs, num_steps=ode_steps, deterministic=True)

        # Smooth 1 kHz linear interpolation across each 50ms 20 Hz tick (zero step shock)
        alpha = min(1.0, (sub + 1) / float(max(1, stride // 2)))
        interp_act = (1.0 - alpha) * prev_act + alpha * curr_act
        apply_teacher_action(player, interp_act, t=t, rh_notes=rh_notes, lh_notes=lh_notes)

        if has_gravity:
            player.data.qfrc_applied[:] = 0.0
            player.data.qfrc_applied[player._arm_dofs] = player.data.qfrc_bias[player._arm_dofs]
        mujoco.mj_step(player.model, player.data)

        for midi, qadr in player._key_q.items():
            depth = float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0)
            if depth >= KEY_DOWN:
                if midi not in held_down:
                    held_down.add(midi)
                    strikes.append((round(t, 4), midi))
            elif depth < 0.0045:
                held_down.discard(midi)

        if sub == 0:
            row = np.zeros(88, dtype=bool)
            for midi, qadr in player._key_q.items():
                if float(player.data.qpos[qadr]) * player._key_scale.get(midi, 1.0) >= KEY_DOWN:
                    row[midi - 21] = True
            key_roll.append(row)

        step += 1
        t += dt

    f1m = compute_robopianist_f1(
        [(n.pitch, n.onset, n.release) for n in planned],
        np.asarray(key_roll, dtype=bool),
        strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    return {
        "title": entry.title,
        "frame_f1": f1m.frame_f1,
        "onset_f1": f1m.onset_f1,
        "strikes": len(strikes),
        "planned": len(planned),
    }


def _resolve_entry_for_pid(data, pid: int) -> Optional[LadderEntry]:
    by_path = {e.score_path: e for e in (CONSERVATORY_SUITE + LEGACY_SUITE)}
    if "score_paths" in data and 0 <= pid < len(data["score_paths"]):
        sp = str(data["score_paths"][pid])
        if sp in by_path:
            return by_path[sp]
        title = str(data["piece_names"][pid]) if "piece_names" in data else os.path.basename(sp)
        return LadderEntry("Extra", title, sp, "both", (0.0, 22.0))
    if 0 <= pid < len(CONSERVATORY_SUITE):
        return CONSERVATORY_SUITE[pid]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OT-CFM Flow Matching generalist policy.")
    parser.add_argument("--dataset", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy"),
        default="torch" if HAS_TORCH else "numpy",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--exec-steps", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=192, help="Hidden dim for NumPy backend.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.out is None:
        args.out = "outputs/flow_transformer.pt" if args.backend == "torch" else "outputs/flow_generalist.npz"

    data = np.load(args.dataset)
    obs = data["obs"].astype(np.float32)
    act = data["action"].astype(np.float32)
    pid = data["piece_id"].astype(np.int32)
    unique_pids = sorted(int(x) for x in np.unique(pid))

    # Hold out the last piece for unseen zero-shot test evaluation
    held_out_pid = unique_pids[-1] if len(unique_pids) > 1 else -1
    train_mask = pid != held_out_pid
    val_mask = pid == held_out_pid

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()

    if args.backend == "torch":
        pol = ActionChunkFlowTransformer(
            obs_dim=obs.shape[1],
            act_dim=act.shape[1],
            chunk_size=args.chunk_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            device=args.device,
        )
        stats = pol.train_cfm(
            obs[train_mask],
            act[train_mask],
            piece_id=pid[train_mask],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        wall = time.perf_counter() - t0
        pol.save(args.out)

        tr_pred = pol.sample_action(obs[train_mask][:256], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act[train_mask][:256]) ** 2))
        va_mse = (
            float(
                np.mean(
                    (
                        pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True)
                        - act[val_mask][:256]
                    )
                    ** 2
                )
            )
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM Transformer | {pol.device} | {pol.num_parameters/1e6:.2f}M params | H={args.chunk_size}] "
            f"Trained on {int(train_mask.sum())} transitions ({max(1, len(unique_pids) - 1)} songs) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
            f"train_act_mse={tr_mse:.4f} unseen_act_mse={va_mse:.4f} -> {args.out}"
        )
    else:
        pol = ConditionalFlowMatchingPolicy(
            obs_dim=obs.shape[1], act_dim=act.shape[1], hidden_dim=args.hidden
        )
        stats = pol.train_cfm(obs[train_mask], act[train_mask], epochs=args.epochs)
        wall = time.perf_counter() - t0
        pol.save(args.out)

        tr_pred = pol.sample_action(obs[train_mask][:256], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act[train_mask][:256]) ** 2))
        va_mse = (
            float(
                np.mean(
                    (
                        pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True)
                        - act[val_mask][:256]
                    )
                    ** 2
                )
            )
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM NumPy] Trained on {int(train_mask.sum())} transitions ({max(1, len(unique_pids) - 1)} songs) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
            f"train_act_mse={tr_mse:.4f} unseen_act_mse={va_mse:.4f} -> {args.out}"
        )

    # Closed-loop MuJoCo eval on 1 in-distribution piece + 1 unseen piece
    in_entry = _resolve_entry_for_pid(data, unique_pids[0])
    if in_entry is not None:
        r_in = rollout_flow_policy_in_mujoco(
            pol,
            in_entry,
            exec_steps=args.exec_steps,
            temporal_ensemble=not args.no_ensemble,
        )
        print(
            f"[OT-CFM Closed-Loop In-Dist] {r_in['title']}: "
            f"20Hz F1={r_in['frame_f1']:.3f}, ±50ms Onset F1={r_in['onset_f1']:.3f} "
            f"(strikes={r_in['strikes']}/{r_in['planned']})"
        )
    if held_out_pid >= 0:
        un_entry = _resolve_entry_for_pid(data, held_out_pid)
        if un_entry is not None:
            r_un = rollout_flow_policy_in_mujoco(
                pol,
                un_entry,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
            )
            print(
                f"[OT-CFM Closed-Loop Unseen ] {r_un['title']}: "
                f"20Hz F1={r_un['frame_f1']:.3f}, ±50ms Onset F1={r_un['onset_f1']:.3f} "
                f"(strikes={r_un['strikes']}/{r_un['planned']})"
            )


if __name__ == "__main__":
    main()
