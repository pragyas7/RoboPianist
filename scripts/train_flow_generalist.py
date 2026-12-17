"""Train and evaluate a multi-song Conditional Flow Matching (OT-CFM) Generalist
distilled from our fast zero-shot kinematic teacher dataset.

Evaluates:
  1. Held-out action prediction MSE (in-distribution vs unseen songs).
  2. Closed-loop MuJoCo rollout measuring exact official RoboPianist 20 Hz Frame F1
     and ±50ms Onset F1 without calling the teacher FSM at test time.

Usage:
    PYTHONPATH=. python scripts/train_flow_generalist.py \
        --dataset outputs/kinematic_teacher_dataset.npz \
        --epochs 90 --out outputs/flow_generalist.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LadderEntry, prepare_entry_events
from scripts.confirm_play import _planned_notes
from scripts.generate_dataset import (
    apply_teacher_action,
    extract_teacher_obs,
)
from src.control.player import KEY_DOWN, HandPlayer, schedule_notes
from src.eval.metrics import compute_robopianist_f1
from src.rl.flow_policy import ConditionalFlowMatchingPolicy


def rollout_flow_policy_in_mujoco(
    policy: ConditionalFlowMatchingPolicy,
    entry: LadderEntry,
    ode_steps: int = 8,
) -> Dict[str, float]:
    """Closed-loop MuJoCo evaluation of the distilled Flow Matching Generalist."""
    all_ev, hands = prepare_entry_events(entry, full=False)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)
    planned, _ = _planned_notes(all_ev, hands=hands)

    player = HandPlayer()
    mujoco.mj_resetData(player.model, player.data)
    durs = []
    if rh_notes:
        _, dr = player.rh.init_run(rh_notes)
        player.rh.write_initial_state()
        durs.append(dr)
    if lh_notes and player.lh is not None:
        _, dl = player.lh.init_run(lh_notes)
        player.lh.write_initial_state()
        durs.append(dl)
    mujoco.mj_forward(player.model, player.data)

    duration = max(durs) if durs else 1.0
    dt = float(player.model.opt.timestep)
    stride = max(1, int(round(0.05 / dt)))  # 20 Hz control & evaluation grid
    has_gravity = abs(float(player.model.opt.gravity[2])) > 1e-6

    held_down = set()
    strikes = []
    key_roll = []

    step = 0
    t = 0.0
    while t <= duration:
        if step % stride == 0:
            obs = extract_teacher_obs(player, t, rh_notes, lh_notes)
            act = policy.sample_action(obs, num_steps=ode_steps, deterministic=True)
            apply_teacher_action(player, act, t=t, rh_notes=rh_notes, lh_notes=lh_notes)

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

        if step % stride == 0:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OT-CFM Flow Matching generalist policy.")
    parser.add_argument("--dataset", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--out", default="outputs/flow_generalist.npz")
    args = parser.parse_args()

    data = np.load(args.dataset)
    obs = data["obs"].astype(np.float32)
    act = data["action"].astype(np.float32)
    pid = data["piece_id"].astype(np.int32)
    unique_pids = sorted(int(x) for x in np.unique(pid))

    # Hold out the last piece for unseen zero-shot test evaluation
    held_out_pid = unique_pids[-1] if len(unique_pids) > 1 else -1
    train_mask = pid != held_out_pid
    val_mask = pid == held_out_pid

    pol = ConditionalFlowMatchingPolicy(
        obs_dim=obs.shape[1], act_dim=act.shape[1], hidden_dim=args.hidden
    )
    t0 = time.perf_counter()
    stats = pol.train_cfm(obs[train_mask], act[train_mask], epochs=args.epochs)
    wall = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pol.save(args.out)

    # Measure action MSE on train vs unseen held-out song
    tr_pred = pol.sample_action(obs[train_mask][:256], num_steps=8, deterministic=True)
    tr_mse = float(np.mean((tr_pred - act[train_mask][:256]) ** 2))
    va_mse = float(
        np.mean(
            (
                pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True)
                - act[val_mask][:256]
            )
            ** 2
        )
    ) if np.any(val_mask) else 0.0

    print(
        f"[OT-CFM] Trained on {int(train_mask.sum())} transitions ({len(unique_pids) - 1} songs) "
        f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
        f"train_act_mse={tr_mse:.4f} unseen_act_mse={va_mse:.4f} -> {args.out}"
    )

    # Closed-loop MuJoCo eval on 1 in-distribution piece + 1 unseen piece
    in_entry = CONSERVATORY_SUITE[unique_pids[0]]
    r_in = rollout_flow_policy_in_mujoco(pol, in_entry)
    print(
        f"[OT-CFM Closed-Loop In-Dist] {r_in['title']}: "
        f"20Hz F1={r_in['frame_f1']:.3f}, ±50ms Onset F1={r_in['onset_f1']:.3f} "
        f"(strikes={r_in['strikes']}/{r_in['planned']})"
    )
    if held_out_pid >= 0 and held_out_pid < len(CONSERVATORY_SUITE):
        un_entry = CONSERVATORY_SUITE[held_out_pid]
        r_un = rollout_flow_policy_in_mujoco(pol, un_entry)
        print(
            f"[OT-CFM Closed-Loop Unseen ] {r_un['title']}: "
            f"20Hz F1={r_un['frame_f1']:.3f}, ±50ms Onset F1={r_un['onset_f1']:.3f} "
            f"(strikes={r_un['strikes']}/{r_un['planned']})"
        )


if __name__ == "__main__":
    main()
