"""Train and evaluate a zero-shot multi-song Flow Matching Generalist distilled from
our kinematics-grounded bimanual teacher.

Supports two data/policy architectures (auto-detected from the `.npz` dataset):
  1. `mode="mirror"` (Z2 Mirror-Equivariant Single-Hand Action-Chunking Transformer):
     - Exploits exact RH<->LH X-mirror equivariance (`0.0000` joint difference across
       all 22 Shadow Hand DOFs) so ONE canonical 25-DOF Flow Matching Transformer
       controls both hands in a single batched MPS/CUDA GPU forward pass.
     - Zero absolute 88-key memorization shortcut (162-D purely hand-centric state
       with 8-note lookahead, 5-D finger one-hot, per-note key depth, tactile force,
       and bimanual separation context).
     - Anchor-consistent world-space chunk decoding (`build_anchored_chunks` +
       `MirroredBimanualController`) eliminates mid-chunk anchor jumps across note
       releases.
     - Supports online MuJoCo DAgger (`--dagger-rounds`) querying the exact 1 kHz
       kinematic teacher at neural-visited states to crush covariate shift.
  2. `mode="bimanual"` (legacy 202-D -> 50-D bimanual policy, PyTorch or pure-NumPy).

Usage:
    PYTHONPATH=. python scripts/train_flow_generalist.py \
        --dataset outputs/mirror_teacher_dataset.npz \
        --backend torch --chunk-size 12 --exec-steps 2 \
        --epochs 120 --dagger-rounds 2 --out outputs/flow_mirror_transformer.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.benchmark_ladder import CONSERVATORY_SUITE, LEGACY_SUITE, LadderEntry, prepare_entry_events
from scripts.confirm_play import _planned_notes
from scripts.generate_dataset import (
    ACT_DIM_MIRROR,
    FINGER_JOINT_SUFFIXES,
    OBS_DIM_MIRROR_V2,
    apply_teacher_action,
    extract_hand_mirror_obs,
    extract_hand_mirror_v2_obs,
    extract_hand_world_action,
    extract_teacher_action,
    extract_teacher_obs,
    strip_proprio_mirror_obs,
)
from src.control.player import KEY_DOWN, HandPlayer, schedule_notes
from src.eval.metrics import compute_robopianist_f1
from src.rl.flow_policy import (
    HAS_TORCH,
    ActionChunkController,
    ActionChunkFlowTransformer,
    ConditionalFlowMatchingPolicy,
    MirroredBimanualController,
    build_anchored_chunks,
)


def _command_world_action_direct(arm, act_world: np.ndarray) -> None:
    """Write a 25-D world-space target directly to MuJoCo actuators without mutating teacher state."""
    a = np.asarray(act_world, dtype=float).reshape(ACT_DIM_MIRROR)
    gantry = a[:3].copy()
    for ax_i, axis_n in enumerate(("tx", "ty", "tz")):
        lo, hi = arm._joint_range[arm._gantry_map[axis_n]]
        gantry[ax_i] = float(np.clip(gantry[ax_i], lo, hi))
    joints: Dict[str, float] = {}
    for j_i, suf in enumerate(FINGER_JOINT_SUFFIXES):
        jn = f"{arm.prefix}_{suf}"
        if jn in arm._joint_range:
            lo, hi = arm._joint_range[jn]
            joints[jn] = float(np.clip(a[3 + j_i], lo, hi))
    arm._command(gantry, joints)


def rollout_mirror_policy_in_mujoco(
    policy: ActionChunkFlowTransformer,
    entry: LadderEntry,
    sample_hz: float = 40.0,
    ode_steps: int = 8,
    exec_steps: int = 2,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.35,
    collect_dagger: bool = False,
    dagger_stream_base: int = 0,
    max_sec: Optional[float] = None,
    drop_proprio: bool = True,
    obs_version: str = "v1",
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Closed-loop MuJoCo evaluation (and optional online DAgger collection) for Z2 mirror policy."""
    eff_entry = entry
    if max_sec is not None:
        eff_entry = LadderEntry(entry.tier, entry.title, entry.score_path, entry.hands, (0.0, float(max_sec)))
    all_ev, hands = prepare_entry_events(eff_entry, full=False)
    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)
    planned, _ = _planned_notes(all_ev, hands=hands)

    player = HandPlayer()
    mujoco.mj_resetData(player.model, player.data)
    durs = []
    use_rh = bool(rh_notes) and hands in ("right", "both")
    use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
    active_arms = []
    if use_rh:
        fitted_rh, dr = player.rh.init_run(rh_notes)
        rh_notes = [n for cl, _, _ in fitted_rh for n in cl]
        player.rh.write_initial_state()
        durs.append(dr)
        active_arms.append(player.rh)
    elif player.lh is not None:
        park_tx = float(player.rh._joint_range[player.rh._gantry_map["tx"]][1])
        player.rh._gantry = np.array([park_tx, -0.508, 0.117], dtype=float)
        player.rh._joints = player.rh._idle_joints()
        player.rh.write_initial_state()
    if use_lh and player.lh is not None:
        fitted_lh, dl = player.lh.init_run(lh_notes)
        lh_notes = [n for cl, _, _ in fitted_lh for n in cl]
        player.lh.write_initial_state()
        durs.append(dl)
        active_arms.append(player.lh)
    elif player.lh is not None:
        park_tx = float(player.lh._joint_range[player.lh._gantry_map["tx"]][0])
        player.lh._gantry = np.array([park_tx, -0.508, 0.117], dtype=float)
        player.lh._joints = player.lh._idle_joints()
        player.lh.write_initial_state()
    mujoco.mj_forward(player.model, player.data)

    # Crisp flexion tracking impedance matching teacher's strike/hold stiffness
    if not collect_dagger:
        for arm in active_arms:
            for aids in arm._flex_acts.values():
                for aid in aids:
                    kp = arm._base_flex_kp[aid] * 1.95
                    kv = arm._base_flex_kv[aid] * 1.25
                    player.model.actuator_gainprm[aid, 0] = kp
                    player.model.actuator_biasprm[aid, 1] = -kp
                    player.model.actuator_biasprm[aid, 2] = -kv

    duration = max(durs) if durs else 1.0
    dt = float(player.model.opt.timestep)
    ctrl_stride = max(1, int(round(1.0 / (sample_hz * dt))))
    eval_stride = max(1, int(round(0.05 / dt)))  # official 20 Hz RoboPianist evaluation grid
    has_gravity = abs(float(player.model.opt.gravity[2])) > 1e-6

    ctrl = MirroredBimanualController(
        policy,
        exec_steps=exec_steps,
        ode_steps=ode_steps,
        temporal_ensemble=temporal_ensemble,
        ensemble_k=ensemble_k,
    )

    prev_rh = extract_hand_world_action(player.rh) if use_rh else None
    curr_rh = prev_rh.copy() if prev_rh is not None else None
    prev_lh = extract_hand_world_action(player.lh) if (use_lh and player.lh is not None) else None
    curr_lh = prev_lh.copy() if prev_lh is not None else None

    held_down = set()
    strikes = []
    key_roll = []

    dag_rh_o, dag_rh_a, dag_rh_ax = [], [], []
    dag_lh_o, dag_lh_a, dag_lh_ax = [], [], []

    step = 0
    t = 0.0
    while t <= duration:
        sub = step % ctrl_stride

        # During DAgger, run the shadow kinematic teacher on the neural-visited MuJoCo state
        # BEFORE overwriting actuators with the neural policy's command.
        if collect_dagger:
            for arm in active_arms:
                arm.step_control(t, dt)
            # Re-assert crisp tracking impedance for neural rollout execution
            for arm in active_arms:
                for aids in arm._flex_acts.values():
                    for aid in aids:
                        kp = arm._base_flex_kp[aid] * 1.95
                        kv = arm._base_flex_kv[aid] * 1.25
                        player.model.actuator_gainprm[aid, 0] = kp
                        player.model.actuator_biasprm[aid, 1] = -kp
                        player.model.actuator_biasprm[aid, 2] = -kv

        if sub == 0:
            obs_rh, ax_rh = (None, 0.0)
            obs_lh, ax_lh = (None, 0.0)
            obs_fn = extract_hand_mirror_v2_obs if obs_version == "v2" else extract_hand_mirror_obs
            if use_rh:
                obs_rh, ax_rh, _ = obs_fn(player, player.rh, rh_notes, player.lh, t)
                if obs_version != "v2" and drop_proprio:
                    obs_rh = strip_proprio_mirror_obs(obs_rh)
                if collect_dagger:
                    dag_rh_o.append(obs_rh)
                    dag_rh_a.append(extract_hand_world_action(player.rh))
                    dag_rh_ax.append(ax_rh)
            if use_lh and player.lh is not None:
                obs_lh, ax_lh, _ = obs_fn(player, player.lh, lh_notes, player.rh, t)
                if obs_version != "v2" and drop_proprio:
                    obs_lh = strip_proprio_mirror_obs(obs_lh)
                if collect_dagger:
                    dag_lh_o.append(obs_lh)
                    dag_lh_a.append(extract_hand_world_action(player.lh))
                    dag_lh_ax.append(ax_lh)

            act_rh, act_lh = ctrl.act_pair(obs_rh, ax_rh, obs_lh, ax_lh)
            if act_rh is not None:
                prev_rh = curr_rh
                curr_rh = act_rh
            if act_lh is not None:
                prev_lh = curr_lh
                curr_lh = act_lh

        alpha = min(1.0, (sub + 1) / float(max(1, ctrl_stride // 2)))
        if use_rh and prev_rh is not None and curr_rh is not None:
            _command_world_action_direct(player.rh, (1.0 - alpha) * prev_rh + alpha * curr_rh)
        if use_lh and player.lh is not None and prev_lh is not None and curr_lh is not None:
            _command_world_action_direct(player.lh, (1.0 - alpha) * prev_lh + alpha * curr_lh)
        if player.lh is not None and not use_lh:
            player.lh._command(player.lh._gantry, player.lh._joints)
        if not use_rh:
            player.rh._command(player.rh._gantry, player.rh._joints)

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

        if step % eval_stride == 0:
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
    metrics = {
        "title": entry.title,
        "frame_f1": f1m.frame_f1,
        "onset_f1": f1m.onset_f1,
        "strikes": len(strikes),
        "planned": len(planned),
    }

    dag_buf = None
    if collect_dagger:
        o_p, a_p, ax_p, s_p, stm_p = [], [], [], [], []
        if len(dag_rh_o) >= 2:
            n_r = len(dag_rh_o)
            o_p.append(np.stack(dag_rh_o, axis=0))
            a_p.append(np.stack(dag_rh_a, axis=0))
            ax_p.append(np.asarray(dag_rh_ax, dtype=np.float32))
            s_p.append(np.ones(n_r, dtype=np.float32))
            stm_p.append(np.full(n_r, dagger_stream_base, dtype=np.int32))
        if len(dag_lh_o) >= 2:
            n_l = len(dag_lh_o)
            o_p.append(np.stack(dag_lh_o, axis=0))
            a_p.append(np.stack(dag_lh_a, axis=0))
            ax_p.append(np.asarray(dag_lh_ax, dtype=np.float32))
            s_p.append(np.full(n_l, -1.0, dtype=np.float32))
            stm_p.append(np.full(n_l, dagger_stream_base + 1, dtype=np.int32))
        if o_p:
            dag_buf = {
                "obs": np.concatenate(o_p, axis=0),
                "action": np.concatenate(a_p, axis=0),
                "anchor_x": np.concatenate(ax_p, axis=0),
                "mirror_sign": np.concatenate(s_p, axis=0),
                "stream_id": np.concatenate(stm_p, axis=0),
            }
    return metrics, dag_buf


def rollout_flow_policy_in_mujoco(
    policy: Union[ActionChunkFlowTransformer, ConditionalFlowMatchingPolicy],
    entry: LadderEntry,
    ode_steps: int = 8,
    exec_steps: int = 2,
    temporal_ensemble: bool = True,
    ensemble_k: float = 0.25,
) -> Dict[str, float]:
    """Closed-loop MuJoCo evaluation of the legacy bimanual Flow Matching Generalist."""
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
    stride = max(1, int(round(0.05 / dt)))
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


def _select_holdout_pids(data, unique_pids: Sequence[int], holdout_arg: Optional[str]) -> List[int]:
    if holdout_arg:
        return [int(x) for x in holdout_arg.split(",") if x.strip()]
    if len(unique_pids) <= 1:
        return []
    # Prefer holding out Official RoboPianist pieces + Nocturne C# minor for rigorous zero-shot reporting
    names = [str(x) for x in data["piece_names"]] if "piece_names" in data else []
    preferred_substrings = ("Twinkle", "Nocturne Op.9/2", "Nocturne in C# minor")
    picked = [
        pid for pid in unique_pids
        if 0 <= pid < len(names) and any(sub in names[pid] for sub in preferred_substrings)
    ]
    if picked and len(picked) < len(unique_pids):
        return picked
    return [unique_pids[-1]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OT-CFM Flow Matching generalist policy.")
    parser.add_argument("--dataset", default="outputs/kinematic_teacher_dataset.npz")
    parser.add_argument(
        "--backend",
        choices=("torch", "numpy"),
        default="torch" if HAS_TORCH else "numpy",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--chunk-stride", type=int, default=2)
    parser.add_argument("--exec-steps", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--obs-noise", type=float, default=0.02)
    parser.add_argument("--hidden", type=int, default=192, help="Hidden dim for NumPy backend.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--dagger-rounds", type=int, default=1, help="Online MuJoCo DAgger rounds (mirror mode).")
    parser.add_argument("--dagger-pieces", type=int, default=6, help="Training pieces rolled out per DAgger round.")
    parser.add_argument("--dagger-epochs", type=int, default=12, help="Fine-tuning epochs per DAgger round.")
    parser.add_argument("--holdout", default=None, help="Comma-separated held-out piece_ids for unseen zero-shot test.")
    parser.add_argument("--keep-proprio", action="store_true", help="Keep raw self-qpos/qvel in mirror obs (disabled by default to prevent causal confusion).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ensemble-k", type=float, default=1.2)
    parser.add_argument("--gantry-weight", type=float, default=3.5)
    parser.add_argument("--no-ensemble", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data = np.load(args.dataset)
    mode = str(data["mode"]) if "mode" in data else "bimanual"
    sample_hz = float(data["sample_hz"]) if "sample_hz" in data else (40.0 if mode == "mirror" else 20.0)
    if args.out is None:
        if mode == "mirror":
            args.out = "outputs/flow_mirror_transformer.pt"
        else:
            args.out = "outputs/flow_transformer.pt" if args.backend == "torch" else "outputs/flow_generalist.npz"

    obs = data["obs"].astype(np.float32)
    act = data["action"].astype(np.float32)
    pid = data["piece_id"].astype(np.int32)
    unique_pids = sorted(int(x) for x in np.unique(pid))
    held_out_pids = _select_holdout_pids(data, unique_pids, args.holdout)
    train_pids = [p for p in unique_pids if p not in held_out_pids]
    train_mask = np.isin(pid, train_pids) if train_pids else np.ones(len(pid), dtype=bool)
    val_mask = np.isin(pid, held_out_pids) if held_out_pids else np.zeros(len(pid), dtype=bool)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()

    if mode == "mirror":
        obs_version = str(data["obs_version"]) if "obs_version" in data else ("v2" if obs.shape[1] == OBS_DIM_MIRROR_V2 else "v1")
        drop_proprio = (not args.keep_proprio) and (obs_version != "v2")
        if drop_proprio and obs.shape[1] >= 162:
            obs = strip_proprio_mirror_obs(obs)
        anc = data["anchor_x"].astype(np.float32)
        sgn = data["mirror_sign"].astype(np.float32)
        stm = data["stream_id"].astype(np.int32)

        obs_tr_c, act_tr_c = build_anchored_chunks(
            obs[train_mask],
            act[train_mask],
            anc[train_mask],
            sgn[train_mask],
            stm[train_mask],
            chunk_size=args.chunk_size,
            stride=args.chunk_stride,
        )
        obs_va_c, act_va_c = (
            build_anchored_chunks(
                obs[val_mask],
                act[val_mask],
                anc[val_mask],
                sgn[val_mask],
                stm[val_mask],
                chunk_size=args.chunk_size,
                stride=args.chunk_stride,
            )
            if np.any(val_mask)
            else (None, None)
        )

        pol = ActionChunkFlowTransformer(
            obs_dim=obs.shape[1],
            act_dim=act.shape[1],
            chunk_size=args.chunk_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            dropout=args.dropout,
            device=args.device,
        )
        stats = pol.train_cfm(
            obs_tr_c,
            act_tr_c,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            obs_noise_std=args.obs_noise,
            gantry_loss_weight=args.gantry_weight,
            obs_val=obs_va_c,
            act_val=act_va_c,
            log_every=5,
        )
        wall = time.perf_counter() - t0
        pol.save(args.out)

        tr_pred = pol.sample_action(obs_tr_c[:512], num_steps=8, deterministic=True)
        tr_mse = float(np.mean((tr_pred - act_tr_c[:512, 0, :]) ** 2))
        va_mse = (
            float(np.mean((pol.sample_action(obs_va_c[:512], num_steps=8, deterministic=True) - act_va_c[:512, 0, :]) ** 2))
            if obs_va_c is not None and len(obs_va_c) > 0
            else 0.0
        )
        print(
            f"[OT-CFM Z2-Mirror Transformer | {pol.device} | {pol.num_parameters/1e6:.2f}M params | "
            f"H={args.chunk_size} @ {sample_hz:.0f}Hz] "
            f"Trained on {len(obs_tr_c)} chunks ({len(train_pids)} songs, held-out {len(held_out_pids)}) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} "
            f"(best_val={stats.get('best_val_loss', 0.0):.4f}) | "
            f"train_mse={tr_mse:.5f} unseen_mse={va_mse:.5f} -> {args.out}",
            flush=True,
        )

        # Online DAgger rounds on training pieces
        next_stream = int(stm.max()) + 10
        dag_obs_chunks = [obs_tr_c]
        dag_act_chunks = [act_tr_c]
        for rnd in range(1, args.dagger_rounds + 1):
            t_d = time.perf_counter()
            pick_pids = train_pids[: min(args.dagger_pieces, len(train_pids))]
            # Spread picks across Tier 1/2/3 if many pieces exist
            if len(train_pids) > args.dagger_pieces:
                idxs = np.linspace(0, len(train_pids) - 1, args.dagger_pieces, dtype=int)
                pick_pids = [train_pids[i] for i in idxs]
            new_frames = 0
            for dpid in pick_pids:
                ent = _resolve_entry_for_pid(data, dpid)
                if ent is None:
                    continue
                _, dbuf = rollout_mirror_policy_in_mujoco(
                    pol,
                    ent,
                    sample_hz=sample_hz,
                    exec_steps=args.exec_steps,
                    temporal_ensemble=not args.no_ensemble,
                    collect_dagger=True,
                    dagger_stream_base=next_stream,
                    drop_proprio=drop_proprio,
                    obs_version=obs_version,
                )
                next_stream += 4
                if dbuf is not None:
                    do_c, da_c = build_anchored_chunks(
                        dbuf["obs"],
                        dbuf["action"],
                        dbuf["anchor_x"],
                        dbuf["mirror_sign"],
                        dbuf["stream_id"],
                        chunk_size=args.chunk_size,
                    )
                    dag_obs_chunks.append(do_c)
                    dag_act_chunks.append(da_c)
                    new_frames += len(do_c)
            all_o = np.concatenate(dag_obs_chunks, axis=0)
            all_a = np.concatenate(dag_act_chunks, axis=0)
            d_stats = pol.train_cfm(
                all_o,
                all_a,
                epochs=args.dagger_epochs,
                batch_size=args.batch_size,
                lr=args.lr * 0.4,
                obs_noise_std=args.obs_noise * 0.5,
                gantry_loss_weight=args.gantry_weight,
                obs_val=obs_va_c,
                act_val=act_va_c,
                resume=True,
                log_every=5,
                seed=42 + rnd,
            )
            pol.save(args.out)
            print(
                f"[DAgger Round {rnd}/{args.dagger_rounds}] +{new_frames} corrective chunks "
                f"(total={len(all_o)}) | loss={d_stats['final_loss']:.4f} "
                f"best_val={d_stats.get('best_val_loss', 0.0):.4f} ({time.perf_counter() - t_d:.1f}s)",
                flush=True,
            )

        # Evaluate closed-loop MuJoCo performance on In-Dist + ALL Held-Out Unseen pieces
        print("\n=== Zero-Shot Closed-Loop MuJoCo Evaluation (No Teacher FSM at Test Time) ===")
        print("| Split | Piece | 20Hz F1 | ±50ms Onset F1 | Strikes/Planned |")
        print("| --- | --- | ---: | ---: | ---: |")
        for in_pid in train_pids[:2]:
            ent = _resolve_entry_for_pid(data, in_pid)
            if ent is None:
                continue
            r_in, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=sample_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_proprio,
                obs_version=obs_version,
            )
            print(
                f"| In-Dist | {r_in['title']} | {r_in['frame_f1']:.3f} | {r_in['onset_f1']:.3f} | "
                f"{r_in['strikes']}/{r_in['planned']} |",
                flush=True,
            )
        unseen_f1s, unseen_of1s = [], []
        for u_pid in held_out_pids:
            ent = _resolve_entry_for_pid(data, u_pid)
            if ent is None:
                continue
            r_un, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=sample_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_proprio,
                obs_version=obs_version,
            )
            unseen_f1s.append(r_un["frame_f1"])
            unseen_of1s.append(r_un["onset_f1"])
            print(
                f"| **Unseen Zero-Shot** | {r_un['title']} | **{r_un['frame_f1']:.3f}** | "
                f"**{r_un['onset_f1']:.3f}** | {r_un['strikes']}/{r_un['planned']} |",
                flush=True,
            )
        if unseen_f1s:
            print(
                f"\nMean Unseen Zero-Shot ({len(unseen_f1s)} pieces): "
                f"20Hz Frame F1 = {float(np.mean(unseen_f1s)):.3f}, "
                f"±50ms Onset F1 = {float(np.mean(unseen_of1s)):.3f}"
            )
        return

    # Legacy bimanual 202-D -> 50-D pipeline
    if args.backend == "torch":
        pol = ActionChunkFlowTransformer(
            obs_dim=obs.shape[1],
            act_dim=act.shape[1],
            chunk_size=args.chunk_size,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            dropout=args.dropout,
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
            float(np.mean((pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True) - act[val_mask][:256]) ** 2))
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM Transformer | {pol.device} | {pol.num_parameters/1e6:.2f}M params | H={args.chunk_size}] "
            f"Trained on {int(train_mask.sum())} transitions ({len(train_pids)} songs) "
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
            float(np.mean((pol.sample_action(obs[val_mask][:256], num_steps=8, deterministic=True) - act[val_mask][:256]) ** 2))
            if np.any(val_mask)
            else 0.0
        )
        print(
            f"[OT-CFM NumPy] Trained on {int(train_mask.sum())} transitions ({len(train_pids)} songs) "
            f"in {wall:.1f}s | CFM loss {stats['first_loss']:.4f} -> {stats['final_loss']:.4f} | "
            f"train_act_mse={tr_mse:.4f} unseen_act_mse={va_mse:.4f} -> {args.out}"
        )

    in_entry = _resolve_entry_for_pid(data, train_pids[0] if train_pids else unique_pids[0])
    if in_entry is not None:
        r_in = rollout_flow_policy_in_mujoco(
            pol, in_entry, exec_steps=args.exec_steps, temporal_ensemble=not args.no_ensemble
        )
        print(
            f"[OT-CFM Closed-Loop In-Dist] {r_in['title']}: "
            f"20Hz F1={r_in['frame_f1']:.3f}, ±50ms Onset F1={r_in['onset_f1']:.3f} "
            f"(strikes={r_in['strikes']}/{r_in['planned']})"
        )
    for u_pid in held_out_pids[:1]:
        un_entry = _resolve_entry_for_pid(data, u_pid)
        if un_entry is not None:
            r_un = rollout_flow_policy_in_mujoco(
                pol, un_entry, exec_steps=args.exec_steps, temporal_ensemble=not args.no_ensemble
            )
            print(
                f"[OT-CFM Closed-Loop Unseen ] {r_un['title']}: "
                f"20Hz F1={r_un['frame_f1']:.3f}, ±50ms Onset F1={r_un['onset_f1']:.3f} "
                f"(strikes={r_un['strikes']}/{r_un['planned']})"
            )


if __name__ == "__main__":
    main()
