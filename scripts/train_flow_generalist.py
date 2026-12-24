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
from src.control.dual_arm_ik import DualArmConcertPlayer
from src.control.gantry_planner import estimate_sustain_pedal, plan_sustain_pedal_schedule
from src.control.ik import TY_NOMINAL, TZ_HOVER
from src.control.player import KEY_DOWN, HandPlayer, PlayResult, calibrate_physical_velocity, schedule_notes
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


def play_with_flow_policy(
    events: Sequence[dict],
    policy_or_path: Union[ActionChunkFlowTransformer, str],
    hands: str = "both",
    dual_arm: bool = False,
    hinged: bool = False,
    viewer: bool = False,
    sample_hz: float = 40.0,
    ode_steps: int = 8,
    exec_steps: int = 1,
    temporal_ensemble: bool = True,
    ensemble_k: float = 1.2,
    on_step=None,
    pedal_intervals: Optional[Sequence[Tuple[float, float]]] = None,
    device: Optional[str] = None,
) -> PlayResult:
    """Execute any score end-to-end with a Z2 Mirror Flow Transformer on gantry or 62-DOF dual-arm."""
    policy = (
        ActionChunkFlowTransformer.load(policy_or_path, device=device)
        if isinstance(policy_or_path, str)
        else policy_or_path
    )
    meta = getattr(policy, "meta", {}) or {}
    obs_version = str(meta.get("obs_version", "v2" if policy.obs_dim == OBS_DIM_MIRROR_V2 else "v1"))
    drop_proprio = bool(meta.get("drop_proprio", obs_version != "v2" and policy.obs_dim < 160))
    sample_hz = float(meta.get("sample_hz", sample_hz))

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    da_player: Optional[DualArmConcertPlayer] = None
    if dual_arm:
        da_player = DualArmConcertPlayer(hinged=hinged)
        player = da_player.ref_player
        sim_model = da_player.model
        sim_data = da_player.data
        key_q = da_player._key_q
        key_dof = da_player._key_dof
        key_scale = da_player._key_scale
        sustain_qadr = da_player._sustain_qadr
        sustain_aid = da_player._sustain_aid
        rh_palm_gid = da_player._rh_palm_gid
        lh_palm_gid = da_player._lh_palm_gid
        arm_dofs = da_player.arm_ctrl.robot_dofs
    else:
        mpath = os.path.join(repo_root, "assets", "scene_shadow_hinged.xml") if hinged else None
        player = HandPlayer(model_path=mpath)
        sim_model = player.model
        sim_data = player.data
        key_q = player._key_q
        key_dof = player._key_dof
        key_scale = player._key_scale
        sustain_qadr = player._sustain_qadr
        sustain_aid = player._sustain_act_id
        rh_palm_gid = player._rh_palm_gid
        lh_palm_gid = player._lh_palm_gid
        arm_dofs = player._arm_dofs

    rh_notes = schedule_notes(events, staff=1)
    lh_notes = schedule_notes(events, staff=2)
    use_rh = bool(rh_notes) and hands in ("right", "both")
    use_lh = bool(lh_notes) and hands in ("left", "both") and player.lh is not None
    if not use_rh and not use_lh:
        raise RuntimeError(f"No notes to play for hands={hands!r}")

    mujoco.mj_resetData(player.model, player.data)
    if da_player is not None:
        da_player.arm_ctrl.reset()

    durs: List[float] = []
    active_arms = []
    intended_flat = []
    if use_rh:
        fitted_rh, dr = player.rh.init_run(rh_notes)
        rh_notes = [n for cl, _, _ in fitted_rh for n in cl]
        intended_flat.extend(rh_notes)
        player.rh.write_initial_state()
        durs.append(dr)
        active_arms.append(player.rh)
    elif player.lh is not None:
        park_tx = float(player.rh._joint_range[player.rh._gantry_map["tx"]][1])
        player.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
        player.rh._joints = player.rh._idle_joints()
        player.rh.write_initial_state()

    if use_lh and player.lh is not None:
        fitted_lh, dl = player.lh.init_run(lh_notes)
        lh_notes = [n for cl, _, _ in fitted_lh for n in cl]
        intended_flat.extend(lh_notes)
        player.lh.write_initial_state()
        durs.append(dl)
        active_arms.append(player.lh)
    elif player.lh is not None:
        park_tx = float(player.lh._joint_range[player.lh._gantry_map["tx"]][0])
        player.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
        player.lh._joints = player.lh._idle_joints()
        player.lh.write_initial_state()

    mujoco.mj_forward(player.model, player.data)

    for arm in active_arms:
        for aids in arm._flex_acts.values():
            for aid in aids:
                kp = arm._base_flex_kp[aid] * 1.95
                kv = arm._base_flex_kv[aid] * 1.25
                player.model.actuator_gainprm[aid, 0] = kp
                player.model.actuator_biasprm[aid, 1] = -kp
                player.model.actuator_biasprm[aid, 2] = -kv

    prev_rh_w = np.zeros(3, dtype=float)
    prev_lh_w = np.zeros(3, dtype=float)
    if da_player is not None:
        rh_w0 = player.rh._gantry + da_player.RH_GANTRY_TO_WRIST
        lh_w0 = (
            player.lh._gantry + da_player.LH_GANTRY_TO_WRIST
            if player.lh is not None
            else np.array([0.25, TY_NOMINAL + 0.213, TZ_HOVER], dtype=float)
        )
        da_player.arm_ctrl.warm_start_pose(rh_w0, lh_w0, track_orientation=True, iters=100)
        for real_q, ref_q in da_player._hand_q_map:
            sim_data.qpos[real_q] = player.data.qpos[ref_q]
        da_player._sync_hand_gains_and_ctrl()
        mujoco.mj_forward(sim_model, sim_data)
        prev_rh_w = rh_w0.copy()
        prev_lh_w = lh_w0.copy()

    duration = max(durs) if durs else 1.0
    dt = float(sim_model.opt.timestep)
    ctrl_stride = max(1, int(round(1.0 / (sample_hz * dt))))
    eval_stride = max(1, int(round(0.05 / dt)))
    has_gravity = abs(float(sim_model.opt.gravity[2])) > 1e-6

    used_events = [
        e
        for e in events
        if (use_rh and int(e.get("staff", 1)) == 1) or (use_lh and int(e.get("staff", 1)) == 2)
    ]
    pedal_schedule = plan_sustain_pedal_schedule(
        used_events, intended_flat, duration, explicit_pedal=pedal_intervals
    )
    ped_lead = 0.020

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

    peaks = {midi: 0.0 for midi in key_q}
    held_down = set()
    sustain_latched = set()
    strikes: List[Tuple[float, int]] = []
    open_presses: Dict[int, Tuple[float, int, int]] = {}
    strike_events: List[Tuple[float, int, int, float]] = []
    phys_strike_events: List[Tuple[float, int, int, float]] = []
    phys_pedal_intervals: List[Tuple[float, float]] = []
    phys_ped_open: Optional[float] = None
    key_roll_frames: List[np.ndarray] = []
    sounding_roll_frames: List[np.ndarray] = []
    pedal_roll_frames: List[bool] = []
    hand_collisions = 0

    obs_fn = extract_hand_mirror_v2_obs if obs_version == "v2" else extract_hand_mirror_obs
    ctx_viewer = (
        player._open_viewer(viewer) if (viewer and da_player is None) else player._open_viewer(False)
    )
    step = 0
    t = 0.0
    with ctx_viewer as view:
        while t <= duration and (view is None or view.is_running()):
            if da_player is not None:
                da_player._sync_real_state_to_ref()
            sub = step % ctrl_stride
            if sub == 0:
                obs_rh, ax_rh = (None, 0.0)
                obs_lh, ax_lh = (None, 0.0)
                if use_rh:
                    obs_rh, ax_rh, _ = obs_fn(player, player.rh, rh_notes, player.lh, t)
                    if obs_version != "v2" and drop_proprio:
                        obs_rh = strip_proprio_mirror_obs(obs_rh)
                if use_lh and player.lh is not None:
                    obs_lh, ax_lh, _ = obs_fn(player, player.lh, lh_notes, player.rh, t)
                    if obs_version != "v2" and drop_proprio:
                        obs_lh = strip_proprio_mirror_obs(obs_lh)
                act_rh, act_lh = ctrl.act_pair(obs_rh, ax_rh, obs_lh, ax_lh)
                if act_rh is not None:
                    prev_rh = curr_rh
                    curr_rh = act_rh
                if act_lh is not None:
                    prev_lh = curr_lh
                    curr_lh = act_lh

            alpha = min(1.0, (sub + 1) / float(max(1, ctrl_stride // 2)))
            cmd_rh = (1.0 - alpha) * prev_rh + alpha * curr_rh if (use_rh and prev_rh is not None and curr_rh is not None) else None
            cmd_lh = (1.0 - alpha) * prev_lh + alpha * curr_lh if (use_lh and player.lh is not None and prev_lh is not None and curr_lh is not None) else None

            # Bimanual Layer A anti-collision safety shield for neural rollouts
            if cmd_rh is not None and cmd_lh is not None:
                min_sep = 0.088
                if abs(float(cmd_rh[2]) - float(cmd_lh[2])) < 0.025 and (float(cmd_rh[0]) - float(cmd_lh[0])) < min_sep:
                    cmd_rh = cmd_rh.copy()
                    cmd_lh = cmd_lh.copy()
                    mid_x = 0.5 * (float(cmd_rh[0]) + float(cmd_lh[0]))
                    cmd_rh[0] = mid_x + 0.5 * min_sep
                    cmd_lh[0] = mid_x - 0.5 * min_sep

            if cmd_rh is not None:
                _command_world_action_direct(player.rh, cmd_rh)
            elif not use_rh:
                player.rh._command(player.rh._gantry, player.rh._joints)
            if cmd_lh is not None and player.lh is not None:
                _command_world_action_direct(player.lh, cmd_lh)
            elif player.lh is not None and not use_lh:
                player.lh._command(player.lh._gantry, player.lh._joints)

            if da_player is not None:
                rh_g = cmd_rh[:3] if cmd_rh is not None else player.rh._gantry
                lh_g = cmd_lh[:3] if cmd_lh is not None else (player.lh._gantry if player.lh is not None else np.array([0.25, TY_NOMINAL, TZ_HOVER]))
                rh_w_des = np.asarray(rh_g, dtype=float) + da_player.RH_GANTRY_TO_WRIST
                lh_w_des = np.asarray(lh_g, dtype=float) + da_player.LH_GANTRY_TO_WRIST
                vr_ff = np.clip((rh_w_des - prev_rh_w) / dt, -12.0, 12.0)
                vl_ff = np.clip((lh_w_des - prev_lh_w) / dt, -12.0, 12.0)
                prev_rh_w = rh_w_des.copy()
                prev_lh_w = lh_w_des.copy()
                qd_arm = da_player.arm_ctrl.solve_ik_step(
                    rh_w_des,
                    lh_w_des,
                    dt=dt,
                    kp_pos=180.0,
                    kp_rot=105.0,
                    track_orientation=True,
                    min_sep_x=0.058,
                    min_elbow_sep_x=0.10,
                    max_qdot=28.0,
                    rh_vel_ff=vr_ff,
                    lh_vel_ff=vl_ff,
                )
                q_cur_arm = np.array([float(sim_data.qpos[qa]) for qa in da_player.arm_ctrl.q_adrs])
                q_arm_cmd = np.clip(q_cur_arm + qd_arm * (dt * 2.5), da_player.arm_ctrl.q_min, da_player.arm_ctrl.q_max)
                for idx, aid in enumerate(da_player.arm_ctrl.act_ids):
                    sim_data.ctrl[aid] = q_arm_cmd[idx]
                da_player._sync_hand_gains_and_ctrl()

            if sustain_aid >= 0:
                ped_cmd = 1.0 if any((a - ped_lead) <= t < (b - ped_lead) for a, b in pedal_schedule) else 0.0
                sim_data.ctrl[sustain_aid] = ped_cmd

            if has_gravity:
                sim_data.qfrc_applied[:] = 0.0
                sim_data.qfrc_applied[arm_dofs] = sim_data.qfrc_bias[arm_dofs]
            mujoco.mj_step(sim_model, sim_data)

            if rh_palm_gid >= 0 and lh_palm_gid >= 0 and sim_data.ncon > 0:
                for ci in range(sim_data.ncon):
                    c = sim_data.contact[ci]
                    if (c.geom1 == rh_palm_gid and c.geom2 == lh_palm_gid) or (
                        c.geom1 == lh_palm_gid and c.geom2 == rh_palm_gid
                    ):
                        hand_collisions += 1
                        break

            pedal_down = bool(sustain_qadr >= 0 and float(sim_data.qpos[sustain_qadr]) >= 0.5)
            if pedal_down and phys_ped_open is None:
                phys_ped_open = round(t, 4)
            elif not pedal_down and phys_ped_open is not None:
                if t - phys_ped_open >= 0.04:
                    phys_pedal_intervals.append((phys_ped_open, round(t, 4)))
                phys_ped_open = None
            if not pedal_down:
                sustain_latched.clear()

            for midi, qadr in key_q.items():
                scale = key_scale.get(midi, 1.0)
                depth = float(sim_data.qpos[qadr]) * scale
                peaks[midi] = max(peaks[midi], depth)
                if depth >= KEY_DOWN:
                    if pedal_down:
                        sustain_latched.add(midi)
                    if midi not in held_down:
                        held_down.add(midi)
                        st = round(t, 4)
                        strikes.append((st, midi))
                        kv_phys = abs(float(sim_data.qvel[key_dof[midi]])) * scale
                        pvel = calibrate_physical_velocity(kv_phys, player._key_black.get(midi, False))
                        open_presses[midi] = (st, pvel, pvel)
                elif depth < 0.0045 and midi in held_down:
                    held_down.discard(midi)
                    prev_p = open_presses.pop(midi, None)
                    if prev_p is not None:
                        strike_events.append((prev_p[0], midi, prev_p[1], round(t, 4)))
                        phys_strike_events.append((prev_p[0], midi, prev_p[2], round(t, 4)))

            if step % eval_stride == 0:
                row = np.zeros(88, dtype=bool)
                srow = np.zeros(88, dtype=bool)
                for midi, qadr in key_q.items():
                    if float(sim_data.qpos[qadr]) * key_scale.get(midi, 1.0) >= KEY_DOWN:
                        row[midi - 21] = True
                        srow[midi - 21] = True
                    elif midi in sustain_latched:
                        srow[midi - 21] = True
                key_roll_frames.append(row)
                sounding_roll_frames.append(srow)
                pedal_roll_frames.append(pedal_down)

            if on_step is not None:
                on_step(step, t, sim_model, sim_data)
            if view is not None and step % 16 == 0:
                view.sync()

            step += 1
            t += dt

    for midi, (st, vel_out, pvel) in list(open_presses.items()):
        strike_events.append((st, midi, vel_out, round(duration, 4)))
        phys_strike_events.append((st, midi, pvel, round(duration, 4)))
    strike_events.sort(key=lambda x: (x[0], x[1]))
    phys_strike_events.sort(key=lambda x: (x[0], x[1]))
    if phys_ped_open is not None and duration - phys_ped_open >= 0.04:
        phys_pedal_intervals.append((phys_ped_open, round(duration, 4)))
    intended_flat.sort(key=lambda n: (n.onset, n.pitch))

    return PlayResult(
        peaks={m: d for m, d in peaks.items() if d > 1e-5},
        intended=intended_flat,
        duration=duration,
        strikes=strikes,
        strike_events=strike_events,
        phys_strike_events=phys_strike_events,
        pedal_intervals=phys_pedal_intervals if sustain_qadr >= 0 else estimate_sustain_pedal(used_events),
        hand_collisions=hand_collisions,
        key_roll_20hz=np.asarray(key_roll_frames, dtype=bool) if key_roll_frames else None,
        sounding_roll_20hz=np.asarray(sounding_roll_frames, dtype=bool) if sounding_roll_frames else None,
        pedal_roll_20hz=np.asarray(pedal_roll_frames, dtype=bool) if pedal_roll_frames else None,
    )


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
    hinged: bool = False,
    dual_arm: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Closed-loop MuJoCo evaluation (and optional online DAgger collection) for Z2 mirror policy."""
    eff_entry = entry
    if max_sec is not None:
        eff_entry = LadderEntry(entry.tier, entry.title, entry.score_path, entry.hands, (0.0, float(max_sec)))
    all_ev, hands = prepare_entry_events(eff_entry, full=False)
    planned, _ = _planned_notes(all_ev, hands=hands)

    if not collect_dagger and (hinged or dual_arm):
        res = play_with_flow_policy(
            all_ev,
            policy,
            hands=hands,
            dual_arm=dual_arm,
            hinged=hinged,
            sample_hz=sample_hz,
            ode_steps=ode_steps,
            exec_steps=exec_steps,
            temporal_ensemble=temporal_ensemble,
            ensemble_k=ensemble_k,
        )
        f1m = compute_robopianist_f1(
            [(n.pitch, n.onset, n.release) for n in planned],
            res.key_roll_20hz,
            res.strikes,
            fps=20.0,
            onset_tol=0.050,
        )
        return (
            {
                "title": entry.title,
                "frame_f1": f1m.frame_f1,
                "onset_f1": f1m.onset_f1,
                "strikes": len(res.strikes),
                "planned": len(planned),
                "hand_collisions": res.hand_collisions,
            },
            None,
        )

    rh_notes = schedule_notes(all_ev, staff=1)
    lh_notes = schedule_notes(all_ev, staff=2)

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
        player.rh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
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
        player.lh._gantry = np.array([park_tx, TY_NOMINAL, TZ_HOVER], dtype=float)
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
    parser.add_argument("--streaming", action="store_true", help="Stream mini-batches from CPU RAM to GPU/MPS (for GiantMIDI-scale datasets).")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate a saved Flow Transformer checkpoint without training.")
    parser.add_argument("--checkpoint", default=None, help="Path to saved `.pt` checkpoint for `--eval-only`.")
    parser.add_argument("--hinged", action="store_true", help="Evaluate closed-loop rollouts on hinged piano keys.")
    parser.add_argument("--dual-arm", action="store_true", help="Evaluate closed-loop rollouts on the 62-DOF dual-arm robot.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.eval_only:
        ckpt = args.checkpoint or args.out or "outputs/flow_mirror_v2.pt"
        pol = ActionChunkFlowTransformer.load(ckpt, device=args.device)
        meta = getattr(pol, "meta", {}) or {}
        obs_ver = str(meta.get("obs_version", "v2" if pol.obs_dim == OBS_DIM_MIRROR_V2 else "v1"))
        drop_p = bool(meta.get("drop_proprio", obs_ver != "v2" and pol.obs_dim < 160))
        s_hz = float(meta.get("sample_hz", 40.0))
        eval_entries = [
            ("In-Dist", CONSERVATORY_SUITE[1]),
            ("In-Dist", CONSERVATORY_SUITE[0]),
            ("Unseen Zero-Shot", CONSERVATORY_SUITE[4]),
            ("Unseen Zero-Shot", CONSERVATORY_SUITE[5]),
            ("Unseen Zero-Shot", LEGACY_SUITE[6]),
        ]
        tag = ("62-DOF Dual-Arm " if args.dual_arm else "Gantry ") + ("Hinged" if args.hinged else "Prismatic")
        print(f"\n=== Flow Transformer Eval-Only ({ckpt} | {tag} | obs={obs_ver}) ===")
        print("| Split | Piece | 20Hz F1 | ±50ms Onset F1 | Strikes/Planned |")
        print("| --- | --- | ---: | ---: | ---: |")
        u_f1s, u_of1s = [], []
        for split, ent in eval_entries:
            rm, _ = rollout_mirror_policy_in_mujoco(
                pol,
                ent,
                sample_hz=s_hz,
                exec_steps=args.exec_steps,
                temporal_ensemble=not args.no_ensemble,
                ensemble_k=args.ensemble_k,
                drop_proprio=drop_p,
                obs_version=obs_ver,
                hinged=args.hinged,
                dual_arm=args.dual_arm,
            )
            if "Unseen" in split:
                u_f1s.append(rm["frame_f1"])
                u_of1s.append(rm["onset_f1"])
            print(
                f"| {split} | {rm['title']} | {rm['frame_f1']:.3f} | {rm['onset_f1']:.3f} | "
                f"{rm['strikes']}/{rm['planned']} |",
                flush=True,
            )
        if u_f1s:
            print(
                f"\nMean Unseen Zero-Shot ({len(u_f1s)} pieces, {tag}): "
                f"20Hz Frame F1 = {float(np.mean(u_f1s)):.3f}, ±50ms Onset F1 = {float(np.mean(u_of1s)):.3f}"
            )
        return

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
        if args.backend != "torch":
            raise SystemExit(
                "Z2 mirror-equivariant Flow Transformer requires `--backend torch` (PyTorch). "
                "Use a `bimanual` dataset for `--backend numpy`."
            )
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
            streaming=True if args.streaming else None,
            log_every=5,
        )
        wall = time.perf_counter() - t0
        pol_meta = {
            "mode": "mirror",
            "obs_version": obs_version,
            "sample_hz": sample_hz,
            "drop_proprio": drop_proprio,
        }
        pol.save(args.out, meta=pol_meta)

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
                    ensemble_k=args.ensemble_k,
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
                streaming=True if args.streaming else None,
                log_every=5,
                seed=42 + rnd,
            )
            pol.save(args.out, meta=pol_meta)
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
            streaming=True if args.streaming else None,
        )
        wall = time.perf_counter() - t0
        pol_meta = {
            "mode": "bimanual",
            "sample_hz": sample_hz,
        }
        pol.save(args.out, meta=pol_meta)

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
