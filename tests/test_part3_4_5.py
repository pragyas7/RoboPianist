"""Tests covering Parts 3, 4, and 5:
- Part 3: Raw MusicXML <pedal> marks, dynamic hairpins, grace notes, rubato,
          explicit <arpeggiate/> rolling, and Standard MIDI File export.
- Part 4: Joint 2-staff chord hand-sharing and quantitative fingering evaluation.
- Part 5: Unified CLI parsing and Gymnasium-compatible BimanualPianoResidualEnv.
"""

from __future__ import annotations

import os
import tempfile

import music21 as m21
import numpy as np

from scripts.eval_fingering import evaluate_suite
from src.audio.piano_synth import write_midi_file
from src.cli import build_parser
from src.fingering.dp_solver import expand_rolled_chords, redistribute_two_staff_chords
from src.ingest.parse_musicxml import extract_note_table, extract_pedal_marks
from src.rl.env import BimanualPianoResidualEnv


def test_part3_musicality_and_midi():
    # Raw <pedal> marks + hairpin velocity variation on Winter Wind
    mxl = "data/raw/etude-op25-no11-in-a-minor-winter-wind-f-chopin.mxl"
    if os.path.exists(mxl):
        score = m21.converter.parse(mxl)
        peds = extract_pedal_marks(score, musicxml_path=mxl)
        assert len(peds) > 50, f"Expected >50 composer pedal intervals, got {len(peds)}"
        notes = extract_note_table(score)
        vels = {n.velocity for n in notes}
        assert len(vels) >= 15, f"Expected rich hairpin velocity levels, got {len(vels)}"

    # Explicit <arpeggiate/> rolling on a compact triad
    ev = [{
        "onset_sec": 0.5,
        "pitches": [60, 64, 67],
        "arpeggiate": True,
        "notes": [
            {"pitch_midi": 60, "onset_sec": 0.5, "duration_sec": 0.5},
            {"pitch_midi": 64, "onset_sec": 0.5, "duration_sec": 0.5},
            {"pitch_midi": 67, "onset_sec": 0.5, "duration_sec": 0.5},
        ],
    }]
    rolled = expand_rolled_chords(ev, hand="right")
    assert len(rolled) == 3
    assert [r["pitches"] for r in rolled] == [[60], [64], [67]]
    assert rolled[0]["onset_sec"] < rolled[1]["onset_sec"] < rolled[2]["onset_sec"]

    # Standard MIDI File export
    with tempfile.NamedTemporaryFile(suffix=".mid") as tf:
        write_midi_file(
            tf.name,
            [(0.0, 60, 88, 0.35), (0.4, 64, 96, 0.75)],
            pedal_intervals=[(0.0, 0.7)],
        )
        raw = open(tf.name, "rb").read()
        assert raw[:4] == b"MThd" and b"MTrk" in raw and len(raw) > 50


def test_part4_bimanual_sharing_and_eval():
    # RH has unplayable 16-semitone chord while LH is idle -> LH takes lowest note
    rh = [{
        "onset_sec": 0.5,
        "staff": 1,
        "pitches": [55, 64, 71],
        "notes": [
            {"pitch_midi": p, "onset_sec": 0.5, "duration_sec": 0.5, "staff": 1}
            for p in [55, 64, 71]
        ],
    }]
    lh = []
    rh2, lh2, n_shared = redistribute_two_staff_chords(rh, lh)
    assert n_shared == 1
    assert rh2[0]["pitches"] == [64, 71]
    assert lh2[0]["pitches"] == [55]

    # Cross-staff sustained-bass rescue (Moonlight-style): LH sustains low bass octave [37, 49]
    # for 2.0s while inner accompaniment [56] appears on staff=2 -> handed to free nearby RH
    rh_cs = [
        {"onset_sec": 0.5, "staff": 1, "pitches": [64], "notes": [{"pitch_midi": 64, "onset_sec": 0.5, "duration_sec": 0.2, "staff": 1}]},
        {"onset_sec": 1.1, "staff": 1, "pitches": [64], "notes": [{"pitch_midi": 64, "onset_sec": 1.1, "duration_sec": 0.2, "staff": 1}]},
    ]
    lh_cs = [
        {"onset_sec": 0.5, "staff": 2, "pitches": [37, 49], "notes": [
            {"pitch_midi": 37, "onset_sec": 0.5, "duration_sec": 2.0, "staff": 2},
            {"pitch_midi": 49, "onset_sec": 0.5, "duration_sec": 2.0, "staff": 2},
        ]},
        {"onset_sec": 0.8, "staff": 2, "pitches": [56], "notes": [{"pitch_midi": 56, "onset_sec": 0.8, "duration_sec": 0.2, "staff": 2}]},
    ]
    rh_cs2, lh_cs2, n_cs = redistribute_two_staff_chords(rh_cs, lh_cs)
    assert n_cs == 1 and len(lh_cs2) == 1 and any(e["pitches"] == [56] for e in rh_cs2)

    # Built-in quantitative pedagogy suite via src.eval.metrics
    rows = evaluate_suite()
    tot_ex = sum(r["notes_exact"] for r in rows)
    tot_n = sum(r["notes_total"] for r in rows)
    acc = tot_ex / max(1, tot_n)
    assert acc >= 0.90, f"Expected >=90% pedagogy agreement, got {acc:.1%}"
    assert all(r["legal_pct"] == 100.0 for r in rows)


def test_part5_cli_and_residual_rl_env():
    # CLI argument parser checks
    parser = build_parser()
    for argv in [
        ["plan", "in.mxl", "--out", "out.json", "--roll-chords"],
        ["confirm", "out.json", "--hands", "both"],
        ["render", "out.json", "--out", "out.webp", "--fps", "24"],
        ["bench", "--tier", "3"],
        ["eval", "--extended"],
        ["train-fingering", "--epochs", "10"],
        ["demo", "--port", "7860", "--backend", "http"],
        ["dual-arm", "--tier3", "--hinged"],
        ["bench-dynamics"],
        ["teleop", "--keyboard"],
    ]:
        ns = parser.parse_args(argv)
        assert ns.command == argv[0]

    # Residual RL environment smoke test (zero action reproduces nominal bimanual playing)
    events = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.3}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [1],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.3}]},
        {"onset_sec": 0.75, "staff": 2, "pitches": [55], "fingering": [1],
         "notes": [{"pitch_midi": 55, "duration_sec": 0.3}]},
        {"onset_sec": 0.75, "staff": 1, "pitches": [76], "fingering": [3],
         "notes": [{"pitch_midi": 76, "duration_sec": 0.3}]},
    ]
    env = BimanualPianoResidualEnv(events=events, hands="both", control_hz=25.0)
    obs, info = env.reset(seed=42)
    assert env.OBS_DIM == 134
    assert obs.shape == (env.OBS_DIM,) and obs.dtype == np.float32

    total_reward = 0.0
    max_tactile = 0.0
    terminated = False
    steps = 0
    while not terminated and steps < 200:
        obs, reward, terminated, truncated, info = env.step(np.zeros(env.ACT_DIM, dtype=np.float32))
        total_reward += reward
        max_tactile = max(max_tactile, float(np.max(obs[env.TACTILE_SLICE])))
        steps += 1
        assert not truncated

    assert terminated, "Episode should terminate at end of score"
    assert info["hits"] == 4, f"Zero-action nominal policy should hit all 4 notes, got {info}"
    assert info["strays"] == 0, f"Zero-action nominal policy should have 0 strays, got {info}"
    assert info["hand_collisions"] == 0
    assert max_tactile > 0.05, f"Expected nonzero tactile contact obs[110:120], got {max_tactile}"
    assert info["tactile"].shape == (10,) and info["finger_lag"].shape == (10,) and info["contact_err"].shape == (4,)
    assert total_reward >= 3.5, f"Expected high positive reward, got {total_reward}"


def test_advanced_tracks_rl_midi_hinged_dualarm():
    from scripts.confirm_play import _match, _planned_notes
    from src.control.dual_arm_ik import DualArmWholeBodyController
    from src.control.player import HandPlayer
    from src.ingest.parse_musicxml import parse_score
    from src.rl.policy import ResidualMLPPolicy

    # 1. ResidualMLPPolicy save/load + exact zero-action init
    pol = ResidualMLPPolicy(obs_dim=110, act_dim=16, hidden_dim=32, seed=1)
    assert np.allclose(pol.act(np.ones(110, dtype=np.float32)), 0.0)
    with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
        pol.save(tf.name)
        pol2 = ResidualMLPPolicy.load(tf.name)
        assert np.allclose(pol.get_params(), pol2.get_params())

    # 2. Direct .mid ingestion + melody voicing
    with tempfile.NamedTemporaryFile(suffix=".mid") as tf:
        write_midi_file(tf.name, [(0.0, 48, 80, 0.4), (0.0, 60, 80, 0.4), (0.0, 67, 80, 0.4)])
        sc = parse_score(tf.name)
        nt = extract_note_table(sc)
        assert len(nt) >= 3

    # 3. Hinged-key piano lever execution under Earth gravity
    events = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.3}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [1],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.3}]},
    ]
    hp = HandPlayer(model_path="assets/scene_shadow_hinged.xml")
    res = hp.play(events, viewer=False, hands="both")
    planned, _ = _planned_notes(events, hands="both")
    matched, missed, _ = _match(planned, res.strikes)
    assert len(matched) == 2 and not missed and not res.strays

    # 4. Dual 7-DOF articulated arms + 2x 24-DOF Shadow Hands (62-DOF hardware scene)
    #    with OSQP whole-body IK tracking & physical same-hand inter-finger collisions
    import mujoco

    ctrl = DualArmWholeBodyController()
    assert len(ctrl.robot_dofs) == 62, f"Expected 62 robot DOFs, got {len(ctrl.robot_dofs)}"
    assert ctrl.model.nu == 55 and ctrl.model.nsensor == 10  # 54 robot + 1 physical CC64 sustain pedal
    assert mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "A_sustain_pedal") >= 0

    # 4b. Physical CC64 sustain-pedal damper-lift test on HandPlayer
    ped_events = [
        {"onset_sec": 0.35, "staff": 1, "pitches": [60], "fingering": [1], "pedal": "start",
         "notes": [{"pitch_midi": 60, "duration_sec": 0.20}]},
        {"onset_sec": 1.05, "staff": 1, "pitches": [64], "fingering": [3], "pedal": "stop",
         "notes": [{"pitch_midi": 64, "duration_sec": 0.20}]},
    ]
    ped_res = HandPlayer().play(ped_events, hands="right")
    assert ped_res.pedal_roll_20hz is not None and bool(np.any(ped_res.pedal_roll_20hz))
    assert ped_res.sounding_roll_20hz is not None
    # Key 60 must sound longer under physical CC64 damper lift than finger-only key depression
    assert int(ped_res.sounding_roll_20hz[:, 60 - 21].sum()) > int(ped_res.key_roll_20hz[:, 60 - 21].sum())
    mujoco.mj_resetData(ctrl.model, ctrl.data)
    mujoco.mj_forward(ctrl.model, ctrl.data)
    assert ctrl.data.ncon == 0, f"Unexpected rest collisions: {ctrl.data.ncon}"
    # Force adjacent fingers (FF<->MF and RF<->LF) into physical crossing to verify inter-finger collision capsules
    j_mf = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_JOINT, "rh_MFJ4")
    j_rf = mujoco.mj_name2id(ctrl.model, mujoco.mjtObj.mjOBJ_JOINT, "rh_RFJ4")
    ctrl.data.qpos[ctrl.model.jnt_qposadr[j_mf]] = -0.35
    ctrl.data.qpos[ctrl.model.jnt_qposadr[j_rf]] = 0.35
    mujoco.mj_forward(ctrl.model, ctrl.data)
    fcol_pairs = [
        (
            mujoco.mj_id2name(ctrl.model, mujoco.mjtObj.mjOBJ_GEOM, ctrl.data.contact[i].geom1) or "",
            mujoco.mj_id2name(ctrl.model, mujoco.mjtObj.mjOBJ_GEOM, ctrl.data.contact[i].geom2) or "",
        )
        for i in range(ctrl.data.ncon)
    ]
    assert any("fcol" in g1 and "fcol" in g2 for g1, g2 in fcol_pairs), fcol_pairs

    tr = ctrl.track_waypoints(
        [np.array([0.80, -0.22, 0.14]), np.array([0.92, -0.20, 0.13])],
        [np.array([0.46, -0.22, 0.14]), np.array([0.34, -0.20, 0.13])],
        steps_per_waypoint=100,
    )
    assert tr.joint_limit_violations == 0
    assert tr.rh_rms_mm < 15.0 and tr.lh_rms_mm < 15.0, tr
    assert tr.min_ee_separation_mm > 80.0

    # 5. End-to-end concert execution on the true 62-DOF Dual-Arm + Shadow Hand robot
    from src.control.dual_arm_ik import DualArmConcertPlayer
    from src.eval.metrics import compute_robopianist_f1

    da_events = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.35}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [2],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.35}]},
        {"onset_sec": 0.80, "staff": 2, "pitches": [50, 55], "fingering": [4, 1],
         "notes": [{"pitch_midi": 50, "duration_sec": 0.35}, {"pitch_midi": 55, "duration_sec": 0.35}]},
        {"onset_sec": 0.80, "staff": 1, "pitches": [74, 79], "fingering": [3, 5],
         "notes": [{"pitch_midi": 74, "duration_sec": 0.35}, {"pitch_midi": 79, "duration_sec": 0.35}]},
    ]
    da_res = DualArmConcertPlayer().play(da_events, hands="both")
    da_planned, _ = _planned_notes(da_events, hands="both")
    da_matched, da_missed, _ = _match(da_planned, da_res.play.strikes)
    assert len(da_matched) == 6 and not da_missed and not da_res.play.strays, (da_matched, da_missed, da_res.play.strays)
    assert da_res.joint_limit_violations == 0 and da_res.play.hand_collisions == 0
    assert da_res.rh_ori_rms_deg < 1.5 and da_res.lh_ori_rms_deg < 1.5, da_res
    assert max(da_res.play.tactile_peak_n.values()) > 0.0
    da_f1 = compute_robopianist_f1(
        [(n.pitch, n.onset, n.release) for n in da_planned],
        da_res.play.key_roll_20hz,
        da_res.play.strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    assert da_f1.frame_f1 >= 0.70 and da_f1.onset_f1 == 1.0, da_f1


def test_benchmark_rigor_flow_and_world_model():
    from src.control.player import HandPlayer
    from src.eval.metrics import compute_robopianist_f1
    from src.rl.flow_policy import ConditionalFlowMatchingPolicy
    from src.rl.world_model import LatentMPPIPlanner, ResidualLatentWorldModel

    # 1. Official 20Hz RoboPianist F1 + fingertip tactile sensors on real MuJoCo run
    events = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.35}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [1],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.35}]},
    ]
    res = HandPlayer().play(events, viewer=False, hands="both")
    assert res.key_roll_20hz is not None and res.key_roll_20hz.shape[1] == 88
    assert len(res.tactile_peak_n) == 10 and max(res.tactile_peak_n.values()) > 0.0
    f1m = compute_robopianist_f1(
        [(48, 0.35, 0.70), (72, 0.35, 0.70)],
        res.key_roll_20hz,
        res.strikes,
        fps=20.0,
        onset_tol=0.050,
    )
    assert f1m.frame_f1 >= 0.70 and f1m.onset_f1 == 1.0, f1m

    # 2. OT-CFM Flow Matching policy training & sampling smoke test
    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 1.0, (128, 32)).astype(np.float32)
    act = np.tanh(obs[:, :10] * 0.8).astype(np.float32)
    fp = ConditionalFlowMatchingPolicy(obs_dim=32, act_dim=10, hidden_dim=32, seed=0)
    st = fp.train_cfm(obs, act, epochs=25, batch_size=32, lr=5e-3)
    assert st["final_loss"] < st["first_loss"]
    sample = fp.sample_action(obs[:4], num_steps=6, deterministic=True)
    assert sample.shape == (4, 10)

    # 3. Residual Latent World Model + MPPI planner smoke test
    wm = ResidualLatentWorldModel(obs_dim=20, act_dim=6, latent_dim=16, hidden_dim=32, seed=0)
    o = rng.normal(0.0, 1.0, (96, 20)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, (96, 6)).astype(np.float32)
    no = (o + 0.05 * rng.normal(0.0, 1.0, (96, 20))).astype(np.float32)
    r = (np.sum(a[:, :2], axis=1)).astype(np.float32)
    wm_st = wm.fit(o, a, no, r, epochs=30, batch_size=32)
    assert wm_st["dyn_mse"] < 0.1 and wm_st["rew_mse"] < 0.2, wm_st
    planner = LatentMPPIPlanner(wm, horizon=3, num_samples=32, seed=0)
    act_plan = planner.plan(o[0])
    assert act_plan.shape == (6,) and np.all(np.abs(act_plan) <= 1.0)

    # 4. PyTorch Action-Chunking Flow Transformer & TD-MPC2 World Model tests
    from src.rl.flow_policy import (
        HAS_TORCH,
        ActionChunkController,
        ActionChunkFlowTransformer,
        MirroredBimanualController,
        build_anchored_chunks,
    )
    from src.rl.world_model import TDMPC2Planner, TDMPC2WorldModel

    if HAS_TORCH:
        with tempfile.TemporaryDirectory() as td:
            # 4a. Action-Chunking Flow Matching Transformer + temporal ensembling + .pt roundtrip
            pids = np.repeat(np.arange(2, dtype=np.int32), 64)
            ft = ActionChunkFlowTransformer(
                obs_dim=32, act_dim=10, chunk_size=4, d_model=64, n_heads=4, n_layers=2, device="cpu", seed=0
            )
            st_ft = ft.train_cfm(obs, act, piece_id=pids, epochs=15, batch_size=32, lr=3e-3)
            assert st_ft["final_loss"] < st_ft["first_loss"], st_ft
            ch = ft.sample_chunk(obs[0], num_steps=4, deterministic=True)
            assert ch.shape == (4, 10)
            ctrl = ActionChunkController(ft, exec_steps=2, ode_steps=4, temporal_ensemble=True)
            a0 = ctrl.act(obs[0])
            a1 = ctrl.act(obs[1])
            assert a0.shape == (10,) and a1.shape == (10,)

            # 4a-ii. Z2 Mirror-Equivariant anchor-consistent chunking, causal-free obs & batched controller
            from scripts.generate_dataset import OBS_DIM_MIRROR, strip_proprio_mirror_obs

            dummy_mirror = np.zeros((4, OBS_DIM_MIRROR), dtype=np.float32)
            assert strip_proprio_mirror_obs(dummy_mirror).shape == (4, 109)
            anc = np.where(pids == 0, 0.70, 0.40).astype(np.float32)
            sgn = np.where(pids == 0, 1.0, -1.0).astype(np.float32)
            oc, ac = build_anchored_chunks(obs, act, anc, sgn, stream_id=pids, chunk_size=4, stride=2)
            assert oc.shape == (64, 32) and ac.shape == (64, 4, 10)
            # Verify chunk-0 X is expressed relative to anc[0] with mirror sign
            assert np.allclose(ac[0, :, 0], sgn[0] * (act[:4, 0] - anc[0]), atol=1e-5)
            mctrl = MirroredBimanualController(ft, exec_steps=2, ode_steps=4, temporal_ensemble=True)
            rh_w, lh_w = mctrl.act_pair(obs[0], 0.75, obs[64], 0.45)
            assert rh_w is not None and lh_w is not None and rh_w.shape == (10,) and lh_w.shape == (10,)

            ft_path = os.path.join(td, "flow.pt")
            ft.save(ft_path)
            ft_loaded = ActionChunkFlowTransformer.load(ft_path, device="cpu")
            assert np.allclose(
                ft.sample_chunk(obs[0], num_steps=4, deterministic=True),
                ft_loaded.sample_chunk(obs[0], num_steps=4, deterministic=True),
                atol=1e-4,
            )

            # 4b. Full PyTorch Tactile-Context TD-MPC2 (Online System-ID + TTCA + CQL Q + Trust-Region MPPI)
            tac = np.abs(rng.normal(0.0, 0.3, (96, 10))).astype(np.float32)
            ep_ids = np.repeat(np.arange(3, dtype=np.int32), 32)
            phys_p = np.repeat(
                np.array([[0.65, -0.45, 0.70, 0.70, 0.0], [0.80, -0.50, -0.75, -0.75, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                32,
                axis=0,
            )
            tdwm = TDMPC2WorldModel(
                obs_dim=20, act_dim=6, latent_dim=32, hidden_dim=64, tactile_dim=10, context_dim=8, phys_dim=5, num_q=3, device="cpu", seed=0
            )
            td_st = tdwm.fit(
                o, a, no, r, tactile=tac, episode_id=ep_ids, phys_params=phys_p, horizon=3, epochs=20, batch_size=32
            )
            assert td_st["dyn_mse"] < 0.05 and td_st["tactile_loss"] < 0.5, td_st
            ctx_hat = tdwm.infer_context(no[:16], a[:16], r[:16], tac[:16])
            assert ctx_hat.shape == (8,) and np.all(np.abs(ctx_hat) <= 1.0)
            ctx_ttca = tdwm.adapt_context(o[:16], a[:16], no[:16], r[:16], tac[:16], init_context=ctx_hat, steps=5)
            assert ctx_ttca.shape == (8,) and np.all(np.isfinite(ctx_ttca))
            phys_est = tdwm.predict_physics(ctx_hat)
            assert set(phys_est.keys()) == {"key_stiff_scale", "act_gain_scale", "rh_drift_mm", "lh_drift_mm", "key_damp_scale"}
            tac_hat = tdwm.predict_tactile(o[:4], a[:4], context=ctx_hat)
            assert tac_hat.shape == (4, 10) and np.all(tac_hat >= 0.0)
            td_planner = TDMPC2Planner(
                tdwm, horizon=3, num_samples=32, num_pi_trajs=4, num_iters=2, trust_radius=0.25, seed=0
            )
            anchor = np.full(6, 0.3, dtype=np.float32)
            td_planner.set_context(ctx_ttca)
            td_planner.set_anchor(anchor)
            td_act = td_planner.plan(o[0])
            assert td_act.shape == (6,) and np.all(np.abs(td_act - anchor) <= 0.25 + 1e-4)
            td_planner.observe_transition(no[0], td_act, float(r[0]), tac[0])
            wm_path = os.path.join(td, "tdmpc2.pt")
            tdwm.save(wm_path)
            tdwm_loaded = TDMPC2WorldModel.load(wm_path, device="cpu")
            assert np.allclose(tdwm.encode(o[:2]), tdwm_loaded.encode(o[:2]), atol=1e-4)
            assert np.allclose(
                tdwm.infer_context(no[:8], a[:8], r[:8], tac[:8]),
                tdwm_loaded.infer_context(no[:8], a[:8], r[:8], tac[:8]),
                atol=1e-4,
            )


def test_pig_metrics_neuro_symbolic_and_demo():
    from scripts.app_demo import _render_html_page, available_examples, run_concert_demo
    from scripts.eval_fingering import _builtin_suite, evaluate_pig_corpus, load_musicxml_fingerings
    from src.eval.metrics import compute_pig_multi_annotator_metrics
    from src.fingering.dp_solver import DPSolver
    from src.fingering.neural_scorer import NeuralTransitionScorer

    # 1. Exact Nakamura PIG v1.2 multi-annotator metrics (M_gen, M_high, M_soft, M_rec)
    #    Annotator 1 agrees on [0,1], Annotator 2 agrees on [2,3] -> 1 switch => M_rec = (4-1)/4 = 0.75
    pred = [1, 2, 3, 4]
    gts = [[1, 2, 5, 5], [5, 5, 3, 4]]
    pm = compute_pig_multi_annotator_metrics(pred, gts)
    assert pm.num_notes == 4 and pm.num_annotators == 2
    assert abs(pm.m_gen - 0.50) < 1e-6
    assert abs(pm.m_high - 0.50) < 1e-6
    assert abs(pm.m_soft - 1.00) < 1e-6
    assert abs(pm.m_rec - 0.75) < 1e-6

    # 2. Synthetic PIG directory multi-annotator corpus loader & evaluator (8-note C major scale)
    with tempfile.TemporaryDirectory() as td:
        scale_names = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
        for ann_idx, fgs in ((1, [1, 2, 3, 1, 2, 3, 4, 5]), (2, [1, 2, 3, 4, 1, 2, 3, 4])):
            lines = []
            for k, (midi_name, fg) in enumerate(zip(scale_names, fgs)):
                lines.append(f"{k}\t{k * 0.25:.3f}\t{(k + 1) * 0.25:.3f}\t{midi_name}\t80\t80\t0\t{fg}")
            with open(os.path.join(td, f"001-{ann_idx}_fingering.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        pig_res = evaluate_pig_corpus(td)
        assert pig_res["num_pieces"] == 1 and pig_res["num_files"] == 2
        assert pig_res["total_notes"] == 8 and pig_res["m_high"] == 100.0 and pig_res["m_soft"] == 100.0
        assert pig_res["m_rec"] == 100.0 and pig_res["legal_pct"] == 100.0

    # 3. MusicXML real human <fingering> extractor on Revolutionary Etude
    rev_path = "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl"
    if os.path.exists(rev_path):
        rh_e, lh_e, n_ann = load_musicxml_fingerings(rev_path)
        assert n_ann >= 300 and len(lh_e) > 200 and len(rh_e) > 50

    # 4. Z2-canonical NeuralTransitionScorer train/save/load + DPSolver integration
    passages = _builtin_suite(extended=False)[:4]
    train_seqs = [
        (
            p.hand,
            [
                {"onset_sec": round(i * p.dt, 4), "staff": 1 if p.hand == "right" else 2, "pitches": list(ps), "fingering": list(fs)}
                for i, (ps, fs) in enumerate(zip(p.pitches, p.fingering))
            ],
        )
        for p in passages
    ]
    scorer = NeuralTransitionScorer(hidden1=32, hidden2=24, seed=0)
    fit_st = scorer.fit_sequences(train_seqs, epochs=12, lr=5e-3)
    assert fit_st["num_examples"] >= 20
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "nf.pt")
        scorer.save(ckpt)
        scorer2 = NeuralTransitionScorer.load(ckpt)
        solver = DPSolver(hand="right", neural_scorer=scorer2, neural_weight=0.5)
        res_fg = solver.solve(train_seqs[0][1])
        assert len(res_fg) == len(train_seqs[0][1]) and all(all(f is not None for f in fg) for fg in res_fg)

    # 5. Interactive Web Demo helper + HTML rendering + short end-to-end render smoke test
    ex = available_examples()
    assert len(ex) >= 7, f"Expected all 7 built-in demo scores, got {len(ex)}"
    page = _render_html_page(ex)
    assert "RoboPianist" in page and "/api/run_upload" in page
    with tempfile.TemporaryDirectory() as td:
        twinkle = "data/raw/repertoire/robopianist_twinkle_rousseau.mid"
        assert os.path.exists(twinkle)
        demo_out = run_concert_demo(twinkle, hands="both", dual_arm=False, max_seconds=2.5, fps=12, width=320, height=180, out_dir=td)
        assert os.path.isfile(demo_out["video"]) and os.path.isfile(demo_out["wav"])
        assert demo_out["metrics"]["planned"] >= 2 and demo_out["metrics"]["matched"] >= 2


def test_b2_hinged_dualarm_and_b3_dynamics_teleop():
    from scripts.generate_dataset import OBS_DIM_MIRROR_V2, extract_hand_mirror_v2_obs
    from src.control.dual_arm_ik import DualArmConcertPlayer
    from src.control.midi_teleop import OnlineFingeringAssigner, StreamingPianoTeleop, TeleopEvent
    from src.control.player import HandPlayer, calibrate_physical_velocity, schedule_notes
    from src.eval.metrics import compute_dynamics_metrics

    # 1. 120-D Z2 Mirror v2 Finger-Aligned + Leap-Aware observation shape & finiteness
    p = HandPlayer()
    ev_v2 = [
        {"onset_sec": 0.35, "staff": 1, "pitches": [60, 64], "fingering": [1, 3],
         "notes": [{"pitch_midi": 60, "duration_sec": 0.3}, {"pitch_midi": 64, "duration_sec": 0.3}]},
        {"onset_sec": 0.75, "staff": 1, "pitches": [67], "fingering": [5],
         "notes": [{"pitch_midi": 67, "duration_sec": 0.3}]},
    ]
    rh_n = schedule_notes(ev_v2, staff=1)
    p.rh.init_run(rh_n)
    o_v2, ax_v2, s_v2 = extract_hand_mirror_v2_obs(p, p.rh, rh_n, p.lh, 0.50)
    assert o_v2.shape == (OBS_DIM_MIRROR_V2,) and np.all(np.isfinite(o_v2)) and s_v2 == 1.0

    # 2. 62-DOF Dual-Arm Hinged-Key Lever scene + physical CC64 sustain pedal execution
    da_h = DualArmConcertPlayer(hinged=True)
    assert len(da_h.arm_ctrl.robot_dofs) == 62
    da_ev = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5], "pedal": "start",
         "notes": [{"pitch_midi": 48, "duration_sec": 0.25}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [2],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.25}]},
        {"onset_sec": 0.85, "staff": 1, "pitches": [76], "fingering": [4], "pedal": "stop",
         "notes": [{"pitch_midi": 76, "duration_sec": 0.25}]},
    ]
    da_res = da_h.play(da_ev, hands="both")
    assert da_res.joint_limit_violations == 0 and da_res.play.hand_collisions == 0
    assert len(da_res.play.strikes) >= 3 and da_res.play.sounding_roll_20hz is not None

    # 3. White/Black physical key-velocity calibration & expressive dynamics metrics
    assert calibrate_physical_velocity(1.95, False) < calibrate_physical_velocity(3.35, False)
    assert calibrate_physical_velocity(0.22, True) < calibrate_physical_velocity(0.76, True)
    dyn_ev = [
        {"onset_sec": 0.35, "staff": 1, "pitches": [60], "fingering": [3],
         "notes": [{"pitch_midi": 60, "duration_sec": 0.25, "velocity": 28}]},
        {"onset_sec": 0.90, "staff": 1, "pitches": [61], "fingering": [3],
         "notes": [{"pitch_midi": 61, "duration_sec": 0.25, "velocity": 76}]},
        {"onset_sec": 1.45, "staff": 1, "pitches": [60], "fingering": [3],
         "notes": [{"pitch_midi": 60, "duration_sec": 0.25, "velocity": 122}]},
    ]
    dyn_res = HandPlayer().play(dyn_ev, viewer=False, hands="right")
    dm = compute_dynamics_metrics(
        [(0.35, 60, 28), (0.90, 61, 76), (1.45, 60, 122)],
        dyn_res.strike_events,
        dyn_res.phys_strike_events,
    )
    assert dm.num_matched == 3 and dm.phys_pearson_r > 0.90 and dm.phys_vel_mae < 15.0, dm

    # 4. Zero-lookahead online MIDI teleop & biomechanical OnlineFingeringAssigner
    asg = OnlineFingeringAssigner(split_pitch=60)
    h1, f1, _ = asg.assign_note_on(60)
    h2, f2, _ = asg.assign_note_on(48)
    assert h1 == "right" and h2 == "left" and 1 <= f1 <= 5 and 1 <= f2 <= 5
    teleop = StreamingPianoTeleop()
    t_evs = [
        TeleopEvent(0.25, "note_on", 60, 90),
        TeleopEvent(0.50, "note_off", 60, 0),
        TeleopEvent(0.55, "note_on", 64, 95),
        TeleopEvent(0.80, "note_off", 64, 0),
        TeleopEvent(0.55, "note_on", 48, 85),
        TeleopEvent(0.80, "note_off", 48, 0),
    ]
    t_res = teleop.run_stream(t_evs, max_seconds=2.0)
    assert t_res.notes_hit == 3 and t_res.hit_pct == 100.0, t_res


def test_audit_upgrades():
    import json
    import queue
    import threading
    from src.assets_cli import check_assets, main as assets_main
    from src.control.dual_arm_ik import DualArmConcertPlayer
    from src.control.midi_teleop import StreamingPianoTeleop, TeleopEvent
    from src.eval.metrics import compute_pig_multi_annotator_metrics
    from src.fingering.constraints import BiomechanicalHand
    from src.ingest.parse_musicxml import _diatonic_upper_neighbor, extract_pedal_marks, parse_score
    from src.render.export_pdf import plot_plan_to_pdf
    from src.rl.flow_policy import HAS_TORCH, ActionChunkFlowTransformer
    from src.rl.world_model import TDMPC2WorldModel

    # 1. Direct MIDI CC64 pedal extraction + key-signature-aware diatonic trills
    twinkle = "data/raw/repertoire/robopianist_twinkle_rousseau.mid"
    if os.path.exists(twinkle):
        sc = parse_score(twinkle)
        peds = extract_pedal_marks(sc, musicxml_path=twinkle)
        assert len(peds) >= 8, f"Expected MIDI CC64 pedal intervals, got {len(peds)}"
    assert _diatonic_upper_neighbor(64, 0.0, [(0.0, 0)]) == 65   # E -> F in C major
    assert _diatonic_upper_neighbor(60, 0.0, [(0.0, 0)]) == 62   # C -> D in C major
    assert _diatonic_upper_neighbor(62, 0.0, [(0.0, -3)]) == 63  # D -> Eb in C minor

    # 2. Sparse-annotator M_rec excludes all-None annotators cleanly
    pm_sparse = compute_pig_multi_annotator_metrics([1, 2, 3], [[1, 2, 3], [None, None, None]])
    assert pm_sparse.num_annotators == 1 and pm_sparse.m_rec == 1.0

    # 3. Exact thumb-Y coupling across [tx_lo, tx_hi]
    bh = BiomechanicalHand("right")
    iv = bh.feasible_gantry_x_interval([60, 64, 67], [1, 2, 4])
    assert iv is not None and iv[0] <= iv[1]

    # 4. Concurrent real-time run_live() teleop via background queue producer
    teleop = StreamingPianoTeleop()
    ev_q: "queue.Queue[TeleopEvent]" = queue.Queue()
    stop_ev = threading.Event()

    def _producer():
        ev_q.put(TeleopEvent(0.20, "note_on", 60, 90))
        ev_q.put(TeleopEvent(0.45, "note_off", 60, 0))
        ev_q.put(TeleopEvent(0.50, "note_on", 64, 92))
        ev_q.put(TeleopEvent(0.75, "note_off", 64, 0))

    th = threading.Thread(target=_producer)
    th.start()
    th.join()
    live_res = teleop.run_live(ev_q, stop_ev, max_seconds=1.2, viewer=False, realtime=False)
    assert live_res.events_received == 4 and live_res.notes_hit == 2 and live_res.hit_pct == 100.0, live_res

    # 5. 62-DOF Dual-Arm with hardware-realistic KUKA iiwa velocity cap (3.1 rad/s)
    da = DualArmConcertPlayer()
    da_ev = [
        {"onset_sec": 0.35, "staff": 2, "pitches": [48], "fingering": [5],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.30}]},
        {"onset_sec": 0.35, "staff": 1, "pitches": [72], "fingering": [2],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.30}]},
    ]
    da_r = da.play(da_ev, hands="both", max_qdot=3.1)
    assert da_r.joint_limit_violations == 0 and da_r.play.hand_collisions == 0 and len(da_r.play.strikes) >= 2

    # 6. CLI subcommands (compare, export-pdf, download-assets, play --hardware-realistic, train-flow --streaming)
    parser = build_parser()
    for argv in [
        ["play", "p.json", "--dual-arm", "--hardware-realistic", "--realtime", "--no-viewer"],
        ["dual-arm", "--hardware-realistic"],
        ["train-flow", "--streaming"],
        ["compare", "--reference", "a.json", "--candidate", "b.json"],
        ["export-pdf", "p.json", "--out", "p.pdf"],
        ["download-assets", "--check"],
    ]:
        ns = parser.parse_args(argv)
        assert ns.command == argv[0]
    assert assets_main(["--check"]) == 0 and len(check_assets()) >= 4

    with tempfile.TemporaryDirectory() as td:
        p_json = os.path.join(td, "plan.json")
        p_pdf = os.path.join(td, "plan.pdf")
        with open(p_json, "w", encoding="utf-8") as f:
            json.dump({"source": "test", "events": da_ev}, f)
        plot_plan_to_pdf(p_json, p_pdf)
        assert os.path.isfile(p_pdf) and os.path.getsize(p_pdf) > 500

    # 7. Streaming Flow training & non-redundant TD-MPC2 context encoder + context_group_id
    if HAS_TORCH:
        rng = np.random.default_rng(3)
        obs = rng.normal(0.0, 1.0, (64, 24)).astype(np.float32)
        act = rng.normal(0.0, 0.5, (64, 8)).astype(np.float32)
        pids = np.zeros(64, dtype=np.int32)
        ft = ActionChunkFlowTransformer(obs_dim=24, act_dim=8, chunk_size=4, d_model=32, n_heads=2, n_layers=1, device="cpu", seed=0)
        st = ft.train_cfm(obs, act, piece_id=pids, epochs=4, batch_size=16, streaming=True)
        assert st["streaming"] == 1.0 and np.isfinite(st["final_loss"])

        wm = TDMPC2WorldModel(obs_dim=134, act_dim=16, latent_dim=32, hidden_dim=64, tactile_dim=10, context_dim=8, phys_dim=5, num_q=2, device="cpu", seed=0)
        assert wm.net.ctx_obs_dim == 14
        o134 = rng.normal(0.0, 0.5, (48, 134)).astype(np.float32)
        a16 = rng.uniform(-0.5, 0.5, (48, 16)).astype(np.float32)
        no134 = (o134 + 0.02 * rng.normal(0.0, 1.0, (48, 134))).astype(np.float32)
        rew = rng.normal(0.0, 1.0, 48).astype(np.float32)
        tac = np.abs(rng.normal(0.0, 0.2, (48, 10))).astype(np.float32)
        ep = np.repeat(np.arange(3, dtype=np.int32), 16)
        cg = np.array([0] * 32 + [1] * 16, dtype=np.int32)
        pp = np.zeros((48, 5), dtype=np.float32)
        wst = wm.fit(o134, a16, no134, rew, tactile=tac, episode_id=ep, context_group_id=cg, phys_params=pp, horizon=3, epochs=4, batch_size=16)
        assert np.isfinite(wst["dyn_mse"]) and np.isfinite(wst["pi_loss"])


if __name__ == "__main__":
    test_part3_musicality_and_midi()
    print("Part 3 tests PASSED")
    test_part4_bimanual_sharing_and_eval()
    print("Part 4 tests PASSED")
    test_part5_cli_and_residual_rl_env()
    print("Part 5 tests PASSED")
    test_advanced_tracks_rl_midi_hinged_dualarm()
    print("Advanced tracks (RL policy, MIDI, hinged keys, dual 7-DOF arm IK) PASSED")
    test_benchmark_rigor_flow_and_world_model()
    print("Benchmark rigor (20Hz F1 + tactile), OT-CFM Flow & World-Model MPC PASSED")
    test_pig_metrics_neuro_symbolic_and_demo()
    print("PIG v1.2 metrics, Z2 Neuro-Symbolic DP & Interactive Web Demo PASSED")
    test_b2_hinged_dualarm_and_b3_dynamics_teleop()
    print("B1 v2 Mirror Obs, B2 62-DOF Hinged Dual-Arm, B3 Calibrated Dynamics & Online Teleop PASSED")
    test_audit_upgrades()
    print("Audit upgrades (MIDI CC64, live teleop, 3.1 rad/s dual-arm, streaming Flow, TD-MPC2) PASSED")
    print("\nALL PART 3/4/5 & ADVANCED TRACK TESTS PASSED")
