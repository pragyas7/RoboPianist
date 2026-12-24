"""Regression tests for the Layer A shield, predictive strike trigger, velocity calibration and RL eval."""

import os
import sys

import mujoco
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.control.finger_fsm import AdaptiveVelocityController, _align_eta
from src.control.player import KEY_DOWN, TY_NOMINAL, TZ_PRESS, HandPlayer, schedule_notes
from src.control.safety_shield import Z_STACK_CLEAR_M, apply_layer_a_shield


def _place_hands(player, rh_xyz, lh_xyz):
    # Initialise both arms with a far-future note so they are idle, then pin the gantries
    events = [
        {"onset_sec": 5.0, "staff": 1, "pitches": [72], "fingering": [3],
         "notes": [{"pitch_midi": 72, "duration_sec": 0.3}]},
        {"onset_sec": 5.0, "staff": 2, "pitches": [48], "fingering": [3],
         "notes": [{"pitch_midi": 48, "duration_sec": 0.3}]},
    ]
    player.rh.init_run(schedule_notes(events, staff=1))
    player.lh.init_run(schedule_notes(events, staff=2))
    for arm, xyz in ((player.rh, rh_xyz), (player.lh, lh_xyz)):
        arm._gantry = np.array(xyz, dtype=float)
        arm._joints = arm._idle_joints()
        for i, axis in enumerate(("tx", "ty", "tz")):
            player.data.qpos[arm._joint_q[arm._gantry_map[axis]]] = xyz[i]
            player.data.qvel[arm._joint_dof[arm._gantry_map[axis]]] = 0.0
    mujoco.mj_forward(player.model, player.data)


def test_shield_barrier_separates_side_by_side_hands():
    # Hands side by side at the same height, 8mm inside the 79mm separation, FSM asking to close in:
    # the barrier must command a separating velocity (the old dt-scaled row was out-voted).
    p = HandPlayer()
    _place_hands(p, (0.60, TY_NOMINAL, TZ_PRESS), (0.529, TY_NOMINAL, TZ_PRESS))
    p.rh._gantry[0] -= 0.004
    p.lh._gantry[0] += 0.004
    assert apply_layer_a_shield(p.rh, p.lh, p._layer_a_qp, 0.001)
    dx_cmd = float(p.rh._gantry[0] - p.lh._gantry[0])
    assert dx_cmd > 0.071 + 0.0003, f"shield did not separate the hands (cmd dx {dx_cmd * 1000:.2f}mm)"


def test_shield_keeps_stacked_hands_apart_and_idle_hand_yields():
    # RH hovers directly above an idle LH and must descend for its next note (La Campanella
    # crossing): RH is held above the clearance band, the LH may not rise into it, and the idle
    # LH is sent sideways out of the overlap band.
    p = HandPlayer()
    lh_z = TZ_PRESS
    _place_hands(p, (0.55, TY_NOMINAL, lh_z + 0.032), (0.55, TY_NOMINAL, lh_z))
    p.rh._active[3] = object()  # RH busy with a note
    p.rh._gantry[2] = TZ_PRESS
    apply_layer_a_shield(p.rh, p.lh, p._layer_a_qp, 0.001)
    assert float(p.rh._gantry[2]) >= lh_z + Z_STACK_CLEAR_M - 1e-6
    assert float(p.lh._gantry[2]) <= lh_z + 1e-6
    assert abs(float(p.lh._gantry[0]) - 0.55) > 0.03


def test_align_eta_is_conservative_and_rejects_diverging_axes():
    assert _align_eta(0.002, 0.5, 0.003) == 0.0
    assert _align_eta(0.010, 0.5, 0.003) == float("inf")  # moving away
    eta = _align_eta(-0.010, 1.0, 0.003)
    assert eta > 0.007  # safety factor > 1 over the constant-velocity estimate


def test_adaptive_velocity_controller_bounds_and_saturation():
    ctrl = AdaptiveVelocityController()
    for _ in range(50):
        ctrl.record(5, False, score_vel=100, phys_vel=60)
    assert 1.0 < ctrl.multiplier(5, False) <= ctrl.hi
    assert ctrl.multiplier(5, True) == 1.0  # black/white tracked separately
    for _ in range(50):
        ctrl.record(1, False, score_vel=40, phys_vel=90)
    assert ctrl.lo <= ctrl.multiplier(1, False) < 1.0
    before = ctrl.multiplier(2, False)
    ctrl.record(2, False, score_vel=127, phys_vel=127)  # saturated: no information
    assert ctrl.multiplier(2, False) == before


def test_fast_octave_leaps_strike_on_time_without_strays():
    # Revolutionary LH 16th-note octave leaps: the predictive trigger must keep every note,
    # sound no wrong keys, and land well inside the onset window on average. (A pre-existing
    # ~4.2mm non-sounding flick of A2 by the pinky's distal segment while it plays G2 still
    # registers as a STRAY_DEPTH stray here.)
    from scripts.train_residual_rl import build_excerpt_events

    events = build_excerpt_events(
        "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl", (8.8, 10.8)
    )
    res = HandPlayer().play(events, hands="both")
    sounded = [k for k in res.strays if res.peaks.get(k, 0.0) >= KEY_DOWN]
    assert sounded == [], f"wrong keys sounded: {sounded}"
    assert set(res.strays) <= {45}, f"new strays {res.strays}"
    lat = []
    for n in res.intended:
        hits = [t for t, m in res.strikes if m == n.pitch and n.onset - 0.06 <= t <= n.release + 0.16]
        assert hits, f"missed pitch {n.pitch} at {n.onset:.3f}"
        lat.append(hits[0] - n.onset)
    assert float(np.mean(lat)) < 0.036, f"mean strike latency {np.mean(lat) * 1000:.1f}ms"


def test_world_model_eval_aligns_frames_to_reset_observation():
    # A key held exactly over [onset, release) must score frame F1 = 1.0: frame 0 is the reset
    # observation, so post-step observations must not be shifted one frame early.
    from scripts.benchmark_world_model import run_eval_with_f1

    class _Note:
        pitch, onset, release = 60, 0.10, 0.20

    class _FakeEnv:
        control_hz = 20.0
        _intended_notes = [_Note()]

        def _obs(self):
            o = np.zeros(134, dtype=np.float32)
            if _Note.onset <= self.t < _Note.release:
                o[22 + 60 - 21] = 1.0
            return o

        def reset(self, seed=None):
            self.t = 0.0
            return self._obs(), {}

        def step(self, a):
            self.t = round(self.t + 0.05, 6)
            info = {"hits": 1, "planned": 1, "strays": 0, "tactile": np.zeros(10)}
            return self._obs(), 0.0, self.t >= 0.4, False, info

        @property
        def episode_strikes(self):
            return [(0.10, 60)]

    res = run_eval_with_f1(_FakeEnv(), lambda o: np.zeros(16, dtype=np.float32))
    assert res["frame_f1"] == 1.0


def test_stacked_upper_hand_does_not_ratchet_upward():
    # Both hands idle and stacked during a crossing: the upper hand's target must stay anchored to
    # the lower hand instead of climbing 32mm per tick toward the gantry ceiling.
    p = HandPlayer()
    lh_z = TZ_PRESS
    _place_hands(p, (0.56, TY_NOMINAL, lh_z + 0.040), (0.53, TY_NOMINAL, lh_z))
    for _ in range(5):
        apply_layer_a_shield(p.rh, p.lh, p._layer_a_qp, 0.001)
    assert float(p.rh._gantry[2]) <= lh_z + 0.065


def test_predictive_strike_deferral_is_bounded():
    # A hand parked 8mm off target (outside even the static tolerance, e.g. lateral drift) must still strike (bounded
    # deferral) instead of freezing the arm with a never-pressed active note.
    import src.control.finger_fsm as fsm
    from src.control.finger_fsm import ActiveFingerNote

    p = HandPlayer()
    _place_hands(p, (0.60, TY_NOMINAL, TZ_PRESS), (0.30, TY_NOMINAL, TZ_PRESS))
    arm = p.rh
    note = arm._fitted[0][0][0]
    pose = arm._fitted[0][2]
    act = ActiveFingerNote(
        cluster_idx=0, note=note, is_black=False, press_joints=dict(pose.press_joints),
        pose_tx=0.60 + 0.0080, pose_ty=TY_NOMINAL, deadline=0.2, min_dwell=0.012,
        press_at=0.0, is_fast=True, predictive=True, align_tol=0.0065,
        predict_until=fsm.PREDICT_MAX_DEFER_S,
    )
    arm._active[note.finger] = act
    t = 0.0
    while t < 0.1 and act.predictive:
        fsm.step_arm_control(arm, t, 0.001)
        t += 0.001
    assert not act.predictive and act.press_at <= fsm.PREDICT_MAX_DEFER_S + 0.002
