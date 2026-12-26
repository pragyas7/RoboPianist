#!/usr/bin/env python3
"""
Integration test for CHORD v5 system.

Tests the complete pipeline:
1. MusicXML ingestion
2. Fingering solver
3. Kinematics generation
4. Layer C contact planning
5. Layer B integration
6. Layer A servo
7. MuJoCo simulation

This test can be run headless (no viewer) for CI/CD.
"""

import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.fingering.dp_solver import DPSolver
from src.planning.kinematics import HandKinematics
from src.planning.layer_c import LayerCPlanner
from src.control.servo import ChordServo


def test_imports():
    """Test that all critical modules can be imported."""
    print("[TEST] Checking imports...")
    from src.control.player import HandPlayer
    from src.control.servo import ChordServo
    from src.fingering.dp_solver import DPSolver
    from src.planning.layer_c import LayerCPlanner
    from src.planning.piano_geometry import PianoGeometry

    assert HandPlayer and ChordServo and DPSolver and LayerCPlanner and PianoGeometry
    print("  ✓ All imports successful")


def test_dp_solver():
    """Test the DP fingering solver."""
    print("[TEST] Testing DP Solver...")

    solver = DPSolver()

    # Simple C major scale
    events = [
        {'pitches': [60], 'onset_sec': 0.0},  # C
        {'pitches': [62], 'onset_sec': 0.5},  # D
        {'pitches': [64], 'onset_sec': 1.0},  # E
        {'pitches': [65], 'onset_sec': 1.5},  # F
        {'pitches': [67], 'onset_sec': 2.0},  # G
    ]

    fingerings = solver.solve(events)
    assert len(fingerings) == len(events), "Fingering count mismatch"
    assert all(isinstance(f, list) for f in fingerings), "Fingerings should be lists"
    print(f"  ✓ DP Solver works: {fingerings}")


def test_layer_c():
    """Test Layer C contact planning."""
    print("[TEST] Testing Layer C...")

    layer_c = LayerCPlanner()

    events = [
        {
            'onset_sec': 1.0,
            'staff': 1,
            'pitches': [60, 64, 67],
            'fingering': [1, 3, 5],
            'notes': [
                {'pitch_midi': 60, 'velocity': 64},
                {'pitch_midi': 64, 'velocity': 64},
                {'pitch_midi': 67, 'velocity': 64},
            ]
        }
    ]

    result = layer_c.annotate_events(events)
    assert len(result) == 1, "Should have one event"
    assert 'contacts' in result[0], "Should have contacts field"
    contacts = result[0]['contacts']
    assert len(contacts) == 3, "Should have 3 contacts"

    # Check contact structure
    for c in contacts:
        assert 'pitch' in c
        assert 'finger' in c
        assert 'strike_time_sec' in c
        assert 'pretouch_start_sec' in c
        assert 'key_center' in c

    print(f"  ✓ Layer C works: {len(contacts)} contacts generated")


def test_servo_qp():
    """Layer A servo QP: the soft separation barrier used by the live safety shield."""
    print("[TEST] Testing Layer A Servo...")
    from scipy import sparse

    from src.control.finger_fsm import MAX_GANTRY_SPEED
    from src.control.servo import ConstraintBlock, RobotState

    def solve(prev, nominal, demand):
        # Same configuration as HandPlayer._layer_a_qp
        servo = ChordServo(n_dof=6, acc_limit=1500.0, v_max=MAX_GANTRY_SPEED, dt=0.001)
        servo.prev_q_dot = np.asarray(prev, dtype=float)
        state = RobotState(
            q=np.zeros(6), q_dot=servo.prev_q_dot.copy(), J=np.zeros((6, 6)), ee_pos=np.zeros(3), ee_rot=np.eye(3)
        )
        sep = ConstraintBlock(
            A=sparse.csc_matrix(np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]])),
            l=np.array([demand]),
            u=np.array([np.inf]),
        )
        return servo.step(state=state, q_dot_nom=np.asarray(nominal, dtype=float), sep_constraints=sep)

    # Feasible: nominal closes the RH-LH gap, the barrier demands +0.05 m/s apart
    v, diag = solve(np.zeros(6), [-0.1, 0, 0, 0.1, 0, 0], 0.05)
    assert v.shape == (6,) and diag["status"] == "opt", diag
    assert abs((v[0] - v[3]) - 0.05) < 1e-3, v

    # Infeasible as a hard constraint (hands closing at 3 m/s, one tick can change each by
    # 1.5 m/s): the slack must absorb it, and the command must stop the approach within limits
    v, diag = solve([-1.5, 0, 0, 1.5, 0, 0], [-1.5, 0, 0, 1.5, 0, 0], 4.7)
    assert diag["status"] in ("opt", "inexact"), diag
    assert -3.0 - 1e-6 <= v[0] <= 1e-6 and -1e-6 <= v[3] <= 3.0 + 1e-6, v
    assert v[0] - v[3] > -3.0 + 0.5, "barrier must reduce the closing speed"
    print(f"  ✓ Layer A Servo works: status={diag['status']}")

def test_end_to_end_pipeline():
    """Test complete pipeline without MuJoCo simulation."""
    print("[TEST] Testing End-to-End Pipeline...")

    # 1. Create synthetic events
    events = [
        {'onset_sec': 0.0, 'pitches': [60], 'staff': 1, 'notes': [{'pitch_midi': 60, 'velocity': 64}]},
        {'onset_sec': 0.5, 'pitches': [62], 'staff': 1, 'notes': [{'pitch_midi': 62, 'velocity': 64}]},
        {'onset_sec': 1.0, 'pitches': [64], 'staff': 1, 'notes': [{'pitch_midi': 64, 'velocity': 64}]},
    ]

    # 2. Solve fingerings
    solver = DPSolver()
    fingerings = solver.solve(events)

    for i, f in enumerate(fingerings):
        events[i]['fingering'] = f

    # 3. Generate kinematics
    kinematics = HandKinematics()
    events_with_kin = kinematics.generate_trajectory(events)

    # 4. Layer C
    layer_c = LayerCPlanner()
    final_events = layer_c.annotate_events(events_with_kin)

    # Verify structure
    assert len(final_events) == 3
    for e in final_events:
        assert 'fingering' in e
        assert 'wrist_target' in e
        assert 'contacts' in e

    print("  ✓ End-to-End Pipeline works")


def run_all_tests():
    """Run all integration tests."""
    print("\n" + "="*60)
    print("CHORD v5 Integration Tests")
    print("="*60 + "\n")

    tests = [
        ("Imports", test_imports),
        ("DP Solver", test_dp_solver),
        ("Layer C", test_layer_c),
        ("Layer A Servo", test_servo_qp),
        ("End-to-End Pipeline", test_end_to_end_pipeline),
    ]

    results = []
    for name, test_func in tests:
        try:
            test_func()
            results.append((name, True))
        except Exception as e:
            print(f"[FATAL ERROR in {name}]: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
        print()

    # Summary
    print("="*60)
    print("Test Summary")
    print("="*60)

    passed = sum(1 for _, success in results if success)
    total = len(results)

    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status:8s} {name}")

    print()
    print(f"Total: {passed}/{total} tests passed")

    if passed == total:
        print("\nAll planning tests passed. The hand is moved by tests/test_play.py.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Review errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
