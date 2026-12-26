import sys
import os
import json
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.ingest.parse_musicxml import extract_note_table, extract_pedal_marks, notes_to_events, parse_score
from src.fingering.dp_solver import DPSolver, expand_rolled_chords, redistribute_two_staff_chords
from src.planning.kinematics import HandKinematics
from src.planning.layer_c import LayerCPlanner


def run(infile, outfile, roll_chords=False, neural_model=None, neural_weight=0.85):
    print(f"--- 1. Ingesting: {infile} ---")
    score = parse_score(infile)
    note_table = extract_note_table(score)
    events = notes_to_events(note_table)
    pedal_intervals = extract_pedal_marks(score, musicxml_path=infile)
    print(f"Found {len(events)} events (explicit pedal intervals: {len(pedal_intervals)}).")

    # separation
    rh_events = [vars(e) for e in events if e.staff == 1]
    lh_events = [vars(e) for e in events if e.staff == 2]

    rh_events, lh_events, n_shared = redistribute_two_staff_chords(rh_events, lh_events)
    if n_shared:
        print(f"Bimanual hand-sharing redistributed {n_shared} overflow chord note(s).")

    if roll_chords:
        rh_events = expand_rolled_chords(rh_events, hand="right")
        lh_events = expand_rolled_chords(lh_events, hand="left")

    scorer = None
    if neural_model:
        from src.fingering.neural_scorer import NeuralTransitionScorer

        scorer = NeuralTransitionScorer.load(neural_model)
        print(f"Loaded Z2 Neuro-Symbolic DP scorer: {neural_model} (weight={neural_weight})")

    rh_solver = DPSolver(hand="right", neural_scorer=scorer, neural_weight=neural_weight)
    lh_solver = DPSolver(hand="left", neural_scorer=scorer, neural_weight=neural_weight)

    print("--- 2. Solving Fingerings ---")
    print(f"Right Hand: {len(rh_events)} events")
    rh_fingerings = rh_solver.solve(rh_events)
    
    print(f"Left Hand:  {len(lh_events)} events")
    lh_fingerings = lh_solver.solve(lh_events)

    # Re-Injection (chronologically merged across both hands)
    annotated_events = []
    for e_dict, fingers in zip(rh_events, rh_fingerings):
        e_copy = dict(e_dict)
        e_copy["fingering"] = fingers
        annotated_events.append(e_copy)
    for e_dict, fingers in zip(lh_events, lh_fingerings):
        e_copy = dict(e_dict)
        e_copy["fingering"] = fingers
        annotated_events.append(e_copy)
    annotated_events.sort(key=lambda e: (float(e.get("onset_sec", 0.0)), int(e.get("staff", 1))))

    print("--- 3. Generating Kinematics ---")
    kinematics = HandKinematics()
    events_with_kin = kinematics.generate_trajectory(annotated_events)

    print("--- 4. Layer C: Contact Planning ---")
    layer_c = LayerCPlanner()
    final_events = layer_c.annotate_events(events_with_kin)

    # output
    payload = {
        "source": str(infile),
        "total_events": len(final_events),
        "events": final_events,
    }
    if pedal_intervals:
        payload["pedal_intervals"] = [[float(a), float(b)] for a, b in pedal_intervals]

    out_dir = os.path.dirname(os.path.abspath(outfile))
    os.makedirs(out_dir, exist_ok=True)
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    
    print("--- 5. Success ---")
    print(f"Saved annotated data to: {outfile}")
    if final_events:
        sample = final_events[len(final_events) // 2]
        print(
            f"Sample Middle Event: "
            f"t={sample['onset_sec']:.2f}s | "
            f"Fingers={sample.get('fingering')} | "
            f"Wrist={sample.get('wrist_target')} | "
            f"Contacts={len(sample.get('contacts', []))}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True)
    parser.add_argument("--outfile", required=True)
    parser.add_argument(
        "--roll-chords",
        action="store_true",
        help="Roll wide chords (>hand span) into fast arpeggios instead of omitting notes.",
    )
    parser.add_argument("--neural-model", default=None, help="Optional Z2 NeuralTransitionScorer checkpoint.")
    parser.add_argument("--neural-weight", type=float, default=0.85)
    args = parser.parse_args()
    run(
        args.infile,
        args.outfile,
        roll_chords=args.roll_chords,
        neural_model=args.neural_model,
        neural_weight=args.neural_weight,
    )