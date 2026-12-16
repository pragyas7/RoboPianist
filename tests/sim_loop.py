"""Watch the Shadow Hand(s) play a plan.

On macOS the MuJoCo viewer needs mjpython:

    mjpython -m tests.sim_loop data/processed/bach_plan.json
    mjpython -m tests.sim_loop data/processed/bach_plan.json --hands both
"""

import argparse

from src.control.player import HandPlayer, load_events


def run_sim(json_file: str, hands: str = "auto") -> None:
    events = load_events(json_file)
    player = HandPlayer()
    if hands == "auto":
        has_lh = any(int(e.get("staff", 1)) == 2 for e in events)
        has_rh = any(int(e.get("staff", 1)) == 1 for e in events)
        hands = "both" if (has_rh and has_lh and player.has_left_hand) else ("left" if has_lh and not has_rh else "right")
    result = player.play(events, viewer=True, realtime=True, hands=hands)
    print(result.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path")
    parser.add_argument("--hands", choices=("auto", "right", "left", "both"), default="auto")
    args = parser.parse_args()
    run_sim(args.json_path, hands=args.hands)
