"""Play a plan without a window and print which keys went down.

    python -m tests.headless_sim data/processed/test_one_note.json
    python -m tests.headless_sim data/processed/bach_plan.json --hands both
"""

import argparse

from src.control.player import HandPlayer, load_events


def run_sim(json_file: str, hands: str = "right") -> None:
    events = load_events(json_file)
    player = HandPlayer()
    result = player.play(events, viewer=False, hands=hands)
    print(result.summary())
    missed = [n for n in result.intended if not result.pressed(n.pitch)]
    if missed or result.strays:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path")
    parser.add_argument("--hands", choices=("right", "left", "both"), default="right")
    args = parser.parse_args()
    run_sim(args.json_path, hands=args.hands)
