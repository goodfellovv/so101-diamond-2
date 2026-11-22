"""Collect full expert assembly demonstrations with exact motion labels from fresh resets."""

import argparse
from pathlib import Path

from .joint_history import JointHistory
from .learning import seeds
from .motion_context import MotionHistory
from .recovery import (
    FULL_REFERENCE_OUTCOME,
    RESET_REFERENCE_EVENT,
    _collect_corrections,
    _snapshot,
)
from .sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim

SEED_OFFSETS = {"grid": 900_000, "continuous": 910_000}


def _sample_reset(sim: DiamondSim, _seed, _group, _rejected):
    history = JointHistory()
    history.reset(sim.state)
    start = _snapshot(
        sim, history, 0, RESET_REFERENCE_EVENT, 0, motion_prehistory=MotionHistory().observe()
    )
    return [start], RESET_REFERENCE_EVENT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new LeRobot dataset directory")
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=90)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--video", action="store_true", help="store all camera frames in H.264 MP4")
    args = parser.parse_args()
    if not 0 < args.episodes <= args.max_attempts:
        parser.error("Require 1 to --max-attempts episodes")
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    try:
        candidates = seeds("train", offset, args.max_attempts)
    except ValueError as error:
        parser.error(str(error))
    _collect_corrections(
        args.root,
        f"local/diamond-full-reference-{args.domain}",
        None,
        args.group,
        args.episodes,
        candidates,
        None,
        _sample_reset,
        domain=args.domain,
        motion_options={"prefix_source": "reset", "prefix_steps": 0},
        collection_outcome=FULL_REFERENCE_OUTCOME,
        use_videos=args.video,
    )


if __name__ == "__main__":
    main()
