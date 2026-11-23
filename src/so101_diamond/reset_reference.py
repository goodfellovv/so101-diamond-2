"""Collect full expert assembly demonstrations with exact motion labels from fresh resets."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import valid_slot_order
from .joint_history import JointHistory
from .learning import seeds
from .motion_context import MotionHistory
from .recovery import (
    FULL_REFERENCE_OUTCOME,
    RESET_REFERENCE_EVENT,
    _collect_corrections,
    _loose_rejection,
    _snapshot,
)
from .scene import CUBE_COUNT
from .sim import FACE_NAMES, FACE_ROTATIONS, PLACEMENT_DOMAINS, DiamondSim, Layout

SEED_OFFSETS = {"grid": 900_000, "continuous": 910_000}
EXACT_DOWN_COUNTS = (2, 3, 4)


def _parse_slot_order(value: str) -> tuple[int, ...]:
    try:
        order = tuple(int(item) for item in value.split(","))
        if valid_slot_order(order):
            return order
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"Expected a comma-separated permutation of slots 0 to {CUBE_COUNT - 1}"
    )


def _sample_reset(sim: DiamondSim, _seed, _group, _rejected):
    history = JointHistory()
    history.reset(sim.state)
    start = _snapshot(
        sim, history, 0, RESET_REFERENCE_EVENT, 0, motion_prehistory=MotionHistory().observe()
    )
    return [start], RESET_REFERENCE_EVENT


def _layout_with_down_count(layout: Layout, seed: int, count: int) -> Layout:
    faces = layout.faces.copy()
    down = np.flatnonzero(faces == 1)
    missing = count - len(down)
    if missing == 0:
        return layout
    rng = np.random.default_rng([seed, count])
    if missing > 0:
        changed = rng.choice(np.flatnonzero(faces != 1), missing, replace=False)
        faces[changed] = 1
    else:
        changed = rng.choice(down, -missing, replace=False)
        faces[changed] = rng.choice((0, 2, 3, 4, 5), size=-missing)

    # Keep the sampled table yaw while replacing only the face orientation.
    yaw = layout.rotations[changed] * FACE_ROTATIONS[layout.faces[changed]].inv()
    quaternions = layout.rotations.as_quat()
    quaternions[changed] = (yaw * FACE_ROTATIONS[faces[changed]]).as_quat()
    return replace(layout, faces=faces, rotations=Rotation.from_quat(quaternions))


def _sample_exact_reset(sim, seed, group, rejected, *, count):
    layout = _layout_with_down_count(sim.layout, seed, count)
    if layout is not sim.layout:
        sim.set_layout(layout)
    measured_down = sim.cube_rotations.as_matrix()[:, 2, 2] <= -0.96
    reason = (
        _loose_rejection(sim)
        if np.array_equal(measured_down, layout.faces == 1)
        else "initial_blue_down_count_unstable"
    )
    if reason is not None:
        rejected[reason] += 1
        return [], reason
    return _sample_reset(sim, seed, group, rejected)


def _publish_exact_collection(root: Path, count: int, collect) -> None:
    if root.exists():
        raise ValueError(f"Reference output already exists: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".exact-down-reference-", dir=root.parent) as workspace:
        raw = Path(workspace) / "raw"
        collect(raw)
        manifest = raw / "generation.json"
        receipt = json.loads(manifest.read_text())
        receipt["initial_blue_down_count"] = count
        for episode in receipt["episodes"]:
            episode["initial_blue_down_count"] = count
        manifest.write_text(json.dumps(receipt, indent=2) + "\n")
        raw.rename(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new LeRobot dataset directory")
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=90)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument(
        "--blue-down-count",
        type=int,
        choices=EXACT_DOWN_COUNTS,
        help="require this exact blue-down count with --group blue_down and --seed-offset",
    )
    parser.add_argument("--video", action="store_true", help="store all camera frames in H.264 MP4")
    parser.add_argument(
        "--slot-order",
        type=_parse_slot_order,
        help="visit staging slots in this order, e.g. 2,0,1,3",
    )
    args = parser.parse_args()
    if not 0 < args.episodes <= args.max_attempts:
        parser.error("Require 1 to --max-attempts episodes")
    count = args.blue_down_count
    if count is not None and (args.group != "blue_down" or args.seed_offset is None):
        parser.error("--blue-down-count requires --group blue_down and an explicit --seed-offset")
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    try:
        candidates = seeds("train", offset, args.max_attempts)
    except ValueError as error:
        parser.error(str(error))
    motion_options = {"prefix_source": "reset", "prefix_steps": 0}
    if args.slot_order is not None:
        motion_options["slot_order"] = args.slot_order
    sample = _sample_reset if count is None else partial(_sample_exact_reset, count=count)
    collect = partial(
        _collect_corrections,
        repo_id=f"local/diamond-full-reference-{args.domain}",
        checkpoint=None,
        group=args.group,
        episodes=args.episodes,
        candidates=candidates,
        prefix_steps=None,
        sample=sample,
        domain=args.domain,
        motion_options=motion_options,
        collection_outcome=FULL_REFERENCE_OUTCOME,
        use_videos=args.video,
    )
    if count is None:
        collect(args.root)
    else:
        _publish_exact_collection(args.root, count, collect)


if __name__ == "__main__":
    main()
