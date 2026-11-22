"""Label active cubes with the goal slots they reach in complete demonstrations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .recorded_columns import macro_intervals, numeric_rows, recorded_batches, save_npz
from .scene import (
    ANGLE_TOLERANCE,
    CUBE_COUNT,
    GOAL_XY,
    GOAL_YAW,
    HALF_CUBE,
    HEIGHT_TOLERANCE,
    MAX_SEAM,
    NEIGHBORS,
    POSITION_TOLERANCE,
    SEAM_AXES,
)
from .waypoint_labels import TaskPhase

SLOT_LABEL = "diamond.active_slot"
NO_SLOT = -1
GOAL_FRAMES = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
ACTIVE_CUBE_PHASES = (TaskPhase.STAGE, TaskPhase.PICK, TaskPhase.TURN, TaskPhase.PLACE)


def _final_slots(poses: np.ndarray) -> np.ndarray | None:
    """Return the terminal slot for each episode-local body, given a valid assembly."""
    if not np.isfinite(poses).all():
        return None
    poses = poses.reshape(CUBE_COUNT, POSE_SIZE).astype(np.float64)
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]
    x, y = poses[:, 3:6], poses[:, 6:9]
    frames = np.stack((x, y, np.cross(x, y)), axis=-1)
    if not np.allclose(np.swapaxes(frames, 1, 2) @ frames, np.eye(3), atol=1e-4):
        return None

    distances = np.linalg.norm(centers[:, None, :2] - GOAL_XY[None], axis=-1)
    bodies, slots = linear_sum_assignment(distances)
    angle_cos = (np.einsum("nij,nij->n", frames[bodies], GOAL_FRAMES[slots]) - 1) / 2
    if (
        np.any(distances[bodies, slots] > POSITION_TOLERANCE)
        or np.any(np.abs(centers[:, 2] - HALF_CUBE) > HEIGHT_TOLERANCE)
        or np.any(angle_cos < np.cos(ANGLE_TOLERANCE))
    ):
        return None

    ordered = bodies[np.argsort(slots)]
    left, right = NEIGHBORS.T
    positions = centers[ordered]
    radii = HALF_CUBE * np.abs(frames[ordered]).sum(axis=2)
    seams = (
        positions[right, SEAM_AXES]
        - positions[left, SEAM_AXES]
        - radii[right, SEAM_AXES]
        - radii[left, SEAM_AXES]
    )
    if np.any(seams > MAX_SEAM):
        return None
    result = np.empty(CUBE_COUNT, dtype=np.int8)
    result[bodies] = slots
    return result


def active_slot_frames(phases: np.ndarray) -> np.ndarray:
    return (phases[:, 0] >= 0) & np.isin(phases[:, 1], ACTIVE_CUBE_PHASES)


def read_slot_labels(path: Path | str, phases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        labels = archive["slots"]
        stops = archive["episode_stops"]
        phase_digest = archive["phase_sha256"].item()
    if phase_digest != sha256(np.ascontiguousarray(phases)).hexdigest():
        raise ValueError("Slot labels were generated from different active phase labels")
    if (
        labels.shape != (len(phases),)
        or labels.dtype != np.int8
        or np.any((labels < NO_SLOT) | (labels >= CUBE_COUNT))
        or np.any((labels != NO_SLOT) & ~active_slot_frames(phases))
    ):
        raise ValueError("Expected int8 slot IDs aligned to active cube frames")
    if (
        stops.ndim != 1
        or not stops.size
        or stops.dtype != np.int64
        or stops[0] <= 0
        or stops[-1] != len(labels)
        or np.any(np.diff(stops) <= 0)
    ):
        raise ValueError("Slot labels must cover contiguous recorded episodes")
    return labels, np.r_[0, stops]


def prepare(dataset: Path, macros: Path, active_phases: Path, output: Path) -> dict:
    if output.resolve() in (macros.resolve(), active_phases.resolve()):
        raise ValueError("Write slot labels to a new output path")
    _, motion_stops, _, episode_ends = macro_intervals(macros)
    stops = motion_stops[episode_ends - 1]
    starts = np.r_[0, stops[:-1]]
    phases = np.load(active_phases, mmap_mode="r", allow_pickle=False)
    if (
        phases.shape != (stops[-1], 2)
        or phases.dtype != np.int8
        or np.any((phases[:, 0] < -1) | (phases[:, 0] >= CUBE_COUNT))
        or np.any((phases[:, 1] < 0) | (phases[:, 1] >= len(TaskPhase)))
    ):
        raise ValueError("Active phase labels must cover the same recorded frames")

    active = active_slot_frames(phases)
    labels = np.full(len(phases), NO_SLOT, dtype=np.int8)
    aligned = eligible = 0
    for batch in recorded_batches(dataset, stops, ("frame_index", CUBE_POSE)):
        indices = batch.column("index").to_numpy()
        episodes = batch.column("episode_index").to_numpy()
        if not np.array_equal(batch.column("frame_index").to_numpy(), indices - starts[episodes]):
            raise ValueError("Slot labels require episode-relative frames in recorded order")
        terminal = (indices + 1) == stops[episodes]
        if not terminal.any():
            continue
        poses = numeric_rows(batch, CUBE_POSE, CUBE_COUNT * POSE_SIZE, finite=False)
        for episode, final in zip(episodes[terminal], poses[terminal], strict=True):
            slots = _final_slots(final)
            if slots is None:
                continue
            aligned += 1
            span = slice(starts[episode], stops[episode])
            valid = active[span]
            episode_labels = labels[span]
            episode_labels[valid] = slots[phases[span][valid, 0]]
            eligible += int(valid.any())

    save_npz(
        output,
        {
            "slots": labels,
            "episode_stops": stops.astype(np.int64),
            "phase_sha256": np.asarray(sha256(np.ascontiguousarray(phases)).hexdigest()),
        },
    )
    return {
        "episodes": len(stops),
        "aligned_terminal_episodes": aligned,
        "eligible_episodes": eligible,
        "frames": len(labels),
        "active_frames": int(active.sum()),
        "eligible_frames": int((labels != NO_SLOT).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("macros", type=Path)
    parser.add_argument("active_phases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.macros, args.active_phases, args.output), indent=2))


if __name__ == "__main__":
    main()
