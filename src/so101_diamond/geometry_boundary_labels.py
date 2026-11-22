"""Derive motion refresh targets from recorded cube poses and measured joints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE
from .macro_labels import _recorded_batches, _save
from .macro_rollout import LIFT_HOLD_STEPS, LIFT_Z_M
from .macro_targets import phase_query_boundaries
from .pinch_kinematics import PinchKinematics
from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE, JOINTS, QUADRANTS, STAGING_OFFSET
from .sim import ANGLE_TOLERANCE, FPS
from .waypoint_labels import TaskPhase

LIFT_EVENT, STAGE_EVENT = 1, 2
STAGING_CENTERS = GOAL_XY + STAGING_OFFSET * QUADRANTS
GOAL_FRAMES = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()


def _confirmed(condition: np.ndarray, ticks: int) -> np.ndarray:
    """Return frames ending a continuous run at least ticks observations long."""
    result = np.zeros_like(condition)
    if len(result) >= ticks:
        runs = [condition[i : len(condition) - ticks + i + 1] for i in range(ticks)]
        result[ticks - 1 :] = np.logical_and.reduce(runs)
    return result


def _confirmation_frames(poses: np.ndarray, q: np.ndarray, pinch: np.ndarray):
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[..., :3]
    x, y = poses[..., 3:6], poses[..., 6:9]
    frames = np.stack((x, y, np.cross(x, y)), axis=-1)
    wrist_distance = np.linalg.norm(centers - pinch[:, None, :], axis=-1)
    jaw = q[:, -1, None]

    # Geometry and a closed jaw are proxies for grasp support in the recorded data.
    held = (centers[..., 2] >= LIFT_Z_M) & (wrist_distance <= 0.026) & (jaw <= 0.25)
    lift = _confirmed(held, LIFT_HOLD_STEPS)
    lift_start = lift.copy()
    lift_start[1:] &= ~lift[:-1]
    if len(lift_start) >= LIFT_HOLD_STEPS:
        # A correction episode can begin with the cube already held.
        lift_start[LIFT_HOLD_STEPS - 1] = False

    xy_error = np.linalg.norm(centers[:, :, None, :2] - STAGING_CENTERS[None, None, :, :], axis=-1)
    orientation = (np.einsum("ncij,sij->ncs", frames, GOAL_FRAMES) - 1) / 2
    seated = (
        (xy_error <= STAGING_XY_TOLERANCE)
        & (np.abs(centers[..., 2:3] - HALF_CUBE) <= STAGING_Z_TOLERANCE)
        & (orientation >= np.cos(1.5 * ANGLE_TOLERANCE))
    )
    quiet = np.zeros(centers.shape[:2], dtype=bool)
    angular = (np.einsum("ncij,ncij->nc", frames[:-1], frames[1:]) - 1) / 2
    quiet[1:] = (np.linalg.norm(np.diff(centers, axis=0), axis=-1) <= 0.01 / FPS) & (
        angular >= np.cos(0.25 / FPS)
    )
    clear = (jaw >= 0.28) & ((pinch[:, 2, None] >= 0.040) | (wrist_distance >= 0.030))
    stage = _confirmed(seated & (quiet & clear)[..., None], 3)
    # Count the first confirmed placement of each cube in each slot. Existing
    # occupied slots do not become new events when the jaw later opens.
    new_placements = stage.any(axis=0) & ~seated[0]
    stage_frames = stage.argmax(axis=0)[new_placements]
    return np.nonzero(lift_start)[0], stage_frames


def _macro_intervals(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        start, stop, episode = (archive[key] for key in ("start", "stop", "episode_index"))
    if (
        start.ndim != 1
        or not start.size
        or stop.shape != start.shape
        or episode.shape != start.shape
        or any(array.dtype.kind not in "iu" for array in (start, stop, episode))
        or start[0] != 0
        or episode[0] != 0
        or not np.array_equal(start[1:], stop[:-1])
        or np.any(stop <= start)
        or np.any(episode[1:] < episode[:-1])
        or np.any(episode[1:] - episode[:-1] > 1)
    ):
        raise ValueError("Geometry boundaries require contiguous macro intervals and episode IDs")
    ends = np.flatnonzero(np.r_[episode[1:] != episode[:-1], True]) + 1
    return start, stop, episode, ends


def _numeric_rows(batch, name: str, width: int) -> np.ndarray:
    from pyarrow.types import is_fixed_size_list

    column = batch.column(name)
    valid_width = (
        column.type.list_size == width
        if is_fixed_size_list(column.type)
        else np.all(column.value_lengths().to_numpy() == width)
    )
    flat = column.flatten()
    if not valid_width or column.null_count or flat.null_count:
        raise ValueError(f"Expected finite float32 {name} with width {width}")
    values = flat.to_numpy()
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite float32 {name} with width {width}")
    return values.reshape(len(batch), width)


def _episodes(dataset: Path, episode_stops: np.ndarray):
    starts = np.r_[0, episode_stops[:-1]]
    lengths = episode_stops - starts
    capacity = int(lengths.max())
    poses = np.empty((capacity, CUBE_COUNT, POSE_SIZE), dtype=np.float32)
    joints = np.empty((capacity, len(JOINTS)), dtype=np.float32)
    episode = used = 0
    for batch in _recorded_batches(
        dataset, episode_stops, ("frame_index", CUBE_POSE, "observation.state")
    ):
        indices = batch.column("index").to_numpy()
        episode_ids = batch.column("episode_index").to_numpy()
        local_indices = batch.column("frame_index").to_numpy()
        if not np.array_equal(local_indices, indices - starts[episode_ids]):
            raise ValueError("Geometry boundary inputs must preserve episode-relative frame order")
        cube_rows = _numeric_rows(batch, CUBE_POSE, CUBE_COUNT * POSE_SIZE)
        joint_rows = _numeric_rows(batch, "observation.state", len(JOINTS))
        offset = 0
        while offset < len(batch):
            count = min(len(batch) - offset, int(lengths[episode]) - used)
            poses[used : used + count] = cube_rows[offset : offset + count].reshape(
                count, CUBE_COUNT, POSE_SIZE
            )
            joints[used : used + count] = joint_rows[offset : offset + count]
            used += count
            offset += count
            if used == lengths[episode]:
                yield poses[:used], joints[:used]
                episode += 1
                used = 0


def prepare(dataset: Path, macros: Path, active_phases: Path, output: Path) -> dict:
    if output.resolve() in (macros.resolve(), active_phases.resolve()):
        raise ValueError("Write geometry labels to a new output path")
    info = json.loads((dataset / "meta" / "info.json").read_text())
    if info["fps"] != FPS:
        raise ValueError(f"Geometry boundaries require a {FPS} FPS recording")
    start, stop, episode, ends = _macro_intervals(macros)
    phases = np.load(active_phases, mmap_mode="r", allow_pickle=False)
    if (
        phases.shape != (stop[-1], 2)
        or phases.dtype != np.int8
        or np.any((phases[:, 0] < -1) | (phases[:, 0] >= CUBE_COUNT))
        or np.any((phases[:, 1] < 0) | (phases[:, 1] >= len(TaskPhase)))
    ):
        raise ValueError("Active phase labels must cover the same recorded frames")
    legacy = phase_query_boundaries(episode, phases[start])
    events = np.zeros(len(start), dtype=np.uint8)
    counts = {"lift_confirmations": 0, "stage_confirmations": 0}
    kinematics = PinchKinematics()
    with torch.inference_mode():
        begin = 0
        for end, (poses, q) in zip(ends, _episodes(dataset, stop[ends - 1]), strict=True):
            pinch, _ = kinematics(torch.from_numpy(q))
            lifted, staged = _confirmation_frames(poses, q, pinch.numpy())
            local_stops = stop[begin:end] - start[begin]
            for frames, bit in ((lifted, LIFT_EVENT), (staged, STAGE_EVENT)):
                # Observation t precedes issued action t. Its new geometry is
                # attributed to the macro that issued the immediately prior action.
                rows = np.searchsorted(local_stops, frames - 1, side="right")
                np.bitwise_or.at(events[begin:end], rows, bit)
            counts["lift_confirmations"] += len(lifted)
            counts["stage_confirmations"] += len(staged)
            begin = end

    _save(output, {"start": start, "stop": stop, "episode_index": episode, "events": events})
    lift = (events & LIFT_EVENT) != 0
    stage = (events & STAGE_EVENT) != 0
    return counts | {
        "episodes": len(ends),
        "frames": int(stop[-1]),
        "macros": len(start),
        "phase_or_terminal_boundaries": int(legacy.sum()),
        "lift_macros": int(lift.sum()),
        "stage_macros": int(stage.sum()),
        "lift_macros_new": int((lift & ~legacy).sum()),
        "stage_macros_new": int((stage & ~legacy).sum()),
        "boundaries_added": int(((lift | stage) & ~legacy).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("macros", type=Path)
    parser.add_argument("active_phases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(prepare(args.dataset, args.macros, args.active_phases, args.output), indent=2))


if __name__ == "__main__":
    main()
