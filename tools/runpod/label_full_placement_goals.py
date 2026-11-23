#!/usr/bin/env python3
"""Label exact full-trajectory carry/refine macros from recorded poses and commands."""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from prepare_data import episode_stops, load_macro_labels
from pyarrow.compute import list_value_length
from pyarrow.parquet import ParquetFile
from record_training import write_json
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE
from so101_diamond.macro_labels import _save
from so101_diamond.macro_targets import MacroTargets, _held_placement_starts
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE, JOINTS
from so101_diamond.sim import ANGLE_TOLERANCE
from so101_diamond.waypoint_labels import TaskPhase

UNKNOWN, NO_GOAL = -1, CUBE_COUNT
SETTLE_FRAMES = 3
APPROACH_RADIUS_M = 0.020
UP_ALIGNMENT = 0.90
CLOSED_JAW_MAX_RAD = 0.25
OPEN_JAW_MIN_RAD = 0.28
MAX_LINEAR_M_S = 0.01
MAX_ANGULAR_RAD_S = 0.25
NO_GOAL_PHASES = (TaskPhase.IDLE, TaskPhase.PICK, TaskPhase.TURN, TaskPhase.COMPRESS)
GOAL_FRAMES = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
INDEX_FIELDS = ("start", "stop", "episode_index")


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_numeric_rows(dataset, stops):
    columns = ("index", "episode_index", "observation.state", CUBE_POSE)
    numeric = {
        "observation.state": np.empty((stops[-1], len(JOINTS)), dtype=np.float32),
        CUBE_POSE: np.empty((stops[-1], CUBE_COUNT * POSE_SIZE), dtype=np.float32),
    }
    digests = {name: sha256() for name in columns}
    paths = sorted((dataset / "data").glob("chunk-*/file-*.parquet"))
    cursor = 0
    for path in paths:
        for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
            end = cursor + len(batch)
            index = batch.column("index").to_numpy()
            episode = batch.column("episode_index").to_numpy()
            if (
                end > stops[-1]
                or index.dtype.kind not in "iu"
                or episode.dtype.kind not in "iu"
                or not np.array_equal(index, np.arange(cursor, end))
                or not np.array_equal(episode, np.searchsorted(stops, index, side="right"))
            ):
                raise ValueError(f"Noncontiguous frame or episode indices in {path}")
            digests["index"].update(index.astype("<i8", copy=False).tobytes())
            digests["episode_index"].update(episode.astype("<i8", copy=False).tobytes())
            for name, destination in numeric.items():
                column = batch.column(name)
                width = destination.shape[1]
                if column.null_count or not np.all(list_value_length(column).to_numpy() == width):
                    raise ValueError(f"Invalid feature width in {path}: {name}")
                values = column.flatten().to_numpy().reshape(len(batch), width)
                if values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"Expected finite float32 values in {path}: {name}")
                destination[cursor:end] = values
                digests[name].update(values.astype("<f4", copy=False).tobytes())
            cursor = end
    if cursor != stops[-1]:
        raise ValueError(f"Expected {stops[-1]} numeric frame rows, found {cursor}")
    return numeric, {name: digest.hexdigest() for name, digest in digests.items()}


def _world_pose(recorded):
    cubes = recorded.astype(np.float64).reshape(-1, CUBE_COUNT, POSE_SIZE)
    position = cubes[..., :3] * POSITION_SCALE_M + POSITION_ORIGIN_M
    x, y = cubes[..., 3:6], cubes[..., 6:9]
    axes = np.stack((x, y, np.cross(x, y)), axis=-1)
    if not np.allclose(axes.swapaxes(-1, -2) @ axes, np.eye(3), atol=1e-4):
        raise ValueError("Recorded cube axes must describe orthonormal rotations")
    return position, axes


def _stable_assignments(recorded, fps):
    position, axes = _world_pose(recorded)
    xy = np.linalg.norm(position[..., None, :2] - STAGING_CENTERS, axis=-1)
    cosine = (np.einsum("tcij,sij->tcs", axes, GOAL_FRAMES) - 1) / 2
    stage = (xy <= STAGING_XY_TOLERANCE) & (cosine >= np.cos(1.5 * ANGLE_TOLERANCE))
    stage &= np.abs(position[..., 2, None] - HALF_CUBE) <= STAGING_Z_TOLERANCE
    linear = np.linalg.norm(np.diff(position, axis=0), axis=-1) * fps
    change = ((axes[1:] * axes[:-1]).sum(axis=(-1, -2)) - 1) / 2
    angular = np.arccos(change.clip(-1, 1)) * fps
    still = (linear <= MAX_LINEAR_M_S).all(axis=0) & (angular <= MAX_ANGULAR_RAD_S).all(axis=0)
    matches = stage.all(axis=0) & still[:, None]
    if (matches.sum(axis=0) > 1).any() or (matches.sum(axis=1) > 1).any():
        return None
    cubes, slots = np.nonzero(matches)
    return dict(zip(slots.tolist(), cubes.tolist(), strict=True))


def _approach_slot(target):
    axes = target[:, 11:17].reshape(2, 2, 3)
    if not (np.cross(axes[:, 0], axes[:, 1])[:, 2] >= UP_ALIGNMENT).all():
        return None
    if not (target[:, 2] <= CLOSED_JAW_MAX_RAD).all():
        return None
    xy = target[:, 8:10] * POSITION_SCALE_M + POSITION_ORIGIN_M[:2]
    distance = np.linalg.norm(xy[:, None] - STAGING_CENTERS, axis=-1)
    matches = np.flatnonzero((distance <= APPROACH_RADIUS_M).all(axis=0))
    return int(matches[0]) if len(matches) == 1 else None


def label_macros(macros, kind, phases, stops, states, poses, fps):
    labels = np.full(len(macros.start), UNKNOWN, dtype=np.int8)
    non_goal = np.isin(phases[:, 1], NO_GOAL_PHASES).astype(np.int8)
    labels[np.add.reduceat(non_goal, macros.start) == macros.stop - macros.start] = NO_GOAL
    roles = phases[macros.start]
    starts = _held_placement_starts(kind, macros.episode, roles, macros.targets, macros.steps)
    episode_starts = np.r_[0, stops[:-1]]
    rejection, stage_counts = Counter(), [Counter() for _ in range(CUBE_COUNT)]
    verified, episodes_with_labels = [], set()
    for first in starts:
        cube = int(roles[first, 0])
        episode = int(macros.episode[first])
        start, stop = int(macros.start[first]), int(macros.stop[first + 5])
        if not (phases[start:stop] == (cube, TaskPhase.PLACE)).all():
            rejection["mixed_phase_span"] += 1
            continue
        slot = _approach_slot(macros.targets[first : first + 2])
        if slot is None or states[start, -1] > CLOSED_JAW_MAX_RAD:
            rejection["unresolved_closed_upright_approach"] += 1
            continue
        settled = stop - SETTLE_FRAMES
        if (
            settled < macros.stop[first + 3]
            or not (states[settled:stop, -1] >= OPEN_JAW_MIN_RAD).all()
        ):
            rejection["unverified_open_settle"] += 1
            continue
        before = max(int(episode_starts[episode]), start - SETTLE_FRAMES + 1)
        prior = _stable_assignments(poses[before : start + 1], fps)
        after = _stable_assignments(poses[settled:stop], fps)
        if prior is None or after is None or slot in prior or cube in prior.values():
            rejection["ambiguous_or_nonvacant_prior_staging"] += 1
            continue
        if after.get(slot) != cube:
            rejection["recorded_cube_missed_target"] += 1
            continue
        if any(after.get(cell) != prior_cube for cell, prior_cube in prior.items()):
            rejection["prior_staging_changed"] += 1
            continue

        labels[first : first + 2] = slot
        stage_counts[len(prior)][slot] += 1
        episodes_with_labels.add(episode)
        verified.append(
            {
                "episode_index": episode,
                "first_macro": int(first),
                "start_frame": start,
                "verified_frame": stop - 1,
                "cube": cube,
                "staged_count": len(prior),
                "slot": slot,
            }
        )
    return labels, {
        "six_span_candidates": len(starts),
        "verified_spans": len(verified),
        "episodes_with_verified_spans": len(episodes_with_labels),
        "by_initial_staged_count": {
            count: [cells[slot] for slot in range(CUBE_COUNT)]
            for count, cells in enumerate(stage_counts)
        },
        "unknown_macros": int(np.count_nonzero(labels == UNKNOWN)),
        "no_goal_macros": int(np.count_nonzero(labels == NO_GOAL)),
        "positive_macros": int(np.count_nonzero((labels >= 0) & (labels < NO_GOAL))),
        "rejections": dict(sorted(rejection.items())),
        "placements": verified,
    }


def generate(dataset, labels_root, output, report):
    outputs = (output.resolve(), report.resolve())
    if outputs[0] == outputs[1] or any(path.exists() for path in outputs):
        raise ValueError("Label and report outputs must be distinct and new")
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    episodes, frames, fps = (info[key] for key in ("total_episodes", "total_frames", "fps"))
    if not np.isfinite(fps) or not fps > 0:
        raise ValueError("Expected a positive dataset frame rate")
    stops = episode_stops(dataset, episodes, frames)
    motion_path, phase_path = (labels_root / name for name in ("motions.npz", "active-phases.npy"))
    source_paths = {"dataset_info": info_path, "motions": motion_path, "active_phases": phase_path}
    source_hashes = {key: _sha(path) for key, path in source_paths.items()}
    source = load_macro_labels(motion_path, stops)
    phases = np.load(phase_path, mmap_mode="r", allow_pickle=False)
    if (
        phases.dtype != np.int8
        or phases.shape != (frames, 2)
        or not ((phases[:, 0] >= -1) & (phases[:, 0] < CUBE_COUNT)).all()
        or not np.isin(phases[:, 1], list(TaskPhase)).all()
    ):
        raise ValueError("Expected frame-aligned int8 active cube and phase labels")
    macros = MacroTargets(motion_path, chunk_size=1, spatial=True, active_phases=phases)
    data, digests = read_numeric_rows(dataset, stops)
    targets, counts = label_macros(
        macros, source["kind"], phases, stops, data["observation.state"], data[CUBE_POSE], fps
    )
    if source_hashes != {key: _sha(path) for key, path in source_paths.items()}:
        raise ValueError("Source metadata or sidecars changed during labeling")
    _save(output, {"staging_goal": targets, **{key: source[key] for key in INDEX_FIELDS}})
    result = {
        "schema_version": 1,
        "verification": "pose_only_no_contact_data",
        "goal_label_values": {
            "ignore": UNKNOWN,
            "no_goal": NO_GOAL,
            "slots": list(range(CUBE_COUNT)),
        },
        "positive_macro_roles": ["closed_carry", "closed_refine"],
        "minimum_settle_frames": SETTLE_FRAMES,
        "dataset": str(dataset.resolve()),
        "labels_root": str(labels_root.resolve()),
        "frames": frames,
        "episodes": episodes,
        "macros": len(targets),
        "splits": info.get("splits"),
        "sha256": {
            **source_hashes,
            "numeric_columns": digests,
            "staging_goal_npz": _sha(output),
        },
        **counts,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("verified_spans", "episodes_with_verified_spans", "rejections")
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    generate(args.dataset, args.labels, args.output, args.report)


if __name__ == "__main__":
    main()
