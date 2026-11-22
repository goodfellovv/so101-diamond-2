#!/usr/bin/env python3
"""Assemble the staged midpoint training archives and preserve held-out fixtures."""

import argparse
import json
import os
import shutil
import tarfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow.parquet import ParquetFile

from so101_diamond.joint_history import HISTORY_AGES, _past_states, _read_dataset
from so101_diamond.macro_labels import MACRO_PARAMETER_COUNT, MotionKind, _recorded_actions, _save
from so101_diamond.motion_context import HISTORY_COUNT, HISTORY_WIDTH
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.waypoint_labels import TaskPhase

BASE = Path("so101-diamond-single-stage-only")
HISTORICAL = Path("so101-diamond-mid-stage/data")
NATIVE_GROUPS = ("grid-blue_side", "grid-blue_down", "continuous-blue_side", "continuous-blue_down")
HISTORICAL_GROUPS = ("grid-1", "grid-2", "continuous-1", "continuous-2")
FRAME_LABELS = ("active-phases.npy", "joint-history.npy")
MACRO_INDEX = ("start", "stop", "episode_index")
MACRO_FIELDS = (*MACRO_INDEX, "kind", "steps", "settle", "params", "prehistory")


@dataclass(frozen=True)
class Source:
    dataset: Path
    labels: Path
    macro_file: str
    episodes: int
    frames: int


SOURCES = (
    Source(BASE / "data/merged", BASE / "outputs", "motions.npz", 96, 79696),
    *(
        Source(Path("data") / group, Path("data") / group, "macros.npz", episodes, frames)
        for group, episodes, frames in zip(
            NATIVE_GROUPS, (4, 5, 6, 6), (4182, 6262, 5466, 6170), strict=True
        )
    ),
)


def extract(archive: Path, root: Path, sources: tuple[Source, ...], fixtures=()) -> None:
    files = {
        source.labels / label for source in sources for label in (*FRAME_LABELS, source.macro_file)
    }
    files.update(fixture / "generation.json" for fixture in fixtures)
    directories = [source.dataset / folder for source in sources for folder in ("data", "meta")]
    directories.extend(fixture / "snapshots" for fixture in fixtures)
    with tarfile.open(archive) as tar:
        members = []
        seen = set()
        for member in tar:
            path = Path(member.name)
            if path not in files and not any(path.is_relative_to(folder) for folder in directories):
                continue
            if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isreg()):
                raise ValueError(f"Unsafe archive member {member.name!r} in {archive}")
            if path in seen:
                raise ValueError(f"Duplicate archive member {member.name!r} in {archive}")
            seen.add(path)
            members.append(member)
        missing = files - seen
        if missing:
            raise ValueError(f"Missing files in {archive}: {sorted(map(str, missing))}")
        tar.extractall(root, members=members, filter="data")


def episode_stops(dataset: Path, episodes: int, frames: int) -> np.ndarray:
    info = json.loads((dataset / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"]) != (episodes, frames):
        raise ValueError(f"Unexpected dataset totals in {dataset}")
    columns = ["episode_index", "dataset_from_index", "dataset_to_index"]
    paths = sorted(dataset.glob("meta/episodes/chunk-*/file-*.parquet"))
    if not paths:
        raise ValueError(f"No episode metadata in {dataset}")
    tables = [ParquetFile(path).read(columns=columns) for path in paths]
    indices, starts, stops = [
        np.concatenate([table[name].to_numpy() for table in tables]) for name in columns
    ]
    order = np.argsort(indices)
    starts, stops = starts[order], stops[order]
    if (
        not np.array_equal(indices[order], np.arange(episodes))
        or not np.array_equal(starts, np.r_[0, stops[:-1]])
        or len(stops) == 0
        or stops[-1] != frames
        or np.any(stops <= starts)
    ):
        raise ValueError(f"Episode metadata does not cover the recorded frames in {dataset}")
    return stops


def load_macro_labels(path: Path, stops: np.ndarray) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as file:
        if set(file.files) != set(MACRO_FIELDS):
            raise ValueError(f"Unexpected macro schema in {path}")
        labels = dict(file)
    start, stop, episode = (labels[key] for key in MACRO_INDEX)
    count = len(start)
    if (
        count == 0
        or any(labels[key].shape != (count,) for key in (*MACRO_INDEX, "kind", "steps", "settle"))
        or any(
            labels[key].dtype.kind not in "ui" for key in (*MACRO_INDEX, "kind", "steps", "settle")
        )
        or start[0] != 0
        or stop[-1] != stops[-1]
        or not np.array_equal(start[1:], stop[:-1])
        or np.any(stop <= start)
        or not np.array_equal(episode, np.searchsorted(stops, start, side="right"))
        or not np.array_equal(episode, np.searchsorted(stops, stop - 1, side="right"))
        or not np.isin(labels["kind"], list(MotionKind)).all()
        or np.any(labels["steps"] < 0)
        or np.any(labels["settle"] < 0)
        or labels["params"].shape != (count, MACRO_PARAMETER_COUNT)
        or not np.isfinite(labels["params"]).all()
        or labels["prehistory"].shape != (len(stops), HISTORY_COUNT, HISTORY_WIDTH)
        or labels["prehistory"].dtype != np.float32
        or not np.isfinite(labels["prehistory"]).all()
    ):
        raise ValueError(f"Macro labels disagree with episode boundaries in {path}")
    return labels


def load_frame_labels(
    directory: Path, dataset: Path, stops: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase, history = (np.load(directory / label, allow_pickle=False) for label in FRAME_LABELS)
    frames = stops[-1]
    if (
        phase.shape != (frames, 2)
        or phase.dtype != np.int8
        or np.any((phase[:, 0] < -1) | (phase[:, 0] >= CUBE_COUNT))
        or not np.isin(phase[:, 1], list(TaskPhase)).all()
        or history.shape != (frames, len(HISTORY_AGES), len(JOINTS))
        or history.dtype != np.float32
        or not np.isfinite(history).all()
    ):
        raise ValueError(f"Invalid frame labels in {directory}")
    states, episode = _read_dataset(dataset)
    offsets = np.arange(frames) - np.r_[0, stops[:-1]][episode]
    measured = offsets[:, None] >= HISTORY_AGES
    if not np.array_equal(history[measured], _past_states(states, episode)[measured]):
        raise ValueError(f"Joint histories are misaligned with measured frames in {directory}")
    return phase, history, states


def copy_fixtures(source: Path, dest: Path, groups: tuple[str, ...], episodes: int) -> None:
    for group in groups:
        fixture = source / f"holdout-{group}"
        manifest = fixture / "generation.json"
        items = json.loads(manifest.read_text())["episodes"]
        if len(items) != episodes:
            raise ValueError(f"Unexpected holdout episode count in {manifest}")
        snapshots = {Path(item["snapshot"]) for item in items}
        expected = {Path(f"snapshots/episode-{index:06d}.npz") for index in range(episodes)}
        if snapshots != expected:
            raise ValueError(f"Unexpected snapshot names in {manifest}")
        target = dest / fixture.name
        (target / "snapshots").mkdir(parents=True)
        shutil.copyfile(manifest, target / manifest.name)
        for snapshot in snapshots:
            shutil.copyfile(fixture / snapshot, target / snapshot)


def merge(
    sources: tuple[Source, ...],
    output: Path,
    cache: Path,
    *,
    repo_id: str = "local/so101-midpoint-training",
) -> None:
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache))
    from lerobot.datasets.aggregate import aggregate_datasets

    all_stops, actions, states, phases, histories, macros = [], [], [], [], [], []
    frame_offset = episode_offset = 0
    for source in sources:
        dataset, labels = source.dataset, source.labels
        stops = episode_stops(dataset, source.episodes, source.frames)
        actions.append(_recorded_actions(dataset, stops))
        phase, history, joints = load_frame_labels(labels, dataset, stops)
        states.append(joints)
        phases.append(phase)
        histories.append(history)
        motion = load_macro_labels(labels / source.macro_file, stops)
        for field, offset in zip(
            MACRO_INDEX, (frame_offset, frame_offset, episode_offset), strict=True
        ):
            motion[field] = motion[field].astype(np.int64, copy=False) + offset
        macros.append(motion)
        all_stops.append(stops + frame_offset)
        frame_offset += source.frames
        episode_offset += source.episodes

    dataset_out = output / "dataset"
    aggregate_datasets(
        [f"local/source-{index}" for index in range(len(sources))],
        repo_id,
        roots=[source.dataset for source in sources],
        aggr_root=dataset_out,
        concatenate_data=False,
        concatenate_videos=False,
    )
    merged_stops = episode_stops(dataset_out, episode_offset, frame_offset)
    if not np.array_equal(merged_stops, np.concatenate(all_stops)):
        raise ValueError("Merged episode boundaries disagree with source order")
    if not np.array_equal(_recorded_actions(dataset_out, merged_stops), np.concatenate(actions)):
        raise ValueError("Merged actuator commands disagree with source order")
    merged_states, _ = _read_dataset(dataset_out)
    if not np.array_equal(merged_states, np.concatenate(states)):
        raise ValueError("Merged joint observations disagree with source order")

    labels_out = output / "labels"
    labels_out.mkdir()
    np.save(labels_out / FRAME_LABELS[0], np.concatenate(phases), allow_pickle=False)
    np.save(labels_out / FRAME_LABELS[1], np.concatenate(histories), allow_pickle=False)
    macro_out = labels_out / "motions.npz"
    _save(
        macro_out,
        {field: np.concatenate([part[field] for part in macros]) for field in MACRO_FIELDS},
    )
    load_macro_labels(macro_out, merged_stops)
    print(f"Verified {episode_offset} episodes and {frame_offset} action frames", flush=True)


@contextmanager
def staged_output(output: Path):
    output = output.absolute()
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f"Output must be an empty directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-data-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        result = scratch / "result"
        result.mkdir()
        yield scratch, result
        result.replace(output)


def prepare(mid_archive: Path, native_archive: Path, output: Path) -> None:
    with staged_output(output) as (scratch, result):
        mid_root, native_root = scratch / "mid", scratch / "native"
        historical = tuple(HISTORICAL / f"holdout-{group}" for group in HISTORICAL_GROUPS)
        extract(mid_archive, mid_root, SOURCES[:1], historical)
        extract(native_archive, native_root, SOURCES[1:])
        copy_fixtures(mid_root / HISTORICAL, result / "fixtures/historical", HISTORICAL_GROUPS, 4)
        optional_holdout = native_archive.parent / "native-midpoint-holdout/data"
        if optional_holdout.is_dir():
            copy_fixtures(optional_holdout, result / "fixtures/native", NATIVE_GROUPS, 2)
        roots = (mid_root, *(native_root for _ in SOURCES[1:]))
        sources = tuple(
            replace(source, dataset=root / source.dataset, labels=root / source.labels)
            for source, root in zip(SOURCES, roots, strict=True)
        )
        merge(sources, result, scratch / "hf-datasets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mid_archive", type=Path)
    parser.add_argument("native_archive", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    prepare(args.mid_archive, args.native_archive, args.out_dir)


if __name__ == "__main__":
    main()
