"""Merge raw goal-conditioned video placements in source order."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_data import Source, episode_stops, merge, staged_output

from so101_diamond.learning import SPLIT_SIZE, seeds
from so101_diamond.scene import CAMERAS, CUBE_COUNT
from so101_diamond.waypoint_labels import TaskPhase

GOALS = "desired-slot.npy"


def _source(root: Path):
    manifest = json.loads((root / "generation.json").read_text())
    if (
        manifest.get("outcome") != "held_placement"
        or manifest.get("objective") != "held_multitarget_placement"
        or manifest.get("split") != "train"
        or manifest.get("split_key") != "source_seed"
        or manifest.get("desired_slot_file") != GOALS
    ):
        raise ValueError(f"Expected raw goal-conditioned held PLACE training data in {root}")
    rows, rejected = manifest["episodes"], manifest["rejections"]
    count = len(rows)
    info = json.loads((root / "meta/info.json").read_text())
    frames = info["total_frames"]
    if (
        not count
        or type(frames) is not int
        or frames < count
        or info.get("splits") != {"train": f"0:{count}"}
    ):
        raise ValueError(f"Expected a dataset with only the declared train episodes in {root}")
    for camera in CAMERAS:
        feature = info["features"].get(f"observation.images.{camera}", {})
        if feature.get("dtype") != "video" or feature.get("info", {}).get("video.codec") != "h264":
            raise ValueError(f"Expected H.264 video for {camera} in {root}")

    stops = episode_stops(root, count, frames)
    lengths = np.diff(stops, prepend=0)
    start, stop = manifest["train_seed_start"], manifest["train_seed_stop"]
    train_seeds = seeds("train", 0, SPLIT_SIZE)
    if (
        type(start) is not int
        or type(stop) is not int
        or not train_seeds.start <= start < stop <= train_seeds.stop
        or manifest["requested_episodes"] != len(rows) + len(rejected)
    ):
        raise ValueError(f"Invalid training seed interval or branch count in {root}")

    identity, branches = {}, set()
    for row in (*rows, *rejected):
        seed, slot = row["source_seed"], row["desired_slot"]
        if (
            type(seed) is not int
            or row["seed"] != seed
            or not start <= seed < stop
            or type(slot) is not int
            or not 0 <= slot < CUBE_COUNT
            or (seed, slot) in branches
        ):
            raise ValueError(f"Invalid or repeated physical source/goal in {root}: {seed}, {slot}")
        origin = row["domain"], Path(row["source_manifest"]).resolve(), row["source_snapshot"]
        if identity.setdefault(seed, origin) != origin:
            raise ValueError(f"Conflicting physical source identity in {root}: {seed}")
        branches.add((seed, slot))
    origins = {(path, snapshot) for _, path, snapshot in identity.values()}
    included = {row["source_seed"] for row in rows}
    if (
        len(identity) != len(origins)
        or len(identity) != manifest["source_fixtures"]
        or len(included) != manifest["source_fixtures_with_verified_release"]
    ):
        raise ValueError(f"Physical source counts disagree with the manifest in {root}")
    for i, (row, length) in enumerate(zip(rows, lengths, strict=True)):
        if (
            row["episode_index"] != i
            or row["steps"] != length
            or row["desired_slot"] in row["occupied_slots"]
            or type(row["held_cube"]) is not int
            or not 0 <= row["held_cube"] < CUBE_COUNT
        ):
            raise ValueError(f"Invalid PLACE episode {i} in {root}")
    goals = np.load(root / GOALS, allow_pickle=False)
    expected = np.repeat([row["desired_slot"] for row in rows], lengths)
    if goals.dtype != np.int8 or not np.array_equal(goals, expected):
        raise ValueError(f"Desired slots do not match recorded episode frames in {root}")
    phases = np.load(root / "active-phases.npy", mmap_mode="r", allow_pickle=False)
    expected_phases = np.repeat(
        [(row["held_cube"], TaskPhase.PLACE) for row in rows], lengths, axis=0
    )
    if phases.dtype != np.int8 or not np.array_equal(phases, expected_phases):
        raise ValueError(f"Training frames must label the held cube in PLACE in {root}")
    return Source(root, root, "macros.npz", count, frames), goals, set(identity), origins, included


def merge_goals(output: Path, roots: list[Path]) -> None:
    parts, goals, provenance = [], [], []
    seen_seeds, seen_origins, training_seeds = set(), set(), set()
    episodes = frames = 0
    for root in roots:
        root = root.resolve()
        if output.resolve().is_relative_to(root):
            raise ValueError("Output must be outside every input dataset")
        source, desired_slots, source_seeds, origins, included = _source(root)
        if overlap := seen_seeds & source_seeds:
            raise ValueError(f"Physical source seeds overlap: {sorted(overlap)}")
        if seen_origins & origins:
            raise ValueError(f"Physical source snapshots overlap in {root}")
        seen_seeds.update(source_seeds)
        seen_origins.update(origins)
        training_seeds.update(included)
        parts.append(source)
        goals.append(desired_slots)
        provenance.append(
            {
                "root": str(root),
                "episode_offset": episodes,
                "frame_offset": frames,
                "episodes": source.episodes,
                "frames": source.frames,
                "source_fixtures": len(source_seeds),
                "training_seeds": sorted(included),
            }
        )
        episodes += source.episodes
        frames += source.frames

    with staged_output(output) as (scratch, result):
        merge(tuple(parts), result, scratch / "hf-datasets")
        np.save(result / "labels" / GOALS, np.concatenate(goals), allow_pickle=False)
        (result / "training-seeds.json").write_text(json.dumps(sorted(training_seeds)) + "\n")
        report = {"split": "train", "episodes": episodes, "frames": frames, "sources": provenance}
        (result / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty prepared-data directory")
    parser.add_argument("first", type=Path, help="first raw goal placement root")
    parser.add_argument("second", type=Path, help="second raw goal placement root")
    args = parser.parse_args()
    merge_goals(args.out, [args.first, args.second])


if __name__ == "__main__":
    main()
