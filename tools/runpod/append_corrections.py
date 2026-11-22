#!/usr/bin/env python3
"""Append verified spatial corrections or full assembly references to prepared data."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from prepare_data import Source, episode_stops, merge, staged_output

from so101_diamond.expert import valid_slot_order
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME, RESET_REFERENCE_EVENT

TRAINING_SEEDS = "training-seeds.json"


def source_info(dataset: Path, labels: Path, macro_file: str) -> Source:
    info_path = dataset / "meta/info.json"
    if not info_path.is_file():
        raise ValueError(f"No populated LeRobot dataset at {dataset}")
    info = json.loads(info_path.read_text())
    episodes, frames = info["total_episodes"], info["total_frames"]
    if type(episodes) is not int or type(frames) is not int or not 0 < episodes <= frames:
        raise ValueError(f"Invalid dataset totals in {info_path}")
    return Source(dataset, labels, macro_file, episodes, frames)


def _reset_motion_options(options: object) -> bool:
    if not isinstance(options, dict):
        return False
    reset = options.copy()
    if "slot_order" in reset and not valid_slot_order(reset.pop("slot_order")):
        return False
    return reset == {"prefix_source": "reset", "prefix_steps": 0}


def correction_source(root: Path) -> tuple[Source, set[int]]:
    if any("holdout" in part.lower() for part in root.parts):
        raise ValueError(f"Holdout directories cannot be appended: {root}")
    source = source_info(root, root, "macros.npz")
    manifest_path = root / "generation.json"
    manifest = json.loads(manifest_path.read_text())
    outcome = manifest.get("outcome")
    motion_options = manifest.get("motion_rollout")
    if (
        outcome not in ("spatial_dagger_recovery", FULL_REFERENCE_OUTCOME)
        or manifest.get("split", "train") != "train"
    ):
        raise ValueError(f"Expected verified assembly training data in {manifest_path}")
    if (
        outcome != FULL_REFERENCE_OUTCOME
        and isinstance(motion_options, dict)
        and "slot_order" in motion_options
    ):
        raise ValueError(f"A custom slot order requires full reset references in {manifest_path}")
    episodes = manifest["episodes"]
    starts, stops = manifest["train_seed_start"], manifest["train_seed_stop"]
    if type(starts) is not int or type(stops) is not int or not 0 <= starts < stops <= SPLIT_SIZE:
        raise ValueError(f"Invalid training seed interval in {manifest_path}")
    boundaries = episode_stops(root, source.episodes, source.frames)
    steps = [episode["steps"] for episode in episodes]
    if steps != np.diff(boundaries, prepend=0).tolist():
        raise ValueError(f"Manifest episode lengths disagree with LeRobot metadata in {root}")
    seeds = [episode["seed"] for episode in episodes]
    if any(type(seed) is not int or not starts <= seed < stops for seed in seeds):
        raise ValueError(f"Episode outside the declared training seed interval in {manifest_path}")
    if outcome == FULL_REFERENCE_OUTCOME and (
        manifest.get("split") != "train"
        or manifest.get("checkpoint", "missing") is not None
        or not _reset_motion_options(motion_options)
        or manifest.get("quota_complete") is not True
        or type(manifest.get("requested_episodes")) is not int
        or manifest.get("requested_episodes") != source.episodes
        or any(type(count) is not int for count in steps)
        or len(set(seeds)) != len(episodes)
        or any(
            episode.get("event") != RESET_REFERENCE_EVENT
            or episode.get("teacher") != "Expert"
            or episode.get("prefix_steps") != 0
            or episode.get("staged_cubes") != 0
            or episode.get("occupied_slots") != []
            for episode in episodes
        )
    ):
        raise ValueError(f"Expected complete and distinct reset references in {manifest_path}")
    return source, set(seeds)


def append_corrections(base: Path, output: Path, corrections: list[Path]) -> None:
    base = base.resolve()
    corrections = [path.resolve() for path in corrections]
    if not corrections:
        raise ValueError("At least one correction dataset is required")
    if any(output.resolve().is_relative_to(source) for source in (base, *corrections)):
        raise ValueError("Output must be outside every source dataset")
    if (base / "meta/info.json").is_file():
        base_source, seeds = correction_source(base)
    else:
        base_source = source_info(base / "dataset", base / "labels", "motions.npz")
        provenance = base / TRAINING_SEEDS
        seeds = set(json.loads(provenance.read_text())) if provenance.is_file() else set()
    fixtures = base / "fixtures"
    held_out = {
        episode["seed"]
        for path in fixtures.rglob("generation.json")
        for episode in json.loads(path.read_text())["episodes"]
    }

    sources = [base_source]
    for correction in corrections:
        source, new_seeds = correction_source(correction)
        overlap = new_seeds & (seeds | held_out)
        if overlap:
            raise ValueError(f"Seeds already present in training or holdout: {sorted(overlap)}")
        seeds.update(new_seeds)
        sources.append(source)

    with staged_output(output) as (scratch, result):
        merge(tuple(sources), result, scratch / "hf-datasets")
        if fixtures.is_dir():
            shutil.copytree(fixtures, result / "fixtures")
        (result / TRAINING_SEEDS).write_text(json.dumps(sorted(seeds)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="prepared data or first raw training root")
    parser.add_argument("out", type=Path, help="new or empty output directory")
    parser.add_argument("corrections", type=Path, nargs="+", help="raw training datasets")
    args = parser.parse_args()
    append_corrections(args.base, args.out, args.corrections)


if __name__ == "__main__":
    main()
