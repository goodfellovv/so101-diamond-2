"""Merge verified held placement demonstrations with their original motion labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from append_corrections import TRAINING_SEEDS, correction_source, source_info
from prepare_data import (
    MACRO_FIELDS,
    Source,
    episode_stops,
    load_macro_labels,
    merge,
    staged_output,
)

from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.macro_labels import MotionKind, _recorded_actions, _save
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.waypoint_labels import TaskPhase

SLOT_LABELS = "held-placement-slots.npz"
CANONICAL_SLOT_ORDER = "canonical-slot"


def placement_source(root: Path) -> tuple[Source, list[int]]:
    manifest = json.loads((root / "generation.json").read_text())
    if manifest.get("split", "train") != "train":
        raise ValueError(f"Expected a training dataset in {root}")
    if manifest["outcome"] == "held_placement":
        source = source_info(root, root, "macros.npz")
    elif manifest.get("objective") == "native_held_release":
        source, _ = correction_source(root)
    else:
        raise ValueError(f"Expected verified held placement demonstrations in {root}")

    stops = episode_stops(root, source.episodes, source.frames)
    episodes = manifest["episodes"]
    lengths = np.diff(stops, prepend=0)
    if [episode["steps"] for episode in episodes] != lengths.tolist():
        raise ValueError(f"Manifest lengths disagree with the recorded episodes in {root}")
    seeds = [episode["seed"] for episode in episodes]
    if any(type(seed) is not int or not 0 <= seed < SPLIT_SIZE for seed in seeds):
        raise ValueError(f"Non-training seed in {root}")
    cube = [episode["held_cube"] for episode in episodes]
    if any(type(value) is not int or not 0 <= value < CUBE_COUNT for value in cube):
        raise ValueError(f"Invalid held cube labels in {root}")
    labels = np.load(root / "active-phases.npy", allow_pickle=False)
    if (
        labels.shape != (source.frames, 2)
        or not np.array_equal(labels[:, 0], np.repeat(cube, lengths))
        or not np.all(labels[:, 1] == TaskPhase.PLACE)
    ):
        raise ValueError(f"Expected aligned PLACE labels for the held cube in {root}")
    return source, seeds


def prepare(output: Path, roots: list[Path]) -> None:
    sources, training_seeds = [], set()
    for root in roots:
        root = root.resolve()
        if output.resolve().is_relative_to(root):
            raise ValueError("Output must be outside every source dataset")
        source, seeds = placement_source(root)
        if len(set(seeds)) != len(seeds) or training_seeds.intersection(seeds):
            raise ValueError(f"Repeated training seed in {root}")
        sources.append(source)
        training_seeds.update(seeds)
    with staged_output(output) as (scratch, result):
        merge(
            tuple(sources),
            result,
            scratch / "hf-datasets",
            repo_id="local/so101-held-placement",
        )
        (result / TRAINING_SEEDS).write_text(json.dumps(sorted(training_seeds)) + "\n")


def _slot_labels(manifest: dict, canonical_only: bool) -> np.ndarray:
    rows = []
    capture = manifest.get("capture", {})
    source_canonical = capture.get("slot_strategy") == CANONICAL_SLOT_ORDER
    for episode in manifest["episodes"]:
        cube, slot = episode["held_cube"], episode["target_slot"]
        vacant = [idx for idx in range(CUBE_COUNT) if idx not in episode["occupied_slots"]]
        if type(slot) is not int or slot not in vacant:
            raise ValueError(f"Invalid recorded placement slot for seed {episode['seed']}")
        canonical = episode.get("slot_strategy") == CANONICAL_SLOT_ORDER
        if canonical or source_canonical:
            rank = vacant.index(slot)
            rejections = episode.get("slot_rejections", [])
            if (
                not canonical
                or not source_canonical
                or capture.get("moment") != "first-held"
                or episode.get("capture") != "first-held"
                or type(episode.get("slot_rank")) is not int
                or episode.get("slot_rank") != rank + 1
                or [item["slot"] for item in rejections] != vacant[:rank]
                or not all(
                    isinstance(item.get("reason"), str) and item["reason"] for item in rejections
                )
            ):
                raise ValueError(f"Invalid canonical slot provenance for seed {episode['seed']}")
        rows.append((cube, slot) if canonical or not canonical_only else (-1, -1))
    return np.asarray(rows, dtype=np.int8)


def write_slot_labels(output: Path, roots: list[Path], canonical_only: bool) -> None:
    merged = source_info(output / "dataset", output / "labels", "motions.npz")
    merged_stops = episode_stops(merged.dataset, merged.episodes, merged.frames)
    merged_motions = load_macro_labels(merged.labels / merged.macro_file, merged_stops)
    merged_actions = _recorded_actions(merged.dataset, merged_stops)
    merged_phases = np.load(merged.labels / "active-phases.npy", allow_pickle=False)
    frame, episode, motion = 0, 0, 0
    seeds, rows = [], []
    for root in roots:
        source, source_seeds = placement_source(root)
        stops = episode_stops(source.dataset, source.episodes, source.frames)
        motions = load_macro_labels(source.labels / source.macro_file, stops)
        phases = np.load(source.labels / "active-phases.npy", allow_pickle=False)
        next_frame, next_episode = frame + source.frames, episode + source.episodes
        next_motion = motion + len(motions["start"])
        if (
            not np.array_equal(merged_stops[episode:next_episode], stops + frame)
            or not np.array_equal(merged_phases[frame:next_frame], phases)
            or not np.array_equal(
                merged_actions[frame:next_frame], _recorded_actions(source.dataset, stops)
            )
        ):
            raise ValueError(f"Merged frame/episode data disagrees with source order at {root}")
        offsets = {"start": frame, "stop": frame, "episode_index": episode}
        for key in MACRO_FIELDS:
            part = (
                slice(episode, next_episode) if key == "prehistory" else slice(motion, next_motion)
            )
            expected = motions[key]
            if key in offsets:
                expected = expected.astype(np.int64, copy=False) + offsets[key]
            if not np.array_equal(merged_motions[key][part], expected):
                raise ValueError(f"Merged macro field {key} disagrees with {root}")
        manifest = json.loads((root / "generation.json").read_text())
        labels = _slot_labels(manifest, canonical_only)
        selected = labels[:, 1] >= 0
        first = np.searchsorted(motions["start"], np.r_[0, stops[:-1]])[selected]
        if not np.all(motions["kind"][first] == MotionKind.JOINT):
            raise ValueError(f"Expected a first smooth held approach in {root}")
        rows.append(labels)
        seeds.extend(source_seeds)
        frame, episode, motion = next_frame, next_episode, next_motion

    known_seeds = json.loads((output / TRAINING_SEEDS).read_text())
    if (frame, episode, motion) != (merged.frames, merged.episodes, len(merged_motions["start"])):
        raise ValueError("Raw sources do not cover the prepared placement dataset")
    if len(set(seeds)) != len(seeds) or sorted(seeds) != known_seeds:
        raise ValueError("Raw sources do not match the prepared placement training seeds")
    labels = np.concatenate(rows)
    supervised = int((labels[:, 1] >= 0).sum())
    if not supervised:
        raise ValueError("No verified held approach slot labels")
    _save(
        merged.labels / SLOT_LABELS,
        {"labels": labels, "start": np.r_[0, merged_stops[:-1]], "stop": merged_stops},
    )
    print(f"Wrote {supervised}/{episode} verified held approach labels", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--slot-labels-only", action="store_true", help="verify an existing merge")
    parser.add_argument(
        "--canonical-slots-only", action="store_true",
        help="label only verified minimum-feasible canonical first-held training episodes",
    )
    args = parser.parse_args()
    if args.slot_labels_only:
        write_slot_labels(args.output, args.sources, args.canonical_slots_only)
    else:
        if args.canonical_slots_only:
            parser.error("--canonical-slots-only requires --slot-labels-only")
        prepare(args.output, args.sources)


if __name__ == "__main__":
    main()
