"""Merge verified held placement demonstrations with their original motion labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from append_corrections import TRAINING_SEEDS, correction_source, source_info
from prepare_data import Source, episode_stops, merge, staged_output

from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.waypoint_labels import TaskPhase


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    prepare(args.output, args.sources)


if __name__ == "__main__":
    main()
