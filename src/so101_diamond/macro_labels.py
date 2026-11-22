"""Extract frame-aligned actuator motion labels using the recording source revision."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from enum import IntEnum
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .motion import JointMove
from .motion_trace import MotionSpan, MotionTracing, TracedExpert
from .sim import DiamondSim

MACRO_PARAMETER_COUNT = 13


class MotionKind(IntEnum):
    JOINT = 0
    CARTESIAN = 1


def _replay(episode: dict, *, outcome: str) -> tuple[np.ndarray, list[MotionSpan]]:
    if outcome == "first_lift":
        from .first_lift import FirstLiftExpert

        class Teacher(MotionTracing, FirstLiftExpert):
            pass

        simulation = DiamondSim
    elif outcome == "compression":
        from .compression_demo import CompressionExpert, StagedSim

        class Teacher(MotionTracing, CompressionExpert):
            pass

        simulation = StagedSim
    elif outcome == "partial_assembly":
        from .partial_demo import PartialAssemblyExpert, PartialStagedSim

        class Teacher(MotionTracing, PartialAssemblyExpert):
            pass

        simulation = PartialStagedSim
    else:
        Teacher, simulation = TracedExpert, DiamondSim

    with simulation() as sim:
        if domain := episode["domain"]:
            sim.reset(episode["seed"], episode["group"], domain=domain)
        else:
            sim.reset(episode["seed"], episode["group"])
        teacher = Teacher(sim)
        if not teacher.run():
            raise ValueError(f"Teacher replay failed for seed {episode['seed']}")
    return np.asarray(teacher.action_log, dtype=np.float32), teacher.spans


def _recorded_actions(dataset: Path, episode_stops: np.ndarray) -> np.ndarray:
    return np.concatenate([
        batch.column("action").flatten().to_numpy().reshape(len(batch), 6)
        for batch in _recorded_batches(dataset, episode_stops, ("action",))
    ])


def _recorded_batches(dataset: Path, episode_stops: np.ndarray, features: tuple[str, ...]):
    """Stream requested Parquet features in verified dataset and episode order."""
    from pyarrow.parquet import ParquetFile

    paths = sorted(dataset.glob("data/chunk-*/file-*.parquet"))
    if not paths:
        raise ValueError(f"No LeRobot Parquet files found in {dataset / 'data'}")
    count = 0
    columns = ["index", "episode_index", *features]
    for path in paths:
        for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
            indices = batch.column("index").to_numpy()
            if not np.array_equal(indices, np.arange(count, count + len(batch))):
                raise ValueError(f"Dataset frame indices are out of sequence in {path}")
            episodes = np.searchsorted(episode_stops, indices, side="right")
            if not np.array_equal(batch.column("episode_index").to_numpy(), episodes):
                raise ValueError(f"Dataset episode boundaries disagree with the manifest in {path}")
            count += len(batch)
            if count > episode_stops[-1]:
                raise ValueError(f"Exceeded the expected frame count in {path}")
            yield batch
    if count != episode_stops[-1]:
        raise ValueError(f"Found {count} dataset frames but expected {episode_stops[-1]}")


def _encode(episodes: list[dict], recorded: np.ndarray, replays) -> dict[str, np.ndarray]:
    starts, stops, episode_indices, kinds, steps, waits, parameters = [], [], [], [], [], [], []
    offset = 0
    for episode_index, (episode, replay) in enumerate(zip(episodes, replays, strict=True)):
        actions, spans = replay
        end = offset + episode["steps"]
        if not np.array_equal(actions, recorded[offset:end]):
            raise ValueError(
                f"Replayed commands differ for seed {episode['seed']}. "
                "Use the source revision and software environment that generated the dataset."
            )
        cursor = 0
        for span in spans:
            motion = span.motion
            if span.start != cursor or not span.start < span.stop <= len(actions):
                raise ValueError(f"Invalid motion coverage for seed {episode['seed']}")
            starts.append(offset + span.start)
            stops.append(offset + span.stop)
            episode_indices.append(episode_index)
            steps.append(span.steps)
            waits.append(motion.settle)
            params = np.zeros(MACRO_PARAMETER_COUNT, dtype=np.float64)
            if isinstance(motion, JointMove):
                kinds.append(MotionKind.JOINT)
                params[:6] = motion.target
            else:
                kinds.append(MotionKind.CARTESIAN)
                params[:3] = motion.position
                params[3:12] = motion.frame.ravel()
                params[12] = motion.speed
            parameters.append(params)
            cursor = span.stop
        if cursor != len(actions):
            raise ValueError(f"Incomplete motion coverage for seed {episode['seed']}")
        offset = end
        if (episode_index + 1) % 10 == 0 or episode_index + 1 == len(episodes):
            print(f"Verified {episode_index + 1}/{len(episodes)} episodes", flush=True)
    return {
        "start": np.asarray(starts, dtype=np.int64),
        "stop": np.asarray(stops, dtype=np.int64),
        "episode_index": np.asarray(episode_indices, dtype=np.int64),
        "kind": np.asarray(kinds, dtype=np.uint8),
        "steps": np.asarray(steps, dtype=np.int32),
        "settle": np.asarray(waits, dtype=np.int32),
        "params": np.stack(parameters),
    }


def _save(path: Path, labels: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            np.savez(temporary, **labels)
            temporary.close()
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="original, unmerged LeRobot dataset root")
    parser.add_argument("output", type=Path, help="macro label NPZ")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    manifest = json.loads((args.dataset / "generation.json").read_text())
    outcome = manifest.get("outcome", "assembly")
    if outcome not in {"assembly", "first_lift", "compression", "partial_assembly"}:
        parser.error(f"Unknown demonstration outcome {outcome!r}")
    episodes = [
        {**item, "domain": item.get("domain", manifest.get("domain"))}
        for item in manifest["episodes"]
    ]
    if not episodes or any(item["steps"] < 1 for item in episodes):
        parser.error("generation.json must describe nonempty episodes")

    stops = np.cumsum([item["steps"] for item in episodes])
    actions = _recorded_actions(args.dataset, stops)
    replay = partial(_replay, outcome=outcome)
    if args.workers == 1:
        labels = _encode(episodes, actions, map(replay, episodes))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            labels = _encode(episodes, actions, pool.map(replay, episodes))
    _save(args.output, labels)
    print(f"Saved {len(labels['start'])} macros for {len(actions)} frames to {args.output}")


if __name__ == "__main__":
    main()
