"""Replay demonstrations to label the terminal joint command of each movement."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

WAYPOINT_LABEL = "diamond.waypoint"


def _replay(episode: dict) -> tuple[np.ndarray, np.ndarray]:
    # These imports can resolve to the historical source used to generate the dataset.
    from so101_diamond.expert import Expert
    from so101_diamond.sim import DiamondSim

    class WaypointExpert(Expert):
        @contextmanager
        def movement(self, settle):
            start = len(self.action_log)
            completed_settle = 0
            try:
                yield
                completed_settle = settle
            finally:
                end = len(self.action_log) - completed_settle
                if start < end:
                    self.movements.append((start, end))

        def _move(self, target, settle=2):
            with self.movement(settle):
                return super()._move(target, settle)

        def _line(self, position, orientation, settle=2, speed=0.15):
            with self.movement(settle):
                return super()._line(position, orientation, settle, speed)

    with DiamondSim() as sim:
        if domain := episode.get("domain"):
            sim.reset(episode["seed"], episode["group"], domain=domain)
        else:
            sim.reset(episode["seed"], episode["group"])
        expert = WaypointExpert(sim)
        expert.movements = []
        if not expert.run():
            raise ValueError(f"Teacher replay failed for seed {episode['seed']}")
        actions = np.asarray(expert.action_log, dtype=np.float32)

    # A settle frame and an isolated command are immediate waypoints.
    labels = np.column_stack((actions, np.zeros(len(actions), dtype=np.float32)))
    for start, end in expert.movements:
        labels[start:end, :-1] = actions[end - 1]
        labels[start:end, -1] = np.arange(end - start - 1, -1, -1)
    return actions, labels


def _recorded_actions(root: Path, episodes: list[dict]) -> np.ndarray:
    from pyarrow.parquet import ParquetFile

    commands = []
    count = 0
    stops = np.cumsum([episode["steps"] for episode in episodes])
    for path in sorted(root.glob("data/chunk-*/file-*.parquet")):
        columns = ["index", "episode_index", "action"]
        for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
            indices = batch.column("index").to_numpy()
            if not np.array_equal(indices, np.arange(count, count + len(batch))):
                raise ValueError(f"Dataset frame indices are out of sequence in {path}")
            expected_episodes = np.searchsorted(stops, indices, side="right")
            if not np.array_equal(batch.column("episode_index").to_numpy(), expected_episodes):
                raise ValueError(f"Dataset episode boundaries disagree with the manifest in {path}")
            flat = batch.column("action").flatten().to_numpy()
            commands.append(flat.reshape(len(batch), -1))
            count += len(batch)
    if count != stops[-1]:
        raise ValueError(f"Found {count} dataset commands but expected {stops[-1]}")
    return np.concatenate(commands)


def _checked_labels(episodes: list[dict], recorded: np.ndarray, replays) -> np.ndarray:
    labels = []
    offset = 0
    for episode, (actions, waypoints) in zip(episodes, replays, strict=True):
        stop = offset + episode["steps"]
        if not np.array_equal(actions, recorded[offset:stop]):
            raise ValueError(
                f"Replayed commands differ for seed {episode['seed']}. "
                "Use the source revision and software environment that generated the dataset."
            )
        labels.append(waypoints)
        offset = stop
        if len(labels) % 10 == 0 or len(labels) == len(episodes):
            print(f"Verified {len(labels)}/{len(episodes)} episodes", flush=True)
    return np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = json.loads((args.dataset / "generation.json").read_text())
    episodes = [
        {**item, "domain": item.get("domain", manifest.get("domain"))}
        for item in manifest["episodes"]
    ]
    if not episodes or any(item["steps"] < 1 for item in episodes):
        parser.error("generation.json must describe nonempty episodes")

    recorded = _recorded_actions(args.dataset, episodes)
    if args.workers == 1:
        labels = _checked_labels(episodes, recorded, map(_replay, episodes))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            labels = _checked_labels(episodes, recorded, pool.map(_replay, episodes))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        try:
            np.save(temporary, labels, allow_pickle=False)
            temporary.close()
            os.replace(temporary.name, args.output)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(f"Saved {len(labels)} aligned frame labels to {args.output}", flush=True)


if __name__ == "__main__":
    main()
