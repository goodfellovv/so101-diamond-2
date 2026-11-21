"""Replay demonstrations to label movements and active task phases."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from enum import IntEnum
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

WAYPOINT_LABEL = "diamond.waypoint"
ACTIVE_PHASE_LABEL = "diamond.active_phase"


class TaskPhase(IntEnum):
    IDLE = 0
    STAGE = 1
    PICK = 2
    TURN = 3
    PLACE = 4
    COMPRESS = 5


class WaypointTracing:
    """Record the movement and task boundaries of a teacher."""

    def __init__(self, sim):
        super().__init__(sim)
        self.movements = []
        self.phases = []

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

    def _label_phase(self, phase, cube, method, *args):
        start = len(self.action_log)
        try:
            return method(*args)
        finally:
            end = len(self.action_log)
            if start < end:
                self.phases.append((start, end, cube, phase))

    def _stage(self, idx, slot):
        return self._label_phase(TaskPhase.STAGE, idx, super()._stage, idx, slot)

    def _pick(self, idx, cube_position, orientation):
        return self._label_phase(
            TaskPhase.PICK, idx, super()._pick, idx, cube_position, orientation
        )

    def _quarter_turn(self, idx, rotation):
        return self._label_phase(TaskPhase.TURN, idx, super()._quarter_turn, idx, rotation)

    def _place(self, idx, slot):
        return self._label_phase(TaskPhase.PLACE, idx, super()._place, idx, slot)

    def _compress(self):
        return self._label_phase(TaskPhase.COMPRESS, -1, super()._compress)


def traced_labels(
    expert: WaypointTracing, *, include_phases: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    actions = np.asarray(expert.action_log, dtype=np.float32)

    # A settle frame and an isolated command are immediate waypoints.
    labels = np.column_stack((actions, np.zeros(len(actions), dtype=np.float32)))
    for start, end in expert.movements:
        labels[start:end, :-1] = actions[end - 1]
        labels[start:end, -1] = np.arange(end - start - 1, -1, -1)
    if include_phases:
        phases = np.empty((len(actions), 2), dtype=np.int8)
        phases[:] = (-1, TaskPhase.IDLE)
        # Outer spans are logged last. Write children over the outer defaults.
        for start, end, cube, phase in reversed(expert.phases):
            phases[start:end] = (cube, phase)
        labels = np.column_stack((labels, phases))
    return actions, labels


def _replay(episode: dict, *, include_phases: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # These imports can resolve to the historical source used to generate the dataset.
    from so101_diamond.expert import Expert
    from so101_diamond.sim import DiamondSim

    class LabelingExpert(WaypointTracing, Expert):
        pass

    with DiamondSim() as sim:
        if domain := episode.get("domain"):
            sim.reset(episode["seed"], episode["group"], domain=domain)
        else:
            sim.reset(episode["seed"], episode["group"])
        expert = LabelingExpert(sim)
        if not expert.run():
            raise ValueError(f"Teacher replay failed for seed {episode['seed']}")
    return traced_labels(expert, include_phases=include_phases)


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


def _write_labels(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            np.save(temporary, labels, allow_pickle=False)
            temporary.close()
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(f"Saved {len(labels)} aligned frame labels to {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="waypoint label output")
    parser.add_argument("--active-phase-output", type=Path, help="active cube and phase output")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output is None and args.active_phase_output is None:
        parser.error("at least one label output is required")
    if args.output is not None and args.active_phase_output is not None:
        if args.output.resolve() == args.active_phase_output.resolve():
            parser.error("waypoint and active phase outputs must use different paths")
    manifest = json.loads((args.dataset / "generation.json").read_text())
    episodes = [
        {**item, "domain": item.get("domain", manifest.get("domain"))}
        for item in manifest["episodes"]
    ]
    if not episodes or any(item["steps"] < 1 for item in episodes):
        parser.error("generation.json must describe nonempty episodes")

    recorded = _recorded_actions(args.dataset, episodes)
    replay = partial(_replay, include_phases=args.active_phase_output is not None)
    if args.workers == 1:
        labels = _checked_labels(episodes, recorded, map(replay, episodes))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            labels = _checked_labels(episodes, recorded, pool.map(replay, episodes))
    if args.active_phase_output is not None:
        _write_labels(args.active_phase_output, labels[:, -2:].astype(np.int8))
        labels = labels[:, :-2]
    if args.output is not None:
        _write_labels(args.output, labels)


if __name__ == "__main__":
    main()
