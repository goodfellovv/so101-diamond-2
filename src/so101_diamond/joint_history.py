"""Index older joint observations for training and track them during rollouts."""

import argparse
import os
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

JOINT_HISTORY = "observation.joint_history"
HISTORY_AGES = (16, 8, 4)


class JointHistory:
    def __init__(self) -> None:
        self._states: deque[np.ndarray] = deque(maxlen=max(HISTORY_AGES) + 1)

    def reset(self, state: np.ndarray) -> None:
        self._states.clear()
        self.advance(state)

    def advance(self, state: np.ndarray) -> None:
        self._states.append(np.array(state, dtype=np.float32, copy=True))

    def copy(self) -> "JointHistory":
        duplicate = JointHistory()
        duplicate._states.extend(self._states)
        return duplicate

    def samples(self) -> np.ndarray:
        """Copy the measured frames supporting future history observations."""
        return np.stack(self._states)

    def observation(self) -> np.ndarray:
        return np.stack([self._states[max(-len(self._states), -age - 1)] for age in HISTORY_AGES])


def _past_indices(episodes: np.ndarray, ages: tuple[int, ...]) -> np.ndarray:
    starts = np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]])
    if not np.array_equal(episodes[starts], np.arange(len(starts))):
        raise ValueError("Dataset episode indices must follow consecutive frames")
    frame_ids = np.arange(len(episodes))
    first_frames = starts[episodes]
    return np.maximum(frame_ids[:, None] - np.asarray(ages), first_frames[:, None])


def _past_states(states: np.ndarray, episodes: np.ndarray) -> np.ndarray:
    return states[_past_indices(episodes, HISTORY_AGES)]


def _read_dataset(root: Path) -> tuple[np.ndarray, np.ndarray]:
    from pyarrow.parquet import ParquetFile

    states, episodes = [], []
    count = 0
    for path in sorted(root.glob("data/chunk-*/file-*.parquet")):
        columns = ["index", "episode_index", "observation.state"]
        for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
            indices = batch.column("index").to_numpy()
            if not np.array_equal(indices, np.arange(count, count + len(batch))):
                raise ValueError(f"Dataset frame indices are out of sequence in {path}")
            flat = batch.column("observation.state").flatten().to_numpy()
            states.append(flat.reshape(len(batch), -1))
            episodes.append(batch.column("episode_index").to_numpy())
            count += len(batch)
    if not states:
        raise ValueError(f"No observation.state frames in {root}")
    return np.concatenate(states).astype(np.float32, copy=False), np.concatenate(episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    states, episodes = _read_dataset(args.dataset)
    history = _past_states(states, episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        try:
            np.save(temporary, history, allow_pickle=False)
            temporary.close()
            os.replace(temporary.name, args.output)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(f"Saved histories for {len(history)} joint observations to {args.output}")


if __name__ == "__main__":
    main()
