"""Stream aligned numeric LeRobot columns and motion intervals."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def recorded_batches(dataset: Path, episode_stops: np.ndarray, features: tuple[str, ...]):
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


def macro_intervals(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        start, stop, episode = (archive[key] for key in ("start", "stop", "episode_index"))
    if (
        start.ndim != 1
        or not start.size
        or stop.shape != start.shape
        or episode.shape != start.shape
        or any(array.dtype.kind not in "iu" for array in (start, stop, episode))
        or start[0] != 0
        or episode[0] != 0
        or not np.array_equal(start[1:], stop[:-1])
        or np.any(stop <= start)
        or np.any(episode[1:] < episode[:-1])
        or np.any(episode[1:] - episode[:-1] > 1)
    ):
        raise ValueError("Expected contiguous macro intervals and episode IDs")
    ends = np.flatnonzero(np.r_[episode[1:] != episode[:-1], True]) + 1
    return start, stop, episode, ends


def numeric_rows(batch, name: str, width: int, *, finite: bool = True) -> np.ndarray:
    from pyarrow.types import is_fixed_size_list

    column = batch.column(name)
    valid_width = (
        column.type.list_size == width
        if is_fixed_size_list(column.type)
        else np.all(column.value_lengths().to_numpy() == width)
    )
    flat = column.flatten()
    if not valid_width or column.null_count or flat.null_count:
        raise ValueError(f"Expected finite float32 {name} with width {width}")
    values = flat.to_numpy()
    if values.dtype != np.float32 or (finite and not np.isfinite(values).all()):
        raise ValueError(f"Expected finite float32 {name} with width {width}")
    return values.reshape(len(batch), width)


def save_npz(path: Path, labels: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            np.savez(temporary, **labels)
            temporary.close()
            os.replace(temporary.name, path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
