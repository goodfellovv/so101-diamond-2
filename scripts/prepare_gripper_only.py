"""Label stationary-arm joint moves using preceding recorded LeRobot commands."""

import argparse
from pathlib import Path

import numpy as np

from so101_diamond.macro_labels import MotionKind, _recorded_joint_frames, _save


def _episode_stops(start: np.ndarray, stop: np.ndarray, episode: np.ndarray) -> np.ndarray:
    if (
        start.ndim != 1
        or not start.size
        or stop.shape != start.shape
        or episode.shape != start.shape
        or any(column.dtype.kind not in "ui" for column in (start, stop, episode))
        or start[0] != 0
        or episode[0] != 0
        or not np.array_equal(start[1:], stop[:-1])
        or np.any(stop <= start)
        or np.any(episode[1:] < episode[:-1])
        or np.any(episode[1:] - episode[:-1] > 1)
    ):
        raise ValueError("Expected contiguous, dataset-aligned motion and episode boundaries")
    return stop[np.r_[episode[1:] != episode[:-1], True]]


def _gripper_only_labels(
    macros: dict[str, np.ndarray],
    frames: dict[str, np.ndarray],
    reset_episodes: np.ndarray,
) -> np.ndarray:
    start, episode = macros["start"], macros["episode_index"]
    kind, params = macros["kind"], macros["params"]
    if kind.shape != start.shape or params.shape != (len(start), 13):
        raise ValueError("Unexpected motion kinds or parameter shape")
    at_boundary = np.r_[True, episode[1:] != episode[:-1]]
    joint = kind == MotionKind.JOINT
    from_command = joint & ~at_boundary
    from_reset = joint & at_boundary & reset_episodes[episode]
    labels = np.full(len(start), -1, dtype=np.int8)
    target = params[:, :5].astype(np.float32)
    labels[from_command] = (
        target[from_command] == frames["action"][start[from_command] - 1, :5]
    ).all(axis=1)
    if from_reset.any():
        labels[from_reset] = (
            target[from_reset] == frames["observation.state"][start[from_reset], :5]
        ).all(axis=1)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="LeRobot root matching the macro labels")
    parser.add_argument("macros", type=Path, help="existing macro label NPZ")
    parser.add_argument("output", type=Path, help="new macro NPZ with gripper-only labels")
    parser.add_argument(
        "--reset-episodes",
        metavar="START:STOP",
        action="append",
        default=[],
        help="half-open range of known physical reset episodes, repeatable",
    )
    args = parser.parse_args()
    if args.macros.resolve() == args.output.resolve():
        parser.error("Output must differ from the source macros")
    with np.load(args.macros, allow_pickle=False) as archive:
        macros = dict(archive.items())
    episode_stops = _episode_stops(macros["start"], macros["stop"], macros["episode_index"])
    reset_episodes = np.zeros(len(episode_stops), dtype=bool)
    for interval in args.reset_episodes:
        try:
            start, stop = map(int, interval.split(":"))
        except ValueError:
            parser.error(f"Invalid reset episode range {interval!r}")
        if not 0 <= start < stop <= len(episode_stops):
            parser.error(f"Reset episode range {interval!r} is outside the dataset")
        reset_episodes[start:stop] = True

    features = ("action", "observation.state") if reset_episodes.any() else ("action",)
    frames = _recorded_joint_frames(args.dataset, episode_stops, features)
    labels = _gripper_only_labels(macros, frames, reset_episodes)
    macros["gripper_only"] = labels
    _save(args.output, macros)
    print(
        f"Saved {int((labels == 1).sum())} stationary-arm, {int((labels == 0).sum())} "
        f"moving-arm and {int((labels < 0).sum())} unsupervised macro labels to {args.output}"
    )


if __name__ == "__main__":
    main()
