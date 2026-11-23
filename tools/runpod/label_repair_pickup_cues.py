"""Run the frozen seating observer on each repair episode's first recorded RGB frame."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from prepare_data import episode_stops
from record_training import write_json

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.joint_history import _read_dataset
from so101_diamond.macro_labels import _save
from so101_diamond.repair_pickup_cue import PICKUP_CLOSED_JAW_RAD, load_pickup_observer
from so101_diamond.scene import CUBE_COUNT, JOINTS


def first_close(starts, stops, states):
    result = []
    for start, stop in zip(starts, stops, strict=True):
        closed = np.flatnonzero(states[start:stop, -1] <= PICKUP_CLOSED_JAW_RAD)
        result.append(start + closed[0] if len(closed) else stop)
    return np.asarray(result, dtype=np.int64)


def label(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = json.loads((args.dataset / "meta/info.json").read_text())
    episodes, frames = (meta[key] for key in ("total_episodes", "total_frames"))
    if meta["splits"] != {"train": f"0:{episodes}"}:
        raise ValueError("Pickup cue labels require a train-only LeRobot repair dataset")
    stops = episode_stops(args.dataset, episodes, frames)
    starts = np.r_[0, stops[:-1]]
    states, frame_episodes = _read_dataset(args.dataset)
    if (
        states.shape != (frames, len(JOINTS))
        or not np.isfinite(states).all()
        or not np.array_equal(frame_episodes, np.repeat(np.arange(episodes), stops - starts))
    ):
        raise ValueError("Recorded joint positions disagree with the dataset episodes")
    slots = np.load(args.desired_slots, allow_pickle=False)
    if (
        slots.dtype != np.int8
        or slots.shape != (frames,)
        or np.any((slots < 0) | (slots >= CUBE_COUNT))
        or not np.array_equal(slots, np.repeat(slots[starts], stops - starts))
    ):
        raise ValueError("Expected one consistent desired slot per recorded repair episode")
    first_closed = first_close(starts, stops, states)
    data = LeRobotDataset(
        "local/diamond-repair-pickup-cues",
        root=args.dataset,
        video_backend=args.video_backend,
        return_uint8=True,
    )
    observe = load_pickup_observer(args.observer, args.device)
    cues, probabilities = [], []
    for start in range(0, episodes, args.batch_size):
        selection = starts[start : start + args.batch_size]
        rows = data.__getitems__(selection.tolist())
        for index, row in zip(selection, rows, strict=True):
            if (
                int(row["index"]) != index
                or int(row["episode_index"]) != frame_episodes[index]
                or not np.array_equal(row[STATE].numpy(), states[index])
            ):
                raise ValueError(f"Decoded first observation differs from numeric row {index}")
        rgb = torch.stack([torch.stack([row[key] for key in CAMERA_KEYS]) for row in rows])
        values, confidence = observe(
            rgb, torch.from_numpy(states[selection]), torch.from_numpy(slots[selection])
        )
        cues.append(values.numpy().astype(np.float32, copy=False))
        probabilities.extend(confidence.tolist())
    cue = np.concatenate(cues)
    probs = np.asarray(probabilities, dtype=np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _save(
        args.output,
        {
            "cue": cue,
            "episode_stops": stops,
            "first_closed": first_closed,
            "desired_slot": slots[starts],
        },
    )
    write_json(
        args.output.with_suffix(".json"),
        {
            "dataset": str(args.dataset.resolve()),
            "desired_slots": str(args.desired_slots.resolve()),
            "observer": str(args.observer.resolve()),
            "source": "first recorded RGB and measured joints per training episode",
            "episode_count": episodes,
            "available_cues": int(cue[:, 3].sum()),
            "without_measured_close": int((first_closed == stops).sum()),
            "rows": [
                {
                    "episode": index,
                    "frame": int(frame),
                    "first_closed": int(first_closed[index]),
                    "presence": float(probs[index]) if np.isfinite(probs[index]) else None,
                    "cue": cue[index].tolist(),
                }
                for index, frame in enumerate(starts)
            ],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("desired_slots", type=Path)
    parser.add_argument("observer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-backend", default="torchcodec")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if (
        args.output.suffix != ".npz"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
        or args.batch_size < 1
    ):
        parser.error("Choose an unused NPZ/report path and positive batch size")
    label(args)
