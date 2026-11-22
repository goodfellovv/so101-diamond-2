"""Compare decoded full-reference videos with a replay of the recorded commands."""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from append_corrections import correction_source
from prepare_data import episode_stops

from so101_diamond.cube_labels import CUBE_POSE, encode_cube_poses
from so101_diamond.joint_history import _read_dataset
from so101_diamond.macro_labels import _recorded_actions
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME, _integration
from so101_diamond.scene import CAMERAS
from so101_diamond.sim import DiamondSim


def compare(original: np.ndarray, decoded: np.ndarray) -> dict:
    if original.shape != decoded.shape or decoded.dtype != np.uint8:
        raise ValueError("Decoded camera frame has the wrong shape or dtype")
    reference = original.astype(np.float32)
    difference = reference - decoded
    chroma = reference.max(axis=-1) - reference.min(axis=-1) >= 80
    return {
        "mean_absolute_error": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.square(difference).mean())),
        "chroma_pixels": int(chroma.sum()),
        "chroma_mean_absolute_error": (
            float(np.abs(difference[chroma]).mean()) if chroma.any() else None
        ),
    }


def replay(root: Path, episodes: int, frames: int, backend: str) -> list[dict]:
    source, _ = correction_source(root)
    manifest = json.loads((root / "generation.json").read_text())
    info = json.loads((root / "meta/info.json").read_text())
    cameras = {camera: f"observation.images.{camera}" for camera in CAMERAS}
    if manifest["outcome"] != FULL_REFERENCE_OUTCOME or any(
        info["features"][key]["dtype"] != "video" for key in cameras.values()
    ):
        raise ValueError("Expected verified full-reset video references")

    stops = episode_stops(root, source.episodes, source.frames)
    states, _ = _read_dataset(root)
    actions = _recorded_actions(root, stops)
    dataset = LeRobotDataset(
        "local/so101-reference-video-check", root=root, video_backend=backend, return_uint8=True
    )
    starts = np.r_[0, stops[:-1]]
    rows = []
    with DiamondSim() as sim:
        for episode, (row, start, stop) in enumerate(
            zip(manifest["episodes"], starts, stops, strict=True)
        ):
            if episode >= episodes:
                break
            sim.reset(row["seed"], row["group"], domain=row["domain"])
            with np.load(root / row["snapshot"], allow_pickle=False) as state:
                if not np.array_equal(state["state"], _integration(sim)):
                    raise ValueError(f"Initial state differs for seed {row['seed']}")
            wanted = set(np.linspace(start, stop - 1, min(frames, stop - start), dtype=int))
            for index in range(start, stop):
                if index in wanted:
                    observation = sim.observe()
                    item = dataset[index]
                    poses = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
                    if (
                        not np.array_equal(sim.state, states[index])
                        or not np.array_equal(item["observation.state"].numpy(), states[index])
                        or not np.array_equal(item["action"].numpy(), actions[index])
                        or not np.array_equal(item[CUBE_POSE].numpy(), poses)
                    ):
                        raise ValueError(f"Video or replay row is misaligned at index {index}")
                    for camera, key in cameras.items():
                        image = item[key].permute(1, 2, 0).numpy()
                        if image.dtype != np.uint8:
                            if image.dtype.kind != "f" or not np.all((image >= 0) & (image <= 1)):
                                raise ValueError(f"Invalid video pixels at index {index}")
                            image = np.rint(image * 255).astype(np.uint8)
                        rows.append(
                            dict(
                                seed=row["seed"],
                                tick=int(index - start),
                                camera=camera,
                                **compare(observation[key], image),
                            )
                        )
                sim.step(actions[index])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--video-backend", default="pyav")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.frames < 2:
        parser.error("Require at least one episode and two sampled frames")
    rows = replay(args.root, args.episodes, args.frames, args.video_backend)
    report = {
        "root": str(args.root),
        "video_backend": args.video_backend,
        "compared_frames": len(rows),
        "max_rmse": max(row["rmse"] for row in rows),
        "mean_rmse": float(np.mean([row["rmse"] for row in rows])),
        "frames": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    pending = args.report.with_suffix(".partial")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(args.report)


if __name__ == "__main__":
    main()
