"""Extract the frozen RGB pose encoder's first-frame predictions for each episode."""

import argparse
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .cube_labels import POSE_SIZE
from .scene import CUBE_COUNT

INITIAL_POSE_CONTEXT = "observation.initial_rgb_poses"
INITIAL_POSE_SHAPE = (CUBE_COUNT, POSE_SIZE)


class InitialPoseMemory:
    """Keep the first prediction for one live episode."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._first = None

    def update(self, poses):
        if poses.shape != (1, *INITIAL_POSE_SHAPE):
            raise ValueError("Initial RGB pose memory requires a single (1, 4, 9) prediction")
        if self._first is None:
            self._first = poses.detach().clone()
        return self._first


def _encoder_fingerprint(checkpoint, config) -> str:
    import torch
    from safetensors import safe_open

    if checkpoint is None or not (weights := Path(checkpoint) / "model.safetensors").is_file():
        raise ValueError("Initial pose context requires a local frozen ACT checkpoint")
    # Compare just the encoder so the same sidecar works with a warm-started ACT.
    tag = f"{config.pose_encoder}/{config.dense_single_held_peak}\n"
    digest = sha256(tag.encode())
    with safe_open(weights, framework="pt", device="cpu") as model:
        keys = sorted(key for key in model.keys() if key.startswith("pose_encoder."))
        if not keys:
            raise ValueError("The checkpoint has no RGB pose encoder weights")
        for key in keys:
            tensor = model.get_tensor(key)
            digest.update(f"{key} {tensor.dtype} {tuple(tensor.shape)}\n".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def read_initial_sidecar(path, checkpoint, config) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as sidecar:
        poses = sidecar["poses"]
        starts = sidecar["starts"]
        fingerprint = sidecar["encoder_sha256"].item()
    if (
        starts.ndim != 1
        or starts.dtype != np.int64
        or not len(starts)
        or starts[0] != 0
        or np.any(np.diff(starts) <= 0)
    ):
        raise ValueError("Initial pose context must contain increasing episode-start indices")
    if (
        poses.shape != (len(starts), *INITIAL_POSE_SHAPE)
        or poses.dtype != np.float32
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Initial pose context must contain finite float32 (episode, 4, 9) poses")
    if fingerprint != _encoder_fingerprint(checkpoint, config):
        raise ValueError("Initial pose context was extracted with a different RGB pose encoder")
    return poses, starts


def _episode_starts(dataset) -> np.ndarray:
    metadata = dataset.meta.episodes
    if metadata is None or not len(metadata):
        raise ValueError("Expected at least one LeRobot episode")
    episodes = np.asarray(metadata["episode_index"], dtype=np.int64)
    order = np.argsort(episodes)
    if not np.array_equal(episodes[order], np.arange(len(episodes))):
        raise ValueError("LeRobot episode indices must be consecutive and start from zero")
    starts = np.asarray(metadata["dataset_from_index"], dtype=np.int64)[order]
    if starts[0] != 0 or np.any(np.diff(starts) <= 0) or starts[-1] >= len(dataset):
        raise ValueError("LeRobot episode starts do not match the dataset")
    return starts


def _predict_initial(dataset, policy, preprocess, starts, batch_size) -> np.ndarray:
    import torch
    from lerobot.utils.constants import OBS_STATE

    poses = np.empty((len(starts), *INITIAL_POSE_SHAPE), dtype=np.float32)
    policy.eval()
    with torch.inference_mode():
        for start in range(0, len(starts), batch_size):
            frames = starts[start : start + batch_size].tolist()
            rows = dataset.__getitems__(frames)
            for episode, (row, frame) in enumerate(zip(rows, frames, strict=True), start=start):
                if (
                    int(row["index"]) != frame
                    or int(row["episode_index"]) != episode
                    or int(row["frame_index"]) != 0
                ):
                    raise ValueError("Expected the first RGB frame of each LeRobot episode")
            batch = {OBS_STATE: torch.stack([row[OBS_STATE] for row in rows])}
            for camera in policy.pose_camera_keys:
                batch[camera] = torch.stack([row[camera] for row in rows])
            predicted = policy._estimate_poses(preprocess(batch)).float().cpu().numpy()
            if predicted.shape != (len(rows), *INITIAL_POSE_SHAPE):
                raise ValueError("Expected four normalized RGB pose predictions per episode")
            poses[start : start + len(rows)] = predicted
    if not np.isfinite(poses).all():
        raise ValueError("The frozen RGB pose encoder produced non-finite poses")
    return poses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not (args.dataset / "meta" / "info.json").is_file():
        parser.error("Expected a local LeRobotDataset root")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .learning import _load_act

    dataset = LeRobotDataset("local/diamond-initial-poses", root=args.dataset)
    policy, preprocess, _ = _load_act(str(args.checkpoint), args.device)
    if not policy.config.use_spatial_motions or not policy.config.imagenet_rgb:
        raise ValueError("Expected a spatial Diamond ACT with ImageNet RGB normalization")
    starts = _episode_starts(dataset)
    fingerprint = _encoder_fingerprint(args.checkpoint, policy.config)
    poses = _predict_initial(dataset, policy, preprocess, starts, args.batch_size)
    if fingerprint != _encoder_fingerprint(args.checkpoint, policy.config):
        raise ValueError("The frozen RGB checkpoint changed during extraction")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        try:
            np.savez(temporary, poses=poses, starts=starts, encoder_sha256=fingerprint)
            temporary.close()
            os.replace(temporary.name, args.output)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(f"Saved initial RGB poses for {len(starts)} episodes to {args.output}", flush=True)


if __name__ == "__main__":
    main()
