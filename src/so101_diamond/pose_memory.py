"""Cache predictions from a frozen multi-view encoder at earlier observation frames."""

import argparse
import os
from collections import deque
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, default_collate

from .cube_labels import POSE_SIZE
from .joint_history import _past_indices
from .scene import CAMERAS, CUBE_COUNT

POSE_HISTORY = "observation.predicted_pose_history"
POSE_MEMORY_SCHEMA = 2
POSE_AGES = (16, 8)
CAMERA_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
JOINT_STATE = "observation.state"


class PoseMemory:
    def __init__(self, period: int) -> None:
        if period <= 0 or any(age % period for age in POSE_AGES):
            raise ValueError("Pose memory requires an observation period dividing eight frames")
        self._ages = tuple(age // period for age in POSE_AGES)
        self._slots: dict[int, deque[Tensor]] = {}

    def reset(self, slot: int | None = None) -> None:
        if slot is None:
            self._slots.clear()
        else:
            self._slots.pop(slot, None)

    def update(self, predictions: Tensor, slots: list[int] | None = None) -> Tensor:
        active = range(len(predictions)) if slots is None else slots
        windows = []
        for slot, pose in zip(active, predictions.detach(), strict=True):
            if slot not in self._slots:
                self._slots[slot] = deque(maxlen=max(self._ages) + 1)
            history = self._slots[slot]
            history.append(pose)
            windows.append(
                torch.stack([history[max(-len(history), -age - 1)] for age in self._ages])
            )
        return torch.stack(windows)


def source_hash(weights: Path | str) -> str:
    with open(weights, "rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read_sidecar(
    path: Path | str, weights: Path | str | None, scheme: str = "calibrated"
) -> Tensor:
    if weights is None:
        raise ValueError("Training with pose memory requires the frozen pose_encoder_init")
    with np.load(path, allow_pickle=False) as sidecar:
        if "schema" not in sidecar or sidecar["schema"].item() != POSE_MEMORY_SCHEMA:
            raise ValueError("Regenerate pose memory using the current RGB preprocessing")
        history = sidecar["history"]
        recorded = sidecar["encoder_scheme"].item() if "encoder_scheme" in sidecar else "calibrated"
        if recorded != scheme:
            raise ValueError("Pose memory was generated with a different encoder scheme")
        if sidecar["encoder_sha256"].item() != source_hash(weights):
            raise ValueError("Pose memory was generated with different pose encoder weights")
    expected = (len(POSE_AGES), CUBE_COUNT, POSE_SIZE)
    if history.ndim != 4 or history.shape[1:] != expected or history.dtype != np.float32:
        raise ValueError("Pose memory must contain float32 pose sets at both history ages")
    return torch.from_numpy(history)


def rgb_float(image: Tensor) -> Tensor:
    """Keep still-image floats in [0, 1] and convert raw video bytes once."""
    if image.dtype == torch.uint8:
        return image.float() / 255
    return image.float()


def _rgb_and_joints(rows):
    keys = (*CAMERA_KEYS, JOINT_STATE, "index", "episode_index")
    return default_collate([{key: row[key] for key in keys} for row in rows])


@torch.inference_mode()
def _predict_dataset(
    dataset, weights: Path, device: str, batch_size: int, workers: int, scheme: str = "calibrated"
):
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from safetensors.torch import load_file

    from .configuration_diamond_act import DiamondACTConfig
    from .modeling_diamond_act import make_pose_encoder
    from .processor_diamond_act import make_diamond_act_pre_post_processors

    sample = dataset[0]
    config = DiamondACTConfig(
        device=device,
        imagenet_rgb=True,
        normalization_mapping={
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.IDENTITY,
        },
        input_features={
            **{
                key: PolicyFeature(FeatureType.VISUAL, tuple(sample[key].shape))
                for key in CAMERA_KEYS
            },
            JOINT_STATE: PolicyFeature(FeatureType.STATE, tuple(sample[JOINT_STATE].shape)),
        },
    )
    encoder = make_pose_encoder(scheme, sample[JOINT_STATE].numel(), len(CAMERA_KEYS))
    encoder.load_init(load_file(weights))
    encoder.to(device).eval().requires_grad_(False)
    preprocess, _ = make_diamond_act_pre_post_processors(config)
    predictions = np.empty((len(dataset), CUBE_COUNT, POSE_SIZE), np.float32)
    episodes = np.empty(len(dataset), np.int64)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=_rgb_and_joints,
        pin_memory=torch.device(device).type == "cuda",
    )
    start = 0
    for batch_number, batch in enumerate(loader):
        count = len(batch[JOINT_STATE])
        stop = start + count
        if not np.array_equal(batch["index"].reshape(-1).numpy(), np.arange(start, stop)):
            raise ValueError("Dataset frame indices are out of sequence")
        data = preprocess(
            {
                **{key: rgb_float(batch[key]) for key in CAMERA_KEYS},
                JOINT_STATE: batch[JOINT_STATE],
            }
        )
        predicted = encoder([data[key] for key in CAMERA_KEYS], data[JOINT_STATE])
        predictions[start:stop] = predicted.float().cpu().numpy()
        episodes[start:stop] = batch["episode_index"].reshape(-1).numpy()
        start = stop
        if (batch_number + 1) % 100 == 0:
            print(f"Predicted {start}/{len(dataset)} RGB frames", flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError("The RGB pose encoder produced non-finite poses")
    return predictions[_past_indices(episodes, POSE_AGES)]


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoder", choices=("calibrated", "dense"), default="calibrated")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and worker count nonnegative")
    if not (args.dataset / "meta" / "info.json").is_file():
        parser.error("Expected a local LeRobotDataset root")
    dataset = LeRobotDataset("local/diamond-pose-memory", root=args.dataset, return_uint8=True)
    if not len(dataset):
        parser.error("Expected at least one recorded RGB frame")
    digest = source_hash(args.weights)
    history = _predict_dataset(
        dataset, args.weights, args.device, args.batch_size, args.workers, args.encoder
    )
    if source_hash(args.weights) != digest:
        raise ValueError("Pose encoder weights changed during precomputation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        try:
            np.savez(
                temporary,
                history=history,
                encoder_sha256=digest,
                encoder_scheme=args.encoder,
                schema=POSE_MEMORY_SCHEMA,
            )
            temporary.close()
            os.replace(temporary.name, args.output)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(f"Saved {len(history)} pose memories from encoder {digest} to {args.output}")


if __name__ == "__main__":
    main()
