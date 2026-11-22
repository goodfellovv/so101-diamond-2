"""Estimate the raised cube's blue-face direction from gripper-centered RGB crops."""

import argparse
import json
from collections.abc import Callable
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .calibrated_pose import CameraProjection
from .cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .pinch_kinematics import PinchKinematics
from .scene import CAMERAS, CUBE_COUNT, JOINTS

CAMERA_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
STATE = "observation.state"
CROP_SIZE = 40
CROP_RADIUS_M = 0.041


class HeldFace(IntEnum):
    ABSENT = 0
    UP = 1
    SIDE = 2
    DOWN = 3


class HeldOrientation(CameraProjection):
    def __init__(self) -> None:
        super().__init__()
        self.pinch = PinchKinematics()
        axis = torch.linspace(-1, 1, CROP_SIZE)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("crop_grid", torch.stack((x, y), dim=-1), persistent=False)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(len(CAMERAS) * 48 * 9 + 2 * len(JOINTS), 96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, len(HeldFace)),
        )

    def crop(self, images: Tensor, pinch: Tensor) -> Tensor:
        """Sample a metric square around the observed arm's pinch in both views."""
        height, width = images.shape[-2:]
        pixels, depth = self.pixels(pinch[:, None, None, :], (height, width))
        radius = 0.5 * height * CROP_RADIUS_M * self.focal[None, :, None, None, None] / depth
        patch = pixels + radius * self.crop_grid
        grid = (2 * patch + 1) / patch.new_tensor([width, height]) - 1
        cropped = F.grid_sample(
            images.flatten(0, 1).float() / 255,
            grid.flatten(0, 1),
            align_corners=False,
        )
        return cropped.unflatten(0, (len(images), len(CAMERAS)))

    def classify(self, crops: Tensor, joints: Tensor) -> Tensor:
        features = self.encoder(crops.flatten(0, 1)).reshape(len(joints), -1)
        return self.head(torch.cat((features, joints.sin(), joints.cos()), dim=-1))

    def forward(self, images: Tensor, joints: Tensor) -> Tensor:
        pinch, _ = self.pinch(joints)
        return self.classify(self.crop(images, pinch), joints)


def load_held_orientation(
    checkpoint: str | Path, device: str = "cpu"
) -> Callable[[dict[str, np.ndarray]], np.ndarray]:
    """Return probabilities in HeldFace order for a single RGB and joint observation."""
    model = HeldOrientation().to(device).eval()
    model.load_state_dict(load_file(checkpoint), strict=True)

    @torch.inference_mode()
    def predict(observation: dict[str, np.ndarray]) -> np.ndarray:
        images = np.stack([observation[key] for key in CAMERA_KEYS])
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
            raise ValueError("Held orientation requires two uint8 HWC RGB observations")
        rgb = torch.from_numpy(images).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        joints = torch.as_tensor(observation[STATE], device=device, dtype=torch.float32)
        if joints.shape != (len(JOINTS),):
            raise ValueError("Held orientation requires the six measured joint positions")
        scores = model(rgb, joints.unsqueeze(0)).softmax(dim=-1)
        return scores[0].cpu().numpy()

    return predict


def _labels(poses: Tensor, pinch: Tensor, jaw: Tensor) -> Tensor:
    """Score the same elevated, near-gripper geometry as the existing turn gate."""
    poses = poses.reshape(-1, CUBE_COUNT, POSE_SIZE)
    centers = POSITION_SCALE_M * poses[..., :3] + poses.new_tensor(POSITION_ORIGIN_M)
    distances = torch.linalg.vector_norm(centers - pinch[:, None], dim=-1)
    eligible = (centers[..., 2] >= 0.055) & (distances <= 0.020) & (jaw[:, None] <= 0.25)
    closest = distances.masked_fill(~eligible, torch.inf).argmin(dim=-1)
    rows = torch.arange(len(poses), device=poses.device)
    axes = poses[rows, closest, 3:].unflatten(-1, (2, 3))
    blue_z = F.normalize(torch.linalg.cross(axes[:, 0], axes[:, 1]), dim=-1)[:, 2]
    predicted = torch.full_like(closest, HeldFace.SIDE)
    predicted = predicted.masked_fill(blue_z >= 0.90, HeldFace.UP)
    predicted = predicted.masked_fill(blue_z <= -0.90, HeldFace.DOWN)
    return predicted.masked_fill(~eligible.any(dim=-1), HeldFace.ABSENT)


def _frame_indices(bounds: list[tuple[int, int]], cap: int) -> list[int]:
    from .pretrain_vision import _even_frames

    indices = []
    for start, stop in bounds:
        # Include the handoff frame and its three immediate neighbors.
        end_prefix = min(stop, start + 4, start + cap)
        indices.extend(range(start, end_prefix))
        if end_prefix < stop and end_prefix - start < cap:
            indices.extend(_even_frames([(end_prefix, stop)], cap - (end_prefix - start)))
    return sorted(indices)


@torch.no_grad()
def _dataset(model, root: Path, rng, cap: int, fraction: float, device: str):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .pretrain_vision import _read_frames

    if not (root / "meta/info.json").is_file():
        raise ValueError(f"Expected local LeRobot metadata in {root}")
    dataset = LeRobotDataset("local/held-orientation", root=root, return_uint8=True)
    if missing := {*CAMERA_KEYS, STATE, CUBE_POSE} - dataset.meta.features.keys():
        raise ValueError(f"Missing observation or pose columns in {root}: {sorted(missing)}")
    meta = dataset.meta.episodes
    if meta is None or len(meta) < 2:
        raise ValueError(f"Need at least two episodes in {root}")
    bounds = list(zip(meta["dataset_from_index"], meta["dataset_to_index"], strict=True))
    shuffled = rng.permutation(len(bounds))
    count = min(max(1, round(fraction * len(bounds))), len(bounds) - 1)
    heldout = shuffled[:count].tolist()
    splits = (shuffled[count:].tolist(), heldout)
    sets = []
    for episode_ids in splits:
        episodes = [bounds[episode] for episode in episode_ids]
        indices = _frame_indices(episodes, cap)
        starts = {start for start, _ in episodes}
        initial = torch.tensor([index in starts for index in indices])
        frames = _read_frames(dataset, indices)
        crops, states, labels = [], [], []
        for rgb, joints, poses in DataLoader(frames, batch_size=64):
            joints = joints.to(device)
            pinch, _ = model.pinch(joints)
            crops.append(model.crop(rgb.to(device), pinch).half().cpu())
            states.append(joints.cpu())
            labels.append(_labels(poses.to(device), pinch, joints[:, -1]).cpu())
        sets.append(TensorDataset(torch.cat(crops), torch.cat(states), torch.cat(labels), initial))
    return sets[0], sets[1], heldout


def _metrics(probabilities: Tensor, target: Tensor) -> dict:
    prediction = probabilities.argmax(dim=1)
    count = len(HeldFace)
    confusion = torch.bincount(count * target + prediction, minlength=count**2)
    down = target == HeldFace.DOWN
    thresholds = {}
    for value in (0.50, 0.70, 0.85, 0.95):
        admit = probabilities[:, HeldFace.DOWN] >= value
        thresholds[str(value)] = {
            "true_down": int((admit & down).sum()),
            "down_total": int(down.sum()),
            "false_down": int((admit & ~down).sum()),
            "other_total": int((~down).sum()),
            "false_down_by_class": {
                face.name.lower(): int((admit & (target == face)).sum())
                for face in HeldFace
                if face != HeldFace.DOWN
            },
        }
    return {
        "frames": len(target),
        "accuracy": float((prediction == target).float().mean()),
        "confusion": confusion.reshape(count, count).tolist(),
        "down_thresholds": thresholds,
    }


@torch.inference_mode()
def _evaluate(model, validation, device: str, batch_size: int) -> dict:
    model.eval()
    predictions = [
        model.classify(crops.to(device).float(), joints.to(device)).softmax(dim=-1).cpu()
        for crops, joints, _, _ in DataLoader(validation, batch_size=batch_size)
    ]
    scores = torch.cat(predictions)
    _, _, target, initial = validation.tensors
    return {
        "all_frames": _metrics(scores, target),
        "episode_starts": _metrics(scores[initial], target[initial]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset-root", type=Path, action="append", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--frames-per-episode", type=int, default=24)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.frames_per_episode, args.epochs, args.batch_size) < 1:
        parser.error("Frame count, epochs and batch size must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("Validation fraction must be between zero and one")
    roots = [root.resolve() for root in args.dataset_root]
    if len(set(roots)) != len(roots):
        parser.error("Provide each source dataset once")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = HeldOrientation().to(args.device)
    datasets = {}
    for root in roots:
        train, validation, heldout = _dataset(
            model, root, rng, args.frames_per_episode, args.validation_fraction, args.device
        )
        datasets[str(root)] = (train, validation, heldout)
        print(f"{root}: {len(train)} train frames, {len(validation)} validation frames", flush=True)
    train = TensorDataset(
        *(
            torch.cat(tensors)
            for tensors in zip(*(data[0].tensors for data in datasets.values()), strict=True)
        )
    )
    counts = torch.bincount(train.tensors[2], minlength=len(HeldFace))
    if (counts == 0).any():
        parser.error(f"Every held category needs training examples, got {counts.tolist()}")
    weights = counts.float().rsqrt().to(args.device)
    batches = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for crops, joints, labels, _ in batches:
            crops = crops.to(args.device).float()
            gain = torch.empty((len(crops), len(CAMERAS), 1, 1, 1), device=args.device).uniform_(
                0.85, 1.15
            )
            logits = model.classify((crops * gain).clamp(0, 1), joints.to(args.device))
            loss = F.cross_entropy(logits, labels.to(args.device), weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(crops)
        print(f"{epoch + 1}/{args.epochs}, training loss {total / len(train):.4f}", flush=True)

    report = {
        "classes": [face.name.lower() for face in HeldFace],
        "label": "elevated_cube_near_closed_pinch",
        "seed": args.seed,
        "training_counts": counts.tolist(),
        "sources": {
            name: {
                "train_frames": len(training),
                "validation_episode_ids": heldout,
                **_evaluate(model, validation, args.device, args.batch_size),
            }
            for name, (training, validation, heldout) in datasets.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.cpu().state_dict(), args.output)
    path = args.report or args.output.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.output} and {path}", flush=True)


if __name__ == "__main__":
    main()
