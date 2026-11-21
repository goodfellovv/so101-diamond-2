"""Pretrain the ACT pose encoder on labeled MuJoCo snapshots or trajectories."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .cube_labels import CUBE_POSE, POSE_SIZE, POSITION_SCALE_M, encode_cube_poses
from .modeling_diamond_act import make_pose_encoder
from .scene import CAMERAS, CUBE_COUNT, GOAL_CENTER, HALF_CUBE, JOINTS, QUADRANTS
from .sim import FACE_ROTATIONS, IMAGE_SIZE, DiamondSim, sample_layout

ARM_RANGE = np.array([0.49, 0.39, 0.48, 0.66, 1.4, 0.0])
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
CAMERA_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)


def _snapshot(sim: DiamondSim, rng: np.random.Generator, seed: int) -> dict[str, np.ndarray]:
    layout = sample_layout(seed)
    count = int(rng.integers(CUBE_COUNT + 1))
    extra = 0.0005 + rng.uniform(0.0, 0.008, size=2)
    slots = rng.choice(CUBE_COUNT, count, replace=False)
    order = rng.permutation(CUBE_COUNT)
    first, remaining = order[:count], order[count:]
    positions = layout.positions.copy()
    positions[first, :2] = GOAL_CENTER + QUADRANTS[slots] * (HALF_CUBE + extra)
    positions[:, 2] = HALF_CUBE
    angles = layout.rotations.as_quat()
    angles[first] = sim.goal_rotations[slots].as_quat()
    arm = np.clip(
        layout.arm + rng.uniform(-ARM_RANGE, ARM_RANGE), sim.limits[:, 0], sim.limits[:, 1]
    )
    sim.set_layout(
        replace(layout, arm=arm, positions=positions, rotations=Rotation.from_quat(angles)),
        settle_steps=0,
    )

    if len(remaining) and rng.random() < 0.4:
        pinch = sim.data.site("pinch")
        # Use only poses where a carried cube fits above the table and inside the cameras.
        if 0.04 < pinch.xpos[2] < 0.19 and 0.1 < pinch.xpos[0] < 0.33 and abs(pinch.xpos[1]) < 0.17:
            grip = Rotation.from_matrix(pinch.xmat.reshape(3, 3))
            held = remaining[0]
            positions[held] = pinch.xpos + grip.apply([0.0, -0.003, -0.006])
            angles[held] = (grip * FACE_ROTATIONS[int(rng.integers(len(FACE_ROTATIONS)))]).as_quat()
            arm[-1] = 0.19
            sim.set_layout(
                replace(layout, arm=arm, positions=positions, rotations=Rotation.from_quat(angles)),
                settle_steps=0,
            )
    return sim.observe()


def _collect(count: int, seed: int) -> TensorDataset:
    images = np.empty((count, len(CAMERAS), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    joints = np.empty((count, len(JOINTS)), dtype=np.float32)
    poses = np.empty((count, CUBE_COUNT * POSE_SIZE), dtype=np.float32)
    rng = np.random.default_rng(seed)
    with DiamondSim() as sim:
        for idx in range(count):
            observation = _snapshot(sim, rng, int(rng.integers(5_000_000, 9_000_000)))
            for camera_slot, camera in enumerate(CAMERAS):
                images[idx, camera_slot] = observation[f"observation.images.{camera}"].transpose(
                    2, 0, 1
                )
            joints[idx] = observation["observation.state"]
            poses[idx] = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
            if (idx + 1) % 1000 == 0:
                print(f"Rendered {idx + 1}/{count} RGB pairs", flush=True)
    return TensorDataset(*(torch.from_numpy(array) for array in (images, joints, poses)))


def _even_frames(episodes: list[tuple[int, int]], count: int) -> list[int]:
    # Fill short episodes first, then share the remaining budget across longer episodes.
    episodes = sorted(episodes[:count], key=lambda bounds: bounds[1] - bounds[0])
    budget = min(count, sum(end - start for start, end in episodes))
    frames = []
    for n, (start, end) in enumerate(episodes):
        length = end - start
        keep = min(length, budget // (len(episodes) - n))
        if keep:
            # Take the midpoint of each bin to cover the full trajectory without duplicate rows.
            frames.extend(start + (2 * i + 1) * length // (2 * keep) for i in range(keep))
        budget -= keep
    return sorted(frames)


def _read_frames(dataset, indices: list[int]) -> TensorDataset:
    shape = dataset[indices[0]][CAMERA_KEYS[0]].shape
    images = torch.empty((len(indices), len(CAMERA_KEYS), *shape), dtype=torch.uint8)
    joints = torch.empty((len(indices), len(JOINTS)), dtype=torch.float32)
    poses = torch.empty((len(indices), CUBE_COUNT * POSE_SIZE), dtype=torch.float32)
    for offset in range(0, len(indices), 128):
        chunk = dataset.__getitems__(indices[offset : offset + 128])
        end = offset + len(chunk)
        rgb = torch.stack([torch.stack([row[key] for key in CAMERA_KEYS]) for row in chunk])
        if rgb.dtype != torch.uint8:
            rgb = (rgb * 255).round().to(torch.uint8)
        images[offset:end] = rgb
        joints[offset:end] = torch.stack([row["observation.state"] for row in chunk])
        poses[offset:end] = torch.stack([row[CUBE_POSE] for row in chunk])
        if end % 1024 == 0:
            print(f"Loaded {end}/{len(indices)} recorded RGB pairs", flush=True)
    return TensorDataset(images, joints, poses)


def _load_trajectories(
    root: Path, samples: int, validation_samples: int, seed: int
) -> tuple[TensorDataset, TensorDataset | None]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not (root / "meta" / "info.json").is_file():
        raise ValueError(f"No local LeRobot dataset metadata in {root}")
    dataset = LeRobotDataset("local/diamond-vision", root=root, return_uint8=True)
    required = {*CAMERA_KEYS, "observation.state", CUBE_POSE}
    if missing := required - dataset.meta.features.keys():
        raise ValueError(f"Missing trajectory features: {', '.join(sorted(missing))}")

    metadata = dataset.meta.episodes
    if metadata is None or not len(metadata):
        raise ValueError("The trajectory dataset contains no episodes")
    bounds = list(zip(metadata["dataset_from_index"], metadata["dataset_to_index"], strict=True))
    order = np.random.default_rng(seed).permutation(len(bounds)).tolist()
    holdout = min(max(1, round(0.15 * len(order))), validation_samples, len(order) - 1)
    validation_episodes, train_episodes = order[:holdout], order[holdout:]
    train_frames = _even_frames([bounds[episode] for episode in train_episodes], samples)
    validation_frames = _even_frames(
        [bounds[episode] for episode in validation_episodes], validation_samples
    )
    print(
        f"Trajectory split uses {len(train_frames)} training frames and "
        f"{len(validation_frames)} validation frames. Validation episodes {validation_episodes}",
        flush=True,
    )
    if not validation_frames:
        print("Held-out trajectory validation requires at least two episodes.", flush=True)
    return _read_frames(dataset, train_frames), (
        _read_frames(dataset, validation_frames) if validation_frames else None
    )


@torch.inference_mode()
def _validation(encoder, loader, device, mean, std, label="Held-out RGB snapshots") -> None:
    def basis(axes):
        x = F.normalize(axes[..., :3], dim=-1)
        y = F.normalize(axes[..., 3:] - (axes[..., 3:] * x).sum(-1, keepdim=True) * x, dim=-1)
        return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)

    encoder.eval()
    center_errors, angle_errors = [], []
    for images, joints, poses in loader:
        images = (images.to(device, dtype=torch.float32) / 255 - mean) / std
        predicted = encoder(list(images.unbind(dim=1)), joints.to(device))
        labels = poses.to(device).reshape(-1, CUBE_COUNT, POSE_SIZE)[:, encoder.assignments]
        distances = torch.linalg.vector_norm(predicted[:, None, :, :3] - labels[..., :3], dim=-1)
        matching = distances.sum(-1).argmin(-1)
        rows = torch.arange(len(predicted), device=device)
        center_errors.append(distances[rows, matching].flatten() * POSITION_SCALE_M * 1000)
        expected = basis(labels[rows, matching, :, 3:])
        actual = basis(predicted[..., 3:])
        cosine = ((expected * actual).sum((-1, -2)) - 1) / 2
        angle_errors.append(torch.rad2deg(torch.acos(cosine.clamp(-1, 1))).flatten())
    centers, angles = torch.cat(center_errors), torch.cat(angle_errors)
    print(
        f"{label}: center median {centers.median().item():.2f} mm, "
        f"center p90 {centers.quantile(0.90).item():.2f} mm, "
        f"orientation median {angles.median().item():.2f} degrees",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=12_000)
    parser.add_argument(
        "--dataset-root", type=Path, help="read RGB and cube poses from a local LeRobot dataset"
    )
    parser.add_argument("--encoder", choices=("coarse", "calibrated"), default="coarse")
    parser.add_argument("--init", type=Path, help="initialize from pose encoder safetensors")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-samples", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.samples, args.validation_samples, args.epochs, args.batch_size) < 1:
        parser.error("sample counts, epochs and batch size must all be positive")
    if not 0 < args.learning_rate < np.inf:
        parser.error("learning rate must be positive and finite")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    validation_data = None
    if args.dataset_root is None:
        training_data = _collect(args.samples, args.seed)
    else:
        try:
            training_data, validation_data = _load_trajectories(
                args.dataset_root, args.samples, args.validation_samples, args.seed
            )
        except ValueError as error:
            parser.error(str(error))
    data = DataLoader(training_data, batch_size=args.batch_size, shuffle=True)
    encoder = make_pose_encoder(args.encoder, len(JOINTS), len(CAMERAS)).to(device)
    if args.init is not None:
        encoder.load_init(load_file(str(args.init)))
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.learning_rate)
    mean = torch.tensor(RGB_MEAN, device=device).reshape(1, 1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).reshape(1, 1, 3, 1, 1)
    if args.init is not None and validation_data is not None:
        validation = DataLoader(validation_data, batch_size=args.batch_size)
        _validation(encoder, validation, device, mean, std, "Initial held-out trajectory frames")
    for epoch in range(args.epochs):
        encoder.train()
        running_loss = torch.zeros((), device=device)
        for images, joints, labels in data:
            images = (images.to(device, dtype=torch.float32) / 255 - mean) / std
            optimizer.zero_grad(set_to_none=True)
            _, loss = encoder.predict_with_loss(
                list(images.unbind(dim=1)), joints.to(device), labels.to(device)
            )
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * images.shape[0]
        epoch_loss = running_loss.item() / len(training_data)
        print(
            f"Epoch {epoch + 1}/{args.epochs}, pose loss {epoch_loss:.5f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    label = "Held-out trajectory frames"
    if args.dataset_root is None:
        validation_data = _collect(args.validation_samples, args.seed + 1)
        label = "Held-out RGB snapshots"
    if validation_data is not None:
        validation = DataLoader(validation_data, batch_size=args.batch_size)
        _validation(encoder, validation, device, mean, std, label)
    save_file(encoder.cpu().state_dict(), args.output)


if __name__ == "__main__":
    main()
