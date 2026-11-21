"""Pretrain the ACT pose encoder on labeled MuJoCo RGB snapshots."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from scipy.spatial.transform import Rotation
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .cube_labels import POSE_SIZE, POSITION_SCALE_M, encode_cube_poses
from .modeling_diamond_act import CubePoseEncoder
from .scene import CAMERAS, CUBE_COUNT, GOAL_CENTER, HALF_CUBE, JOINTS, QUADRANTS
from .sim import FACE_ROTATIONS, IMAGE_SIZE, DiamondSim, sample_layout

ARM_RANGE = np.array([0.49, 0.39, 0.48, 0.66, 1.4, 0.0])
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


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


@torch.inference_mode()
def _validation(encoder, loader, device, mean, std) -> None:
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
        f"Held-out RGB snapshots: center median {centers.median().item():.2f} mm, "
        f"center p90 {centers.quantile(0.90).item():.2f} mm, "
        f"orientation median {angles.median().item():.2f} degrees",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=12_000)
    parser.add_argument("--validation-samples", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.samples, args.validation_samples, args.epochs, args.batch_size) < 1:
        parser.error("sample counts, epochs and batch size must all be positive")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    data = DataLoader(_collect(args.samples, args.seed), batch_size=args.batch_size, shuffle=True)
    encoder = CubePoseEncoder(len(JOINTS), len(CAMERAS)).to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4)
    mean = torch.tensor(RGB_MEAN, device=device).reshape(1, 1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).reshape(1, 1, 3, 1, 1)
    for epoch in range(args.epochs):
        running_loss = torch.zeros((), device=device)
        for images, joints, labels in data:
            images = (images.to(device, dtype=torch.float32) / 255 - mean) / std
            optimizer.zero_grad(set_to_none=True)
            poses = encoder(list(images.unbind(dim=1)), joints.to(device))
            loss = encoder.loss(poses, labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * images.shape[0]
        print(
            f"Epoch {epoch + 1}/{args.epochs}, pose loss {running_loss.item() / args.samples:.5f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    validation = DataLoader(
        _collect(args.validation_samples, args.seed + 1), batch_size=args.batch_size
    )
    _validation(encoder, validation, device, mean, std)
    save_file(encoder.cpu().state_dict(), args.output)


if __name__ == "__main__":
    main()
