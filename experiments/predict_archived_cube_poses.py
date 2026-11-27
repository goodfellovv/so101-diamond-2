"""Run the archived dense pose encoder with its original source on PYTHONPATH."""

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from so101_diamond.dense_pose import DenseCubePoseEncoder
from so101_diamond.grasp_frame import orthonormal_axes

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.scene import JOINTS, RGB_CAMERAS


def predict(checkpoint, frames, output):
    config = json.loads((checkpoint / "config.json").read_text())
    processor = json.loads((checkpoint / "policy_preprocessor.json").read_text())
    normalizer = next(s for s in processor["steps"] if s["registry_name"] == "normalizer_processor")
    norm = normalizer["config"]
    if norm["norm_map"]["STATE"] != "IDENTITY" or norm["norm_map"]["VISUAL"] != "MEAN_STD":
        raise ValueError("Expected raw joints and mean/std normalization of RGB")
    if config["pose_encoder"] != "dense":
        raise ValueError("Expected a dense pose checkpoint")

    names = tuple(RGB_CAMERAS)
    keys = [f"observation.images.{name}" for name in names]
    with np.load(frames) as data:
        if tuple(data["cameras"]) != names or data["calibration"].item() != json.dumps(
            [RGB_CAMERAS[name] for name in names]
        ):
            raise ValueError("Recorded cameras must match the archived calibration")
        seeds, images, joints = data["seeds"], data["images"], data["joints"]
    if any(list(images.shape[2:]) != config["input_features"][key]["shape"] for key in keys):
        raise ValueError("Recorded image size does not match the checkpoint")

    encoder = DenseCubePoseEncoder(
        len(JOINTS),
        held_pose_loss_weight=config["dense_held_pose_loss_weight"],
        single_held_peak=config["dense_single_held_peak"],
    ).eval()
    prefix = "pose_encoder."
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        encoder.load_state_dict(
            {
                key.removeprefix(prefix): weights.get_tensor(key)
                for key in weights.keys()
                if key.startswith(prefix)
            }
        )
    stats = load_file(checkpoint / normalizer["state_file"])
    estimates = []
    with torch.inference_mode():
        for indices in batched(range(len(seeds)), 8):
            indices = list(indices)
            views = [
                (torch.from_numpy(images[indices, i]).float() / 255 - stats[f"{key}.mean"])
                / (stats[f"{key}.std"] + norm["eps"])
                for i, key in enumerate(keys)
            ]
            estimates.append(encoder(views, torch.from_numpy(joints[indices])))
        poses = torch.cat(estimates)
        rotations = orthonormal_axes(poses[..., 3:]).transpose(-1, -2).numpy()
    positions = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[..., :3].numpy()
    np.savez_compressed(output, seeds=seeds, positions=positions, rotations=rotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    predict(args.checkpoint, args.frames, args.output)


if __name__ == "__main__":
    main()
