"""Warm-start a goal-conditioned spatial ACT checkpoint."""

import argparse
import json
import math
import shutil
from pathlib import Path

from so101_diamond.scene import CUBE_COUNT

SLOT_EMBEDDING = "desired_staging_slot_embedding.weight"
SLOT_ANCHOR_BIAS = "desired_staging_anchor_bias.weight"
SLOT_YAW_HEAD = "desired_staging_yaw."
GEOMETRY_PROJECTION = "model.encoder_env_state_input_proj.weight"


def initialize(
    source: Path, target: Path, anchor_loss_weight: float = 0.0, yaw_loss_weight: float = 0.0
) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = source.resolve(), target.resolve()
    if not 0 <= anchor_loss_weight < math.inf:
        raise ValueError("Anchor loss weight must be finite and nonnegative")
    if not 0 <= yaw_loss_weight < math.inf:
        raise ValueError("Yaw loss weight must be finite and nonnegative")
    if target.is_relative_to(source):
        raise ValueError("The warm checkpoint must be outside its source")
    config = json.loads((source / "config.json").read_text())
    existing_slot = config.get("use_desired_staging_slot")
    if (
        config.get("type") != "diamond_act"
        or not config.get("use_spatial_motions")
        or (existing_slot and (not yaw_loss_weight or anchor_loss_weight))
        or config.get("desired_staging_yaw_loss_weight")
        or (not existing_slot and config.get("desired_staging_anchor_loss_weight"))
    ):
        raise ValueError("Expected spatial Diamond ACT or an existing slot actor for yaw only")
    if yaw_loss_weight and (
        config.get("use_world_cardinal_placement_yaw")
        or config.get("use_held_placement_yaw_anchor")
    ):
        raise ValueError("Desired staging yaw requires no other placement yaw head")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    projection = tensors[GEOMETRY_PROJECTION]
    if (
        projection.ndim != 2
        or projection.shape[1] < 1
        or (SLOT_EMBEDDING in tensors) != bool(existing_slot)
    ):
        raise ValueError("Unexpected spatial ACT geometry projection")
    if not existing_slot:
        tensors[SLOT_EMBEDDING] = projection.new_zeros((CUBE_COUNT, projection.shape[1]))
        config["use_desired_staging_slot"] = True
    if anchor_loss_weight:
        if SLOT_ANCHOR_BIAS in tensors:
            raise ValueError("Source checkpoint already has a staging anchor bias")
        tensors[SLOT_ANCHOR_BIAS] = projection.new_zeros((CUBE_COUNT, CUBE_COUNT))
        config["desired_staging_anchor_loss_weight"] = anchor_loss_weight
    if yaw_loss_weight:
        import torch

        from so101_diamond.desired_staging_yaw import DesiredStagingYaw

        if any(key.startswith(SLOT_YAW_HEAD) for key in tensors):
            raise ValueError("Source checkpoint already contains a desired staging yaw head")
        joints = config["input_features"]["observation.state"]["shape"][0]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            head = DesiredStagingYaw(projection.shape[1] + joints, config["chunk_size"])
        for key, value in head.state_dict().items():
            tensors[SLOT_YAW_HEAD + key] = value.to(projection.dtype)
        config["desired_staging_yaw_loss_weight"] = yaw_loss_weight
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--anchor-loss-weight", type=float, default=0.0)
    parser.add_argument("--yaw-loss-weight", type=float, default=0.0)
    args = parser.parse_args()
    initialize(args.source, args.target, args.anchor_loss_weight, args.yaw_loss_weight)


if __name__ == "__main__":
    main()
