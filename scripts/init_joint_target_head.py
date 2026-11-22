"""Copy a spatial ACT checkpoint with a new joint-target head or gripper-only gate."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.motion_context import JOINT_TARGET_SIZE


def extend_head(source: Path, target: Path, *, gripper_only: bool = False) -> None:
    config = json.loads((source / "config.json").read_text())
    field = "use_gripper_only_gate" if gripper_only else "use_joint_target_head"
    if not config.get("use_spatial_motions") or config.get(field):
        raise ValueError(f"Expected a spatial checkpoint without {field}")

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors["model.action_head.weight"]
    bias = tensors["model.action_head.bias"]
    if weight.ndim != 2 or bias.shape != weight.shape[:1]:
        raise ValueError("Unexpected action head weight and bias shapes")
    rows = 1 if gripper_only else JOINT_TARGET_SIZE
    insertion = len(bias)
    if gripper_only and config.get("use_joint_target_head"):
        insertion -= JOINT_TARGET_SIZE
    extra_weight = weight.new_zeros((rows, weight.shape[1]))
    extra_bias = bias.new_full((rows,), -4 if gripper_only else 0)
    tensors["model.action_head.weight"] = torch.cat(
        (weight[:insertion], extra_weight, weight[insertion:])
    )
    tensors["model.action_head.bias"] = torch.cat(
        (bias[:insertion], extra_bias, bias[insertion:])
    )

    config[field] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--gripper-only-gate", action="store_true")
    args = parser.parse_args()
    extend_head(args.source, args.target, gripper_only=args.gripper_only_gate)
