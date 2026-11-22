"""Copy a spatial ACT checkpoint and append five initialized joint-target outputs."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.motion_context import JOINT_TARGET_SIZE


def extend_head(source: Path, target: Path) -> None:
    config = json.loads((source / "config.json").read_text())
    if not config.get("use_spatial_motions") or config.get("use_joint_target_head"):
        raise ValueError("Expected a spatial checkpoint without learned joint targets")

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors["model.action_head.weight"]
    bias = tensors["model.action_head.bias"]
    if weight.ndim != 2 or bias.shape != weight.shape[:1]:
        raise ValueError("Unexpected action head weight and bias shapes")
    tensors["model.action_head.weight"] = torch.cat(
        (weight, weight.new_zeros((JOINT_TARGET_SIZE, weight.shape[1])))
    )
    tensors["model.action_head.bias"] = torch.cat((bias, bias.new_zeros(JOINT_TARGET_SIZE)))

    config["use_joint_target_head"] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extend_head(args.source, args.target)
