"""Copy a spatial ACT checkpoint and add zero-initialized initial RGB pose inputs."""

import argparse
import json
import shutil
from math import prod
from pathlib import Path

from so101_diamond.initial_pose_context import INITIAL_POSE_SHAPE

PROJECTION = "model.encoder_env_state_input_proj"


def extend_checkpoint(source: Path, target: Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = source.resolve(), target.resolve()
    if target.is_relative_to(source):
        raise ValueError("The new checkpoint must be outside the source checkpoint")
    config = json.loads((source / "config.json").read_text())
    if (
        not config.get("use_spatial_motions")
        or not config.get("imagenet_rgb")
        or config.get("use_initial_pose_context")
    ):
        raise ValueError("Expected a spatial ACT with ImageNet RGB and no initial pose context")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors[f"{PROJECTION}.weight"]
    bias = tensors[f"{PROJECTION}.bias"]
    if weight.ndim != 2 or weight.shape[1] < prod(INITIAL_POSE_SHAPE):
        raise ValueError("Unexpected geometry projection weight shape")
    if bias.shape != weight.shape[:1]:
        raise ValueError("Unexpected geometry projection bias shape")
    zeros = weight.new_zeros((weight.shape[0], prod(INITIAL_POSE_SHAPE)))
    tensors[f"{PROJECTION}.weight"] = torch.cat((weight, zeros), dim=1)

    config["use_initial_pose_context"] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extend_checkpoint(args.source, args.target)
