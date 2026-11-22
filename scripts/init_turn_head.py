"""Copy a spatial ACT checkpoint and initialize the turn selector to free orientation."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.turn_frame import TURN_FRAME_CLASSES


def extend_head(source: Path, target: Path) -> None:
    config = json.loads((source / "config.json").read_text())
    if not config.get("use_spatial_motions") or config.get("use_turn_frame_anchor"):
        raise ValueError("Expected a spatial checkpoint without a turn frame anchor")

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors["model.action_head.weight"]
    bias = tensors["model.action_head.bias"]
    extra_weight = weight.new_zeros((TURN_FRAME_CLASSES, weight.shape[1]))
    extra_bias = bias.new_full((TURN_FRAME_CLASSES,), -4)
    extra_bias[0] = 0
    tensors["model.action_head.weight"] = torch.cat((weight, extra_weight))
    tensors["model.action_head.bias"] = torch.cat((bias, extra_bias))

    config["use_turn_frame_anchor"] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    extend_head(args.source, args.target)
