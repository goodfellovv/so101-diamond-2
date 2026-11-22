"""Copy a spatial ACT checkpoint with an initialized turn selector or residual."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.motion_context import JOINT_TARGET_SIZE
from so101_diamond.turn_frame import TURN_FRAME_CLASSES, TURN_FRAME_RESIDUAL_SIZE


def extend_head(source: Path, target: Path, *, residual: bool = False) -> None:
    config = json.loads((source / "config.json").read_text())
    turn = config.get("use_turn_frame_anchor", False)
    if (
        not config.get("use_spatial_motions")
        or config.get("use_turn_frame_residual")
        or (turn and not residual)
    ):
        raise ValueError("Expected a spatial checkpoint without the requested turn outputs")

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors["model.action_head.weight"]
    bias = tensors["model.action_head.bias"]
    if weight.ndim != 2 or bias.shape != weight.shape[:1]:
        raise ValueError("Unexpected action head weight and bias shapes")
    turn_rows = 0 if turn else TURN_FRAME_CLASSES
    extra_rows = turn_rows + (TURN_FRAME_RESIDUAL_SIZE if residual else 0)
    extra_weight = weight.new_zeros((extra_rows, weight.shape[1]))
    extra_bias = bias.new_zeros(extra_rows)
    extra_bias[1:turn_rows] = -4
    insertion = len(bias) - int(config.get("use_gripper_only_gate", False))
    if config.get("use_joint_target_head"):
        insertion -= JOINT_TARGET_SIZE
    tensors["model.action_head.weight"] = torch.cat(
        (weight[:insertion], extra_weight, weight[insertion:])
    )
    tensors["model.action_head.bias"] = torch.cat(
        (bias[:insertion], extra_bias, bias[insertion:])
    )

    config["use_turn_frame_anchor"] = True
    if residual:
        config["use_turn_frame_residual"] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--residual", action="store_true", help="Add three zero rotation residuals")
    args = parser.parse_args()
    extend_head(args.source, args.target, residual=args.residual)
