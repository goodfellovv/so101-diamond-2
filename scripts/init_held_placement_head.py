"""Copy a spatial ACT checkpoint with added held-placement or world-yaw outputs."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.macro_targets import MOTION_ROLE_COUNT
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import (
    JOINT_TARGET_SIZE,
    MOTION_OUTPUT_SIZE,
    PLACEMENT_YAW_GATE_INDEX,
    PLACEMENT_YAW_RESIDUAL_INDEX,
)
from so101_diamond.turn_frame import TURN_FRAME_CLASSES, TURN_FRAME_RESIDUAL_SIZE
from so101_diamond.world_cardinal_yaw import WORLD_YAW_CLOSED_BIAS, WORLD_YAW_OUTPUTS


def extend_head(
    source: Path,
    target: Path,
    *,
    yaw: bool,
    dense_single_held_peak: bool = False,
    world_cardinal_yaw: bool = False,
) -> None:
    config = json.loads((source / "config.json").read_text())
    if (
        not config.get("use_spatial_motions")
        or config.get("use_held_placement_yaw_anchor")
        or config.get("use_world_cardinal_placement_yaw")
    ):
        raise ValueError("Expected a spatial checkpoint without a trained placement yaw anchor")
    if world_cardinal_yaw and (yaw or dense_single_held_peak):
        raise ValueError("World yaw extension requires the unchanged source placement settings")
    if dense_single_held_peak:
        if config.get("pose_encoder") != "dense":
            raise ValueError("Single held peak suppression requires the dense pose encoder")
        config["dense_single_held_peak"] = True
    roles = MOTION_ROLE_COUNT if config.get("use_phase_motion_heads") else 1
    auxiliary_rows = (
        (roles if roles > 1 else 0)
        + TURN_FRAME_CLASSES * bool(config.get("use_turn_frame_anchor"))
        + TURN_FRAME_RESIDUAL_SIZE * bool(config.get("use_turn_frame_residual"))
        + JOINT_TARGET_SIZE * bool(config.get("use_joint_target_head"))
    )
    width = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
    if config.get("use_compression_anchors"):
        width += MotionAnchors.compression_anchor_count
    already_extended = config.get("use_held_placement_anchors", False)
    added = 0 if already_extended else MotionAnchors.held_placement_anchor_count
    if already_extended:
        width += MotionAnchors.held_placement_anchor_count

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}
    weight = tensors["model.action_head.weight"]
    bias = tensors["model.action_head.bias"]
    if len(weight) != roles * width + auxiliary_rows or len(bias) != len(weight):
        raise ValueError("Unexpected output shape for the source action head")

    if world_cardinal_yaw:
        extra_bias = bias.new_zeros(WORLD_YAW_OUTPUTS)
        extra_bias[0] = WORLD_YAW_CLOSED_BIAS
        tensors["model.action_head.weight"] = torch.cat(
            (weight, weight.new_zeros(WORLD_YAW_OUTPUTS, weight.shape[1]))
        )
        tensors["model.action_head.bias"] = torch.cat((bias, extra_bias))
        config["use_world_cardinal_placement_yaw"] = True
    else:
        new_weight, new_bias = _held_anchor_rows(weight, bias, roles, width, added, yaw)
        tensors["model.action_head.weight"] = new_weight
        tensors["model.action_head.bias"] = new_bias
        config["use_held_placement_anchors"] = True
        if yaw:
            config["use_held_placement_yaw_anchor"] = True

    shutil.copytree(source, target, ignore=shutil.ignore_patterns("model.safetensors"))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


def _held_anchor_rows(weight, bias, roles, width, added, yaw):
    body_weight = weight[: roles * width].reshape(roles, width, weight.shape[1])
    body_bias = bias[: roles * width].reshape(roles, width)
    if yaw:
        body_weight = body_weight.clone()
        body_bias = body_bias.clone()
        body_weight[:, [PLACEMENT_YAW_GATE_INDEX, PLACEMENT_YAW_RESIDUAL_INDEX]] = 0
        body_bias[:, PLACEMENT_YAW_GATE_INDEX] = -4
        body_bias[:, PLACEMENT_YAW_RESIDUAL_INDEX] = 0
    extra_bias = body_bias[:, MOTION_OUTPUT_SIZE:].amin(dim=1, keepdim=True) - 12
    rows = weight.new_zeros((roles, added, weight.shape[1]))
    head_weight = torch.cat((body_weight, rows), dim=1)
    head_bias = torch.cat((body_bias, extra_bias.expand(-1, added)), dim=1)
    return (
        torch.cat((head_weight.flatten(0, 1), weight[roles * width :])),
        torch.cat((head_bias.flatten(), bias[roles * width :])),
    )
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    yaw = parser.add_mutually_exclusive_group()
    yaw.add_argument("--yaw", action="store_true", help="Initialize held-relative yaw outputs")
    yaw.add_argument("--world-cardinal-yaw", action="store_true", help="Append signed world yaw")
    parser.add_argument("--dense-single-held-peak", action="store_true")
    args = parser.parse_args()
    extend_head(
        args.source,
        args.target,
        yaw=args.yaw,
        dense_single_held_peak=args.dense_single_held_peak,
        world_cardinal_yaw=args.world_cardinal_yaw,
    )
