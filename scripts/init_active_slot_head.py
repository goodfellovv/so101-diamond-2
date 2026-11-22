"""Warm-start active-slot supervision from a spatial Diamond ACT checkpoint."""

import argparse
import json
import math
import shutil
from pathlib import Path

from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.waypoint_labels import TaskPhase

TARGET = "active_target.2"
PROJECTION = "model.encoder_env_state_input_proj"


def extend_checkpoint(source: Path, target: Path, loss_weight: float) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if not 0 < loss_weight < math.inf:
        raise ValueError("Slot loss weight must be positive and finite")
    source, target = source.resolve(), target.resolve()
    if target.is_relative_to(source):
        raise ValueError("The new checkpoint must be outside the source checkpoint")
    config = json.loads((source / "config.json").read_text())
    if (
        not config.get("use_spatial_motions")
        or not config.get("active_target_loss_weight")
        or config.get("active_slot_loss_weight")
    ):
        raise ValueError("Expected a spatial ACT with an active target and no slot head")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    weight = tensors[f"{TARGET}.weight"]
    bias = tensors[f"{TARGET}.bias"]
    logits = CUBE_COUNT + 1 + len(TaskPhase)
    if weight.ndim != 2 or weight.shape[0] != logits or bias.shape != (logits,):
        raise ValueError("Unexpected active-target head dimensions")
    tensors[f"{TARGET}.weight"] = torch.cat(
        (weight, weight.new_zeros((CUBE_COUNT, weight.shape[1])))
    )
    tensors[f"{TARGET}.bias"] = torch.cat((bias, bias.new_zeros(CUBE_COUNT)))

    weight = tensors[f"{PROJECTION}.weight"]
    if weight.ndim != 2 or weight.shape[1] < CUBE_COUNT * POSE_SIZE:
        raise ValueError("Unexpected ACT geometry projection dimensions")
    tensors[f"{PROJECTION}.weight"] = torch.cat(
        (weight, weight.new_zeros((weight.shape[0], CUBE_COUNT))), dim=1
    )

    config["active_slot_loss_weight"] = loss_weight
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--loss-weight", type=float, default=0.25)
    args = parser.parse_args()
    extend_checkpoint(args.source, args.target, args.loss_weight)
