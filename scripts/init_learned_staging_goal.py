"""Warm spatial ACT with a closed, zero-residual learned staging goal projection."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.staging_goal import (
    STAGING_GOAL_CLASSES,
    STAGING_GOAL_NONE,
    STAGING_GOAL_NONE_BIAS,
)

ACTION_HEAD = "model.action_head"


def initialize(
    source: Path, target: Path, *, loss_weight: float, anchor_scale: float, confidence: float
) -> None:
    source, target = source.resolve(), target.resolve()
    if target.is_relative_to(source) or target.exists():
        raise ValueError("Warm checkpoint must be a new directory outside its source")
    if not (0 < loss_weight < math.inf and 0 <= anchor_scale < math.inf and 0 < confidence <= 1):
        raise ValueError(
            "Expected a positive loss weight, nonnegative scale and confidence in (0, 1]"
        )
    config = json.loads((source / "config.json").read_text())
    if (
        config.get("type") != "diamond_act"
        or not config.get("use_spatial_motions")
        or config.get("use_desired_staging_slot")
        or config.get("use_learned_staging_goal")
        or config.get("normalization_mapping", {}).get("STATE") != "IDENTITY"
    ):
        raise ValueError("Expected spatial Diamond ACT with measured joints and no slot inputs")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata()
        tensors = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
    weight = tensors.pop(f"{ACTION_HEAD}.weight")
    bias = tensors.pop(f"{ACTION_HEAD}.bias")
    if weight.ndim != 2 or bias.shape != weight.shape[:1]:
        raise ValueError("Unexpected original action-head projection")
    tensors[f"{ACTION_HEAD}.motion.weight"] = weight
    tensors[f"{ACTION_HEAD}.motion.bias"] = bias
    tensors[f"{ACTION_HEAD}.goal.weight"] = weight.new_zeros(
        (STAGING_GOAL_CLASSES, weight.shape[1])
    )
    goal_bias = bias.new_zeros(STAGING_GOAL_CLASSES)
    goal_bias[STAGING_GOAL_NONE] = STAGING_GOAL_NONE_BIAS
    tensors[f"{ACTION_HEAD}.goal.bias"] = goal_bias
    config.update(
        use_learned_staging_goal=True,
        staging_goal_loss_weight=loss_weight,
        staging_goal_anchor_scale=anchor_scale,
        staging_goal_confidence=confidence,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as work:
        ready = Path(work) / "checkpoint"
        shutil.copytree(source, ready, ignore=shutil.ignore_patterns(weights.name))
        (ready / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, ready / weights.name, metadata=metadata)
        ready.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--loss-weight", type=float, default=0.5)
    parser.add_argument("--anchor-scale", type=float, default=4.0)
    parser.add_argument("--confidence", type=float, default=0.75)
    args = parser.parse_args()
    initialize(
        args.source,
        args.target,
        loss_weight=args.loss_weight,
        anchor_scale=args.anchor_scale,
        confidence=args.confidence,
    )
