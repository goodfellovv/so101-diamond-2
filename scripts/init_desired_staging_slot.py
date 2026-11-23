"""Warm spatial ACT with zero-initialized explicit slot conditioning."""

import argparse
import json
import math
import shutil
from pathlib import Path

from so101_diamond.scene import CUBE_COUNT

SLOT_EMBEDDING = "desired_staging_slot_embedding.weight"
SLOT_ANCHOR_BIAS = "desired_staging_anchor_bias.weight"
SLOT_ACTIVE_TARGET = "desired_slot_active_target."
GEOMETRY_PROJECTION = "model.encoder_env_state_input_proj.weight"


def initialize(
    source: Path, target: Path, anchor_loss_weight: float = 0.0, *, active_target_bias: bool = False
) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = source.resolve(), target.resolve()
    if not 0 <= anchor_loss_weight < math.inf:
        raise ValueError("Anchor loss weight must be finite and nonnegative")
    if target.is_relative_to(source):
        raise ValueError("The warm checkpoint must be outside its source")
    config = json.loads((source / "config.json").read_text())
    if (
        config.get("type") != "diamond_act"
        or not config.get("use_spatial_motions")
        or config.get("use_desired_staging_slot")
        or config.get("desired_staging_anchor_loss_weight")
        or config.get("use_desired_slot_active_target")
    ):
        raise ValueError("Expected a spatial Diamond ACT without desired-slot conditioning")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}

    projection = tensors[GEOMETRY_PROJECTION]
    if SLOT_EMBEDDING in tensors or projection.ndim != 2 or projection.shape[1] < 1:
        raise ValueError("Unexpected spatial ACT geometry projection")
    tensors[SLOT_EMBEDDING] = projection.new_zeros((CUBE_COUNT, projection.shape[1]))
    config["use_desired_staging_slot"] = True
    if anchor_loss_weight:
        if SLOT_ANCHOR_BIAS in tensors:
            raise ValueError("Source checkpoint already has a staging anchor bias")
        tensors[SLOT_ANCHOR_BIAS] = projection.new_zeros((CUBE_COUNT, CUBE_COUNT))
        config["desired_staging_anchor_loss_weight"] = anchor_loss_weight
    if active_target_bias:
        from so101_diamond.slot_active_target import SlotActiveTargetBias

        if (
            not config.get("active_target_loss_weight")
            or "active_target.0.weight" not in tensors
            or any(key.startswith(SLOT_ACTIVE_TARGET) for key in tensors)
        ):
            raise ValueError("Expected the original supervised active-target head")
        tensors.update(
            {
                f"{SLOT_ACTIVE_TARGET}{key}": weight.to(projection.dtype)
                for key, weight in SlotActiveTargetBias().state_dict().items()
            }
        )
        config["use_desired_slot_active_target"] = True
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(weights.name))
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, target / weights.name, metadata=metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--anchor-loss-weight", type=float, default=0.0)
    parser.add_argument("--active-target-bias", action="store_true")
    args = parser.parse_args()
    initialize(
        args.source,
        args.target,
        args.anchor_loss_weight,
        active_target_bias=args.active_target_bias,
    )


if __name__ == "__main__":
    main()
