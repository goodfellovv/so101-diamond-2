"""Warm-start a spatial ACT checkpoint with identical phase motion heads."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def _expand_phase_rows(values, command_rows: int, roles: int, concatenate):
    command = values[:command_rows]
    gate = values.new_zeros((roles, *values.shape[1:]))
    # _select_phase_motion reads the command blocks and then the role logits.
    # split_turn_outputs removes the unchanged suffix before that selection.
    return concatenate([command] * roles + [gate, values[command_rows:]])


def extend_head(source: Path, target: Path) -> None:
    config = json.loads((source / "config.json").read_text())
    if (
        config.get("type") != "diamond_act"
        or not config.get("use_motion_macros")
        or not config.get("use_spatial_motions")
        or config.get("use_phase_motion_heads")
        or config.get("use_spatial_joint_fallback")
    ):
        raise ValueError("Expected a spatial Diamond ACT checkpoint eligible for phase heads")
    turn = config.get("use_turn_frame_anchor", False)
    residual = config.get("use_turn_frame_residual", False)
    if residual and not turn:
        raise ValueError("A turn residual requires turn-frame logits")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Checkpoint already exists at {target}")
    if source.resolve() in target.resolve().parents:
        raise ValueError("Place the target outside the source checkpoint")

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from so101_diamond.macro_targets import MOTION_ROLE_COUNT
    from so101_diamond.motion_anchors import MotionAnchors
    from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
    from so101_diamond.turn_frame import TURN_FRAME_CLASSES, TURN_FRAME_RESIDUAL_SIZE

    command_rows = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
    if config.get("use_compression_anchors"):
        command_rows += MotionAnchors.compression_anchor_count
    if config.get("use_held_placement_anchors"):
        command_rows += MotionAnchors.held_placement_anchor_count
    rows = command_rows + turn * TURN_FRAME_CLASSES + residual * TURN_FRAME_RESIDUAL_SIZE

    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {name: model.get_tensor(name) for name in model.keys()}
    weight_name, bias_name = "model.action_head.weight", "model.action_head.bias"
    weight, bias = tensors.get(weight_name), tensors.get(bias_name)
    if (
        weight is None
        or bias is None
        or weight.ndim != 2
        or weight.shape != (rows, config.get("dim_model", weight.shape[1]))
        or bias.shape != (rows,)
    ):
        raise ValueError(f"Expected a spatial action head with {rows} output rows")
    tensors[weight_name] = _expand_phase_rows(weight, command_rows, MOTION_ROLE_COUNT, torch.cat)
    tensors[bias_name] = _expand_phase_rows(bias, command_rows, MOTION_ROLE_COUNT, torch.cat)
    config["use_phase_motion_heads"] = True

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as temporary:
        staged = Path(temporary) / "checkpoint"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns(weights.name))
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, staged / weights.name, metadata=metadata)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        extend_head(args.source, args.target)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
