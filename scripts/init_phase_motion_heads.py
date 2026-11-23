"""Expand a spatial Q checkpoint with identical learned phase readouts."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

HEAD_KEYS = ("model.action_head.weight", "model.action_head.bias")
WEIGHTS = "model.safetensors"


def row_layout(config):
    from so101_diamond.macro_targets import MOTION_ROLE_COUNT
    from so101_diamond.motion_anchors import MotionAnchors
    from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
    from so101_diamond.turn_frame import TURN_FRAME_CLASSES, TURN_FRAME_RESIDUAL_SIZE

    if (
        not config.get("use_spatial_motions")
        or not config.get("use_motion_macros")
        or config.get("use_world_cardinal_placement_yaw")
        or config.get("use_learned_staging_goal")
    ):
        raise ValueError("Expected the original linear spatial Diamond ACT motion head")
    command = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
    if config.get("use_compression_anchors"):
        command += MotionAnchors.compression_anchor_count
    if config.get("use_held_placement_anchors"):
        command += MotionAnchors.held_placement_anchor_count
    suffix = (
        ("use_turn_frame_anchor", TURN_FRAME_CLASSES),
        ("use_turn_frame_residual", TURN_FRAME_RESIDUAL_SIZE),
        ("use_joint_target_head", JOINT_TARGET_SIZE),
    )
    auxiliary = sum(size for flag, size in suffix if config.get(flag))
    return command, MOTION_ROLE_COUNT, auxiliary


def expand_rows(tensor, command, roles):
    import torch

    logits = tensor.new_zeros((roles, *tensor.shape[1:]))
    return torch.cat([tensor[:command]] * roles + [logits, tensor[command:]])


def verify_affine_parity(original, expanded, command, roles):
    import torch
    from torch.nn.functional import linear

    features = torch.randn(16, original[0].shape[1], generator=torch.Generator().manual_seed(10))
    old = linear(features, *(tensor.float() for tensor in original))
    new = linear(features, *(tensor.float() for tensor in expanded))
    blocks = new[:, : command * roles].unflatten(-1, (roles, command))
    torch.testing.assert_close(blocks, old[:, None, :command].expand_as(blocks), rtol=1e-5, atol=2e-6)
    logits = new[:, command * roles : command * roles + roles]
    torch.testing.assert_close(logits, torch.zeros_like(logits), rtol=0, atol=0)
    torch.testing.assert_close(
        new[:, command * roles + roles :], old[:, command:], rtol=1e-5, atol=2e-6
    )


def publish_model(reference, destination, write_weights):
    """Atomically publish exact Q runtime config/processors and one expanded head."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    config = json.loads((reference / "config.json").read_text())
    config["use_phase_motion_heads"] = True
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as root:
        ready = Path(root) / "model"
        ready.mkdir()
        for kind in ("pre", "post"):
            if not (reference / f"policy_{kind}processor.json").is_file():
                raise ValueError(f"Exact Q {kind}processor config is missing")
            for file in reference.glob(f"policy_{kind}processor*"):
                shutil.copyfile(file, ready / file.name)
        (ready / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        write_weights(ready / WEIGHTS)
        ready.rename(destination)


def extend_head(source, target):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((source / "config.json").read_text())
    if config.get("type") != "diamond_act" or config.get("use_phase_motion_heads"):
        raise ValueError("Expected Q before phase motion head expansion")
    if source.resolve() in target.resolve().parents:
        raise ValueError("Put the warm checkpoint outside the source checkpoint")
    command, roles, auxiliary = row_layout(config)
    with safe_open(source / WEIGHTS, framework="pt", device="cpu") as model:
        metadata = model.metadata()
        tensors = {key: model.get_tensor(key) for key in model.keys()}
    original = [tensors[key] for key in HEAD_KEYS]
    rows = command + auxiliary
    if [tuple(tensor.shape) for tensor in original] != [(rows, config["dim_model"]), (rows,)]:
        raise ValueError(f"Expected the exact spatial head with {rows} rows")
    expanded = [expand_rows(tensor, command, roles) for tensor in original]
    for old, new in zip(original, expanded, strict=True):
        if not all(torch.equal(block, old[:command]) for block in new[: command * roles].split(command)):
            raise RuntimeError("The phase-specific command rows were not cloned exactly")
        if not torch.equal(new[command * roles + roles :], old[command:]):
            raise RuntimeError("Auxiliary motion rows changed during expansion")
    verify_affine_parity(original, expanded, command, roles)
    tensors.update(zip(HEAD_KEYS, expanded, strict=True))
    publish_model(source, target, lambda path: save_file(tensors, path, metadata=metadata))
    print(f"Phase head warm start verified: {rows} → {command * roles + roles + auxiliary} rows")


def verify_first_frame(source, warm, data, history_path, motion_path):
    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from so101_diamond.joint_history import HISTORY_AGES, JOINT_HISTORY
    from so101_diamond.learning import _load_act
    from so101_diamond.motion_context import HISTORY_COUNT, HISTORY_WIDTH, MOTION_HISTORY

    dataset = LeRobotDataset("local/diamond-phase-readout", root=data, video_backend="torchcodec")
    first = dataset[0]
    history = np.load(history_path, mmap_mode="r", allow_pickle=False)
    if first["index"].item() != 0 or history.shape != (len(dataset), len(HISTORY_AGES), 6):
        raise ValueError("Expected the first frame and aligned measured joint-history labels")
    with np.load(motion_path, allow_pickle=False) as motions:
        prehistory = motions["prehistory"]
        if (
            motions["start"][0] != 0
            or motions["episode_index"][0] != first["episode_index"].item()
            or prehistory.shape[1:] != (HISTORY_COUNT, HISTORY_WIDTH)
        ):
            raise ValueError("The first frame and initial executed-motion history do not match")
    batch = {
        "observation.state": first["observation.state"][None],
        JOINT_HISTORY: torch.from_numpy(history[0].copy())[None],
        MOTION_HISTORY: torch.from_numpy(prehistory[0].copy())[None],
    }
    for camera in ("overhead", "oblique"):
        key = f"observation.images.{camera}"
        frame = first[key]
        batch[key] = (frame.float().div(255) if frame.dtype == torch.uint8 else frame)[None]
    with torch.inference_mode():
        outputs = []
        for path in (source, warm):
            policy, preprocess, _ = _load_act(str(path), "cpu")
            outputs.append(policy.predict_motion_chunk_with_routing(
                preprocess({key: value.clone() for key, value in batch.items()}),
                with_joint_fallback=True,
            ))
            del policy, preprocess
    for old, new in zip(*outputs, strict=True):
        torch.testing.assert_close(new, old, rtol=1e-5, atol=2e-6)
    print("Q and warm phase-head outputs match on the first real RGB/joint frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--parity-dataset", type=Path)
    parser.add_argument("--parity-joint-history", type=Path)
    parser.add_argument("--parity-motions", type=Path)
    args = parser.parse_args()
    parity_inputs = (args.parity_dataset, args.parity_joint_history, args.parity_motions)
    if any(parity_inputs) and not all(parity_inputs):
        parser.error("Provide parity dataset, joint history, and motion labels together")
    extend_head(args.source, args.target)
    if args.parity_dataset:
        verify_first_frame(args.source, args.target, *parity_inputs)
