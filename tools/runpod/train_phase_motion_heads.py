"""Fit only the phase-specific motion readouts and learned role selector of Q."""

import argparse
import json
import os
import sys
from hashlib import file_digest
from pathlib import Path
from unittest.mock import patch

from init_phase_motion_heads import HEAD_KEYS, WEIGHTS, expand_rows, publish_model, row_layout
from record_training import main as record_training
from record_training import write_json


def check_tensors(q, keys, get_tensor, layout, *, warm=False):
    import torch

    command, roles, auxiliary = layout
    trainable_rows = command * roles + roles
    if set(keys) != set(q.keys()) or not set(HEAD_KEYS) <= set(keys):
        raise ValueError("Expected exactly the persistent Q tensor names")
    for key in keys:
        actual, original = get_tensor(key).detach().cpu(), q.get_tensor(key)
        expected = original
        if key in HEAD_KEYS:
            if actual.shape != (trainable_rows + auxiliary, *original.shape[1:]):
                raise ValueError(f"Unexpected phase-head tensor shape for {key}")
            if not actual.isfinite().all():
                raise ValueError(f"Nonfinite phase-head tensor {key}")
            if warm:
                expected = expand_rows(original, command, roles)
            else:
                actual, expected = actual[trainable_rows:], original[command:]
        if actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.equal(
            actual.reshape(-1).contiguous().view(torch.uint8),
            expected.reshape(-1).contiguous().view(torch.uint8),
        ):
            raise ValueError(f"Frozen or initialized Q tensor changed: {key}")


def freeze_readout(policy, trainable_rows):
    head = policy.model.action_head
    policy.requires_grad_(False)
    head.requires_grad_(True)
    if {name for name, param in policy.named_parameters() if param.requires_grad} != set(HEAD_KEYS):
        raise ValueError("Only the two expanded phase-head tensors may require gradients")

    def mask_suffix(gradient):
        gradient = gradient.clone()
        gradient[trainable_rows:] = 0
        return gradient

    for parameter in head.parameters():
        parameter.register_hook(mask_suffix)
    standard_train = policy.train

    def train(mode=True):
        standard_train(False)
        head.train(mode)
        return policy

    policy.train = train
    # An AdamW decay on the whole tensor would also change the frozen suffix.
    policy.get_optim_params = lambda: [{"params": list(head.parameters()), "weight_decay": 0.0}]
    policy.train()
    return head


def check_optimizer_state(path, head_shapes, trainable_rows):
    from safetensors import safe_open

    state = path / "training_state"
    groups = json.loads((state / "optimizer_param_groups.json").read_text())
    if len(groups) != 1 or groups[0]["params"] != [0, 1] or groups[0]["weight_decay"] != 0:
        raise ValueError("Expected a single two-parameter AdamW phase-head group without decay")
    expected = {f"state/{i}/{name}" for i in range(2) for name in ("step", "exp_avg", "exp_avg_sq")}
    with safe_open(state / "optimizer_state.safetensors", framework="pt", device="cpu") as moments:
        if set(moments.keys()) != expected:
            raise ValueError("Unexpected optimizer moments in the LeRobot checkpoint")
        for index, shape in enumerate(head_shapes):
            for name in ("exp_avg", "exp_avg_sq"):
                moment = moments.get_tensor(f"state/{index}/{name}")
                if moment.shape != shape or not moment.isfinite().all() or moment[trainable_rows:].any():
                    raise ValueError(f"Nonfinite, incompatible, or nonfrozen optimizer moment: {name}")
    completed = json.loads((state / "training_step.json").read_text())["step"]
    if completed != int(path.name) or not (state / "rng_state.safetensors").is_file():
        raise ValueError("Incomplete native LeRobot checkpoint state")
    return completed


def digest(path):
    with path.open("rb") as artifact:
        return file_digest(artifact, "sha256").hexdigest()


def checkpoint_hashes(path):
    files = (
        f"pretrained_model/{WEIGHTS}", "pretrained_model/train_config.json",
        "training_state/optimizer_state.safetensors", "training_state/optimizer_param_groups.json",
        "training_state/rng_state.safetensors", "training_state/training_step.json",
    )
    scheduler = "training_state/scheduler_state.json"
    if (path / scheduler).is_file():
        files += (scheduler,)
    return {name: digest(path / name) for name in files}


def train(run, reference, flags, resume):
    import torch
    from lerobot.scripts import lerobot_train
    from safetensors import safe_open

    from so101_diamond.modeling_diamond_act import DiamondACTPolicy

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The phase-head verification recipe uses one LeRobot process")
    q_config = json.loads((reference / "config.json").read_text())
    layout = row_layout(q_config)
    command, roles, auxiliary = layout
    phase_rows = command * roles + roles
    head_shapes = ((phase_rows + auxiliary, q_config["dim_model"]), (phase_rows + auxiliary,))
    receipt_path = run / "phase-motion-checkpoints.json"
    q_file = reference / WEIGHTS
    q_receipt = {"path": str(q_file.resolve()), "sha256": digest(q_file)}
    if resume is None:
        if receipt_path.exists():
            raise FileExistsError(receipt_path)
        report = {"base_weights": q_receipt, "layout": list(layout), "checkpoints": []}
    else:
        report = json.loads(receipt_path.read_text())
        last = report["checkpoints"][-1]
        if (
            report["base_weights"] != q_receipt
            or report["layout"] != list(layout)
            or resume.resolve() != (run / last["checkpoint"]).resolve()
            or flags
        ):
            raise ValueError("Resume the latest verified phase-head checkpoint without other flags")
        check_optimizer_state(resume, head_shapes, phase_rows)
        if checkpoint_hashes(resume) != last["sha256"]:
            raise ValueError("A verified phase-head checkpoint file changed before resume")
        if any(path.name.isdecimal() and int(path.name) > last["step"]
               for path in resume.parent.iterdir()):
            raise ValueError("A later checkpoint already exists in this run")
        flags = [f"--config_path={resume / 'pretrained_model/train_config.json'}", "--resume=true"]

    make_policy = lerobot_train.make_policy
    build_optimizer = lerobot_train.make_optimizer_and_scheduler
    update_last_checkpoint = lerobot_train.update_last_checkpoint
    head = None

    def install(*args, **kwargs):
        nonlocal head
        policy = make_policy(*args, **kwargs)
        if not isinstance(policy, DiamondACTPolicy) or not policy.config.use_phase_motion_heads:
            raise ValueError("Load the verified phase-expanded Diamond ACT checkpoint")
        state = policy.state_dict()
        with safe_open(q_file, framework="pt", device="cpu") as q:
            check_tensors(q, state.keys(), state.__getitem__, layout, warm=resume is None)
        head = freeze_readout(policy, phase_rows)
        return policy

    def optimizer(*args, **kwargs):
        result, scheduler = build_optimizer(*args, **kwargs)
        if (
            head is None
            or not isinstance(result, torch.optim.AdamW)
            or len(result.param_groups) != 1
            or result.param_groups[0]["weight_decay"] != 0
            or list(map(id, result.param_groups[0]["params"])) != list(map(id, head.parameters()))
        ):
            raise ValueError("Expected an AdamW optimizer for the masked phase head only")
        return result, scheduler

    def checkpoint_ready(path):
        path = path.resolve()
        if path.parent != run / "policy/checkpoints":
            raise ValueError("Use --output_dir=<run_dir>/policy")
        step = check_optimizer_state(path, head_shapes, phase_rows)
        weights = path / "pretrained_model" / WEIGHTS
        with (
            safe_open(q_file, framework="pt", device="cpu") as q,
            safe_open(weights, framework="pt", device="cpu") as learned,
        ):
            check_tensors(q, learned.keys(), learned.get_tensor, layout)
        hashes = checkpoint_hashes(path)
        deployment = path / "deployment_model"
        publish_model(reference, deployment, lambda target: os.link(weights, target))
        report["checkpoints"].append({
            "step": step,
            "checkpoint": str(path.relative_to(run)),
            "deployment_model": str(deployment.relative_to(run)),
            "sha256": hashes,
        })
        write_json(receipt_path, report)
        update_last_checkpoint(path)

    run.mkdir(parents=True, exist_ok=True)
    sys.argv[1:] = flags
    with (
        patch.object(lerobot_train, "make_policy", install),
        patch.object(lerobot_train, "make_optimizer_and_scheduler", optimizer),
        patch.object(lerobot_train, "update_last_checkpoint", checkpoint_ready),
    ):
        record_training(run, resume_from=resume)
    if not report["checkpoints"]:
        raise RuntimeError("Training ended without a verified phase-head checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("exact_q_dir", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    args, flags = parser.parse_known_args()
    if not flags and args.resume_checkpoint is None:
        parser.error("Include the LeRobot training flags or a verified resume checkpoint")
    train(args.run_dir.resolve(), args.exact_q_dir, flags, args.resume_checkpoint)
