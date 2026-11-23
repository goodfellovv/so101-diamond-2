"""Run standard LeRobot training with only the learned staging-goal projection unfrozen."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from record_training import main as record_training
from record_training import write_json
from safetensors import safe_open

from so101_diamond.macro_targets import MACRO_STAGING_GOAL
from so101_diamond.staging_goal import (
    STAGING_GOAL_CLASSES,
    STAGING_GOAL_NONE,
    STAGING_GOAL_NONE_BIAS,
    StagingGoalProjection,
)

HEAD = "model.action_head"
GOAL_KEYS = {f"{HEAD}.goal.{key}" for key in ("weight", "bias")}
WEIGHTS = "model.safetensors"


def byte_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left = left.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    right = right.detach().cpu().reshape(-1).contiguous().view(torch.uint8)
    return torch.equal(left, right)


def original_tensors(reference, keys, get_tensor):
    renamed = {f"{HEAD}.{key}": f"{HEAD}.motion.{key}" for key in ("weight", "bias")}
    mapping = {key: renamed.get(key, key) for key in reference.keys()}
    if not renamed.keys() <= mapping.keys() or set(keys) != set(mapping.values()) | GOAL_KEYS:
        raise RuntimeError("Expected all original Q tensors and exactly two added goal tensors")
    for original, current in mapping.items():
        if not byte_equal(reference.get_tensor(original), get_tensor(current)):
            raise RuntimeError(f"Frozen Q tensor changed: {original}")
    return len(mapping)


def freeze_policy(policy):
    config = policy.config
    head = policy.model.action_head
    if (
        not config.use_learned_staging_goal
        or config.use_desired_staging_slot
        or config.staging_goal_anchor_scale != 4.0
        or config.staging_goal_confidence != 0.75
        or not isinstance(head, StagingGoalProjection)
    ):
        raise ValueError(
            "Expected initialized learned-goal ACT with canonical scale 4 and gate .75"
        )
    goal = head.goal
    bias = torch.zeros_like(goal.bias)
    bias[STAGING_GOAL_NONE] = STAGING_GOAL_NONE_BIAS
    if not byte_equal(goal.weight, torch.zeros_like(goal.weight)) or not byte_equal(
        goal.bias, bias
    ):
        raise ValueError("Start with a fresh learned-goal extension of exact Q")
    policy.requires_grad_(False)
    goal.requires_grad_(True)
    original_train = policy.train

    def train(mode=True):
        original_train(False)
        goal.train(mode)
        return policy

    policy.train = train
    policy.get_optim_params = lambda: [{"params": list(goal.parameters())}]
    policy.train()
    actual = {name for name, tensor in policy.named_parameters() if tensor.requires_grad}
    if actual != GOAL_KEYS:
        raise RuntimeError(f"Unexpected trainable tensors: {sorted(actual)}")
    return goal


def buffer_snapshot(policy, persistent_keys):
    return {
        name: buffer.detach().cpu().clone()
        for name, buffer in policy.named_buffers()
        if name not in persistent_keys
    }


def verify_buffers(policy, initial, persistent_keys):
    current = buffer_snapshot(policy, persistent_keys)
    if current.keys() != initial.keys():
        raise RuntimeError("Frozen nonpersistent buffer set changed")
    for name, buffer in current.items():
        if not byte_equal(buffer, initial[name]):
            raise RuntimeError(f"Frozen nonpersistent buffer changed: {name}")


def deployment_model(reference, weights, destination, config):
    baseline = json.loads((reference / "config.json").read_text())
    if baseline.get("type") != "diamond_act" or baseline.get("use_learned_staging_goal"):
        raise ValueError("Deployment requires the exact Q config before adding the goal head")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        if not (reference / name).is_file():
            raise ValueError(f"Exact Q processor missing: {reference / name}")
    baseline.update(
        use_learned_staging_goal=True,
        staging_goal_anchor_scale=config.staging_goal_anchor_scale,
        staging_goal_confidence=config.staging_goal_confidence,
        staging_goal_loss_weight=config.staging_goal_loss_weight,
    )
    with TemporaryDirectory(dir=destination.parent) as work:
        ready = Path(work) / "model"
        ready.mkdir()
        os.link(weights, ready / WEIGHTS)
        for artifact in sorted(reference.glob("policy_*processor*")):
            shutil.copyfile(artifact, ready / artifact.name)
        write_json(ready / "config.json", baseline)
        ready.rename(destination)


def staged_labels(report_path, goal_path):
    report = json.loads(report_path.read_text())
    if (
        hashlib.sha256(Path(goal_path).read_bytes()).hexdigest()
        != report["sha256"]["staging_goal_npz"]
    ):
        raise ValueError("Placement report does not match the staging-goal sidecar")
    with np.load(goal_path, allow_pickle=False) as source:
        goals = source["staging_goal"]
        starts, episodes = source["start"], source["episode_index"]
        stages = np.full_like(goals, -1)
        for span in report["placements"]:
            first, slot, stage = (span[key] for key in ("first_macro", "slot", "staged_count"))
            approach = slice(first, first + 2)
            if (
                not 0 <= first < len(goals) - 1
                or not 0 <= slot < STAGING_GOAL_NONE
                or not 0 <= stage < STAGING_GOAL_NONE
                or starts[first] != span["start_frame"]
                or not (episodes[approach] == span["episode_index"]).all()
                or not (goals[approach] == slot).all()
                or not (stages[approach] == -1).all()
            ):
                raise ValueError("Staged-count report has an invalid or duplicate macro span")
            stages[approach] = stage
    if not np.array_equal(stages >= 0, (goals >= 0) & (goals < STAGING_GOAL_NONE)):
        raise ValueError("Staged-count report does not cover every supervised placement macro")
    return stages


class GoalCounts:
    def __init__(self):
        self.counts = None
        self.stages = None
        self.groups = ["all_proposed_macros", "first_macro"]

    @torch.no_grad()
    def update(self, logits, labels, weight):
        classes = torch.arange(STAGING_GOAL_CLASSES, device=labels.device)
        supported = (weight[..., None] > 0) & (labels[..., None] == classes)
        predicted = logits.argmax(-1, keepdim=True)
        conditional = logits[..., :STAGING_GOAL_NONE].argmax(-1, keepdim=True)
        confidence = logits.float().softmax(-1).amax(-1, keepdim=True)
        correct = supported & (predicted == classes)
        counts = torch.stack(
            (
                supported,
                correct,
                supported & (conditional == classes),
                correct & (confidence >= 0.75),
            ),
            dim=-1,
        )
        totals = [counts.sum((0, 1)), counts[:, 0].sum(0)]
        if self.stages is not None:
            for stage in range(STAGING_GOAL_NONE):
                in_stage = counts & (self.stages == stage)[..., None, None]
                totals.extend((in_stage.sum((0, 1)), in_stage[:, 0].sum(0)))
        if self.stages is not None and self.counts is None:
            self.groups.extend(
                f"staged_{stage}/{horizon}"
                for stage in range(STAGING_GOAL_NONE)
                for horizon in ("all_proposed_macros", "first_macro")
            )
        counts = torch.stack(totals)
        if self.counts is None:
            self.counts = counts
        else:
            self.counts += counts

    def report(self):
        if self.counts is None:
            return {}
        report = {}
        for horizon, class_counts in zip(self.groups, self.counts.tolist(), strict=True):
            report[horizon] = {}
            for index, (support, correct, conditional, confident) in enumerate(class_counts):
                slot = index < STAGING_GOAL_NONE
                report[horizon][str(index) if slot else "no_goal"] = {
                    "support": support,
                    "correct_5_class": correct,
                    "accuracy_5_class": correct / support if support else None,
                    "correct_slot_conditional": conditional if slot else None,
                    "accuracy_slot_conditional": conditional / support
                    if slot and support
                    else None,
                    "correct_class_confidence_ge_075": confident,
                }
        return report


def train(output: Path, reference: Path, goal_report: Path | None = None):
    from lerobot.scripts import lerobot_train

    from so101_diamond import modeling_diamond_act as model

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The frozen-goal verification launcher uses a single LeRobot process")
    output.mkdir(parents=True, exist_ok=True)
    check_report = output / "goal-head-training.json"
    if check_report.exists():
        raise ValueError(f"Use a new run directory: {output}")
    make_policy = lerobot_train.make_policy
    make_processors = lerobot_train.make_pre_post_processors
    make_optimizer = lerobot_train.make_optimizer_and_scheduler
    update_last = lerobot_train.update_last_checkpoint
    goal_loss = model.staging_goal_loss
    counts = GoalCounts()
    report = {"reference": str(reference.resolve()), "checkpoints": []}
    policy = goal = initial_buffers = persistent_keys = None

    def install(*args, **kwargs):
        nonlocal policy, goal, initial_buffers, persistent_keys
        policy = make_policy(*args, **kwargs)
        if not isinstance(policy, model.DiamondACTPolicy):
            raise ValueError("The frozen-goal launcher requires Diamond ACT")
        state = policy.state_dict()
        with safe_open(reference / WEIGHTS, framework="pt", device="cpu") as q:
            report["verified_original_persistent_tensors_at_start"] = original_tensors(
                q, state, state.__getitem__
            )
        persistent_keys = set(state)
        initial_buffers = buffer_snapshot(policy, persistent_keys)
        report["verified_nonpersistent_buffer_names"] = sorted(initial_buffers)
        goal = freeze_policy(policy)
        return policy

    def align_stage_metrics(*args, **kwargs):
        preprocessor, postprocessor = make_processors(*args, **kwargs)
        if goal_report is None:
            return preprocessor, postprocessor
        goal_path = kwargs["policy_cfg"].staging_goal_labels_path
        if not goal_path:
            raise ValueError("Staged-count metrics require the existing staging-goal sidecar")
        stages = staged_labels(goal_report, goal_path)
        motions = preprocessor.to_transition.keywords["motion_targets"]
        motion_loss = policy._motion_loss

        def count_by_stage(batch, poses):
            indices = batch["index"].reshape(-1).to(device="cpu", dtype=torch.long)
            counts.stages = motions.staging_goal_targets(indices, stages).to(
                batch[MACRO_STAGING_GOAL].device
            )
            try:
                return motion_loss(batch, poses)
            finally:
                counts.stages = None

        policy._motion_loss = count_by_stage
        report["verified_placement_report"] = str(goal_report.resolve())
        return preprocessor, postprocessor

    def enforce_optimizer(*args, **kwargs):
        optimizer, scheduler = make_optimizer(*args, **kwargs)
        params = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if goal is None or params != {id(p) for p in goal.parameters()}:
            raise RuntimeError("The LeRobot optimizer must contain the goal projection only")
        report["optimizer_learning_rates"] = [group["lr"] for group in optimizer.param_groups]
        if not all(math.isfinite(lr) and lr > 0 for lr in report["optimizer_learning_rates"]):
            raise ValueError("Expected a finite, positive goal learning rate")
        write_json(check_report, report)
        return optimizer, scheduler

    def count_targets(logits, labels, weight):
        result = goal_loss(logits, labels, weight)
        if goal is not None and goal.training:
            counts.update(logits, labels, weight)
        return result

    def verify_checkpoint(path):
        saved = path / "pretrained_model" / WEIGHTS
        with (
            safe_open(reference / WEIGHTS, framework="pt", device="cpu") as q,
            safe_open(saved, framework="pt", device="cpu") as candidate,
        ):
            matched = original_tensors(q, candidate.keys(), candidate.get_tensor)
            if not all(candidate.get_tensor(key).isfinite().all() for key in GOAL_KEYS):
                raise RuntimeError(f"Nonfinite learned goal tensor in {saved}")
        verify_buffers(policy, initial_buffers, persistent_keys)
        deploy = path / "deployment_model"
        deployment_model(reference, saved, deploy, policy.config)
        report["checkpoints"].append(
            {
                "step": int(path.name),
                "deployment_model": str(deploy.relative_to(output)),
                "original_persistent_tensors_bit_exact": matched,
                "original_nonpersistent_buffers_bit_exact": len(initial_buffers),
                "cumulative_training_goal_metrics": counts.report(),
            }
        )
        write_json(check_report, report)
        update_last(path)

    with (
        patch.object(lerobot_train, "make_policy", install),
        patch.object(lerobot_train, "make_pre_post_processors", align_stage_metrics),
        patch.object(lerobot_train, "make_optimizer_and_scheduler", enforce_optimizer),
        patch.object(lerobot_train, "update_last_checkpoint", verify_checkpoint),
        patch.object(model, "staging_goal_loss", count_targets),
    ):
        record_training(output)
    if not report["checkpoints"]:
        raise RuntimeError("Training ended without a verified safetensors checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("exact_q_dir", type=Path)
    parser.add_argument("--verified-goal-report", type=Path)
    args, lerobot_flags = parser.parse_known_args()
    if not lerobot_flags:
        parser.error("Include the native LeRobot training flags")
    sys.argv[1:] = lerobot_flags
    train(args.run_dir, args.exact_q_dir, args.verified_goal_report)
