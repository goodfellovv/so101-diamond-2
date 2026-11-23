"""Warm-start one native Q output layer with retained-placement supervision."""

import argparse
import json
import shutil
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from index_retained_stage_progress import (
    EPISODES,
    FRAMES,
    POOL_MANIFEST_SHA,
    SCHEMA,
    SELECTOR,
    SOURCE_ORDER_SHA,
    digest,
)
from lerobot.lerobot_types import TransitionKey
from record_training import main as record_training
from record_training import write_json
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from so101_diamond.macro_targets import RETAINED_STAGE_PROGRESS, MacroTargets
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE

CHECKPOINTS = (6000, 12000, 18000, 24000)
HEAD_WEIGHT = "model.action_head.weight"
HEAD_BIAS = "model.action_head.bias"
HEAD_KEYS = {HEAD_WEIGHT, HEAD_BIAS}
Q_SHA256 = "21c3c190a99fe017c077d6f44bb87fe4484e808336d11b5294c9a9461e998a57"
COMMAND_ROWS = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
LEARNED_ROWS = (0, 1, 2, *range(8, COMMAND_ROWS))
MAX_CHECKPOINT_BYTES = 96_000_000


class RetainedObjective:
    """Give each valid command exactly one owner with separate loss normalization."""

    def __init__(self, head):
        head.register_buffer("retained_q_weight", head.weight.detach().clone(), persistent=False)
        head.register_buffer("retained_q_bias", head.bias.detach().clone(), persistent=False)
        self.reference = None
        head.register_forward_hook(self.capture)

    def capture(self, head, inputs, _output):
        if self.reference is not None:
            raise RuntimeError("Unconsumed Q readout from a previous ACT forward")
        with torch.no_grad():
            self.reference = F.linear(
                inputs[0].detach(), head.retained_q_weight, head.retained_q_bias
            )

    def __call__(self, output, weights, stages):
        reference, self.reference = self.reference, None
        if reference is None or reference.shape != output.shape or stages.shape != weights.shape:
            raise ValueError(
                "Expected aligned native Q outputs, valid weights and retained-stage targets"
            )
        expert = stages > 0
        expert_weight = weights * expert
        anchor_weight = weights * ~expert
        difference = (
            (output[..., LEARNED_ROWS].float() - reference[..., LEARNED_ROWS].float())
            .abs()
            .mean(-1)
        )
        total = anchor_weight.sum()
        anchor = (difference * anchor_weight).sum() / torch.where(total > 0, total, 1.0)
        anchor_selected = anchor_weight > 0
        unweighted = (difference * anchor_selected).sum() / anchor_selected.sum().clamp_min(1)
        active = weights > 0
        counts = (
            torch.stack([((stages == stage) & active).sum() for stage in (0, 1, 2, 3)])
            .detach()
            .tolist()
        )
        masses = (
            torch.stack([(weights * (stages == stage)).sum() for stage in (0, 1, 2, 3)])
            .detach()
            .tolist()
        )
        stats = {
            "retained_q_anchor_loss": anchor.detach().item(),
            "retained_q_anchor_unweighted_loss": unweighted.detach().item(),
            "retained_q_rows": counts[0],
            "retained_q_mass": masses[0],
        }
        stats.update({f"retained_expert_stage{stage}_rows": counts[stage] for stage in (1, 2, 3)})
        stats.update({f"retained_expert_stage{stage}_mass": masses[stage] for stage in (1, 2, 3)})
        return expert_weight, anchor, stats


def trainable_axis(head):
    allowed = torch.zeros(head.out_features, device=head.weight.device, dtype=torch.bool)
    allowed[list(LEARNED_ROWS)] = True
    return allowed


def freeze_native_q(policy):
    config = policy.config
    if (
        not all(
            getattr(config, name)
            for name in (
                "use_motion_macros",
                "use_motion_history",
                "use_spatial_motions",
                "use_joint_target_head",
                "use_learned_query_boundaries",
                "use_grasp_frame_anchor",
            )
        )
        or any(
            getattr(config, name, False)
            for name in (
                "use_phase_motion_heads",
                "use_turn_frame_anchor",
                "use_repair_pickup_cue",
                "use_world_cardinal_placement_yaw",
                "use_held_placement_anchors",
                "use_held_placement_yaw_anchor",
                "use_compression_anchors",
            )
        )
        or getattr(config, "active_target_teacher_probability", None) not in (None, 0.0)
        or policy.motion_anchors is None
    ):
        raise ValueError("Expected the sealed joint-fallback native spatial Q configuration")
    head = policy.model.action_head
    if (
        not isinstance(head, nn.Linear)
        or head.bias is None
        or head.out_features != COMMAND_ROWS + JOINT_TARGET_SIZE
    ):
        raise ValueError("Native Q action-head layout differs")
    policy.requires_grad_(False)
    head.requires_grad_(True)
    if {
        name for name, parameter in policy.named_parameters() if parameter.requires_grad
    } != HEAD_KEYS:
        raise ValueError("Only the weight and bias of native Q's action head may train")
    allowed = trainable_axis(head)
    head.weight.register_hook(lambda gradient: gradient * allowed.to(gradient.device)[:, None])
    head.bias.register_hook(lambda gradient: gradient * allowed.to(gradient.device))
    standard_train = policy.train

    def train(mode=True):
        standard_train(False)
        head.train(mode)
        return policy

    policy.train = train
    policy.get_optim_params = lambda: [{"params": list(head.parameters()), "weight_decay": 0.0}]
    policy._retained_progress_objective = RetainedObjective(head)
    policy.train()


def add_selector(preprocessor, stages):
    convert = preprocessor.to_transition
    targets = convert.keywords.get("motion_targets") if isinstance(convert, partial) else None
    if not isinstance(targets, MacroTargets) or len(targets.start) != len(stages):
        raise ValueError("Native preprocessor is missing the verified, aligned MacroTargets")
    if targets.command_multipliers is not None or targets.replan_boundaries is not None:
        raise ValueError(
            "Retained-stage training requires sole ownership of motion weight modifiers"
        )

    def to_transition(batch):
        transition = convert(batch)
        index = batch["index"].reshape(-1).to(device="cpu", dtype=torch.long).numpy()
        _, rows, valid = targets._motion_rows(index)
        annotations = np.where(valid, stages[rows], 0)
        transition[TransitionKey.COMPLEMENTARY_DATA][RETAINED_STAGE_PROGRESS] = torch.from_numpy(
            annotations
        )
        return transition

    preprocessor.to_transition = to_transition


def check_weights(reference, candidate):
    with (
        safe_open(reference, framework="pt", device="cpu") as old,
        safe_open(candidate, framework="pt", device="cpu") as new,
    ):
        if set(old.keys()) != set(new.keys()) or not HEAD_KEYS <= set(old.keys()):
            raise ValueError("Native checkpoint tensor keys differ")
        changed = False
        for name in old.keys():
            expected, actual = old.get_tensor(name), new.get_tensor(name)
            if expected.shape != actual.shape or expected.dtype != actual.dtype:
                raise ValueError(f"Checkpoint tensor layout differs at {name}")
            if name in HEAD_KEYS:
                if not torch.isfinite(actual).all():
                    raise ValueError(f"Nonfinite learned row at {name}")
                mask = torch.ones(len(expected), dtype=torch.bool)
                mask[list(LEARNED_ROWS)] = False
                changed |= not torch.equal(expected[~mask], actual[~mask])
                expected, actual = expected[mask], actual[mask]
            if not torch.equal(
                expected.flatten().view(torch.uint8), actual.flatten().view(torch.uint8)
            ):
                raise ValueError(f"Frozen native Q parameters differ at {name}")
        if not changed:
            raise ValueError("No native Q projection rows changed during the fit")


def read_selector(selector, prepared):
    receipt = json.loads((selector / "receipt.json").read_text())
    if (
        receipt["schema"] != SCHEMA
        or receipt["split"] != "train"
        or receipt["official_score_eligible"]
        or (receipt["episodes"], receipt["frames"]) != (EPISODES, FRAMES)
        or receipt["source_order_sha256"] != SOURCE_ORDER_SHA
        or receipt["pooled_manifest_sha256"] != POOL_MANIFEST_SHA
    ):
        raise ValueError("Selector is not for the pinned pooled training set")
    selectors = selector / SELECTOR
    if digest(selectors) != receipt["selector_sha256"]:
        raise ValueError("Retained-stage labels differ from the selector receipt")
    stages = np.load(selectors, mmap_mode="r", allow_pickle=False)
    if (
        stages.shape != (receipt["macro_rows"],)
        or stages.dtype != np.uint8
        or set(np.unique(stages)) != {0, 1, 2, 3}
    ):
        raise ValueError("Expected one command owner label per native motion")
    for name in (
        "labels/motions.npz",
        "labels/active-phases.npy",
        "labels/joint-history.npy",
        "training-seeds.json",
    ):
        if digest(prepared / name) != receipt["sources"][name]:
            raise ValueError(f"Training sidecar changed after selection: {name}")
    for name in ("meta/info.json", "meta/stats.json"):
        if digest(prepared / "dataset" / name) != receipt["sources"][name]:
            raise ValueError(f"Dataset metadata changed after selection: {name}")
    return stages, receipt


def train_native(args):
    from lerobot.scripts import lerobot_train

    from so101_diamond import configuration_diamond_act  # noqa: F401

    run, q, prepared = (p.absolute() for p in (args.run, args.warm_q, args.prepared))
    run.mkdir(parents=True, exist_ok=True)
    if any(
        (run / name).exists()
        for name in (
            "policy",
            "schedule.json",
            "loss.json",
            "checkpoints.json",
            "train-loss.csv",
        )
    ):
        raise ValueError("Expected a new training output directory")
    if shutil.disk_usage(run).free < len(CHECKPOINTS) * MAX_CHECKPOINT_BYTES + 100_000_000:
        raise ValueError("Insufficient disk space for the four bounded native checkpoints")
    q_weights = q / "model.safetensors"
    if digest(q_weights) != Q_SHA256:
        raise ValueError("Warm actor is not the exact B1 native Q checkpoint")
    stages, receipt = read_selector(args.selector, prepared)
    training_labels = prepared / "labels"
    write_json(
        run / "schedule.json",
        {
            "steps": CHECKPOINTS[-1],
            "save_steps": list(CHECKPOINTS),
            "save_frequency": CHECKPOINTS[0],
            "batch_size": 16,
            "seed": args.seed,
            "log_frequency": 100,
            "episodes": receipt["episodes"],
            "frames": receipt["frames"],
            "source_families": receipt["source_families"],
            "nominal_frame_epochs": CHECKPOINTS[-1] * 16 / receipt["frames"],
            "selector_sha256": receipt["selector_sha256"],
            "q_sha256": Q_SHA256,
            "max_checkpoint_bytes": MAX_CHECKPOINT_BYTES,
            "stage_domain": receipt["by_stage_domain"],
        },
    )
    make_policy = lerobot_train.make_policy
    make_processors = lerobot_train.make_pre_post_processors
    checkpoint_steps = []

    def make_fit_policy(*positional, **named):
        policy = make_policy(*positional, **named)
        with safe_open(q_weights, framework="pt", device="cpu") as frozen:
            state = policy.state_dict()
            if set(state) != set(frozen.keys()):
                raise ValueError("Native Q warm-start tensor keys differ")
            for name, value in state.items():
                expected = frozen.get_tensor(name)
                actual = value.detach().cpu()
                if (
                    actual.dtype != expected.dtype
                    or actual.shape != expected.shape
                    or not torch.equal(actual, expected)
                ):
                    raise ValueError(f"Warm Q tensor differs at {name}")
        freeze_native_q(policy)
        return policy

    def make_fit_processors(*positional, **named):
        preprocessor, postprocessor = make_processors(*positional, **named)
        add_selector(preprocessor, stages)
        return preprocessor, postprocessor

    def checkpoint(path, step):
        if tuple((*checkpoint_steps, step)) != CHECKPOINTS[: len(checkpoint_steps) + 1]:
            raise ValueError(f"Unexpected retained-stage checkpoint step {step}")
        size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
        if size > MAX_CHECKPOINT_BYTES:
            raise ValueError(f"Retained-stage checkpoint exceeds its disk budget: {size}")
        check_weights(q_weights, path / "pretrained_model/model.safetensors")
        checkpoint_steps.append(step)

    flags = [
        f"--config_path={args.config.absolute()}",
        f"--dataset.root={prepared / 'dataset'}",
        "--dataset.video_backend=torchcodec",
        "--dataset.image_transforms.enable=false",
        f"--policy.path={q}",
        f"--policy.motion_labels_path={training_labels / 'motions.npz'}",
        f"--policy.joint_history_path={training_labels / 'joint-history.npy'}",
        f"--policy.active_phase_labels_path={training_labels / 'active-phases.npy'}",
        "--policy.freeze_pose_and_target=true",
        "--policy.optimizer_lr=0.00003",
        "--policy.optimizer_weight_decay=0.0",
        "--policy.push_to_hub=false",
        "--accelerator.mixed_precision=bf16",
        f"--output_dir={run / 'policy'}",
        f"--steps={CHECKPOINTS[-1]}",
        f"--save_freq={CHECKPOINTS[0]}",
        "--log_freq=100",
        "--batch_size=16",
        "--num_workers=2",
        f"--seed={args.seed}",
        "--env_eval_freq=0",
    ]
    original_argv = sys.argv
    lerobot_train.make_policy, lerobot_train.make_pre_post_processors = (
        make_fit_policy,
        make_fit_processors,
    )
    sys.argv = [original_argv[0], *flags]
    try:
        record_training(run, loss_csv=run / "train-loss.csv", checkpoint_validator=checkpoint)
    finally:
        sys.argv = original_argv
        lerobot_train.make_policy, lerobot_train.make_pre_post_processors = (
            make_policy,
            make_processors,
        )
    if tuple(checkpoint_steps) != CHECKPOINTS:
        raise ValueError("Retained-stage fit did not seal all four expected checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("warm_q", type=Path)
    parser.add_argument("selector", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2339)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/pose_act_waypoint.json",
    )
    train_native(parser.parse_args())


if __name__ == "__main__":
    main()
