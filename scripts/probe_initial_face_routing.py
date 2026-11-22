"""Probe a fixed ACT choice from published Q's initial RGB blue-face normals.

Use the same assembly arguments as the published profile and pass Q24 as
--down-checkpoint. Run --initial-only first to score one pose-head prediction
per reset without acting. Use new validation offsets for the full rollout.
"""

import argparse
import json
from contextlib import ExitStack
from itertools import cycle
from unittest.mock import patch

import numpy as np

from so101_diamond import macro_rollout
from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.learning import seeds
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, DiamondSim

VALIDATION_OFFSETS = {"grid": 61_000, "continuous": 62_000}
PHYSICAL_DOWN_DOT = -0.95


def _normal_dots(poses: np.ndarray) -> list[float] | None:
    if poses.shape != (CUBE_COUNT, POSE_SIZE) or not np.isfinite(poses).all():
        return None
    normals = np.cross(poses[:, 3:6], poses[:, 6:9])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1e-6) or not np.isfinite(lengths).all():
        return None
    return np.clip(normals[:, 2] / lengths, -1, 1).astype(float).tolist()


def _selection(observer, observations, args) -> dict:
    policy, preprocess = observer
    batch = macro_rollout._macro_inputs(preprocess, observations)
    estimates = macro_rollout._pose_estimates(policy._estimate_poses(batch), 1)[0]
    dots = _normal_dots(estimates)
    down = dots is not None and min(dots) <= args.down_dot
    return {
        "predicted_blue_down": down,
        "predicted_normal_z": dots,
        "selected_model_id": args.down_checkpoint if down else args.checkpoint,
        "selected_role": "blue-down" if down else "published",
    }


def _record_truth(sim: DiamondSim, selection: dict) -> dict:
    normals = sim.cube_rotations.as_matrix()[:, 2, 2].tolist()
    return selection | {
        "physical_normal_z": normals,
        "physical_blue_down": min(normals) <= PHYSICAL_DOWN_DOT,
    }


def _summary(episodes: list[dict], args) -> dict:
    diagnostics = [row["initial_face_routing"] for row in episodes]
    return {
        "observer_id": args.checkpoint,
        "blue_down_model_id": args.down_checkpoint,
        "predicted_down_dot": args.down_dot,
        "physical_down_dot": PHYSICAL_DOWN_DOT,
        "split": args.split,
        "seed_offset": args.seed_offset,
        "true_positive": sum(
            d["physical_blue_down"] and d["predicted_blue_down"] for d in diagnostics
        ),
        "false_negative": sum(
            d["physical_blue_down"] and not d["predicted_blue_down"] for d in diagnostics
        ),
        "false_positive": sum(
            not d["physical_blue_down"] and d["predicted_blue_down"] for d in diagnostics
        ),
        "true_negative": sum(
            not d["physical_blue_down"] and not d["predicted_blue_down"] for d in diagnostics
        ),
        "unavailable": sum(d["predicted_normal_z"] is None for d in diagnostics),
    }


def _initial_only(args) -> None:
    import torch

    policy, preprocess, _ = macro_rollout._load_act(args.checkpoint, args.device)
    policy.eval()
    config = policy.config
    if not hasattr(policy, "_estimate_poses") or config.use_pose_memory:
        raise ValueError("The initial observer requires an RGB pose head without pose memory")
    groups = FACE_NAMES if args.group == "mixed" else (args.group,)
    candidates = seeds(args.split, args.seed_offset, args.episodes)
    episodes = []
    with DiamondSim() as sim, torch.inference_mode():
        for seed, group in zip(candidates, cycle(groups), strict=False):
            sim.reset(seed, group, domain=args.domain)
            rollout = macro_rollout._MacroRollout(
                sim,
                seed,
                group,
                1,
                config.use_joint_history,
                args.objective,
                config.use_motion_history,
                spatial=config.use_spatial_motions,
            )
            diagnostic = _selection((policy, preprocess), [rollout.observe()], args)
            episodes.append(
                {
                    "seed": seed,
                    "group": group,
                    "domain": args.domain,
                    "arm_profile": sim.layout.arm_profile,
                    "initial_face_routing": _record_truth(sim, diagnostic),
                }
            )
    summary = _summary(episodes, args)
    report = {
        "objective": "initial-blue-face",
        "domain": args.domain,
        "summary": summary,
        "episodes": episodes,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary))


def _run(args) -> None:
    native_load = macro_rollout._load_act
    native_route = macro_rollout._predict_assembly_handoff
    native_evaluate = macro_rollout.evaluate_macro
    observer = None
    alternate = None
    by_seed = {}

    def load(checkpoint, device):
        nonlocal observer, alternate
        policy, preprocess, postprocess = native_load(checkpoint, device)
        if observer is None and checkpoint == args.checkpoint:
            alternative, alt_preprocess, _ = native_load(args.down_checkpoint, device)
            macro_rollout._validate_staged_policy(policy, alternative, label="initial blue-down")
            if (
                not hasattr(policy, "_estimate_poses")
                or policy.config.use_pose_memory
                or policy.config.use_learned_query_boundaries
                != alternative.config.use_learned_query_boundaries
                or args.motions_per_query > alternative.config.chunk_size
            ):
                raise ValueError("Primary checkpoints must use matching motion controls")
            policy.eval()
            observer, alternate = (policy, preprocess), (alternative, alt_preprocess)
        return policy, preprocess, postprocess

    def route(rollout, observations, primary, *controls, **options):
        if rollout.seed not in by_seed:
            if rollout.steps != 0 or observer is None:
                raise RuntimeError("Initial face selection must run before the first servo command")
            diagnostic = _selection(observer, observations, args)
            by_seed[rollout.seed] = _record_truth(rollout.sim, diagnostic)
        selected = alternate if by_seed[rollout.seed]["predicted_blue_down"] else primary
        return native_route(rollout, observations, selected, *controls, **options)

    def evaluate(*positional, **options):
        report = native_evaluate(*positional, **options)
        episodes = report["episodes"]
        if len(episodes) != len(by_seed) or {row["seed"] for row in episodes} != by_seed.keys():
            raise RuntimeError("Expected one initial face selection per evaluated seed")
        for row in episodes:
            row["initial_face_routing"] = by_seed[row["seed"]]
        report["initial_face_routing"] = _summary(episodes, args)
        return report

    with ExitStack() as changes:
        changes.enter_context(patch.object(macro_rollout, "_load_act", load))
        changes.enter_context(patch.object(macro_rollout, "_predict_assembly_handoff", route))
        changes.enter_context(patch.object(macro_rollout, "evaluate_macro", evaluate))
        macro_rollout.run_cli(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.add_argument("--down-checkpoint", required=True)
    parser.add_argument("--down-dot", type=float, default=-0.8)
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    if args.objective != "assembly" or args.batch_size != 1:
        parser.error("Use single-episode assembly for the initial face probe")
    if not -1 <= args.down_dot < 0:
        parser.error("--down-dot must be between -1 and 0")
    if args.split is None:
        args.split = "validation"
    if args.seed_offset is None:
        args.seed_offset = VALIDATION_OFFSETS[args.domain]
    if args.initial_only:
        _initial_only(args)
    else:
        if not (args.assembly_recovery_checkpoint or args.late_assembly_checkpoint):
            parser.error("Supply the assembly specialists used by the B1 control")
        _run(args)


if __name__ == "__main__":
    main()
