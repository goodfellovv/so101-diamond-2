"""Try discrete learned cube intents for ambiguous ACT grasp predictions.

Run both programs with the same frozen weights and reset seeds. Set `primary`
to the published Q or a compatible fine-tuned Q. With `bundle` pointing to the
published bundle, evaluate one domain with:

    args=("$primary" --device cuda --batch-size 1 --domain "$domain" --group mixed
        --objective assembly --split validation --seed-offset 19000 --episodes 12
        --max-steps 3600 --motions-per-query 6
        --staged-checkpoint "$bundle/compression" --staged-motions-per-query 3
        --staged-yaw-tolerance-deg 30 --staged-release-gate required
        --recover-gripper --recover-upward-line
        --assembly-recovery-checkpoint "$bundle/recovery"
        --assembly-recovery-motions-per-query 3 --assembly-recovery-before-first-stage
        --late-assembly-checkpoint "$bundle/final-correction" --late-assembly-motions-per-query 3)
    python -c 'from so101_diamond.cli import main; main()' evaluate-motion \
        "${args[@]}" --report "$domain-control.json"
    python scripts/probe_coherent_grasp.py "${args[@]}" --grasp-logit-gap 1.0 \
        --report "$domain-probe.json"

Set PYTHONPATH to this checkout's src directory. The probe counts proposals.
A specialist can still take control of a query.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from math import exp, isfinite, log
from unittest.mock import patch


def _ambiguous_cubes(logits, cube_count, maximum_gap):
    if len(logits) != cube_count + 1 or not all(map(isfinite, logits)):
        return ()
    first, second = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:2]
    if second >= cube_count or first >= cube_count or logits[first] - logits[second] > maximum_gap:
        return ()
    return first, second


def _log_probability(logits, index):
    top = max(logits)
    return logits[index] - top - log(sum(exp(x - top) for x in logits))


def _grasp_log_probability(grasp, boundary, anchors, cube):
    """Score only the first learned grasp in the prefix the controller can execute."""
    for grasp_logit, boundary_logit, row in zip(grasp, boundary, anchors, strict=True):
        if grasp_logit > 0:
            if not isfinite(max(row)) or any(x != x or x == float("inf") for x in row):
                return None
            if max(range(len(row)), key=row.__getitem__) == cube:
                return _log_probability(row, cube)
            return None
        if boundary_logit > 0:
            break
    return None


@dataclass
class _Counts:
    considered: int = 0
    consistent_candidates: int = 0
    reranked: int = 0
    alternate_cube: int = 0


def _wrap(policy, args, counts):
    import numpy as np
    import torch
    from lerobot.utils.constants import OBS_STATE

    from so101_diamond.motion_context import GRASP_FRAME_INDEX, QUERY_BOUNDARY_INDEX
    from so101_diamond.placement_routing import (
        _near_elevated,
        _SpecialistRouting,
        estimated_cubes_staged,
    )
    from so101_diamond.scene import CUBE_COUNT
    from so101_diamond.waypoint_labels import TaskPhase

    @torch.no_grad()
    def predict(batch, *, with_joint_fallback=False):
        policy.eval()
        poses = policy._estimate_poses(batch)
        geometry, (cube_logits, phases) = policy._geometry(batch, poses)
        native, _ = policy._decode_motion_chunk(
            batch, poses, geometry, with_joint_fallback=with_joint_fallback
        )
        output = native, poses, phases
        if phases[0].argmax().item() not in (TaskPhase.PICK, TaskPhase.STAGE):
            return output
        logits = cube_logits[0].float().tolist()
        cubes = _ambiguous_cubes(logits, CUBE_COUNT, args.grasp_logit_gap)
        if not cubes or not torch.isfinite(phases).all():
            return output
        joints = batch[OBS_STATE]
        estimate = poses[0].float().cpu().numpy()
        pinch, _ = policy.pinch_kinematics(joints)
        pinch = pinch[0].float().cpu().numpy()
        if (
            not torch.isfinite(joints).all()
            or not np.isfinite(estimate).all()
            or not np.isfinite(pinch).all()
            or not _SpecialistRouting.release_clearance(pinch, joints[0, -1].item())
            or _near_elevated(estimate, pinch, height=0.030, radius=0.026).any()
            or estimated_cubes_staged(estimate, yaw_tolerance_deg=args.staged_yaw_tolerance_deg)
        ):
            return output

        counts.considered += 1
        best = None
        limit = args.motions_per_query
        for cube in cubes:
            intent, _ = policy._geometry(batch, poses, active_cube=cube)
            commands, anchors = policy._decode_motion_chunk(
                batch, poses, intent, with_joint_fallback=with_joint_fallback
            )
            prefix = commands[0, :limit]
            if not torch.isfinite(prefix).all():
                continue
            grasp = prefix[:, GRASP_FRAME_INDEX].float().tolist()
            query = prefix[:, QUERY_BOUNDARY_INDEX].float().tolist()
            if not policy.config.use_learned_query_boundaries:
                query = [0.0] * len(grasp)
            anchor_logp = _grasp_log_probability(
                grasp,
                query,
                anchors[0, :limit].float().tolist(),
                cube,
            )
            if anchor_logp is not None:
                counts.consistent_candidates += 1
                score = _log_probability(logits, cube) + anchor_logp
                if best is None or score > best[0]:
                    best = score, cube, commands
        if best is None:
            return output
        counts.reranked += 1
        counts.alternate_cube += int(best[1] != cubes[0])
        return best[2], poses, phases

    return predict


def _validate_primary(policy, preprocess):
    from lerobot.configs import NormalizationMode
    from lerobot.processor import NormalizerProcessorStep

    from so101_diamond.scene import JOINTS

    state = policy.config.robot_state_feature
    normalizers = [step for step in preprocess.steps if isinstance(step, NormalizerProcessorStep)]
    if (
        not policy.config.use_motion_macros
        or not policy.config.use_spatial_motions
        or policy.active_target is None
        or policy.motion_anchors is None
        or policy.grasp_frame is None
        or policy.pinch_kinematics is None
        or state is None
        or tuple(state.shape) != (len(JOINTS),)
        or policy.config.normalization_mapping.get("STATE") != NormalizationMode.IDENTITY
        or len(normalizers) != 1
        or normalizers[0].norm_map.get("STATE") != NormalizationMode.IDENTITY
    ):
        raise ValueError("The probe needs a spatial grasp ACT with six raw joint angles")


def _run(macro_rollout, args):
    native_load = macro_rollout._load_act
    native_evaluate = macro_rollout.evaluate_macro
    counts = _Counts()
    primary_wrapped = False

    with ExitStack() as changes:

        def load(checkpoint, device):
            nonlocal primary_wrapped
            policy, preprocess, postprocess = native_load(checkpoint, device)
            if checkpoint == args.checkpoint and not primary_wrapped:
                _validate_primary(policy, preprocess)
                changes.enter_context(
                    patch.object(
                        policy, "predict_motion_chunk_with_routing", _wrap(policy, args, counts)
                    )
                )
                primary_wrapped = True
            return policy, preprocess, postprocess

        def evaluate(*positional, **options):
            report = native_evaluate(*positional, **options)
            report["coherent_grasp_probe"] = {
                "maximum_cube_logit_gap": args.grasp_logit_gap,
                "primary_proposals": asdict(counts),
            }
            return report

        changes.enter_context(patch.object(macro_rollout, "_load_act", load))
        changes.enter_context(patch.object(macro_rollout, "evaluate_macro", evaluate))
        macro_rollout.run_cli(args)


def main():
    from so101_diamond import macro_rollout

    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.add_argument("--grasp-logit-gap", type=float, default=1.0)
    args = parser.parse_args()
    if args.objective != "assembly" or args.batch_size != 1:
        parser.error("The coherent grasp probe requires single-episode assembly")
    if not isfinite(args.grasp_logit_gap) or args.grasp_logit_gap <= 0:
        parser.error("The maximum cube logit gap must be finite and positive")
    _run(macro_rollout, args)


if __name__ == "__main__":
    main()
