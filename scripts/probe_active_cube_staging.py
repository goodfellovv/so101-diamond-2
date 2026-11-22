"""Probe a staged-cube veto on the primary ACT's active-target logits."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from lerobot.configs import NormalizationMode
from lerobot.processor import NormalizerProcessorStep
from lerobot.utils.constants import OBS_STATE

from so101_diamond import macro_rollout
from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.placement_routing import (
    _blue_normal,
    _centers,
    _near_elevated,
    _SpecialistRouting,
    _staging_slot_errors,
    estimated_cubes_staged,
)
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE, JOINTS
from so101_diamond.waypoint_labels import TaskPhase


def _strong_staging_mask(poses: np.ndarray) -> np.ndarray:
    centers = _centers(poses)
    slots, distances, yaw_error = _staging_slot_errors(poses, centers)
    valid, normal_z, normal_length = _blue_normal(poses)
    resting = np.abs(centers[:, 2] - HALF_CUBE) <= 0.004
    nearby = resting & (distances <= 0.011)
    # Match the native staged-grasp veto's strong RGB geometry checks.
    occupied = np.bincount(slots[nearby], minlength=CUBE_COUNT)
    if np.any(occupied > 1):
        return np.zeros(CUBE_COUNT, dtype=bool)
    return (
        nearby
        & valid
        & (normal_z >= 0.98 * normal_length)
        & (distances <= 0.006)
        & (yaw_error <= np.deg2rad(15))
    )


@dataclass
class _ActiveCubeProbe:
    staged_yaw_tolerance_deg: float | None
    activations: int = 0
    masked_logits: int = 0

    def gate(self, output, poses, joints, pinch_kinematics):
        cubes, phases = output.split((CUBE_COUNT + 1, len(TaskPhase)), dim=-1)
        selected = cubes.argmax(dim=-1)
        phase = phases.argmax(dim=-1)
        eligible = (
            ((phase == TaskPhase.PICK) | (phase == TaskPhase.STAGE))
            & (selected < CUBE_COUNT)
            & torch.isfinite(output).all(dim=-1)
            & torch.isfinite(joints).all(dim=-1)
            & (joints[:, -1] >= macro_rollout.STAGED_RELEASE_MIN_JAW_RAD)
        )
        result = output
        for row in eligible.nonzero(as_tuple=True)[0].tolist():
            estimated = poses[row].float().cpu().numpy()
            if estimated.shape != (CUBE_COUNT, POSE_SIZE) or not np.isfinite(estimated).all():
                continue
            if estimated_cubes_staged(estimated, yaw_tolerance_deg=self.staged_yaw_tolerance_deg):
                continue
            staged = _strong_staging_mask(estimated)
            if not staged[int(selected[row])] or staged.all():
                continue
            pinches, _ = pinch_kinematics(joints[row : row + 1])
            pinch = pinches[0].float().cpu().numpy()
            if not (
                np.isfinite(pinch).all()
                and _SpecialistRouting.release_clearance(pinch, float(joints[row, -1]))
                and not _near_elevated(estimated, pinch, height=0.030, radius=0.026).any()
            ):
                continue
            if result is output:
                result = output.clone()
            mask = torch.from_numpy(staged).to(output.device)
            result[row, :CUBE_COUNT].masked_fill_(mask, -torch.inf)
            self.activations += 1
            self.masked_logits += int(staged.sum())
        return result

    def wrap_geometry(self, policy):
        native_geometry = policy._geometry

        def geometry(batch, poses):
            def gate(_module, _inputs, output):
                return self.gate(output, poses, batch[OBS_STATE], policy.pinch_kinematics)

            # Read the exact tensors from _geometry without decoding the active head input.
            handle = policy.active_target.register_forward_hook(gate)
            try:
                return native_geometry(batch, poses)
            finally:
                handle.remove()

        return geometry


def _validate_primary(policy, preprocess) -> None:
    if getattr(policy, "active_target", None) is None or not callable(
        getattr(policy, "pinch_kinematics", None)
    ):
        raise ValueError("The primary checkpoint must predict an active cube and include pinch FK")
    normalizers = [step for step in preprocess.steps if isinstance(step, NormalizerProcessorStep)]
    state = policy.config.robot_state_feature
    if (
        state is None
        or tuple(state.shape) != (len(JOINTS),)
        or policy.config.normalization_mapping.get("STATE") != NormalizationMode.IDENTITY
        or len(normalizers) != 1
        or normalizers[0].norm_map.get("STATE") != NormalizationMode.IDENTITY
    ):
        raise ValueError("The probe requires six raw SO-101 joint positions in radians")


def run(args: argparse.Namespace) -> None:
    native_load = macro_rollout._load_act
    native_evaluate = macro_rollout.evaluate_macro
    probe = _ActiveCubeProbe(args.staged_yaw_tolerance_deg)
    primary_hooked = False

    with ExitStack() as changes:

        def load(checkpoint, device):
            nonlocal primary_hooked
            policy, preprocess, postprocess = native_load(checkpoint, device)
            if checkpoint == args.checkpoint and not primary_hooked:
                _validate_primary(policy, preprocess)
                changes.enter_context(
                    patch.object(policy, "_geometry", probe.wrap_geometry(policy))
                )
                primary_hooked = True
            return policy, preprocess, postprocess

        def evaluate(*positional, **options):
            report = native_evaluate(*positional, **options)
            report["active_cube_staging_probe"] = {
                "gate_activations": probe.activations,
                "masked_logits": probe.masked_logits,
            }
            return report

        changes.enter_context(patch.object(macro_rollout, "_load_act", load))
        changes.enter_context(patch.object(macro_rollout, "evaluate_macro", evaluate))
        macro_rollout.run_cli(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    args = parser.parse_args()
    if args.objective != "assembly":
        parser.error("The staged-cube veto probe requires the assembly objective")
    run(args)


if __name__ == "__main__":
    main()
