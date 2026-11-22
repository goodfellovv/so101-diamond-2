"""Record accepted late-assembly handoff inputs during native motion evaluation."""

import argparse

import numpy as np

from so101_diamond import macro_rollout
from so101_diamond.placement_routing import (
    STAGED_XY_TOLERANCE_M,
    STAGED_YAW_TOLERANCE_DEG,
    STAGING_CENTERS,
    _blue_normal,
    _centers,
    _staging_slot_errors,
)
from so101_diamond.scene import GOAL_YAW


def _accepted_entry(step, poses, pinch, jaw):
    centers = _centers(poses)
    slots, distances, yaw_error = _staging_slot_errors(poses, centers)
    staged = (distances <= STAGED_XY_TOLERANCE_M) & (
        yaw_error <= np.deg2rad(STAGED_YAW_TOLERANCE_DEG)
    )
    cube = int(np.flatnonzero(~staged)[0])
    slot = int(slots[cube])
    yaw = np.arctan2(poses[cube, 4], poses[cube, 3])
    signed = (yaw - GOAL_YAW[slot] + np.pi) % (2 * np.pi) - np.pi
    _, blue_z, normals = _blue_normal(poses)
    return {
        "step": step,
        "vacant_slot": slot,
        "estimated_cube_index": cube,
        "signed_yaw_error_deg": float(np.rad2deg(signed)),
        "absolute_yaw_error_deg": float(np.rad2deg(yaw_error[cube])),
        "cube_center_m": centers[cube].tolist(),
        "staging_xy_m": STAGING_CENTERS[slot].tolist(),
        "xy_offset_mm": (1000 * (centers[cube, :2] - STAGING_CENTERS[slot])).tolist(),
        "xy_error_mm": 1000 * float(distances[cube]),
        "blue_normal_z": float(blue_z[cube] / normals[cube]),
        "aligned_slots": slots[staged].tolist(),
        "pinch_m": pinch.tolist(),
        "jaw_rad": float(jaw),
        "pinch_to_cube_xy_mm": 1000 * float(np.linalg.norm(pinch[:2] - centers[cube, :2])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.add_argument("--all-late-entries", action="store_true")
    args = parser.parse_args()
    if args.late_assembly_checkpoint is None:
        parser.error("--late-assembly-checkpoint is required to record accepted entries")

    original = macro_rollout.LateAssemblyRouting

    class TracedLateAssemblyRouting(original):
        def __init__(self):
            super().__init__()
            self.entries = []
            self.checks = 0

        def can_enter(self, step, poses, pinch, jaw):
            accepted = super().can_enter(step, poses, pinch, jaw)
            self.checks += 1
            if accepted and (not self.entries or args.all_late_entries):
                entry = _accepted_entry(step, poses, pinch, jaw)
                entry.update(
                    gate_checks=self.checks,
                    retry_at=self.retry_at,
                    prior_started_at=self.started_at,
                    completed_handoffs=len(self.intervals),
                )
                self.entries.append(entry)
            return accepted

        def report(self, step):
            result = super().report(step)
            result["late_assembly_gate_entries"] = self.entries
            return result

    macro_rollout.LateAssemblyRouting = TracedLateAssemblyRouting
    try:
        macro_rollout.run_cli(args)
    finally:
        macro_rollout.LateAssemblyRouting = original


if __name__ == "__main__":
    main()
