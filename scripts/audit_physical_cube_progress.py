"""Score physical cube milestones on an otherwise standard assembly evaluate-motion run."""

import argparse
from collections import Counter
from math import isfinite
from unittest.mock import patch

import numpy as np

from so101_diamond.placement_routing import STAGED_XY_TOLERANCE_M, STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW

BLUE_UP_DOT = 0.96
MAX_STABLE_LINEAR_MPS = 0.01
MAX_STABLE_ANGULAR_RADPS = 0.25
LIFT = "stable_two_pad_lift"
BLUE = "blue_up_off_table_while_held"
APPROACH = "vacant_slot_approach_while_held"
ALIGN = "vacant_slot_yaw_alignment_while_held"
RELEASE = "physically_released_in_slot"
STABLE = "stable_released_placement"
MILESTONES = (LIFT, BLUE, APPROACH, ALIGN, RELEASE, STABLE)
SLOT_MILESTONES = (APPROACH, ALIGN, RELEASE, STABLE)


class PhysicalCubeProgress:
    def __init__(self, approach_m: float, yaw_tolerance_deg: float, settle_ticks: int):
        self.approach_m = approach_m
        self.yaw_tolerance = np.deg2rad(yaw_tolerance_deg)
        self.settle_ticks = settle_ticks
        self.attached = np.zeros(CUBE_COUNT, dtype=bool)
        self.stable_ticks = np.zeros((CUBE_COUNT, CUBE_COUNT), dtype=int)
        self.first_steps = {name: [None] * CUBE_COUNT for name in MILESTONES}
        self.first_slots = {name: [None] * CUBE_COUNT for name in SLOT_MILESTONES}
        self.peak_simultaneous_stable = 0

    def record(self, name, step, flags, distances=None):
        found = flags if distances is None else flags.any(axis=1)
        for cube in found.nonzero()[0]:
            if self.first_steps[name][cube] is not None:
                continue
            self.first_steps[name][cube] = int(step)
            if distances is not None:
                nearest = np.where(flags[cube], distances[cube], np.inf).argmin()
                self.first_slots[name][cube] = int(nearest)

    def observe(self, step, lifted, two_pad, centers, rotations, on_table, released, seated):
        self.attached = (self.attached | lifted) & two_pad
        blue_up = rotations[:, 2, 2] >= BLUE_UP_DOT
        distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=2)
        # A neighboring cube can occupy a slot physically even with an incorrect heading.
        occupied = on_table[:, None] & (distances <= STAGED_XY_TOLERANCE_M)
        vacant = (occupied.sum(axis=0, keepdims=True) - occupied) == 0
        nearby = self.attached[:, None] & vacant & (distances <= self.approach_m)
        yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
        yaw_error = (yaw[:, None] - GOAL_YAW + np.pi) % (2 * np.pi) - np.pi
        aligned = nearby & blue_up[:, None] & (np.abs(yaw_error) <= self.yaw_tolerance)
        released_in_slot = released[:, None] & seated
        self.stable_ticks = np.where(released_in_slot, self.stable_ticks + 1, 0)
        stable = self.stable_ticks >= self.settle_ticks
        self.peak_simultaneous_stable = max(
            self.peak_simultaneous_stable, int(stable.any(axis=1).sum())
        )

        self.record(LIFT, step, lifted)
        self.record(BLUE, step, self.attached & blue_up & ~on_table)
        self.record(APPROACH, step, nearby, distances)
        self.record(ALIGN, step, aligned, distances)
        self.record(RELEASE, step, released_in_slot, distances)
        self.record(STABLE, step, stable, distances)

    def report(self):
        return {
            "peak_simultaneous_stable_placements": self.peak_simultaneous_stable,
            "cubes": [
                {
                    "cube": cube,
                    "first_steps": {name: self.first_steps[name][cube] for name in MILESTONES},
                    "first_slots": {name: slots[cube] for name, slots in self.first_slots.items()},
                }
                for cube in range(CUBE_COUNT)
            ],
        }


def summarize(episodes):
    cube_steps = [
        [cube["first_steps"] for cube in episode["physical_cube_progress"]["cubes"]]
        for episode in episodes
    ]
    milestones = {}
    for name in MILESTONES:
        counts = Counter(sum(cube[name] is not None for cube in steps) for steps in cube_steps)
        milestones[name] = {
            "cubes": sum(count * frequency for count, frequency in counts.items()),
            "episodes_by_number_of_cubes": [counts[i] for i in range(CUBE_COUNT + 1)],
        }
    gaps = (
        (LIFT, BLUE), (LIFT, APPROACH), (APPROACH, ALIGN), (ALIGN, RELEASE), (RELEASE, STABLE)
    )
    missed = {
        f"{before}_without_{after}": sum(
            cube[before] is not None and cube[after] is None
            for steps in cube_steps for cube in steps
        )
        for before, after in gaps
    }
    simultaneous = Counter(
        ep["physical_cube_progress"]["peak_simultaneous_stable_placements"] for ep in episodes
    )
    return {
        "episodes": len(episodes),
        "milestones": milestones,
        "missed_transitions": missed,
        "episodes_by_peak_simultaneously_stable": [simultaneous[i] for i in range(CUBE_COUNT + 1)],
    }


def run(macro_rollout, args):
    from so101_diamond.held_placement_eval import _cube_contacts
    from so101_diamond.sim import ANGLE_TOLERANCE, HOLD_STEPS

    yaw = args.staged_yaw_tolerance_deg
    if yaw is None:
        yaw = float(np.rad2deg(1.5 * ANGLE_TOLERANCE))

    class ScoredRollout(macro_rollout._MacroRollout):
        def __init__(self, *positional, **options):
            super().__init__(*positional, **options)
            self._cube_progress = PhysicalCubeProgress(args.approach_mm / 1000, yaw, HOLD_STEPS)

        def _step_success(self, assembly_succeeded):
            result = super()._step_success(assembly_succeeded)
            sim = self.sim
            centers = sim.cube_positions
            supported, touched = _cube_contacts(sim)
            on_table = np.array([body in supported for body in sim.cubes])
            seated = self._physical_staging(centers)
            released = on_table & seated.any(axis=1)
            for cube in released.nonzero()[0]:
                dof = int(sim.cube_joints[cube].dofadr[0])
                velocity = sim.data.qvel[dof : dof + 6]
                released[cube] = (
                    sim.cubes[cube] not in touched
                    and np.linalg.norm(velocity[:3]) <= MAX_STABLE_LINEAR_MPS
                    and np.linalg.norm(velocity[3:]) <= MAX_STABLE_ANGULAR_RADPS
                )
            self._cube_progress.observe(
                self.steps,
                self.lift_score.held >= macro_rollout.LIFT_HOLD_STEPS,
                self.lift_score.pad_support(sim) == 3,
                centers,
                sim.cube_rotations.as_matrix(),
                on_table,
                released,
                seated,
            )
            return result

        def run_predictions(self, predictions):
            result = super().run_predictions(predictions)
            if result is not None:
                result["physical_cube_progress"] = self._cube_progress.report()
            return result

    evaluate_native = macro_rollout.evaluate_macro

    def evaluate(*positional, **options):
        report = evaluate_native(*positional, **options)
        episodes = report["episodes"]
        report["physical_cube_progress"] = {
            "lift_height_mm": 1000 * macro_rollout.LIFT_Z_M,
            "lift_hold_ticks": macro_rollout.LIFT_HOLD_STEPS,
            "release_hold_ticks": HOLD_STEPS,
            "approach_mm": args.approach_mm,
            "yaw_tolerance_deg": yaw,
            "vacant_center_tolerance_mm": 1000 * STAGED_XY_TOLERANCE_M,
            "all_episodes": summarize(episodes),
            "failed_episodes": summarize([ep for ep in episodes if not ep["success"]]),
        }
        return report

    with (
        patch.object(macro_rollout, "_MacroRollout", ScoredRollout),
        patch.object(macro_rollout, "evaluate_macro", evaluate),
    ):
        macro_rollout.run_cli(args)


def main():
    from so101_diamond import macro_rollout

    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.add_argument("--approach-mm", type=float, default=20.0)
    args = parser.parse_args()
    if args.objective != "assembly" or args.batch_size != 1:
        parser.error("Physical progress scoring requires batch-size 1 and the assembly objective")
    if not isfinite(args.approach_mm) or not 15 <= args.approach_mm <= 25:
        parser.error("Approach radius must be between 15 and 25 mm")
    run(macro_rollout, args)


if __name__ == "__main__":
    main()
