"""Record consecutive physical staging and retained 0→1→2→3 transitions during B1."""

from unittest.mock import patch

import numpy as np

import evaluate_seating_repair_pilot as pilot
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS


class StagingProgress:
    def __init__(self):
        self.cubes = np.full(CUBE_COUNT, -1, dtype=int)
        self.streak = np.zeros(CUBE_COUNT, dtype=int)
        self.qualified = {}
        self.first = {}
        self.peak = 0

    def update(self, step, cubes):
        same = (cubes >= 0) & (cubes == self.cubes)
        self.streak = np.where(cubes < 0, 0, np.where(same, self.streak + 1, 1))
        self.cubes = cubes.copy()
        qualified = {int(slot): int(cubes[slot]) for slot in np.flatnonzero(self.streak >= HOLD_STEPS)}
        count, previous = len(qualified), len(self.qualified)
        if count > previous and self.qualified.items() <= qualified.items():
            for target in range(previous + 1, count + 1):
                self.first.setdefault(target, step)
        self.qualified = qualified
        self.peak = max(self.peak, count)

    def report(self):
        return {
            "stable_ticks": HOLD_STEPS,
            "first_retained_step_by_target_count": self.first,
            "peak_simultaneous_stable": self.peak,
        }


class PhysicalStagingProbe(pilot._PilotRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.retained_staging = StagingProgress()
        self.stage_velocity_dofs = [int(joint.dofadr[0]) for joint in self.sim.cube_joints]

    def _step_success(self, assembly_succeeded):
        result = super()._step_success(assembly_succeeded)
        sim = self.sim
        assignments = self._physical_staging(sim.cube_positions)
        released = []
        if assignments.any():
            supported, touched = _cube_contacts(sim)
            for body, dof in zip(sim.cubes, self.stage_velocity_dofs, strict=True):
                linear, angular = sim.data.qvel[dof : dof + 3], sim.data.qvel[dof + 3 : dof + 6]
                released.append(
                    body in supported and body not in touched
                    and linear @ linear <= .01 ** 2 and angular @ angular <= .25 ** 2
                )
        cubes = np.full(CUBE_COUNT, -1, dtype=int)
        if released:
            assignments &= np.asarray(released)[:, None]
            slots = np.flatnonzero(assignments.sum(axis=0) == 1)
            cubes[slots] = assignments[:, slots].argmax(axis=0)
        self.retained_staging.update(self.steps, cubes)
        return result

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["retained_staging"] = self.retained_staging.report()
        return result


if __name__ == "__main__":
    with patch.object(pilot, "_PilotRollout", PhysicalStagingProbe):
        pilot.main()
