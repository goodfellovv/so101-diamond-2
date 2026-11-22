from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from so101_diamond.macro_targets import MacroTargets, _held_replan_boundaries
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.waypoint_labels import TaskPhase


def _recorded_motions():
    kind = [0, 0, 1, 0, 1, 1]
    params = np.zeros((len(kind), 13), dtype=np.float32)
    params[:, 2] = [0.078, 0.052, 0.016, 0.016, 0.019, 0.078]
    params[[0, 1, 3], 5] = [0.1, 0.1, 0.33]
    for index in (2, 4, 5):
        params[index, 3:12] = np.eye(3).reshape(-1)
        params[index, 12] = 0.15
    return np.asarray(kind), params


class HeldBoundaryReplanTest(TestCase):
    def test_exact_observation_weight_changes_only_first_command(self):
        kind, params = _recorded_motions()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macros.npz"
            np.savez(
                path,
                start=np.arange(6) * 3,
                stop=np.arange(1, 7) * 3,
                episode_index=np.zeros(6, dtype=np.int64),
                kind=kind,
                params=params,
                steps=np.full(6, 3),
                settle=np.zeros(6),
            )
            phases = np.asarray([[0, TaskPhase.PLACE]] * 18, dtype=np.int8)
            with patch("so101_diamond.macro_targets.PinchKinematics") as kinematics:
                kinematics.return_value.side_effect = lambda q: (
                    q[:, :3], torch.eye(3).repeat(len(q), 1, 1)
                )
                common = dict(
                    spatial=True, active_phases=phases, motion_phase_weights=[0, 0, 0, 0, 2, 0]
                )
                native = MacroTargets(path, 3, **common)
                learned = MacroTargets(path, 3, held_replan_boundary_weight=4, **common)

        indices = torch.tensor([0, 3, 4, 6, 7, 9, 10, 12, 15])
        labels, multiplier, _ = native.supervision(indices)
        trained, weighted, _ = learned.supervision(indices)
        torch.testing.assert_close(labels, trained, rtol=0, atol=0)
        expected = multiplier.clone()
        expected[[1, 3, 5], 0] *= 4
        torch.testing.assert_close(expected, weighted, rtol=0, atol=0)
        torch.testing.assert_close(
            native.history(indices), learned.history(indices), rtol=0, atol=0
        )

    def test_other_phases_incomplete_sequences_and_nonopening_jaw_are_excluded(self):
        kind, _ = _recorded_motions()
        roles = np.asarray([[0, TaskPhase.TURN]] * 6)
        output = np.zeros((6, MOTION_OUTPUT_SIZE))
        output[:3, 10] = [0.78, 0.52, 0.16]
        output[..., 2] = 0.10
        episode = np.zeros(6)
        steps = np.full(6, 3)
        self.assertFalse(_held_replan_boundaries(kind, episode, roles, output, steps).any())
        roles[:, 1] = TaskPhase.PLACE
        self.assertFalse(_held_replan_boundaries(kind, episode, roles, output, steps).any())
        output[3, 2] = 0.33
        episode[-1] = 1
        self.assertFalse(_held_replan_boundaries(kind, episode, roles, output, steps).any())
        self.assertFalse(_held_replan_boundaries(kind[:3], episode, roles, output, steps).any())
