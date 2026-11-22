from unittest import TestCase

import numpy as np

from so101_diamond.cube_labels import POSITION_SCALE_M, encode_cube_poses
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _estimated_cubes_staged,
    _MacroRollout,
)
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE


class StagedCadenceTest(TestCase):
    def test_estimates_require_unique_staging_slots_and_resting_blue_up_faces(self):
        staged = self._staged()
        self.assertTrue(_estimated_cubes_staged(staged))
        for name in ("duplicate", "offset", "raised", "blue_side", "unknown_rotation"):
            with self.subTest(name=name):
                poses = staged.copy()
                if name == "duplicate":
                    poses[0] = poses[1]
                elif name == "offset":
                    poses[0, 0] += 0.012 / POSITION_SCALE_M
                elif name == "raised":
                    poses[0, 2] += 0.008 / POSITION_SCALE_M
                elif name == "blue_side":
                    poses[0, 6:9] = (0, 0, 1)
                else:
                    poses[0, 3:9] = 0
                self.assertFalse(_estimated_cubes_staged(poses))

    def test_latch_is_per_rollout_and_can_switch_on_the_initial_observation(self):
        active = _MacroRollout.__new__(_MacroRollout)
        other = _MacroRollout.__new__(_MacroRollout)
        active.staged_cadence_step = other.staged_cadence_step = None
        active.steps = other.steps = 0
        staged = self._staged()
        loose = staged.copy()
        loose[0] = loose[1]

        self.assertFalse(other.use_staged_cadence(loose))
        self.assertTrue(active.use_staged_cadence(staged))
        self.assertEqual(active.staged_cadence_step, 0)
        active.steps = 100
        self.assertTrue(active.use_staged_cadence(loose))
        self.assertEqual(active.staged_cadence_step, 0)
        self.assertIsNone(other.staged_cadence_step)

    @staticmethod
    def _staged():
        xy = STAGING_CENTERS[[2, 0, 3, 1]]
        centers = np.column_stack((xy, np.full(CUBE_COUNT, HALF_CUBE)))
        frames = np.tile(np.eye(3), (CUBE_COUNT, 1, 1))
        return encode_cube_poses(centers, frames).reshape(CUBE_COUNT, -1)
