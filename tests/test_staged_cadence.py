from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_SCALE_M, encode_cube_poses
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _estimated_cubes_staged,
    _MacroRollout,
    _predict_macro_batch,
)
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE


class StagedCadenceTest(TestCase):
    def test_single_rgb_frame_preserves_the_deployment_tensor_layout(self):
        camera = "observation.images.overhead"
        frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        expected = torch.from_numpy(frame).permute(2, 0, 1).float().div(255).unsqueeze(0)

        def predict(batch):
            torch.testing.assert_close(batch[camera], expected, check_stride=True)
            return torch.zeros(1, 1, MOTION_OUTPUT_SIZE)

        policy = SimpleNamespace(predict_motion_chunk=predict)
        _predict_macro_batch(policy, lambda batch: batch, [{camera: frame}], 1)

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

    def test_yaw_compares_directed_axes_of_assigned_slots_across_wraparound(self):
        order = [2, 0, 3, 1]
        centers = np.column_stack((STAGING_CENTERS[order], np.full(CUBE_COUNT, HALF_CUBE)))
        errors = np.array([25.8, -10, 5, -22])
        for first_error, expected in ((25.8, True), (90, False), (177, False)):
            with self.subTest(first_error=first_error):
                errors[0] = first_error
                yaw = GOAL_YAW[order] + np.deg2rad(errors)
                frames = Rotation.from_rotvec(yaw[:, None] * [0, 0, 1]).as_matrix()
                poses = encode_cube_poses(centers, frames).reshape(CUBE_COUNT, -1)
                self.assertTrue(_estimated_cubes_staged(poses))
                self.assertEqual(_estimated_cubes_staged(poses, yaw_tolerance_deg=30), expected)

    def test_latch_is_per_rollout_and_can_switch_on_the_initial_observation(self):
        active = _MacroRollout.__new__(_MacroRollout)
        other = _MacroRollout.__new__(_MacroRollout)
        active.staged_cadence_step = other.staged_cadence_step = None
        active.staged_yaw_tolerance_deg = other.staged_yaw_tolerance_deg = None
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
