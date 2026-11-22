from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_SCALE_M, encode_cube_poses
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _estimated_cubes_staged,
    _MacroRollout,
    _predict_handoff,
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

    def test_handoff_audit_logs_candidate_without_changing_the_latch(self):
        rollout = self._release_rollout("audit")
        self.assertTrue(rollout.use_staged_cadence(self._staged()))
        self.assertEqual(rollout.staged_cadence_step, 0)
        event = rollout.staged_handoff["first_candidate"]
        self.assertIs(event, rollout.staged_handoff["first_latch"])
        self.assertFalse(event["release_clearance"])
        self.assertEqual(event["physics_staged_cubes"], 3)
        self.assertEqual(event["physics_two_pad_cube_indices"], [1])

    def test_required_release_keeps_the_primary_chunk_until_both_thresholds_pass(self):
        rollout = self._release_rollout("required")
        poses = self._staged()[None]
        primary = np.zeros((1, 6, MOTION_OUTPUT_SIZE))
        staged = np.ones((1, 3, MOTION_OUTPUT_SIZE))
        with (
            patch(
                "so101_diamond.macro_rollout._predict_macro_batch", return_value=(primary, poses)
            ),
            patch("so101_diamond.macro_rollout._predict_specialist", return_value=staged),
        ):
            self.assertIs(_predict_handoff(rollout, [{}], (), (), 6, 3), primary)
            rollout.steps = 12
            rollout.sim.state[-1] = 0.28
            self.assertIs(_predict_handoff(rollout, [{}], (), (), 6, 3), primary)
            rollout.steps = 23
            rollout.pinch[2] = 0.040
            self.assertIs(_predict_handoff(rollout, [{}], (), (), 6, 3), staged)
        trace = rollout.staged_handoff
        self.assertEqual(trace["blocked"], 2)
        self.assertEqual(trace["first_candidate"]["step"], 0)
        self.assertEqual(trace["first_latch"]["step"], 23)
        self.assertEqual(rollout.staged_cadence_step, 23)

    @staticmethod
    def _release_rollout(mode):
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.staged_cadence_step = None
        rollout.staged_yaw_tolerance_deg = None
        rollout.staged_release_gate = mode
        rollout.staged_handoff = {"first_candidate": None, "first_latch": None, "blocked": 0}
        rollout.staged_handoff_kinematics = object()
        rollout.steps = 0
        rollout.pinch = np.array([0.2, 0.0, 0.02])
        rollout._read_pinch = lambda _: rollout.pinch
        rollout.sim = SimpleNamespace(state=np.array([0.20]), cube_positions=None)
        rollout._physical_staging = lambda _: np.diag([True, True, False, True])
        rollout.lift_score = SimpleNamespace(pad_support=lambda _: np.array([0, 3, 1, 0]))
        return rollout

    @staticmethod
    def _staged():
        xy = STAGING_CENTERS[[2, 0, 3, 1]]
        centers = np.column_stack((xy, np.full(CUBE_COUNT, HALF_CUBE)))
        frames = np.tile(np.eye(3), (CUBE_COUNT, 1, 1))
        return encode_cube_poses(centers, frames).reshape(CUBE_COUNT, -1)
