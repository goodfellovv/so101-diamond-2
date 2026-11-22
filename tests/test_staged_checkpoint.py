from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import encode_cube_poses
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.macro_rollout import (
    STAGING_CENTERS,
    _MacroRollout,
    _predict_handoff,
    _validate_staged_policy,
)
from so101_diamond.motion_context import MOTION_HISTORY, MOTION_OUTPUT_SIZE
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE


class StagedCheckpointTest(TestCase):
    def test_handoff_reuses_trigger_observation_and_keeps_specialist_latched(self):
        centers = np.column_stack((STAGING_CENTERS, np.full(CUBE_COUNT, HALF_CUBE)))
        rotations = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
        staged = torch.from_numpy(encode_cube_poses(centers, rotations)).reshape(1, CUBE_COUNT, -1)
        reversed_cube = staged.clone()
        reversed_cube[:, 0, 3:9] *= -1
        primary_commands = torch.ones(1, 1, MOTION_OUTPUT_SIZE)
        primary = SimpleNamespace(
            predict_motion_chunk_with_poses=Mock(
                side_effect=[(primary_commands, reversed_cube), (primary_commands, staged)]
            )
        )
        specialist_commands = torch.full((1, 3, MOTION_OUTPUT_SIZE), 2.0)
        specialist = SimpleNamespace(
            config=SimpleNamespace(use_learned_query_boundaries=False),
            predict_motion_chunk=Mock(return_value=specialist_commands),
        )
        primary_preprocess = Mock(side_effect=lambda batch: batch)
        specialist_preprocess = Mock(side_effect=lambda batch: batch)
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.staged_cadence_step = None
        rollout.staged_yaw_tolerance_deg = 30
        rollout.learned_query_boundaries = True
        rollout.steps = 120
        observation = {
            "observation.images.overhead": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
            "observation.state": np.arange(6, dtype=np.float32),
            JOINT_HISTORY: np.ones((3, 6), dtype=np.float32),
            MOTION_HISTORY: np.ones((2, MOTION_OUTPUT_SIZE + 1), dtype=np.float32),
        }

        def query(observation):
            return _predict_handoff(
                rollout,
                [observation],
                (primary, primary_preprocess),
                (specialist, specialist_preprocess),
                1,
                3,
            )

        np.testing.assert_array_equal(query(observation), primary_commands.numpy())
        specialist.predict_motion_chunk.assert_not_called()
        self.assertTrue(rollout.learned_query_boundaries)

        rollout.steps = 240
        np.testing.assert_array_equal(query(observation), specialist_commands.numpy())
        self.assertEqual(rollout.staged_cadence_step, 240)
        self.assertFalse(rollout.learned_query_boundaries)
        triggering_batch = primary_preprocess.call_args.args[0]
        delivered_batch = specialist_preprocess.call_args.args[0]
        for key in observation:
            torch.testing.assert_close(
                triggering_batch[key], delivered_batch[key], check_stride=True
            )

        next_observation = {**observation, JOINT_HISTORY: observation[JOINT_HISTORY] + 1}
        np.testing.assert_array_equal(query(next_observation), specialist_commands.numpy())
        self.assertEqual(primary.predict_motion_chunk_with_poses.call_count, 2)
        context = specialist_preprocess.call_args.args[0][JOINT_HISTORY]
        torch.testing.assert_close(context[0], torch.from_numpy(next_observation[JOINT_HISTORY]))

    def test_specialist_can_change_query_boundaries_but_requires_matching_input_schema(self):
        config = {
            "image_features": {"overhead": (3, 224, 224)},
            "robot_state_feature": (6,),
            "use_motion_macros": True,
            "use_spatial_motions": True,
            "use_joint_history": True,
            "use_motion_history": True,
            "use_learned_query_boundaries": True,
        }
        primary = SimpleNamespace(config=SimpleNamespace(**config))
        specialist = SimpleNamespace(
            config=SimpleNamespace(**(config | {"use_learned_query_boundaries": False})),
            predict_motion_chunk=Mock(),
        )
        _validate_staged_policy(primary, specialist)
        for key, incompatible in (
            ("image_features", {}),
            ("robot_state_feature", (5,)),
            ("use_spatial_motions", False),
            ("use_joint_history", False),
            ("use_motion_history", False),
        ):
            with self.subTest(key=key):
                specialist.config = SimpleNamespace(**(config | {key: incompatible}))
                with self.assertRaisesRegex(ValueError, "matching RGB and motion schemas"):
                    _validate_staged_policy(primary, specialist)
