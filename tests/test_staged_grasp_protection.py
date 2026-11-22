from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout, _predict_specialist
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS, rgb_staged_grasp_slot
from so101_diamond.scene import GOAL_YAW, HALF_CUBE


def _poses() -> np.ndarray:
    centers = np.column_stack((STAGING_CENTERS, np.full(4, HALF_CUBE)))
    frames = np.column_stack(
        (
            np.cos(GOAL_YAW),
            np.sin(GOAL_YAW),
            np.zeros(4),
            -np.sin(GOAL_YAW),
            np.cos(GOAL_YAW),
            np.zeros(4),
        )
    )
    return np.column_stack(((centers - POSITION_ORIGIN_M) / POSITION_SCALE_M, frames))


class StagedGraspProtectionTest(TestCase):
    def test_visual_match_requires_correct_heading_and_unambiguous_empty_wrist(self):
        poses = _poses()
        pinch = np.r_[STAGING_CENTERS[0], 0.020]
        self.assertEqual(rgb_staged_grasp_slot(poses, pinch, pinch), 0)

        wrong_yaw = poses.copy()
        wrong_yaw[0, 3:] = [0, 1, 0, -1, 0, 0]
        self.assertIsNone(rgb_staged_grasp_slot(wrong_yaw, pinch, pinch))

        duplicate = poses.copy()
        duplicate[1, :3] = poses[0, :3]
        self.assertIsNone(rgb_staged_grasp_slot(duplicate, pinch, pinch))

        held = poses.copy()
        held[1, :3] = (pinch + [0, 0, 0.015] - POSITION_ORIGIN_M) / POSITION_SCALE_M
        self.assertIsNone(rgb_staged_grasp_slot(held, pinch, pinch))

    def test_audit_uses_physical_match_only_for_counters(self):
        rollout = self._rollout(protect=False, audit=True)
        pinch = rollout._read_pinch()
        self.assertIsNone(rollout.run_predictions(self._prediction(pinch)[None]))
        rollout.controller.execute.assert_called_once()
        rollout._send.assert_not_called()
        self.assertEqual(
            rollout.staged_grasps,
            {
                "rgb_candidates": 1,
                "vetoes": 0,
                "eligible_closures": 1,
                "physics_targets": 1,
                "matching_slots": 1,
            },
        )

    def test_veto_holds_for_one_tick_and_refreshes_without_issuing_the_rest_of_the_chunk(self):
        rollout = self._rollout(protect=True)
        prediction = self._prediction(rollout._read_pinch())
        self.assertIsNone(rollout.run_predictions(np.stack((prediction, prediction))))
        rollout.controller.execute.assert_not_called()
        rollout._physical_staging.assert_not_called()
        rollout._send.assert_called_once_with(rollout.last_command)
        self.assertEqual(rollout.macros, 1)
        self.assertEqual(rollout.controller_failures, 0)
        self.assertEqual(rollout.staged_grasps, {"rgb_candidates": 1, "vetoes": 1})

    def test_specialist_and_closed_or_high_wrist_never_veto(self):
        for mode in ("specialist", "closed", "low_issued_jaw", "high"):
            with self.subTest(mode=mode):
                rollout = self._rollout(protect=True)
                pinch = rollout._read_pinch()
                if mode == "specialist":
                    policy = SimpleNamespace(config=SimpleNamespace())
                    _predict_specialist(
                        rollout, [], (policy, None), 1, commands=np.empty((1, 1, 20))
                    )
                elif mode == "closed":
                    rollout.sim.state[-1] = 0.30
                elif mode == "low_issued_jaw":
                    rollout.last_command[-1] = 0.20
                else:
                    pinch[2] = 0.05
                pose = PoseMove(pinch, np.eye(3), 0.12, 5, 2)
                self.assertFalse(rollout._staged_grasp_veto(pose))

    @staticmethod
    def _prediction(pinch):
        prediction = np.zeros(MOTION_OUTPUT_SIZE)
        prediction[0] = 1
        prediction[2] = 0.12
        prediction[8:11] = (pinch - POSITION_ORIGIN_M) / POSITION_SCALE_M
        prediction[11:17] = np.eye(3)[:, :2].T.reshape(-1)
        return prediction

    @staticmethod
    def _rollout(*, protect, audit=False):
        obj = _MacroRollout.__new__(_MacroRollout)
        obj.protect_staged_grasps, obj.audit_staged_grasps = protect, audit
        obj.staged_grasp_poses = _poses()
        obj.staged_cadence_step = obj.first_staged_grasp_candidate = None
        obj.staged_grasps = {"rgb_candidates": 0, "vetoes": 0}
        if audit:
            obj.staged_grasps |= {"eligible_closures": 0, "physics_targets": 0, "matching_slots": 0}
        obj._read_pinch = Mock(return_value=np.r_[STAGING_CENTERS[0], 0.02])
        obj._physical_staging = Mock(return_value=np.eye(4, dtype=bool))
        obj._sample_progress = Mock()
        obj._record_recovery_motion = Mock()
        obj._send = Mock()
        obj.controller = SimpleNamespace(execute=Mock())
        obj.sim = SimpleNamespace(
            state=np.r_[np.zeros(5), 0.40],
            limits=np.array([[-1.0, 1.0]] * 6),
            cube_positions=np.column_stack((STAGING_CENTERS, np.full(4, HALF_CUBE))),
        )
        obj.spatial = True
        obj.learned_query_boundaries = False
        obj.motion_history = None
        obj.last_command = obj.sim.state.copy()
        obj.limit = 20
        obj.steps = obj.macros = obj.queries = 0
        obj.controller_failures = obj.gripper_recoveries = obj.line_recovery_attempts = 0
        obj.joint_target_recoveries = 0
        return obj
