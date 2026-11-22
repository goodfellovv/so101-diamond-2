from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _IKTelemetry, _MacroRollout
from so101_diamond.motion import (
    SPEED,
    CartesianLine,
    IKFit,
    JointMove,
    MotionController,
    MotionFailure,
    PoseMove,
)
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

PINCH = np.array([0.220, 0.0, 0.080])


class IKProjectionTest(TestCase):
    def test_projects_position_fit_on_local_joint_branch_with_velocity_limits(self):
        controller = self._controller()
        last = np.r_[np.zeros(5), 0.40]
        pose = PoseMove(PINCH + [0.010, 0, 0], np.eye(3), 0.15, 2, 3)
        failure = self._failure(pose.position)
        motion = controller.project_clearance(pose, failure, last)
        np.testing.assert_allclose(motion.target, [0.25, 0, 0, 0, 0, 0.15])
        self.assertEqual(motion.settle, pose.settle)
        self.assertTrue(np.all(1.5 * np.abs(motion.target - last) / motion.steps <= SPEED / 30))

        line = CartesianLine(PINCH + [0.020, 0, 0], np.eye(3), 0.05, 2)
        prefix = controller.project_clearance(line, failure, last)
        self.assertEqual(prefix.target[-1], last[-1])
        self.assertEqual(prefix.settle, 0)
        self.assertGreaterEqual(prefix.steps, 9)

    def test_rejects_low_contact_and_joint_interpolation_that_dips_below_clearance(self):
        controller = self._controller()
        last = np.zeros(6)
        low = PoseMove(PINCH - [0, 0, 0.040], np.eye(3), 0.15, 2, 1)
        self.assertIsNone(controller.project_clearance(low, self._failure(low.position), last))

        pose = PoseMove(PINCH + [0.010, 0, 0], np.eye(3), 0.15, 4, 1)
        forward = controller.forward_pose

        def dipping(command):
            position, frame, grip = forward(command)
            if 0.08 < command[0] < 0.17:
                position[2] = 0.040
            return position, frame, grip

        controller.forward_pose = dipping
        self.assertIsNone(controller.project_clearance(pose, self._failure(pose.position), last))

    def test_records_effective_fk_and_reobserves_before_the_next_learned_macro(self):
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.steps = rollout.queries = rollout.macros = rollout.controller_failures = 0
        rollout.gripper_recoveries = rollout.line_recovery_attempts = 0
        rollout.spatial, rollout.project_high_clearance_ik = True, True
        rollout.recover_gripper = rollout.recover_upward_line = False
        rollout.learned_query_boundaries = False
        rollout.lift_recovery_routing = None
        rollout.limit = 100
        rollout.last_command = np.r_[np.zeros(5), 0.40]
        rollout.sim = SimpleNamespace(limits=np.array([[-2, 2]] * 6))
        rollout.controller = self._controller()
        rollout.motion_history = Mock()
        rollout.ik_telemetry = _IKTelemetry()
        rollout._sample_progress = Mock()
        endpoint = PINCH + [0.010, 0, 0]

        def execute(command):
            if isinstance(command, PoseMove):
                raise self._failure(endpoint)
            self.assertIsInstance(command, JointMove)
            rollout.last_command = command.target.astype(np.float32)
            rollout.steps += command.steps

        rollout.controller.execute = Mock(side_effect=execute)
        prediction = np.zeros(MOTION_OUTPUT_SIZE)
        prediction[2] = 0.15
        prediction[8:11] = (endpoint - POSITION_ORIGIN_M) / POSITION_SCALE_M
        prediction[11:17] = [1, 0, 0, 0, 1, 0]
        self.assertIsNone(rollout.run_predictions(np.stack([prediction, prediction])))
        self.assertEqual(rollout.macros, 1)
        self.assertEqual(rollout.controller_failures, 0)
        self.assertEqual(rollout.ik_telemetry.projections, 1)
        self.assertTrue(rollout.ik_telemetry.first_fault["projectable"])
        effective = rollout.motion_history.append.call_args.args[0]
        np.testing.assert_allclose(effective.position, endpoint)
        self.assertAlmostEqual(effective.gripper, 0.15)

    @staticmethod
    def _controller():
        controller = MotionController.__new__(MotionController)
        controller.frequency = 30
        controller.gripper_bounds = np.array([0, 1])
        controller.read_pinch = PINCH.copy
        controller.forward_pose = lambda q: (PINCH + [0.04 * q[0], 0, 0], np.eye(3), q[-1])
        return controller

    @staticmethod
    def _failure(position):
        return MotionFailure(
            "unreachable",
            position=position,
            fits=(
                IKFit(np.array([0.25, 0, 0, 0, 0]), 0.0001, np.deg2rad(17)),
                IKFit(np.array([0.45, 0, 0, 0, 0]), 0.0001, np.deg2rad(16.5)),
            ),
        )
