from argparse import ArgumentParser
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M
from so101_diamond.macro_rollout import _MacroRollout, add_cli_arguments
from so101_diamond.motion import MotionController, MotionFailure, PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE, MotionHistory
from so101_diamond.sim import FPS


class MotionHistoryDurationTest(TestCase):
    def test_history_uses_the_velocity_limited_duration_without_changing_servo_commands(self):
        expected = PoseMove(POSITION_ORIGIN_M, np.eye(3), 0.0, 2, 3)
        old, old_commands = self._rollout(enabled=False)
        new, new_commands = self._rollout(enabled=True)
        for rollout in (old, new):
            rollout.controller._solve_frame.return_value = np.array([0.75, 0, 0, 0, 0])
            with patch("so101_diamond.macro_rollout.decode_motion", return_value=expected):
                rollout._execute(np.zeros(MOTION_OUTPUT_SIZE))

        self.assertEqual(old.steps, 13)
        self.assertEqual(new.steps, old.steps)
        np.testing.assert_array_equal(new_commands, old_commands)
        old_history = old.motion_history.observe()[-1]
        new_history = new.motion_history.observe()[-1]
        np.testing.assert_array_equal(new_history[:17], old_history[:17])
        np.testing.assert_array_equal(new_history[18:], old_history[18:])
        self.assertAlmostEqual(old_history[17], np.log1p(2), places=6)
        self.assertAlmostEqual(new_history[17], np.log1p(10), places=6)
        self.assertEqual(old.motion_history_duration_updates, 0)
        self.assertEqual(new.motion_history_duration_updates, 1)
        self.assertEqual(new.motion_history_added_ticks, 8)

    def test_completed_recoveries_keep_their_already_bounded_duration(self):
        for joint_fallback in (False, True):
            with self.subTest(joint_fallback=joint_fallback):
                rollout, commands = self._rollout(enabled=True)
                rollout.recover_joint_target = joint_fallback
                rollout.recover_gripper = not joint_fallback
                rollout.controller._solve_frame.side_effect = MotionFailure("rejected pose")
                expected = PoseMove(POSITION_ORIGIN_M, np.eye(3), 0.5, 2, 3)
                prediction = np.zeros(MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE)
                prediction[MOTION_OUTPUT_SIZE] = 0.75
                with patch("so101_diamond.macro_rollout.decode_motion", return_value=expected):
                    rollout._execute(prediction)

                ticks = 10 if joint_fallback else 4
                record = rollout.motion_history.observe()[-1]
                self.assertEqual(len(commands), ticks + expected.settle)
                self.assertAlmostEqual(record[17], np.log1p(ticks), places=6)
                self.assertEqual(rollout.motion_history_duration_updates, 0)
                self.assertEqual(rollout.motion_history_added_ticks, 0)

    def test_cli_flag_is_opt_in(self):
        parser = ArgumentParser()
        add_cli_arguments(parser)
        arguments = ["checkpoint", "--report", "report.json"]
        self.assertFalse(parser.parse_args(arguments).record_executed_motion_duration)
        self.assertTrue(
            parser.parse_args(
                arguments + ["--record-executed-motion-duration"]
            ).record_executed_motion_duration
        )

    @staticmethod
    def _rollout(*, enabled: bool):
        rollout = _MacroRollout.__new__(_MacroRollout)
        rollout.limit = 100
        rollout.steps = 0
        rollout.spatial = True
        rollout.recover_joint_target = False
        rollout.recover_gripper = False
        rollout.recover_upward_line = False
        rollout.gripper_recoveries = 0
        rollout.joint_target_candidates = 0
        rollout.joint_target_recoveries = 0
        rollout.sim = SimpleNamespace(limits=np.tile([-1.0, 1.0], (6, 1)), state=np.zeros(6))
        rollout.last_command = np.zeros(6)
        rollout.motion_history = MotionHistory()
        rollout.record_executed_motion_duration = enabled
        rollout.motion_history_duration_updates = 0
        rollout.motion_history_added_ticks = 0
        rollout._staged_grasp_veto = Mock(return_value=False)
        rollout._sample_progress = Mock()
        commands = []

        def send(value):
            commands.append(value.copy())
            rollout.last_command = value.copy()
            rollout.steps += 1

        controller = MotionController.__new__(MotionController)
        controller.frequency = FPS
        controller.gripper_bounds = [-1.0, 1.0]
        controller.send = send
        controller._solve_frame = Mock()
        controller.forward_pose = Mock(side_effect=lambda q: (POSITION_ORIGIN_M, np.eye(3), q[-1]))
        controller.joint_path_above_table = Mock(return_value=True)
        rollout.controller = controller
        return rollout, commands
