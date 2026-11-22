from unittest import TestCase

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout
from so101_diamond.motion import SPEED, JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.sim import FPS, DiamondSim


def _prediction(rollout: _MacroRollout) -> np.ndarray:
    prediction = np.zeros(MOTION_OUTPUT_SIZE)
    prediction[0] = 1
    prediction[2] = 0.43
    prediction[3:8] = rollout.last_command[:5] + [0.3, 0, 0, 0, 0]
    prediction[11:17] = [1, 0, 0, 0, 1, 0]
    return prediction


class MacroRolloutTest(TestCase):
    def test_rejected_pose_executes_bounded_fallback_and_requests_new_observation(self):
        with DiamondSim() as sim:
            sim.reset(250, "blue_up")
            rollout = _MacroRollout(
                sim,
                250,
                "blue_up",
                100,
                False,
                "assembly",
                True,
                True,
                spatial_joint_fallback=True,
            )
            initial = rollout.last_command.copy()
            prediction = _prediction(rollout)
            calls = []

            def execute(motion):
                calls.append(motion)
                if isinstance(motion, PoseMove):
                    raise MotionFailure("test pose rejection")
                rollout._send(motion.target)

            rollout.controller.execute = execute
            result = rollout.run_predictions(np.stack((prediction, prediction)))

            self.assertIsNone(result)
            self.assertEqual(len(calls), 2)
            self.assertIsInstance(calls[0], PoseMove)
            self.assertIsInstance(calls[1], JointMove)
            self.assertEqual(rollout.macros, 1)
            self.assertEqual(rollout.joint_fallbacks, 1)
            self.assertEqual(rollout.controller_failures, 0)

            joint = calls[1]
            expected = np.r_[prediction[3:8], prediction[2]]
            np.testing.assert_allclose(joint.target, expected)
            minimum_steps = np.ceil(np.max(np.abs(expected - initial) / SPEED) * FPS * 1.5)
            self.assertGreaterEqual(joint.steps, minimum_steps)
            position, frame, grip = rollout.controller.forward_pose(expected)
            row = rollout.motion_history.observe()[-1]
            np.testing.assert_allclose(row[:3], [1, 0, grip], atol=1e-6)
            np.testing.assert_array_equal(row[3:8], np.zeros(5))
            np.testing.assert_allclose(
                row[8:11], (position - POSITION_ORIGIN_M) / POSITION_SCALE_M, atol=1e-6
            )
            np.testing.assert_allclose(row[11:17], frame[:, :2].T.reshape(-1), atol=1e-6)

    def test_does_not_fallback_when_disabled_or_when_controls_already_emitted(self):
        for enabled, emitted in ((False, False), (True, True)):
            with self.subTest(enabled=enabled, emitted=emitted), DiamondSim() as sim:
                sim.reset(250, "blue_up")
                rollout = _MacroRollout(
                    sim,
                    250,
                    "blue_up",
                    100,
                    False,
                    "assembly",
                    False,
                    True,
                    spatial_joint_fallback=enabled,
                )
                calls = []

                def execute(motion, calls=calls, emitted=emitted, rollout=rollout):
                    calls.append(motion)
                    if emitted:
                        rollout._send(rollout.last_command)
                    raise MotionFailure("test pose rejection")

                rollout.controller.execute = execute
                prediction = _prediction(rollout)
                rollout.run_predictions(np.stack((prediction, prediction)))

                self.assertEqual(len(calls), 1)
                self.assertEqual(rollout.joint_fallbacks, 0)
                self.assertEqual(rollout.controller_failures, 1)
                self.assertEqual(rollout.steps, 1 + int(emitted))
