from unittest import TestCase
from unittest.mock import patch

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout
from so101_diamond.motion import JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.sim import DiamondSim


class GripperRecoveryTest(TestCase):
    def test_rejected_nearby_pose_uses_only_the_learned_gripper_angle(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            rollout = _MacroRollout(
                sim, 0, "blue_up", 600, True, "first-lift", True,
                spatial=True, recover_gripper=True,
            )
            joints = rollout.last_command.copy()
            position, rotation, _ = rollout.controller.forward_pose(joints)
            prediction = np.zeros(MOTION_OUTPUT_SIZE)
            prediction[0] = 1
            prediction[2] = sim.limits[-1, 1]
            prediction[8:11] = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
            prediction[11:17] = rotation[:, :2].T.reshape(-1)

            with patch.object(rollout.controller, "execute") as execute:
                execute.side_effect = [MotionFailure("rejected"), None]
                self.assertIsNone(rollout.run_predictions(np.stack([prediction, prediction])))

            primary, recovery = [call.args[0] for call in execute.call_args_list]
            self.assertIsInstance(primary, PoseMove)
            self.assertIsInstance(recovery, JointMove)
            np.testing.assert_array_equal(recovery.target[:5], joints[:5])
            self.assertAlmostEqual(recovery.target[-1], prediction[2], places=6)
            self.assertEqual(rollout.macros, 1)
            self.assertEqual(rollout.controller_failures, 0)
            self.assertEqual(rollout.gripper_recoveries, 1)
            record = rollout.motion_history.observe()[-1]
            np.testing.assert_allclose(record[8:11], prediction[8:11], atol=1e-6)
