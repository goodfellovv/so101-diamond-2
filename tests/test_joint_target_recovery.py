from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout, _predict_macros
from so101_diamond.motion import SPEED, JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.sim import FPS, DiamondSim


class JointTargetRecoveryTest(TestCase):
    def test_rejected_pose_uses_safe_joint_target_and_reobserves_with_effective_history(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            rollout, target, prediction = self._prediction(sim)
            with patch.object(rollout.controller, "execute") as execute:
                execute.side_effect = [MotionFailure("rejected"), None]
                self.assertIsNone(rollout.run_predictions(np.stack((prediction, prediction))))

            primary, recovery = [call.args[0] for call in execute.call_args_list]
            self.assertIsInstance(primary, PoseMove)
            self.assertIsInstance(recovery, JointMove)
            np.testing.assert_array_equal(recovery.target, target)
            self.assertGreaterEqual(
                recovery.steps, np.max(np.abs(target - rollout.last_command) / SPEED) * FPS * 1.5
            )
            self.assertEqual(rollout.macros, 1)
            self.assertEqual(rollout.controller_failures, 0)
            self.assertEqual(
                rollout.joint_target_report(),
                {"joint_target_candidates": 1, "joint_target_recoveries": 1},
            )
            record = rollout.motion_history.observe()[-1]
            position, frame, _ = rollout.controller.forward_pose(target)
            expected_position = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
            np.testing.assert_allclose(record[8:11], expected_position)
            np.testing.assert_allclose(record[11:17], frame[:, :2].T.reshape(-1), atol=1e-7)

    def test_can_disable_recovery_and_rejects_spatially_inconsistent_joint_targets(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), DiamondSim() as sim:
                sim.reset(0, "blue_up")
                rollout, _, prediction = self._prediction(sim, enabled=enabled)
                prediction[8] += 0.10 / POSITION_SCALE_M
                reject = patch.object(rollout.controller, "execute", side_effect=MotionFailure)
                with reject as execute:
                    rollout.run_predictions(prediction[None])
                execute.assert_called_once()
                self.assertEqual(rollout.steps, 1)
                self.assertEqual(rollout.controller_failures, 1)
                self.assertEqual(rollout.joint_target_candidates, int(enabled))
                self.assertEqual(rollout.joint_target_recoveries, 0)

    def test_clearance_checks_interpolation_before_any_servo_step(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            rollout, target, _ = self._prediction(sim)
            start = rollout.last_command.copy()
            self.assertTrue(rollout.controller.joint_path_above_table(target, sim.state))

            def distance(_model, data, _table, _geom, _distmax, _segment):
                shoulder_offset = data.qpos[rollout.controller.joint_addresses[0]] - start[0]
                return -0.001 if 0.07 < shoulder_offset < 0.13 else 0.002

            with patch("so101_diamond.motion.mujoco.mj_geomDistance", side_effect=distance):
                self.assertFalse(rollout.controller.joint_path_above_table(target, sim.state))
            self.assertEqual(rollout.steps, 0)
            np.testing.assert_array_equal(rollout.last_command, start)

    def test_runtime_requests_joint_endpoints_only_from_the_enriched_checkpoint(self):
        motion = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE)
        policy = SimpleNamespace(
            config=SimpleNamespace(use_joint_target_head=True),
            predict_motion_chunk_with_routing=Mock(return_value=(motion, None, None)),
        )
        observations = [{"observation.state": np.zeros(6, dtype=np.float32)}]
        np.testing.assert_array_equal(
            _predict_macros(policy, lambda batch: batch, observations, 1), motion.numpy()
        )
        _, options = policy.predict_motion_chunk_with_routing.call_args
        self.assertEqual(options, {"with_joint_fallback": True})

    @staticmethod
    def _prediction(sim, *, enabled=True):
        rollout = _MacroRollout(
            sim,
            0,
            "blue_up",
            600,
            False,
            "first-lift",
            True,
            spatial=True,
            recover_joint_target=enabled,
        )
        target = rollout.last_command.astype(np.float64)
        target[0] += 0.18
        position, frame, gripper = rollout.controller.forward_pose(target)
        prediction = np.zeros(MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE)
        prediction[0] = 1
        prediction[2] = gripper
        prediction[8:11] = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
        prediction[11:17] = (frame @ np.diag([-1, -1, 1]))[:, :2].T.reshape(-1)
        prediction[MOTION_OUTPUT_SIZE:] = target[:JOINT_TARGET_SIZE]
        return rollout, target, prediction
