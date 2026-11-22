from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout, _predict_macros
from so101_diamond.motion import SPEED, JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.pinch_kinematics import PinchKinematics
from so101_diamond.sim import FPS, DiamondSim


class JointTargetRecoveryTest(TestCase):
    def test_native_joint_endpoint_uses_only_learned_kind_jaw_and_timing(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            rollout, target, prediction = self._prediction(sim, enabled=False)
            rollout.use_joint_endpoints = True
            prediction[8:17] = np.nan
            prediction[17:19] = np.log1p([2, 3])
            with patch.object(rollout.controller, "execute") as execute:
                self.assertIsNone(rollout.run_motion(prediction))

            execute.assert_called_once()
            executed = execute.call_args.args[0]
            self.assertIsInstance(executed, JointMove)
            np.testing.assert_array_equal(executed.target, target)
            self.assertGreater(executed.steps, 2)
            self.assertEqual(executed.settle, 3)
            self.assertEqual(
                rollout.joint_endpoint_report(),
                {"joint_endpoint_candidates": 1, "joint_endpoint_motions": 1},
            )
            record = rollout.motion_history.observe()[-1]
            position, frame, _ = rollout.controller.forward_pose(target)
            expected = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
            np.testing.assert_allclose(record[8:11], expected)
            np.testing.assert_allclose(record[11:17], frame[:, :2].T.flatten(), atol=1e-7)

    def test_rejected_native_candidate_falls_back_to_spatial_pose(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            for reject in ("limits", "clearance", "nonfinite"):
                with self.subTest(reject=reject):
                    rollout, _, prediction = self._prediction(sim)
                    rollout.use_joint_endpoints = True
                    if reject == "limits":
                        prediction[-1] = 99.0
                    elif reject == "nonfinite":
                        prediction[-1] = np.nan
                    controller = rollout.controller
                    with (
                        patch.object(controller, "execute") as execute,
                        patch.object(
                            controller, "joint_path_above_table", return_value=False
                        ) as clearance,
                    ):
                        rollout.run_motion(prediction)
                    execute.assert_called_once()
                    self.assertIsInstance(execute.call_args.args[0], PoseMove)
                    self.assertEqual(clearance.call_count, int(reject == "clearance"))
                    self.assertEqual(rollout.joint_endpoint_candidates, 1)
                    self.assertEqual(rollout.joint_endpoint_motions, 0)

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


class JointTargetFKLossTest(TestCase):
    def test_weighted_loss_uses_only_valid_joint_targets_and_preserves_gradients(self):
        kinematics = PinchKinematics()
        expected = torch.zeros(1, 3, JOINT_TARGET_SIZE)
        estimated = expected.clone()
        estimated[..., 0] = torch.tensor([0.15, 0.8, -0.2])
        estimated.requires_grad_()
        valid = torch.tensor([[True, False, True]])
        weights = torch.tensor([[0.1, 3.0, 0.4]])
        loss = kinematics.loss(estimated, expected, valid, sample_weight=weights)
        first = kinematics.loss(estimated[..., :1, :], expected[..., :1, :], valid[..., :1])
        third = kinematics.loss(estimated[..., 2:, :], expected[..., 2:, :], valid[..., 2:])
        torch.testing.assert_close(loss, (first * 0.1 + third * 0.4) / 0.5)
        loss.backward()
        self.assertGreater(estimated.grad[0, 0].abs().max().item(), 0)
        self.assertGreater(estimated.grad[0, 2].abs().max().item(), 0)
        self.assertEqual(estimated.grad[0, 1].abs().max().item(), 0.0)
        self.assertEqual(
            kinematics.loss(estimated, expected, ~torch.ones_like(valid), sample_weight=weights)
            .detach()
            .item(),
            0.0,
        )
