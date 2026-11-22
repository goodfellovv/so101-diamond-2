import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts.init_joint_target_head import extend_head
from scripts.prepare_gripper_only import _episode_stops, _gripper_only_labels
from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout, _predict_macros
from so101_diamond.motion import CartesianLine, JointMove, PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.sim import DiamondSim


class GripperOnlyGateTest(TestCase):
    def test_preceding_action_and_explicit_physical_reset_labels(self):
        start = np.arange(0, 14, 2)
        episode = np.array([0, 0, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(_episode_stops(start, start + 2, episode), [8, 12, 14])
        params = np.ones((len(start), 13), dtype=np.float64)
        frames = {
            "action": np.ones((14, 6), dtype=np.float32),
            "observation.state": np.zeros((14, 6), dtype=np.float32),
        }
        frames["action"][:, 5] = 0.42
        frames["action"][5, 0] = 0.75
        frames["observation.state"][8, :5] = 1
        macros = {
            "start": start,
            "episode_index": episode,
            "kind": np.array([0, 0, 1, 0, 0, 0, 0]),
            "params": params,
        }
        labels = _gripper_only_labels(macros, frames, np.array([False, True, True]))
        np.testing.assert_array_equal(labels, [-1, 1, -1, 0, 1, 1, 0])
        self.assertEqual(labels.dtype, np.int8)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            _episode_stops(start, start + 2, episode + 1)

    def test_warm_expansion_preserves_legacy_and_joint_target_rows(self):
        weight = torch.arange(42, dtype=torch.float32).reshape(21, 2)
        bias = torch.arange(21, dtype=torch.float32)
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            output = Path(temporary) / "output"
            source.mkdir()
            config = {"use_spatial_motions": True, "use_joint_target_head": True}
            (source / "config.json").write_text(json.dumps(config))
            save_file(
                {"model.action_head.weight": weight, "model.action_head.bias": bias},
                source / "model.safetensors",
            )
            extend_head(source, output, gripper_only=True)
            actual = load_file(output / "model.safetensors")
            output_config = json.loads((output / "config.json").read_text())
            self.assertTrue(output_config["use_gripper_only_gate"])
        insertion = len(bias) - JOINT_TARGET_SIZE
        expected_weight = torch.cat((weight[:insertion], torch.zeros(1, 2), weight[insertion:]))
        expected_bias = torch.cat((bias[:insertion], torch.tensor([-4.0]), bias[insertion:]))
        torch.testing.assert_close(actual["model.action_head.weight"], expected_weight)
        torch.testing.assert_close(actual["model.action_head.bias"], expected_bias)

    def test_gate_changes_only_confident_spatial_joint_moves(self):
        cases = [
            (False, 4.0, 0, PoseMove),
            (True, 1.0, 0, PoseMove),
            (True, 4.0, 1, CartesianLine),
            (True, 4.0, 0, JointMove),
        ]
        with DiamondSim() as sim:
            for enabled, logit, kind, expected in cases:
                with self.subTest(enabled=enabled, logit=logit, kind=kind):
                    sim.reset(0, "blue_up")
                    rollout = _MacroRollout(
                        sim,
                        0,
                        "blue_up",
                        600,
                        False,
                        "first-lift",
                        True,
                        spatial=True,
                        use_gripper_only_gate=enabled,
                        use_joint_endpoints=expected is JointMove,
                    )
                    arm_target = rollout.last_command.copy()
                    position, rotation, _ = rollout.controller.forward_pose(arm_target)
                    prediction = np.zeros(MOTION_OUTPUT_SIZE + 1 + JOINT_TARGET_SIZE)
                    prediction[kind] = 1
                    prediction[2] = 0.42
                    prediction[8:11] = (
                        position - [0, 0, 0.041] - POSITION_ORIGIN_M
                    ) / POSITION_SCALE_M
                    prediction[11:17] = rotation[:, :2].T.reshape(-1)
                    prediction[MOTION_OUTPUT_SIZE] = logit
                    prediction[-JOINT_TARGET_SIZE:] = 100.0
                    with patch.object(rollout.controller, "execute") as execute:
                        rollout.run_motion(prediction)
                    motion = execute.call_args.args[0]
                    self.assertIsInstance(motion, expected)
                    self.assertEqual(rollout.gripper_only_motions, int(expected is JointMove))
                    if isinstance(motion, JointMove):
                        np.testing.assert_array_equal(motion.target[:5], arm_target[:5])
                        self.assertAlmostEqual(motion.target[5], 0.42)
                        history = rollout.motion_history.observe()[-1]
                        actual = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
                        np.testing.assert_allclose(history[8:11], actual)
                        self.assertEqual(rollout.joint_endpoint_candidates, 0)

    def test_runtime_requests_both_optional_tails_in_the_same_forward(self):
        motion = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + 1 + JOINT_TARGET_SIZE)
        policy = SimpleNamespace(
            config=SimpleNamespace(use_gripper_only_gate=True, use_joint_target_head=True),
            predict_motion_chunk_with_routing=Mock(return_value=(motion, None, None)),
        )
        observations = [{"observation.state": np.zeros(6, dtype=np.float32)}]
        np.testing.assert_array_equal(
            _predict_macros(policy, lambda batch: batch, observations, 1), motion.numpy()
        )
        _, options = policy.predict_motion_chunk_with_routing.call_args
        self.assertEqual(options, {"with_gripper_only_gate": True, "with_joint_fallback": True})
