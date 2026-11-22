from unittest import TestCase

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.grasp_frame import orthonormal_axes
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE, PLACEMENT_YAW_GATE_INDEX
from so101_diamond.world_cardinal_yaw import (
    WORLD_YAW_OUTPUTS,
    WorldCardinalYawHead,
    apply_world_cardinal_yaw,
    world_cardinal_yaw_loss,
)


class WorldCardinalYawTest(TestCase):
    def test_head_warm_projection_is_bitwise_preserved(self):
        original = torch.nn.Linear(61, 49)
        extended = WorldCardinalYawHead(61, 49 + WORLD_YAW_OUTPUTS)
        with torch.no_grad():
            extended.weight[:49].copy_(original.weight)
            extended.bias[:49].copy_(original.bias)
        features = torch.randn(3, 6, 61)
        output = extended(features)
        self.assertTrue(torch.equal(output[..., :49], original(features)))
        self.assertTrue(torch.all(output[..., 49].sigmoid() < 0.8))

    def test_snap_uses_signed_cardinal_and_preserves_tilt(self):
        rotations = Rotation.from_euler("xyz", [[10, 15, 32]] * 4 + [[0, 90, 30]], degrees=True)
        command = torch.randn(1, 5, MOTION_OUTPUT_SIZE)
        axes = rotations.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(5, 6)
        command[0, :, 11:17] = torch.from_numpy(axes)
        logits = torch.tensor([[[8., -4, -4, 8, -4]] * 5])
        logits[0, 1, 0] = -4  # Closed by the learned gate.
        logits[0, 2, 1:] = 0  # Ambiguous orientation class.
        logits[0, 3, 1:] = torch.tensor([-4, -4, -4, 8])
        corrected, active = apply_world_cardinal_yaw(command, logits)
        self.assertEqual(active.tolist(), [[True, False, False, True, False]])
        self.assertTrue(torch.equal(command[~active], corrected[~active]))
        self.assertTrue(torch.equal(command[..., :11], corrected[..., :11]))
        self.assertTrue(torch.equal(command[..., 17:], corrected[..., 17:]))
        frames = orthonormal_axes(corrected[0, [0, 3], 11:17]).transpose(-1, -2)
        delta = Rotation.from_euler("z", [[180 - 32], [-90 - 32]], degrees=True)
        expected = delta * rotations[[0, 3]]
        np.testing.assert_allclose(frames.numpy(), expected.as_matrix(), atol=1e-6)

    def test_class_gradients_apply_only_to_valid_upright_place(self):
        target = torch.zeros(1, 6, MOTION_OUTPUT_SIZE + 1)
        yaw = Rotation.from_euler("z", [[0], [90], [180], [-90], [0], [0]], degrees=True)
        axes = yaw.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(6, 6)
        target[0, :, 11:17] = torch.from_numpy(axes)
        target[0, :4, PLACEMENT_YAW_GATE_INDEX] = 1
        target[0, 5, PLACEMENT_YAW_GATE_INDEX] = 1
        target[0, 5, 11:17] = torch.tensor([0, 0, -1, 0, 1, 0])
        weight = torch.tensor([[1, 1, 1, 0, 1, 1]])
        scores = torch.zeros(1, 6, WORLD_YAW_OUTPUTS, requires_grad=True)
        gate, yaw_loss, _ = world_cardinal_yaw_loss(scores, target, weight)
        (gate + yaw_loss).backward()
        self.assertEqual(scores.grad[0, :3, 1:].argmin(-1).tolist(), [0, 1, 2])
        self.assertTrue(torch.all(scores.grad[0, 3:, 1:] == 0))
        self.assertTrue(torch.all(scores.grad[0, :3, 0] < 0))
        self.assertTrue(torch.all(scores.grad[0, 4:, 0] > 0))
