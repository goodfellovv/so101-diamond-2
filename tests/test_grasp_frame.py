from math import cos, radians, sin
from unittest import TestCase

import torch

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.grasp_frame import GraspFrameAnchor
from so101_diamond.motion_context import GRASP_FRAME_INDEX, MOTION_OUTPUT_SIZE


class GraspFrameTest(TestCase):
    def test_snap_preserves_tilt_signed_yaw_and_raw_gradient(self):
        anchor = GraspFrameAnchor()
        commands, poses = self._scene()
        commands.requires_grad_()
        output, _ = anchor(commands, poses)

        tilt = radians(12)
        expected = torch.tensor([-cos(tilt), 0, -sin(tilt), 0, -1, 0])
        torch.testing.assert_close(output[0, 0, 11:17], expected, atol=1e-6, rtol=0)
        output[..., 11:17].sum().backward()
        torch.testing.assert_close(commands.grad[..., 11:17], torch.ones(1, 1, 6))

    def test_gate_and_physical_guards_apply_to_prediction_and_label(self):
        anchor = GraspFrameAnchor()
        commands, poses = self._scene()
        commands = commands.repeat(1, 4, 1)
        commands[0, 1, GRASP_FRAME_INDEX] = -1
        commands[0, 2, 8] += 0.020 / POSITION_SCALE_M
        commands[0, 3, 10] += 0.070 / POSITION_SCALE_M
        target = commands.clone()
        target[..., GRASP_FRAME_INDEX] = 1

        output, labels = anchor(commands, poses, target)
        torch.testing.assert_close(output[:, 1:], commands[:, 1:])
        torch.testing.assert_close(labels, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))

        poses[..., 2] += 0.03 / POSITION_SCALE_M
        output, labels = anchor(commands, poses, target)
        torch.testing.assert_close(output, commands)
        torch.testing.assert_close(labels, torch.zeros(1, 4))

    @staticmethod
    def _scene():
        origin = torch.tensor(POSITION_ORIGIN_M, dtype=torch.float32)
        poses = torch.zeros(1, 1, 9)
        poses[0, 0, :3] = (torch.tensor([0.20, 0.05, 0.015]) - origin) / POSITION_SCALE_M
        poses[0, 0, 3:] = torch.tensor([1, 0, 0, 0, 1, 0])
        commands = torch.zeros(1, 1, MOTION_OUTPUT_SIZE)
        commands[..., GRASP_FRAME_INDEX] = 1
        commands[0, 0, 8:11] = (torch.tensor([0.20, 0.05, 0.04]) - origin) / POSITION_SCALE_M
        yaw, tilt = radians(142), radians(12)
        commands[0, 0, 11:17] = torch.tensor(
            [cos(yaw) * cos(tilt), sin(yaw) * cos(tilt), -sin(tilt), -sin(yaw), cos(yaw), 0]
        )
        return commands, poses
