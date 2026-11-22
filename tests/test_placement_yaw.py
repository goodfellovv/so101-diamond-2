from math import cos, pi, radians, sin
from unittest import TestCase

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M, encode_cube_poses
from so101_diamond.grasp_frame import GraspFrameAnchor
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import (
    GRASP_FRAME_INDEX,
    MOTION_OUTPUT_SIZE,
    PLACEMENT_YAW_GATE_INDEX,
    PLACEMENT_YAW_RESIDUAL_INDEX,
)
from so101_diamond.placement_yaw import apply_placement_yaw, placement_yaw_losses
from so101_diamond.scene import CUBE_COUNT


def frame(yaw: float, tilt: float = 0) -> torch.Tensor:
    return torch.tensor(
        [cos(yaw) * cos(tilt), sin(yaw) * cos(tilt), -sin(tilt), -sin(yaw), cos(yaw), 0]
    )


class PlacementYawTest(TestCase):
    def test_uses_selected_directed_slot_heading_and_preserves_tilt(self):
        commands = torch.zeros(1, 4, MOTION_OUTPUT_SIZE)
        tilt = radians(12)
        commands[..., 11:17] = frame(radians(37), tilt)
        commands[..., PLACEMENT_YAW_GATE_INDEX] = 1
        commands[..., PLACEMENT_YAW_RESIDUAL_INDEX] = radians(25)
        commands[:, 3, PLACEMENT_YAW_GATE_INDEX] = -1
        headings = torch.tensor([[[0.0, 1.0], [-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]])
        scores = torch.zeros(1, 4, 6)
        scores[0, torch.arange(4), torch.tensor([3, 0, 4, 2])] = 5
        actual, active = apply_placement_yaw(commands, scores, headings)
        torch.testing.assert_close(actual[0, 0, 11:17], frame(radians(205), tilt))
        torch.testing.assert_close(actual[:, 1:], commands[:, 1:])
        torch.testing.assert_close(active, torch.tensor([[True, False, False, False]]))

    def test_endpoint_reference_ignores_static_and_inconsistent_selector_slots(self):
        commands = torch.zeros(1, 4, MOTION_OUTPUT_SIZE)
        tilt = radians(12)
        commands[..., 11:17] = frame(radians(37), tilt)
        commands[..., 8] = torch.tensor([1.0, 1.0, 2.1, 1.0])
        commands[..., PLACEMENT_YAW_GATE_INDEX] = torch.tensor([1.0, 1.0, 1.0, -1.0])
        commands[..., PLACEMENT_YAW_RESIDUAL_INDEX] = radians(25)
        headings = torch.tensor([[[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]])
        anchors = torch.tensor([[[1.0, 0.0], [1.15, 0.0], [1.0, 0.0], [1.7, 0.0]]])
        scores = torch.zeros(1, 4, 4)
        scores[0, 1, 3] = 2
        previous, previous_active = apply_placement_yaw(commands, scores, headings)
        self.assertFalse(previous_active[0, 0])
        torch.testing.assert_close(previous[0, 1, 11:17], frame(radians(115), tilt))

        actual, active = apply_placement_yaw(commands, scores, headings, endpoint_anchors=anchors)
        torch.testing.assert_close(active, torch.tensor([[True, True, False, False]]))
        torch.testing.assert_close(actual[0, :2, 11:17], frame(radians(205), tilt).expand(2, -1))
        self.assertTrue(torch.equal(actual[:, 2:], commands[:, 2:]))
        self.assertTrue(torch.equal(actual[..., :11], commands[..., :11]))

    def test_periodic_supervision_uses_nearest_valid_teacher_slot(self):
        commands = torch.zeros(1, 1, MOTION_OUTPUT_SIZE)
        commands[..., PLACEMENT_YAW_GATE_INDEX] = 4
        commands[..., PLACEMENT_YAW_RESIDUAL_INDEX] = 2 * pi + radians(15)
        headings = torch.tensor([[[0.0, 1.0], [-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]])
        anchors = torch.tensor([[[9.0, 9.0], [3.0, 3.0], [1.2, 0.9], [1.0, 0.9], [5.0, 5.0]]])
        target = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + 1)
        target[..., 8:10] = torch.tensor([1.0, 0.9])
        target[..., 11:17] = frame(radians(-165))
        target[..., PLACEMENT_YAW_GATE_INDEX] = 1
        target[..., -1] = 1
        gate, residual = placement_yaw_losses(commands, target, anchors, headings)
        self.assertLess(gate.item(), 0.02)
        self.assertLess(residual.item(), 1e-6)

        headings.zero_()
        gate, residual = placement_yaw_losses(commands, target, anchors, headings)
        self.assertGreater(gate.item(), 4)
        self.assertEqual(residual.item(), 0)

    def test_near_vertical_reference_keeps_xy_available_but_disables_yaw(self):
        pinch = torch.tensor([[0.22, 0.0, 0.07]])
        positions = np.array([[0.23, 0.0, 0.07], [0.30, 0.1, 0.015]] * 2)
        angles = np.array([[84], [0], [84], [0]])
        frames = Rotation.from_euler("y", angles, degrees=True).as_matrix()
        poses = torch.from_numpy(encode_cube_poses(positions, frames)).reshape(1, CUBE_COUNT, -1)
        model = MotionAnchors(use_held_placement_anchors=True)
        output = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + model.anchor_count + CUBE_COUNT)
        _, scores, _, headings = model.resolve(
            output, poses, pinch, pinch_frame=torch.eye(3).unsqueeze(0)
        )
        self.assertTrue(scores[..., -CUBE_COUNT:].isfinite().all())
        self.assertFalse(headings.any())

    def test_grasp_correction_cannot_replace_an_active_placement_heading(self):
        commands = torch.zeros(1, 1, MOTION_OUTPUT_SIZE)
        center = (np.array([0.20, 0.05, 0.015]) - POSITION_ORIGIN_M) / POSITION_SCALE_M
        commands[0, 0, 8:11] = torch.from_numpy(center)
        commands[0, 0, 11:17] = frame(radians(37))
        commands[..., GRASP_FRAME_INDEX] = 1
        commands[..., PLACEMENT_YAW_GATE_INDEX] = 1
        commands[..., PLACEMENT_YAW_RESIDUAL_INDEX] = radians(20)
        headings = torch.tensor([[[0.0, 1.0]]])
        placed, active = apply_placement_yaw(commands, torch.ones(1, 1, 1), headings)
        poses = torch.zeros(1, 1, 9)
        poses[0, 0, :3] = torch.from_numpy(center)
        poses[0, 0, 3:] = frame(0)
        corrected, _ = GraspFrameAnchor()(placed, poses)
        preserved, _ = GraspFrameAnchor()(placed, poses, suppress=active)
        self.assertFalse(torch.equal(corrected, placed))
        torch.testing.assert_close(preserved, placed)
