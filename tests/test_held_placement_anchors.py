from unittest import TestCase

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M, encode_cube_poses
from so101_diamond.expert import gripper_frame
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, QUADRANTS, STAGING_OFFSET


class HeldPlacementAnchorsTest(TestCase):
    @staticmethod
    def _poses(positions, frames):
        encoded = encode_cube_poses(np.asarray(positions), frames)
        return torch.from_numpy(encoded).reshape(1, CUBE_COUNT, -1)

    def test_all_slots_match_expert_offset_transfer_and_preserve_prior_anchors(self):
        pinch = np.array([0.23, -0.04, 0.08])
        measured = Rotation.from_euler("xyz", [11, -22, 37], degrees=True)
        held_rotation = Rotation.from_euler("xyz", [8, 16, -27], degrees=True)
        local_offset = np.array([0.011, -0.009, 0.005])
        cube = pinch + measured.apply(local_offset)
        frames = np.tile(np.eye(3), (CUBE_COUNT, 1, 1))
        frames[2] = (measured * held_rotation).as_matrix()
        poses = self._poses(
            [[0.19, 0.1, 0.015], pinch + [0.022, 0, 0.011], cube, [0.20, -0.11, 0.015]],
            frames,
        )
        position = torch.tensor(pinch[None], dtype=torch.float32)
        pinch_frame = torch.tensor(measured.as_matrix()[None], dtype=torch.float32)
        original_count = MotionAnchors.anchor_count + MotionAnchors.compression_anchor_count
        original_output = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + original_count)
        _, _, original = MotionAnchors(use_compression_anchors=True)(
            original_output, poses, position
        )

        output = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + original_count + CUBE_COUNT)
        output[..., 8:10] = torch.tensor([0.13, -0.05])
        output[..., 11:17] = torch.arange(6)
        output[..., MOTION_OUTPUT_SIZE + original_count + 2] = 5
        model = MotionAnchors(use_compression_anchors=True, use_held_placement_anchors=True)
        commands, scores, anchors = model(output, poses, position, pinch_frame=pinch_frame)
        torch.testing.assert_close(anchors[:, :original_count], original)

        expected = []
        staging = GOAL_XY + STAGING_OFFSET * QUADRANTS
        goal = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1])
        for center, rotation in zip(staging, goal, strict=True):
            jaw = (rotation * held_rotation.inv()).as_matrix()[:, 0]
            expected.append(center - gripper_frame(jaw).apply(local_offset)[:2])
        placed = anchors[0, original_count:].numpy() * POSITION_SCALE_M + POSITION_ORIGIN_M[:2]
        np.testing.assert_allclose(placed, expected, atol=1e-7, rtol=0)
        self.assertEqual(scores.argmax(-1).item(), original_count + 2)
        torch.testing.assert_close(
            commands[0, 0, 8:10], anchors[0, original_count + 2] + output[0, 0, 8:10]
        )
        torch.testing.assert_close(commands[..., 11:17], output[..., 11:17])

    def test_unavailable_held_anchors_are_masked_for_policy_and_teacher_selection(self):
        model = MotionAnchors(use_held_placement_anchors=True)
        original_count = model.anchor_count
        output = torch.zeros(1, 1, MOTION_OUTPUT_SIZE + original_count + CUBE_COUNT)
        output[..., MOTION_OUTPUT_SIZE + original_count :] = 99
        pose = self._poses(
            [[0.23, -0.04, 0.025], [0.31, -0.04, 0.07], [0.23, 0.05, 0.016], [0.2, 0.1, 0.02]],
            np.tile(np.eye(3), (CUBE_COUNT, 1, 1)),
        )
        pinch = torch.tensor([[0.23, -0.04, 0.045]])
        commands, scores, anchors = model(
            output, pose, pinch, pinch_frame=torch.eye(3).unsqueeze(0)
        )
        self.assertTrue(scores[..., original_count:].isneginf().all())
        self.assertTrue(commands.isfinite().all())

        teacher_xy = torch.tensor([[[2.1, 0.75]]])
        anchors[:, original_count] = teacher_xy[:, 0]
        self.assertNotEqual(model.nearest(teacher_xy, anchors, scores).item(), original_count)
