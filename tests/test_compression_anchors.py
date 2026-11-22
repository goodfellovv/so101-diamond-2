from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M, encode_cube_poses
from so101_diamond.expert import COMPRESSION_SIDES, Expert
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import CUBE_COUNT, GOAL_XY, HALF_CUBE, QUADRANTS, STAGING_OFFSET


class CompressionAnchorsTest(TestCase):
    def test_compression_appends_the_teachers_xy_points_and_keeps_learned_selection(self):
        centers = GOAL_XY + STAGING_OFFSET * QUADRANTS
        centers += [[0.002, -0.004], [0.001, 0.003], [0.004, -0.002], [-0.003, 0.001]]
        order = [2, 0, 3, 1]
        positions = np.column_stack((centers[order], np.full(CUBE_COUNT, HALF_CUBE)))
        frames = np.tile(np.eye(3), (CUBE_COUNT, 1, 1))
        poses = torch.from_numpy(encode_cube_poses(positions, frames)).reshape(1, CUBE_COUNT, -1)
        pinch = torch.tensor([[0.25, 0.04, 0.08]])
        original_width = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
        original = torch.zeros(1, 1, original_width)
        _, _, original_anchors = MotionAnchors()(original, poses, pinch)

        output = torch.zeros(1, 1, original_width + MotionAnchors.compression_anchor_count)
        output[..., 8:10] = torch.tensor([0.1, -0.2])
        chosen = 8
        output[..., original_width + chosen] = 5
        commands, scores, anchors = MotionAnchors(use_compression_anchors=True)(
            output, poses, pinch
        )
        torch.testing.assert_close(anchors[:, : MotionAnchors.anchor_count], original_anchors)

        teacher = Expert.__new__(Expert)
        teacher.sim = SimpleNamespace(cube_positions=positions)
        teacher.placed = np.argsort(order).tolist()
        teacher._gripper = Mock()
        teacher._pose = Mock()
        teacher._line = Mock()
        expected = []
        for axis, side in COMPRESSION_SIDES:
            teacher._line.reset_mock()
            teacher._push_pair(axis, side)
            expected.extend(call.args[0][:2] for call in teacher._line.call_args_list[:3])
        new_anchors = anchors[0, MotionAnchors.anchor_count :]
        points = new_anchors.numpy() * POSITION_SCALE_M + POSITION_ORIGIN_M[:2]
        np.testing.assert_allclose(points, expected, atol=1e-7, rtol=0)
        self.assertEqual(scores.argmax(-1).item(), MotionAnchors.anchor_count + chosen)
        torch.testing.assert_close(commands[0, 0, 8:10], new_anchors[chosen] + output[0, 0, 8:10])
