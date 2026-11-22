"""Metric reference points for the ACT motion decoder."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .expert import COMPRESSION_MARGIN, COMPRESSION_SIDES, FIXED_PAD_OFFSET, PAD_EDGE_REACH
from .motion_context import MOTION_OUTPUT_SIZE
from .scene import CUBE_COUNT, GOAL_CENTER, GOAL_XY, HALF_CUBE, QUADRANTS, STAGING_OFFSET, TURN_XY


class MotionAnchors(nn.Module):
    anchor_count = 3 * CUBE_COUNT + 3
    compression_anchor_count = 3 * len(COMPRESSION_SIDES)

    def __init__(self, *, use_compression_anchors: bool = False) -> None:
        super().__init__()
        self.use_compression_anchors = use_compression_anchors
        table = np.vstack(
            (
                POSITION_ORIGIN_M[:2],
                GOAL_XY,
                GOAL_XY + STAGING_OFFSET * QUADRANTS,
                TURN_XY,
            )
        )
        points = (table - POSITION_ORIGIN_M[:2]) / POSITION_SCALE_M
        self.register_buffer("table", torch.from_numpy(points).float(), persistent=False)
        self.register_buffer(
            "origin", torch.from_numpy(POSITION_ORIGIN_M[:2]).float(), persistent=False
        )

    def _compression_xy(self, centers: Tensor) -> Tensor:
        points = []
        pad_distance = HALF_CUBE + PAD_EDGE_REACH
        for axis, side in COMPRESSION_SIDES:
            outward, pair = (side * centers[..., axis]).topk(2, dim=-1)
            cross = centers[..., 1 - axis].gather(-1, pair).amin(-1) + FIXED_PAD_OFFSET
            start = side * (outward[:, 0] + pad_distance + COMPRESSION_MARGIN)
            goal_extent = abs(GOAL_XY[0, axis] - GOAL_CENTER[axis])
            finish = GOAL_CENTER[axis] + side * (goal_extent + pad_distance)
            retreat = finish + side * COMPRESSION_MARGIN
            along = torch.stack(
                (
                    start,
                    torch.full_like(start, float(finish)),
                    torch.full_like(start, float(retreat)),
                ),
                dim=-1,
            )
            across = cross[:, None].expand_as(along)
            coordinates = (along, across) if axis == 0 else (across, along)
            points.append(torch.stack(coordinates, dim=-1))
        return torch.cat(points, dim=1)

    def forward(
        self, output: Tensor, poses: Tensor, pinch: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        palm = ((pinch[..., :2] - self.origin) / POSITION_SCALE_M).unsqueeze(1)
        cubes = poses[..., :2].float()
        anchors = torch.cat((cubes, palm, self.table.expand(len(poses), -1, -1)), dim=1)
        if self.use_compression_anchors:
            points = self._compression_xy(cubes * POSITION_SCALE_M + self.origin)
            normalized = (points - self.origin) / POSITION_SCALE_M
            anchors = torch.cat((anchors, normalized), dim=1)
        anchor_count = anchors.shape[1]
        raw, scores = output.float().split((MOTION_OUTPUT_SIZE, anchor_count), dim=-1)
        probabilities = scores.softmax(-1)
        picked = F.one_hot(scores.argmax(-1), anchor_count)
        choice = probabilities + (picked - probabilities).detach()
        xy = (choice[..., None] * anchors[:, None]).sum(-2) + raw[..., 8:10]
        commands = torch.cat((raw[..., :8], xy, raw[..., 10:]), dim=-1)
        return commands, scores, anchors
