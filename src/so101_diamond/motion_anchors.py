"""Metric reference points for the ACT motion decoder."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .motion_context import MOTION_OUTPUT_SIZE
from .scene import CUBE_COUNT, GOAL_XY, QUADRANTS, STAGING_OFFSET, TURN_XY


class MotionAnchors(nn.Module):
    anchor_count = 3 * CUBE_COUNT + 3

    def __init__(self) -> None:
        super().__init__()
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

    def forward(
        self, output: Tensor, poses: Tensor, pinch: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        palm = ((pinch[..., :2] - self.origin) / POSITION_SCALE_M).unsqueeze(1)
        anchors = torch.cat(
            (poses[..., :2].float(), palm, self.table.expand(len(poses), -1, -1)), 1
        )
        raw, scores = output.float().split((MOTION_OUTPUT_SIZE, self.anchor_count), dim=-1)
        probabilities = scores.softmax(-1)
        picked = F.one_hot(scores.argmax(-1), self.anchor_count)
        choice = probabilities + (picked - probabilities).detach()
        xy = (choice[..., None] * anchors[:, None]).sum(-2) + raw[..., 8:10]
        commands = torch.cat((raw[..., :8], xy, raw[..., 10:]), dim=-1)
        return commands, scores, anchors
