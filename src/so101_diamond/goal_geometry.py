"""Relative goal features from learned RGB poses and measured robot joints."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor, nn
from torch.nn.functional import normalize

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE, QUADRANTS, STAGING_OFFSET, TURN_XY


class GoalGeometry(nn.Module):
    output_size = CUBE_COUNT * (3 * CUBE_COUNT + 5)

    def __init__(self) -> None:
        super().__init__()
        geometry = {
            "goal": GOAL_XY,
            "staging": GOAL_XY + STAGING_OFFSET * QUADRANTS,
            "turn": TURN_XY[None],
        }
        for name, xy in geometry.items():
            points = np.column_stack((xy, np.full(len(xy), HALF_CUBE)))
            points = (points - POSITION_ORIGIN_M) / POSITION_SCALE_M
            self.register_buffer(name, torch.from_numpy(points).float(), persistent=False)
        frames = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
        self.register_buffer("axes", torch.from_numpy(frames[..., :2]).float(), persistent=False)
        self.register_buffer(
            "origin", torch.from_numpy(POSITION_ORIGIN_M).float(), persistent=False
        )

    def forward(self, poses: Tensor, pinch: Tensor) -> Tensor:
        xyz = poses[..., :3].float()
        directed = poses[..., 3:].float().unflatten(-1, (2, 3))
        x = normalize(directed[:, :, 0], dim=-1)
        y = directed[:, :, 1]
        y = normalize(y - (x * y).sum(-1, keepdim=True) * x, dim=-1)
        xy = torch.stack((x, y), dim=-1)
        heading_match = torch.einsum("bcpk,spk->bcs", xy, self.axes) / 2
        blue_up = torch.linalg.cross(x, y)[..., 2:3]
        pinch = (pinch - self.origin)[:, None] / POSITION_SCALE_M

        def distance(points: Tensor) -> Tensor:
            return torch.linalg.vector_norm(xyz[:, :, None] - points, dim=-1)

        features = torch.cat(
            (
                distance(self.goal),
                distance(self.staging),
                heading_match,
                blue_up,
                xyz - pinch,
                distance(self.turn),
            ),
            dim=-1,
        )
        return features.flatten(1)
