"""Select a directed wrist frame from the known turn-station geometry."""

from math import cos, radians

import numpy as np
import torch
from torch import Tensor, nn

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .expert import turn_axes, turn_frames
from .grasp_frame import orthonormal_axes
from .scene import TURN_XY

TURN_FRAME_CLASSES = 7
TURN_FRAME_RADIUS_M = 0.035
TURN_FRAME_TOLERANCE_DEG = 18


class TurnFrameAnchor(nn.Module):
    def __init__(self, shoulder_xy: np.ndarray) -> None:
        super().__init__()
        radial, tangent = turn_axes(shoulder_xy)
        frames = [
            frame.as_matrix().T for sign in (-1, 1) for frame in turn_frames(radial, tangent, sign)
        ]
        self.register_buffer(
            "frames", torch.tensor(np.stack(frames), dtype=torch.float32), persistent=False
        )
        xy = (TURN_XY - POSITION_ORIGIN_M[:2]) / POSITION_SCALE_M
        self.register_buffer("center", torch.from_numpy(xy).float(), persistent=False)

    def _near(self, commands: Tensor) -> Tensor:
        distance_sq = (commands[..., 8:10].float() - self.center).square().sum(-1)
        return distance_sq <= (TURN_FRAME_RADIUS_M / POSITION_SCALE_M) ** 2

    def labels(self, target: Tensor, turn: Tensor) -> Tensor:
        axes = orthonormal_axes(target[..., 11:17])
        trace = (axes[..., None, :, :] * self.frames).sum((-1, -2))
        similarity, closest = trace.max(-1)
        minimum = 1 + 2 * cos(radians(TURN_FRAME_TOLERANCE_DEG))
        return torch.where(turn & self._near(target) & (similarity >= minimum), closest + 1, 0)

    def forward(self, commands: Tensor, logits: Tensor) -> Tensor:
        selected = logits.argmax(-1)
        active = (selected != 0) & self._near(commands)
        reference = self.frames[(selected - 1).clamp_min(0)][..., :2, :].flatten(-2)
        raw = commands[..., 11:17]
        frame = torch.where(active[..., None], reference + (raw - raw.detach()), raw)
        return torch.cat((commands[..., :11], frame, commands[..., 17:]), dim=-1)
