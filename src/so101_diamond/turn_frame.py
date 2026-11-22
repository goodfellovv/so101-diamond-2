"""Select a directed wrist frame from the known turn-station geometry."""

from math import cos, radians, sin

import numpy as np
import torch
from torch import Tensor, nn

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .expert import turn_axes, turn_frames
from .grasp_frame import orthonormal_axes
from .scene import TURN_XY

TURN_FRAME_CLASSES = 7
TURN_FRAME_RESIDUAL_SIZE = 3
TURN_FRAME_RADIUS_M = 0.035
TURN_FRAME_TOLERANCE_DEG = 18
MAX_TURN_RESIDUAL_DEG = 25


def split_turn_outputs(
    output: Tensor, *, with_residual: bool
) -> tuple[Tensor, Tensor, Tensor | None]:
    residual = None
    if with_residual:
        output, residual = (
            output[..., :-TURN_FRAME_RESIDUAL_SIZE],
            output[..., -TURN_FRAME_RESIDUAL_SIZE:],
        )
    return output[..., :-TURN_FRAME_CLASSES], output[..., -TURN_FRAME_CLASSES:], residual


def _rotation_from_sine_axis(values: Tensor) -> Tensor:
    axis = values.float()
    length = axis.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
    axis = axis * (sin(radians(MAX_TURN_RESIDUAL_DEG)) / length).clamp(max=1)
    cosine = (1 - axis.square().sum(-1)).sqrt()[..., None, None]
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))
    identity = torch.eye(3, device=axis.device, dtype=axis.dtype)
    # Rodrigues with the sine already in the skew matrix is regular at zero.
    return identity + skew + (skew @ skew) / (1 + cosine)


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

    @torch.no_grad()
    def residual_targets(self, targets: Tensor, classes: Tensor) -> Tensor:
        with torch.autocast(targets.device.type, enabled=False):
            frame = orthonormal_axes(targets[..., 11:17]).transpose(-1, -2)
            reference = self.frames[(classes - 1).clamp_min(0)].float()
            delta = frame @ reference
            return 0.5 * torch.stack(
                (
                    delta[..., 2, 1] - delta[..., 1, 2],
                    delta[..., 0, 2] - delta[..., 2, 0],
                    delta[..., 1, 0] - delta[..., 0, 1],
                ),
                dim=-1,
            )

    def forward(self, commands: Tensor, logits: Tensor, residual: Tensor | None = None) -> Tensor:
        selected = logits.argmax(-1)
        active = (selected != 0) & self._near(commands)
        reference = self.frames[(selected - 1).clamp_min(0)]
        raw = commands[..., 11:17]
        if residual is None:
            anchored = reference[..., :2, :].flatten(-2) + (raw - raw.detach())
        else:
            with torch.autocast(residual.device.type, enabled=False):
                delta = _rotation_from_sine_axis(residual)
                composed = delta @ reference.float().transpose(-1, -2)
                anchored = composed.transpose(-1, -2)[..., :2, :].flatten(-2)
        frame = torch.where(active[..., None], anchored, raw)
        return torch.cat((commands[..., :11], frame, commands[..., 17:]), dim=-1)
