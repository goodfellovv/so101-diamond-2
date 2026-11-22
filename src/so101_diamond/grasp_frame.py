"""Align a learned top-down grasp yaw to signed axes from estimated cube poses."""

from math import cos, radians

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .motion_context import GRASP_FRAME_INDEX
from .scene import HALF_CUBE

NEAR_CUBE_M = 0.018
CUBE_HEIGHT_TOLERANCE_M = 0.007
TOOL_MIN_Z_M = 0.012
TOOL_MAX_Z_M = 0.085
UP_ALIGNMENT = cos(radians(35))
HORIZONTAL_AXIS_MAX_Z = 0.25


def orthonormal_axes(frame: Tensor) -> Tensor:
    x, y = frame.float().unflatten(-1, (2, 3)).unbind(-2)
    x = normalize(x, dim=-1, eps=1e-6)
    y = normalize(y - (x * y).sum(-1, keepdim=True) * x, dim=-1, eps=1e-6)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-2)


def rotate_frame_yaw(axes: Tensor, jaw: Tensor, heading: Tensor) -> Tensor:
    """Rotate the first two frame axes around world up."""
    cosine = (jaw * heading).sum(-1)[..., None, None]
    sine = (jaw[..., 0] * heading[..., 1] - jaw[..., 1] * heading[..., 0])[..., None, None]
    xy = axes[..., :2, :2]
    perpendicular = torch.stack((-xy[..., 1], xy[..., 0]), dim=-1)
    rotated = cosine * xy + sine * perpendicular
    return torch.cat((rotated, axes[..., :2, 2:]), dim=-1).flatten(-2)


class GraspFrameAnchor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "origin", torch.from_numpy(POSITION_ORIGIN_M).float(), persistent=False
        )

    def _proposal(
        self, commands: Tensor, centers: Tensor, cube_axes: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        tool = commands[..., 8:11].float() * POSITION_SCALE_M + self.origin
        axes = orthonormal_axes(commands[..., 11:17])
        horizontal = cube_axes[..., 2].abs() < HORIZONTAL_AXIS_MAX_Z
        resting = (
            ((centers[..., 2] - HALF_CUBE).abs() <= CUBE_HEIGHT_TOLERANCE_M)
            & (cube_axes[..., 2].abs().amax(-1) >= UP_ALIGNMENT)
            & (cube_axes[..., 2, :].square().sum(-1) > 0.99)
            & horizontal.any(-1)
        )
        delta = tool[:, :, None, :2] - centers[:, None, :, :2]
        distances = delta.square().sum(-1).masked_fill(~resting[:, None], torch.inf)
        distance, nearest = distances.min(-1)
        batches = torch.arange(len(centers), device=centers.device)[:, None]
        candidates = cube_axes[batches, nearest]
        eligible = (
            (distance <= NEAR_CUBE_M**2)
            & (tool[..., 2] >= TOOL_MIN_Z_M)
            & (tool[..., 2] <= TOOL_MAX_Z_M)
            & (axes[..., 2, 2] >= UP_ALIGNMENT)
        )
        return axes, candidates, eligible

    def forward(
        self,
        commands: Tensor,
        poses: Tensor,
        target: Tensor | None = None,
        *,
        suppress: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        centers = poses[..., :3].float() * POSITION_SCALE_M + self.origin
        cube_axes = orthonormal_axes(poses[..., 3:])
        axes, candidates, eligible = self._proposal(commands, centers, cube_axes)
        jaw = normalize(axes[..., 0, :2], dim=-1, eps=1e-6)
        directions = normalize(candidates[..., :2], dim=-1, eps=1e-6)
        match = (directions * jaw.unsqueeze(-2)).sum(-1)
        score = match.abs().masked_fill(candidates[..., 2].abs() >= HORIZONTAL_AXIS_MAX_Z, -1)
        closest = score.argmax(-1, keepdim=True)
        direction = directions.gather(-2, closest[..., None].expand(-1, -1, -1, 2)).squeeze(-2)
        signed = torch.where(match.gather(-1, closest) >= 0, direction, -direction)

        # Rotate about world up so the chosen jaw yaw does not change the predicted tilt.
        snapped = rotate_frame_yaw(axes, jaw, signed)
        yaw = commands[..., 11:17]
        corrected = yaw + (snapped - yaw).detach()
        use_anchor = eligible & (commands[..., GRASP_FRAME_INDEX] > 0)
        if suppress is not None:
            use_anchor = use_anchor & ~suppress
        frame = torch.where(use_anchor[..., None], corrected, yaw)
        output = torch.cat((commands[..., :11], frame, commands[..., 17:]), dim=-1)

        gate_target = None
        if target is not None:
            _, _, qualifies = self._proposal(target, centers, cube_axes)
            gate_target = target[..., GRASP_FRAME_INDEX] * qualifies
        return output, gate_target
