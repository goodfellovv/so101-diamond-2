"""Predict a signed jaw heading in the requested staging slot's local frame."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .grasp_frame import UP_ALIGNMENT, orthonormal_axes, rotate_frame_yaw
from .motion_context import PLACEMENT_YAW_GATE_INDEX
from .scene import GOAL_YAW

_GATE_CONFIDENCE = 0.8
_MIN_DIRECTION_LENGTH = 0.3


def _rotate(direction: Tensor, basis: Tensor) -> Tensor:
    x, y = direction.unbind(-1)
    cosine, sine = basis.unbind(-1)
    return torch.stack((cosine * x - sine * y, sine * x + cosine * y), dim=-1)


class DesiredStagingYaw(nn.Sequential):
    def __init__(self, input_size: int, chunk_size: int):
        super().__init__(nn.Linear(input_size, 64), nn.SiLU(), nn.Linear(64, chunk_size + 2))
        with torch.no_grad():
            self[-1].weight.zero_()
            self[-1].bias.zero_()
        yaw = torch.from_numpy(GOAL_YAW).float()
        self.register_buffer(
            "slot_heading", torch.stack((yaw.cos(), yaw.sin()), -1), persistent=False
        )

    def losses(self, outputs: Tensor, slots: Tensor, target: Tensor, weight: Tensor):
        direction, gates = outputs[..., -2:].float(), outputs[..., :-2].float()
        axes = orthonormal_axes(target[..., 11:17])
        valid = (target[..., PLACEMENT_YAW_GATE_INDEX] > 0) & (axes[..., 2, 2] >= UP_ALIGNMENT)
        jaw = F.normalize(axes[..., 0, :2], dim=-1)
        inverse = self.slot_heading[slots] * jaw.new_tensor((1, -1))
        relative = _rotate(jaw, inverse[:, None])
        gate_errors = F.binary_cross_entropy_with_logits(gates, valid.float(), reduction="none")
        gate_loss = (gate_errors * weight).sum() / weight.sum().clamp_min(1)
        yaw_errors = (direction[:, None] - relative).square().mean(-1)
        positive = valid * weight
        count = positive.sum().clamp_min(1)
        yaw_loss = (yaw_errors * positive).sum() / count
        with torch.no_grad():
            unit = F.normalize(direction, dim=-1)
            dot = (unit[:, None] * relative).sum(-1).clamp(-1, 1)
            error_deg = (torch.rad2deg(dot.acos()) * positive).sum() / count
            confident = self._confident(direction, gates)
            recall = (confident * positive).sum() / count
        return gate_loss, yaw_loss, error_deg, recall

    @staticmethod
    def _confident(direction: Tensor, gates: Tensor) -> Tensor:
        # Short predicted vectors indicate an ambiguous signed heading.
        return (gates.sigmoid() >= _GATE_CONFIDENCE) & (
            direction.norm(dim=-1, keepdim=True) >= _MIN_DIRECTION_LENGTH
        )

    def apply_yaw(self, command: Tensor, outputs: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
        direction, gates = outputs[..., -2:].float(), outputs[..., :-2].float()
        axes = orthonormal_axes(command[..., 11:17])
        active = self._confident(direction, gates) & (axes[..., 2, 2] >= UP_ALIGNMENT)
        world = _rotate(F.normalize(direction, dim=-1), self.slot_heading[slots])
        snapped = rotate_frame_yaw(axes, F.normalize(axes[..., 0, :2], dim=-1), world[:, None])
        orientation = torch.where(active[..., None], snapped.to(command.dtype), command[..., 11:17])
        return torch.cat((command[..., :11], orientation, command[..., 17:]), dim=-1), active
