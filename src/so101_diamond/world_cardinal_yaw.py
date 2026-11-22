"""Learn signed world-axis yaw for upright PLACE motions."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .grasp_frame import UP_ALIGNMENT, orthonormal_axes, rotate_frame_yaw
from .motion_context import PLACEMENT_YAW_GATE_INDEX

WORLD_YAW_OUTPUTS = 5
WORLD_YAW_CLOSED_BIAS = -4.0
_DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
_GATE_CONFIDENCE = 0.8
_YAW_CONFIDENCE = 0.6


class WorldCardinalYawHead(nn.Linear):
    """Keep the legacy projection dimensions and checkpoint parameter layout."""

    def reset_parameters(self) -> None:
        super().reset_parameters()
        with torch.no_grad():
            self.weight[-WORLD_YAW_OUTPUTS:].zero_()
            self.bias[-WORLD_YAW_OUTPUTS:].zero_()
            self.bias[-WORLD_YAW_OUTPUTS] = WORLD_YAW_CLOSED_BIAS

    def forward(self, inputs: Tensor) -> Tensor:
        split = -WORLD_YAW_OUTPUTS
        original = F.linear(inputs, self.weight[:split], self.bias[:split])
        cardinal = F.linear(inputs, self.weight[split:], self.bias[split:])
        return torch.cat((original, cardinal), dim=-1)


def world_cardinal_yaw_loss(logits: Tensor, target: Tensor, weight: Tensor):
    frame = orthonormal_axes(target[..., 11:17])
    placement = (target[..., PLACEMENT_YAW_GATE_INDEX] > 0) & (frame[..., 2, 2] >= UP_ALIGNMENT)
    x, y = frame[..., 0, :2].unbind(-1)
    target_yaw = torch.stack((x, y, -x, -y), dim=-1).argmax(-1)
    gates, classes = logits[..., 0], logits[..., 1:]
    gate_loss = F.binary_cross_entropy_with_logits(gates, placement.float(), reduction="none")
    gate_loss = (gate_loss * weight).sum() / weight.sum().clamp_min(1)
    class_loss = F.cross_entropy(classes.transpose(1, 2), target_yaw, reduction="none")
    positive = weight * placement
    count = positive.sum().clamp_min(1)
    class_loss = (class_loss * positive).sum() / count
    accuracy = ((classes.argmax(-1) == target_yaw) * positive).sum() / count
    return gate_loss, class_loss, accuracy


def apply_world_cardinal_yaw(command: Tensor, logits: Tensor) -> tuple[Tensor, Tensor]:
    frame = orthonormal_axes(command[..., 11:17])
    score, selected = logits[..., 1:].float().softmax(-1).max(-1)
    gate = logits[..., 0].float().sigmoid() >= _GATE_CONFIDENCE
    active = gate & (score >= _YAW_CONFIDENCE) & (frame[..., 2, 2] >= UP_ALIGNMENT)
    heading = frame.new_tensor(_DIRECTIONS)[selected]
    snapped = rotate_frame_yaw(frame, F.normalize(frame[..., 0, :2], dim=-1), heading)
    orientation = torch.where(active[..., None], snapped.to(command.dtype), command[..., 11:17])
    return torch.cat((command[..., :11], orientation, command[..., 17:]), dim=-1), active
