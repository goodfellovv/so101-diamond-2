"""Learn a directed yaw residual on a held cube's selected staging anchor."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .cube_labels import POSITION_SCALE_M
from .grasp_frame import UP_ALIGNMENT, orthonormal_axes, rotate_frame_yaw
from .motion_context import PLACEMENT_YAW_GATE_INDEX, PLACEMENT_YAW_RESIDUAL_INDEX

HELD_MATCH_DISTANCE_M = 0.025


def _gather_headings(headings: Tensor, slots: Tensor) -> Tensor:
    return headings.gather(1, slots[..., None].expand(-1, -1, 2))


def _nearest_held_heading(xy: Tensor, anchors: Tensor, headings: Tensor) -> tuple[Tensor, Tensor]:
    held_anchors = anchors[:, -headings.shape[1] :]
    delta = xy[..., None] - held_anchors.transpose(1, 2)[:, None]
    distances = delta.square().sum(-2).masked_fill(~headings.any(-1)[:, None], torch.inf)
    distance, slot = distances.min(-1)
    return _gather_headings(headings, slot), distance <= (
        HELD_MATCH_DISTANCE_M / POSITION_SCALE_M
    ) ** 2


def _with_residual(headings: Tensor, residual: Tensor) -> Tensor:
    perpendicular = torch.stack((-headings[..., 1], headings[..., 0]), dim=-1)
    return residual.cos()[..., None] * headings + residual.sin()[..., None] * perpendicular


def apply_placement_yaw(
    commands: Tensor,
    scores: Tensor,
    headings: Tensor,
    *,
    endpoint_anchors: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    headings = headings.detach()
    if endpoint_anchors is None:
        offset = scores.shape[-1] - headings.shape[1]
        selected = scores.argmax(-1) - offset
        reference = _gather_headings(headings, selected.clamp_min(0))
        matched = selected >= 0
    else:
        reference, matched = _nearest_held_heading(
            commands[..., 8:10].detach(), endpoint_anchors.detach(), headings
        )
    axes = orthonormal_axes(commands[..., 11:17])
    jaw = F.normalize(axes[..., 0, :2], dim=-1, eps=1e-6)
    active = (
        matched
        & reference.any(-1)
        & (axes[..., 2, 2] >= UP_ALIGNMENT)
        & (commands[..., PLACEMENT_YAW_GATE_INDEX] > 0)
    )
    heading = _with_residual(reference.float(), commands[..., PLACEMENT_YAW_RESIDUAL_INDEX])
    aligned = rotate_frame_yaw(axes, jaw, heading)
    frame = torch.where(active[..., None], aligned, commands[..., 11:17])
    return torch.cat((commands[..., :11], frame, commands[..., 17:]), dim=-1), active


def placement_yaw_losses(
    commands: Tensor, target: Tensor, anchors: Tensor, headings: Tensor
) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        reference, matched = _nearest_held_heading(target[..., 8:10], anchors, headings)
        axes = orthonormal_axes(target[..., 11:17])
        target_jaw = F.normalize(axes[..., 0, :2], dim=-1, eps=1e-6)
        supervised = (
            (target[..., PLACEMENT_YAW_GATE_INDEX] > 0)
            & matched
            & (axes[..., 2, 2] >= UP_ALIGNMENT)
        )
    weight = target[..., -1]
    gate_error = F.binary_cross_entropy_with_logits(
        commands[..., PLACEMENT_YAW_GATE_INDEX], supervised.to(commands.dtype), reduction="none"
    )
    gate_loss = (gate_error * weight).sum() / weight.sum().clamp_min(1)
    heading = _with_residual(reference, commands[..., PLACEMENT_YAW_RESIDUAL_INDEX])
    periodic_error = 1 - (heading * target_jaw).sum(-1).clamp(-1, 1)
    residual_weight = weight * supervised
    residual_loss = (periodic_error * residual_weight).sum() / residual_weight.sum().clamp_min(1)
    return gate_loss, residual_loss
