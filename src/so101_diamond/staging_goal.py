"""Learn a staging goal per macro while retaining the original ACT projection."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .grasp_frame import orthonormal_axes
from .motion_context import MOTION_OUTPUT_SIZE
from .scene import CUBE_COUNT

STAGING_GOAL_IGNORE = -1
STAGING_GOAL_NONE = CUBE_COUNT
STAGING_GOAL_CLASSES = CUBE_COUNT + 1
STAGING_GOAL_NONE_BIAS = 2.0
CLOSED_JAW_MAX_RAD = 0.25
UP_ALIGNMENT = 0.90


class StagingGoalProjection(nn.Module):
    def __init__(self, motion: nn.Linear) -> None:
        super().__init__()
        self.motion = motion
        self.goal = nn.Linear(
            motion.in_features,
            STAGING_GOAL_CLASSES,
            device=motion.weight.device,
            dtype=motion.weight.dtype,
        )
        with torch.no_grad():
            self.goal.weight.zero_()
            self.goal.bias.zero_()
            self.goal.bias[STAGING_GOAL_NONE] = STAGING_GOAL_NONE_BIAS

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.cat((self.motion(inputs), self.goal(inputs)), dim=-1)


def staging_goal_loss(logits: Tensor, labels: Tensor, weight: Tensor) -> tuple[Tensor, dict]:
    if (
        logits.ndim != 3
        or logits.shape[-1] != STAGING_GOAL_CLASSES
        or labels.shape != logits.shape[:-1]
        or weight.shape != labels.shape
        or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
        or torch.any((labels < STAGING_GOAL_IGNORE) | (labels > STAGING_GOAL_NONE))
    ):
        raise ValueError("Expected aligned staging goal classes [-1, 4] and macro weights")
    errors = F.cross_entropy(
        logits.float().transpose(1, 2),
        labels.long(),
        ignore_index=STAGING_GOAL_IGNORE,
        reduction="none",
    )
    predicted = logits.argmax(dim=-1)
    slot = (labels >= 0) & (labels < STAGING_GOAL_NONE)
    no_goal = labels == STAGING_GOAL_NONE
    groups = torch.stack((slot, no_goal))
    weights = weight.float() * groups
    totals = weights.sum(dim=(1, 2))
    denominator = torch.where(totals > 0, totals, 1.0)
    means = (errors * weights).sum(dim=(1, 2)) / denominator
    accuracy = ((predicted == labels) * weights).sum(dim=(1, 2)) / denominator
    loss = means.sum() / (totals > 0).sum().clamp_min(1)
    return loss, {
        "staging_goal_loss": loss.detach().item(),
        "staging_slot_loss": means[0].detach().item(),
        "staging_no_goal_loss": means[1].detach().item(),
        "staging_slot_accuracy": accuracy[0].detach().item(),
        "staging_no_goal_accuracy": accuracy[1].detach().item(),
        "staging_slot_examples": int((slot & (weight > 0)).sum()),
        "staging_no_goal_examples": int((no_goal & (weight > 0)).sum()),
    }


def staging_goal_eligible(command: Tensor, logits: Tensor, joints: Tensor, confidence: float):
    probability, label = logits.float().softmax(dim=-1).max(dim=-1)
    smooth = command[..., :2].argmax(dim=-1) == 0
    upright = orthonormal_axes(command[..., 11:17])[..., 2, 2] >= UP_ALIGNMENT
    closed = (joints[:, None, -1] <= CLOSED_JAW_MAX_RAD) & (command[..., 2] <= CLOSED_JAW_MAX_RAD)
    return (label < STAGING_GOAL_NONE) & (probability >= confidence) & smooth & upright & closed


def condition_staging_logits(
    command: Tensor, logits: Tensor, active: Tensor, anchor_slice: slice, scale: float
) -> Tensor:
    if scale == 0:
        return command
    start = MOTION_OUTPUT_SIZE + anchor_slice.start
    stop = MOTION_OUTPUT_SIZE + anchor_slice.stop
    scores = command[..., start:stop]
    goal = logits[..., :CUBE_COUNT].float()
    if scores.shape != goal.shape or active.shape != goal.shape[:-1] or active.dtype != torch.bool:
        raise ValueError("Staging goal residual requires four staging anchors per macro")
    residual = scale * (goal - goal.mean(dim=-1, keepdim=True)).tanh()
    adjusted = torch.where(active[..., None], scores + residual.to(scores.dtype), scores)
    return torch.cat((command[..., :start], adjusted, command[..., stop:]), dim=-1)
