"""Learn a small target logit adjustment near the requested staging slot."""

import torch
from torch import Tensor, nn

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .placement_routing import STAGED_HEIGHT_TOLERANCE_M, STAGING_CENTERS
from .scene import CUBE_COUNT, HALF_CUBE
from .waypoint_labels import TaskPhase

SLOT_TARGET_RADIUS_M = 0.020


class SlotActiveTargetBias(nn.Module):
    """Score each supported RGB cube independently under the learned phase posterior."""

    def __init__(self):
        super().__init__()
        centers = torch.empty((CUBE_COUNT, 3), dtype=torch.float32)
        centers[:, :2] = torch.as_tensor(STAGING_CENTERS)
        centers[:, 2] = HALF_CUBE
        centers = (centers - torch.as_tensor(POSITION_ORIGIN_M).float()) / POSITION_SCALE_M
        self.register_buffer("centers", centers, persistent=False)
        self.phase_scores = nn.Linear(4, len(TaskPhase))
        nn.init.zeros_(self.phase_scores.weight)
        nn.init.zeros_(self.phase_scores.bias)

    def forward(self, poses: Tensor, slots: Tensor, phase_posterior: Tensor) -> Tensor:
        valid = torch.isfinite(poses).all(-1)
        relative = (poses[..., :3].float() - self.centers[slots, None]) * POSITION_SCALE_M
        relative = relative.masked_fill(~valid[..., None], 0)
        xy_squared = relative[..., :2].square().sum(-1)
        supported = (
            valid
            & (xy_squared <= SLOT_TARGET_RADIUS_M**2)
            & (relative[..., 2].abs() <= STAGED_HEIGHT_TOLERANCE_M)
        )
        scaled = relative / SLOT_TARGET_RADIUS_M
        radius = xy_squared / SLOT_TARGET_RADIUS_M**2
        features = torch.cat((scaled, radius[..., None]), dim=-1)
        features = features.masked_fill(~supported[..., None], 0)
        by_phase = self.phase_scores(features)
        # The target loss can train this adjustment without changing the phase through its weights.
        residual = (by_phase * phase_posterior.detach()[:, None]).sum(-1)
        return residual.masked_fill(~supported, 0)
