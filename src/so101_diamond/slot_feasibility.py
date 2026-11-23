"""Score whether a held cube can be placed into each staging slot."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import normalize

from .placement_routing import STAGING_CENTERS
from .scene import CUBE_COUNT, GOAL_YAW


class SlotFeasibility(nn.Module):
    """Use one shared scorer for all candidate positions."""

    def __init__(self, features: int):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(features, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, observations: Tensor) -> Tensor:
        return self.scorer(observations).squeeze(-1)


def feasibility_features(
    joints: Tensor,
    images: Tensor | None,
    *,
    carried: nn.Module | None = None,
    staged: nn.Module | None = None,
    reference_slots: Tensor | None = None,
) -> Tensor:
    """Encode sensor observations and fixed candidate geometry for the shared scorer."""
    slots = joints.new_tensor(STAGING_CENTERS)
    angles = joints.new_tensor(GOAL_YAW)
    cosine, sine = angles.cos(), angles.sin()
    batch = len(joints)
    context = [joints.sin(), joints.cos()]
    local = [
        ((slots - slots.mean(dim=0)) / 0.050).expand(batch, -1, -1),
        torch.stack((cosine, sine), dim=-1).expand(batch, -1, -1),
    ]
    if carried is not None:
        pinch, frame = carried.pinch(joints)
        held, center, rotation = carried.heads(carried.crop(images, pinch), joints)
        probabilities = rotation.softmax(-1)
        orientation = carried.orientations[probabilities.argmax(dim=-1)]
        world_center = pinch + (frame @ center[..., None]).squeeze(-1)
        local.append((slots - world_center[:, None, :2]) / 0.150)
        x, y = orientation[:, 0, :2].unbind(-1)
        desired = normalize(
            torch.stack((x[:, None] * cosine - y[:, None] * sine,
                         x[:, None] * sine + y[:, None] * cosine), dim=-1),
            dim=-1,
        )
        local.append(desired)
        context.extend((held.sigmoid()[:, None], center / 0.020, probabilities))
    if staged is not None:
        occupancy = staged(images, joints).softmax(-1)
        local.append(occupancy)
        context.append(occupancy.flatten(1))
    if reference_slots is not None:
        local.append((slots - slots[reference_slots, None]) / 0.050)
        original = torch.arange(CUBE_COUNT, device=joints.device) == reference_slots[:, None]
        local.append(original[..., None].to(joints.dtype))
    shared = torch.cat(context, dim=-1)[:, None, :].expand(-1, CUBE_COUNT, -1)
    return torch.cat((shared, *local), dim=-1)
