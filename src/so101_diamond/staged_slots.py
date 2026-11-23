"""Estimate local staging-slot occupancy from calibrated RGB views and measured joints."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_pose import CameraProjection
from .pinch_kinematics import PinchKinematics
from .placement_routing import STAGING_CENTERS
from .scene import CAMERAS, CUBE_COUNT, HALF_CUBE

PATCH_SIZE = 16
PATCH_RADIUS_M = 0.022
PATCH_SHAPE = (len(CAMERAS), CUBE_COUNT, 6, PATCH_SIZE, PATCH_SIZE)
PRESENT_XY_M = 0.018
PRESENT_HEIGHT_M = 0.007


def slot_targets(xy_error: np.ndarray, height_error: np.ndarray, staged: np.ndarray) -> np.ndarray:
    """Return empty (0), present (1), or stably staged (2) for each slot."""
    present = ((xy_error <= PRESENT_XY_M) & (height_error[..., None] <= PRESENT_HEIGHT_M)).any(-2)
    if (staged & ~present).any():
        raise ValueError("A stable slot has no nearby cube")
    return present.astype(np.uint8) + staged.astype(np.uint8)


def slot_metrics(logits: Tensor, targets: Tensor) -> dict:
    probabilities = logits.softmax(-1)
    return {
        name: {
            str(threshold): {
                "positives_by_slot": actual.sum(0).tolist(),
                "false_vacant_by_slot": (actual & ~accepted).sum(0).tolist(),
                "false_blocked_by_slot": (~actual & accepted).sum(0).tolist(),
                "exact_mask": int((accepted == actual).all(-1).sum()),
            }
            for threshold in (0.25, 0.5, 0.75)
            for accepted in (score >= threshold,)
        }
        for name, score, actual in (
            ("present", probabilities[..., 1:].sum(-1), targets > 0),
            ("staged", probabilities[..., 2], targets == 2),
        )
    }


class StagedSlots(CameraProjection):
    """Return three state logits per physical slot for two uint8 RGB views and measured q."""

    def __init__(self):
        super().__init__()
        self.pinch = PinchKinematics()
        axis = torch.linspace(-PATCH_RADIUS_M, PATCH_RADIUS_M, PATCH_SIZE)
        heights = torch.tensor([HALF_CUBE, 2 * HALF_CUBE])
        z, y, x = torch.meshgrid(heights, axis, axis, indexing="ij")
        centers = torch.from_numpy(STAGING_CENTERS).float()
        centers = F.pad(centers, (0, 1))
        sites = centers[:, None] + torch.stack((x, y, z), -1).reshape(-1, 3)
        self.register_buffer("sites", sites[None], persistent=False)
        self.register_buffer(
            "centers", centers + torch.tensor([0, 0, 2 * HALF_CUBE]), persistent=False
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        self.visibility = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        self.head = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3))

    def crop(self, images: Tensor) -> Tensor:
        height, width = images.shape[-2:]
        pixels, _ = self.pixels(self.sites, (height, width))
        grid = (2 * pixels + 1) / pixels.new_tensor([width, height]) - 1
        grid = grid.expand(len(images), -1, -1, -1, -1).reshape(
            -1, CUBE_COUNT, 2 * PATCH_SIZE**2, 2
        )
        views = F.grid_sample(images.flatten(0, 1).float() / 255, grid, align_corners=False)
        views = views.reshape(len(images), len(CAMERAS), 3, CUBE_COUNT, 2, PATCH_SIZE, PATCH_SIZE)
        return views.permute(0, 1, 3, 4, 2, 5, 6).flatten(3, 4)

    def classify(self, crops: Tensor, joints: Tensor) -> Tensor:
        pinch, _ = self.pinch(joints)
        points = torch.cat((pinch[:, None], self.centers.expand(len(pinch), -1, -1)), dim=1)
        pixels, depth = self.pixels(points[:, None], (PATCH_SIZE, PATCH_SIZE))
        radius = 0.5 * PATCH_SIZE * PATCH_RADIUS_M * self.focal[None, :, None, None, None]
        radius = radius / depth[..., 1:, :]
        delta = ((pixels[..., :1, :] - pixels[..., 1:, :]) / radius).squeeze(2).clamp(-4, 4)
        arm = torch.stack((pinch[:, 2] / 0.08, joints[:, -1]), dim=-1)
        geometry = torch.cat((delta, arm[:, None, None].expand_as(delta)), dim=-1)
        weights = self.visibility(geometry).sigmoid()
        features = self.encoder(crops.flatten(0, 2)).unflatten(0, crops.shape[:3])
        return self.head((features * weights).sum(1) / (0.5 + weights.sum(1)))

    def forward(self, images: Tensor, joints: Tensor) -> Tensor:
        return self.classify(self.crop(images), joints)
