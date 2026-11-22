"""Refine coarse cube poses using calibrated projections into fixed RGB cameras."""

from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cube_labels import POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .scene import CUBE_COUNT, RGB_CAMERAS, camera_axes

# The search covers 32 mm laterally and 24 mm vertically around each coarse center.
XY_OFFSETS_M = torch.linspace(-0.032, 0.032, 9)
Z_OFFSETS_M = torch.linspace(-0.024, 0.024, 5)


class _Refinement(NamedTuple):
    poses: Tensor
    coarse: Tensor
    centers: Tensor
    scores: Tensor


class CameraProjection(nn.Module):
    """Project world positions into the two fixed RGB views."""

    def __init__(self):
        super().__init__()
        origins, axes, fovys = zip(*RGB_CAMERAS.values(), strict=True)
        bases = np.stack([camera_axes(p, aim) for p, aim in zip(origins, axes, strict=True)])
        bases[:, 1:] *= -1  # Image rows increase downwards and depth increases forwards.
        self.register_buffer(
            "camera_origins", torch.tensor(origins, dtype=torch.float32), persistent=False
        )
        self.register_buffer("camera_bases", torch.from_numpy(bases).float(), persistent=False)
        self.register_buffer(
            "focal", torch.from_numpy(1 / np.tan(np.deg2rad(fovys) / 2)).float(), persistent=False
        )

    def pixels(self, xyz: Tensor, image_shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
        h, w = image_shape
        relative = xyz[:, None] - self.camera_origins[None, :, None, None, :]
        camera = (relative[..., None, :] * self.camera_bases[None, :, None, None]).sum(-1)
        depth = camera[..., 2:].clamp_min(0.03)
        focal = self.focal[None, :, None, None, None]
        projected = camera[..., :2] * focal / depth
        units = projected.new_tensor([h, h])
        return (units * projected + projected.new_tensor([w, h]) - 1) / 2, depth


class ProjectedRGBFeatures(CameraProjection):
    """A shared image stem with metric sampling in the fixed camera views."""

    channels_per_view = 24
    feature_channels = len(RGB_CAMERAS) * channels_per_view

    def __init__(self):
        super().__init__()
        channels = self.channels_per_view
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 5, stride=2, padding=2),
            nn.GroupNorm(6, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(6, channels),
            nn.SiLU(),
        )

        self.register_buffer(
            "position_origin", torch.from_numpy(POSITION_ORIGIN_M).float(), persistent=False
        )

    def _image_grid(
        self, points: Tensor, image_shape: tuple[int, int], feature_shape: tuple[int, int]
    ) -> Tensor:
        """Return sampling coordinates for normalized world points and the stride-2 stem."""
        rows, cols = feature_shape
        xyz = self.position_origin + points.float() * POSITION_SCALE_M
        pixels, _ = self.pixels(xyz, image_shape)
        return (pixels + 1) / pixels.new_tensor([cols, rows]) - 1

    def _sample(
        self, features: Tensor, points: Tensor, image_shape: tuple[int, int], batch: int
    ) -> Tensor:
        rows, cols = features.shape[-2:]
        grid = self._image_grid(points, image_shape, (rows, cols))
        samples = F.grid_sample(
            features.float(), grid.flatten(0, 1), align_corners=False, padding_mode="zeros"
        )
        # Keep both views as distinct features in the scoring and orientation heads.
        return samples.unflatten(0, (batch, -1)).permute(0, 3, 4, 1, 2).flatten(-2)


class CalibratedCubePoseEncoder(ProjectedRGBFeatures):
    """Score metric candidate centers using local features from both camera views."""

    def __init__(self, coarse: nn.Module):
        super().__init__()
        self.coarse = coarse
        width = 48
        self.score_features = nn.Linear(self.feature_channels, width)
        self.score_context = nn.Linear(coarse.readout.in_features, width)
        self.score_offset = nn.Linear(3, width, bias=False)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(width, 1))
        patch_axes = torch.eye(3) * 0.009 / POSITION_SCALE_M
        patch = torch.cat((torch.zeros(1, 3), patch_axes, -patch_axes))
        self.orientation = nn.Sequential(
            nn.Linear(len(patch) * self.feature_channels + coarse.readout.in_features, 96),
            nn.SiLU(),
            nn.Linear(96, POSE_SIZE - 3),
        )
        nn.init.zeros_(self.orientation[-1].weight)
        nn.init.zeros_(self.orientation[-1].bias)
        offsets = torch.cartesian_prod(XY_OFFSETS_M, XY_OFFSETS_M, Z_OFFSETS_M)
        self.register_buffer("offsets", offsets / POSITION_SCALE_M, persistent=False)
        self.register_buffer("patch", patch, persistent=False)

    @property
    def assignments(self) -> Tensor:
        return self.coarse.assignments

    def _refine(self, cameras: list[Tensor], joints: Tensor) -> _Refinement:
        images = torch.stack(cameras, dim=1).flatten(0, 1)
        shape = images.shape[-2:]
        batch = len(joints)
        contexts = self.coarse.decode(images, joints, len(cameras))
        coarse = self.coarse.readout(contexts)
        features = self.stem(images)
        centers = coarse[..., :3].detach().float().unsqueeze(2) + self.offsets
        evidence = self._sample(features, centers, shape, batch)
        scores = (
            self.score(
                self.score_features(evidence)
                + self.score_context(contexts).unsqueeze(2)
                + self.score_offset(self.offsets)
            )
            .squeeze(-1)
            .float()
        )
        center = (scores.softmax(-1).unsqueeze(-1) * centers).sum(dim=2)
        patch = self._sample(features, center.unsqueeze(2) + self.patch, shape, batch)
        axes = coarse[..., 3:] + self.orientation(torch.cat((contexts, patch.flatten(2)), -1))
        return _Refinement(torch.cat((center, axes), -1), coarse, centers, scores)

    def forward(self, cameras: list[Tensor], joints: Tensor) -> Tensor:
        return self._refine(cameras, joints).poses

    def predict_with_loss(
        self, cameras: list[Tensor], joints: Tensor, labels: Tensor
    ) -> tuple[Tensor, Tensor]:
        prediction = self._refine(cameras, joints)
        with torch.no_grad():
            candidates = labels.reshape(-1, CUBE_COUNT, POSE_SIZE)[:, self.assignments, :3]
            center = prediction.poses[..., :3]
            costs = (center[:, None] - candidates).square().sum((-1, -2))
            matched = candidates[torch.arange(len(center), device=center.device), costs.argmin(1)]
            distances = (prediction.centers - matched.unsqueeze(2)).square().sum(-1)
            target = (-0.5 * distances / (0.006 / POSITION_SCALE_M) ** 2).softmax(-1)
        center_loss = -(target * prediction.scores.log_softmax(-1)).sum(-1).mean()
        loss = self.coarse.loss(prediction.poses, labels)
        loss = loss + 0.5 * self.coarse.loss(prediction.coarse, labels) + 0.05 * center_loss
        return prediction.poses, loss

    def load_init(self, weights: dict[str, Tensor]) -> None:
        # A coarse-only initialization has the original encoder's unprefixed keys.
        if "queries" in weights:
            self.coarse.load_state_dict(weights, strict=True)
        else:
            self.load_state_dict(weights, strict=True)
