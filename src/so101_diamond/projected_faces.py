"""Score signed cube rotations against RGB evidence at projected face interiors."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_pose import CameraProjection
from .held_orientation import CROP_RADIUS_M, CROP_SIZE
from .scene import FACE_COLORS, HALF_CUBE

PALETTE_SIZE = len(FACE_COLORS) + 1  # Solid faces and the triangle.
SITES_PER_FACE = 4


class ProjectedFaceClassifier(nn.Module):
    def __init__(self, orientations: Tensor):
        super().__init__()
        axes = torch.eye(3)
        normals = torch.stack((axes, -axes), dim=1).reshape(-1, 3)
        first, second = axes.roll(1, dims=1), axes.roll(2, dims=1)
        tangent = torch.stack((first, -first, second, -second), dim=1)
        tangent = tangent.repeat_interleave(2, dim=0).reshape(-1, 3)
        normals = normals.repeat_interleave(SITES_PER_FACE, dim=0)
        sites = HALF_CUBE * normals + 0.006 * tangent

        # Signed cube rotations permute face sites, so each view samples them only once.
        local = torch.einsum("kij,pi->kpj", orientations, sites)
        axis = local.abs().argmax(-1)
        negative = local.gather(-1, axis[..., None]).squeeze(-1) < 0
        colors = 2 * axis + negative
        yellow = (colors == 4) & (local[..., 0] + local[..., 1] > 0)
        colors = colors.masked_fill(yellow, len(FACE_COLORS))
        for name, value in (("sites", sites), ("normals", normals), ("colors", colors)):
            self.register_buffer(name, value, persistent=False)
        self.readout = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, PALETTE_SIZE + 1, 1)
        )
        with torch.no_grad():
            self.readout[-1].bias[-1].fill_(-1)

    def project(self, camera: CameraProjection, pinch: Tensor, frame: Tensor, center: Tensor):
        sites = pinch[:, None] + (center[:, None] + self.sites) @ frame.transpose(-1, -2)
        origins = torch.cat((pinch[:, None], sites), dim=1)
        pixels, depth = camera.pixels(origins[:, None], (CROP_SIZE, CROP_SIZE))
        radius = 0.5 * CROP_SIZE * CROP_RADIUS_M * camera.focal[None, :, None, None, None]
        radius = radius / depth[..., :1, :]
        grid = (pixels[..., 1:, :] - pixels[..., :1, :]) / radius

        rays = F.normalize(camera.camera_origins[None, :, None] - sites[:, None], dim=-1)
        normals = self.normals @ frame.transpose(-1, -2)
        facing = (rays * normals[:, None]).sum(-1)
        in_crop = grid.squeeze(2).abs().amax(-1) <= 0.95
        return grid, (facing - 0.12).clamp_min(0) * in_crop

    def score(self, probabilities: Tensor, visibility: Tensor) -> Tensor:
        # Occlusion evidence contributes the same likelihood to every expected color.
        unknown = probabilities[..., -1:] / PALETTE_SIZE
        evidence = (probabilities[..., :-1] + unknown).clamp_min(1e-6).log()
        batch, views, sites, _ = evidence.shape
        colors = self.colors.T[None, None].expand(batch, views, sites, -1)
        return (evidence.gather(-1, colors) * visibility[..., None]).sum((1, 2)) / SITES_PER_FACE

    def forward(
        self, camera: CameraProjection, crops: Tensor, pinch: Tensor, frame: Tensor, center: Tensor
    ) -> Tensor:
        grid, visibility = self.project(camera, pinch, frame, center)
        logits = self.readout(crops.flatten(0, 1))
        samples = F.grid_sample(logits, grid.flatten(0, 1), align_corners=True)
        probabilities = samples.squeeze(-2).transpose(1, 2).softmax(-1)
        return self.score(probabilities.unflatten(0, crops.shape[:2]), visibility)
