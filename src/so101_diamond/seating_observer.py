"""Read table-relative seating geometry from calibrated two-view RGB patches."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_pose import CameraProjection
from .expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE
from .pinch_kinematics import PinchKinematics
from .placement_routing import STAGING_CENTERS
from .scene import CAMERAS, CUBE_COUNT, GOAL_YAW, HALF_CUBE
from .sim import ANGLE_TOLERANCE

PATCH_SIZE = 32
PATCH_RADIUS_M = 0.032
PATCH_SHAPE = (len(CAMERAS), 6, PATCH_SIZE, PATCH_SIZE)
POSITION_SCALE_M = 0.020
SIGNAL_CONFIDENCE = 0.75
VISIBILITY_CONFIDENCE = 0.70
MIN_YAW_NORM = 0.50


class SeatingCrop(CameraProjection):
    """Project two metric planes at the selected slot, RGB channels in plane order."""

    def __init__(self) -> None:
        super().__init__()
        offsets = torch.linspace(-PATCH_RADIUS_M, PATCH_RADIUS_M, PATCH_SIZE)
        z, y, x = torch.meshgrid(
            torch.tensor([HALF_CUBE, 2 * HALF_CUBE]), offsets, offsets, indexing="ij"
        )
        centers = F.pad(torch.from_numpy(STAGING_CENTERS).float(), (0, 1))
        sites = centers[:, None] + torch.stack((x, y, z), dim=-1).reshape(-1, 3)
        self.register_buffer("sites", sites, persistent=False)

    def forward(self, images: Tensor, slots: Tensor) -> Tensor:
        if (
            images.ndim != 5
            or images.shape[1:3] != (len(CAMERAS), 3)
            or images.dtype != torch.uint8
        ):
            raise ValueError("Expected uint8 RGB observations [batch, camera, 3, height, width]")
        if slots.shape != images.shape[:1] or slots.dtype not in (
            torch.int8,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected one integer staging slot per observation")
        if torch.any((slots < 0) | (slots >= CUBE_COUNT)):
            raise ValueError("Staging slot must be in [0, 3]")
        height, width = images.shape[-2:]
        coordinates, _ = self.pixels(self.sites[slots.long(), None], (height, width))
        grid = (2 * coordinates + 1) / coordinates.new_tensor([width, height]) - 1
        values = F.grid_sample(
            images.flatten(0, 1).float(), grid.flatten(0, 1), align_corners=False
        )
        planes = values.reshape(len(images), len(CAMERAS), 3, 2, PATCH_SIZE, PATCH_SIZE)
        channels = planes.transpose(2, 3).flatten(2, 3)
        return channels.round().to(torch.uint8)


class SeatingPrediction(NamedTuple):
    present: Tensor
    blue_up: Tensor
    visible: Tensor
    delta_xyz_m: Tensor
    yaw_cos_sin: Tensor


class SeatingObserver(nn.Module):
    """Keep spatial cues and both views until a shared per-slot pose readout."""

    def __init__(self) -> None:
        super().__init__()
        self.pinch = PinchKinematics()
        centers = F.pad(torch.from_numpy(STAGING_CENTERS).float(), (0, 1), value=HALF_CUBE)
        yaw = torch.tensor(GOAL_YAW, dtype=torch.float32)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer(
            "slot_direction", torch.stack((yaw.cos(), yaw.sin()), -1), persistent=False
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(nn.Linear(len(CAMERAS) * 24 * 8**2, 64), nn.SiLU())
        self.visual = nn.Linear(64, 7)
        self.visibility = nn.Sequential(nn.Linear(68, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, crops: Tensor, joints: Tensor, slots: Tensor) -> SeatingPrediction:
        spatial = self.encoder(crops.flatten(0, 1).float() / 255)
        features = self.fusion(spatial.reshape(len(crops), -1))
        pose = self.visual(features)
        slots = slots.long()
        pinch, _ = self.pinch(joints)
        relative = ((pinch - self.centers[slots]) / 0.08).clamp(-4, 4)
        visibility = self.visibility(torch.cat((features, relative, joints[:, -1:]), dim=-1))
        x, y = pose[:, 5:7].unbind(-1)
        cosine, sine = self.slot_direction[slots].unbind(-1)
        yaw = torch.stack((x * cosine + y * sine, -x * sine + y * cosine), dim=-1)
        return SeatingPrediction(
            pose[:, 0], pose[:, 1], visibility[:, 0], pose[:, 2:5] * POSITION_SCALE_M, yaw
        )


def seating_loss(predicted: SeatingPrediction, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
    def mean(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    def binary(logit, target, mask):
        errors = F.binary_cross_entropy_with_logits(
            logit, target.clamp_min(0).float(), reduction="none"
        )
        return mean(errors, mask & (target >= 0))

    present, blue_up, visible = (batch[key] for key in ("present", "blue_up", "visible"))
    observable = visible != 0
    pose_mask = (present == 1) & observable
    xyz = F.smooth_l1_loss(
        predicted.delta_xyz_m / POSITION_SCALE_M,
        batch["delta_xyz_m"] / POSITION_SCALE_M,
        beta=0.10,
        reduction="none",
    ).mean(-1)
    yaw = (predicted.yaw_cos_sin - batch["yaw_cos_sin"]).square().mean(-1)
    losses = {
        "presence": binary(predicted.present, present, observable),
        "blue_up": binary(predicted.blue_up, blue_up, pose_mask),
        "visibility": binary(predicted.visible, visible, torch.ones_like(observable)),
        "position": mean(xyz, pose_mask & batch["delta_xyz_valid"]),
        "yaw": mean(yaw, pose_mask & (blue_up == 1) & batch["yaw_valid"]),
    }
    return sum(losses.values()), {key: val.detach() for key, val in losses.items()}


def seating_decision(
    prediction: SeatingPrediction,
    *,
    confidence: float = SIGNAL_CONFIDENCE,
    visibility: float = VISIBILITY_CONFIDENCE,
    yaw_norm: float = MIN_YAW_NORM,
) -> Tensor:
    """Return 1 for seated, 0 for geometric rejection and -1 for abstention."""
    present, blue_up, visible = (prediction[index].sigmoid() for index in range(3))
    clear = visible >= visibility
    known_bad = (present <= 1 - confidence) | (
        (present >= confidence) & (blue_up <= 1 - confidence)
    )
    angle = prediction.yaw_cos_sin[:, 1].abs().atan2(prediction.yaw_cos_sin[:, 0])
    use_pose = (present >= confidence) & (blue_up >= confidence)
    use_pose &= prediction.yaw_cos_sin.norm(dim=-1) >= yaw_norm
    xy_ok = prediction.delta_xyz_m[:, :2].norm(dim=-1) <= STAGING_XY_TOLERANCE
    z_ok = prediction.delta_xyz_m[:, 2].abs() <= STAGING_Z_TOLERANCE
    accepted = xy_ok & z_ok & (angle <= 1.5 * ANGLE_TOLERANCE)
    decision = torch.full_like(present, -1, dtype=torch.int8)
    decision[clear & known_bad] = 0
    decision[clear & use_pose] = accepted[clear & use_pose].to(torch.int8)
    return decision
