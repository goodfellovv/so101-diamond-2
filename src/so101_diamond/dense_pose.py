"""Detect cube poses on a metric tabletop lattice and around the SO-101 gripper."""

from itertools import permutations
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_pose import ProjectedRGBFeatures
from .cube_labels import POSE_SIZE, POSITION_SCALE_M
from .pinch_kinematics import PinchKinematics
from .scene import CUBE_COUNT, HALF_CUBE, JOINTS

FLOOR_X_MM = range(110, 331, 5)
FLOOR_Y_MM = range(-150, 171, 5)
GRIPPER_OFFSETS_MM = range(-16, 17, 8)
OBJECT_RADIUS_MM = 9.0
PEAK_DISTANCE_MM = 18.0
HEATMAP_SIGMA_MM = 4.0
HELD_MIN_HEIGHT_M = 0.030
HELD_MAX_PINCH_DISTANCE_M = 0.026
HELD_RANK_MARGIN = 1.0


class _Detections(NamedTuple):
    poses: Tensor
    centers: Tensor
    hypotheses: Tensor
    logits: Tensor


def _held_region(locations: Tensor, pinch: Tensor, height_origin: Tensor) -> Tensor:
    lifted = locations[..., 2] * POSITION_SCALE_M + height_origin >= HELD_MIN_HEIGHT_M
    near = (locations - pinch).square().sum(-1) <= (
        HELD_MAX_PINCH_DISTANCE_M / POSITION_SCALE_M
    ) ** 2
    return lifted & near


def _held_pose_loss(
    detected: _Detections,
    targets: Tensor,
    occupied: Tensor,
    hand_count: int,
    height_origin: Tensor,
) -> Tensor:
    hand_centers = detected.centers[:, -hand_count:]
    hand_logits = detected.logits[:, -hand_count:]
    hand_hypotheses = detected.hypotheses[:, -hand_count:]
    with torch.no_grad():
        locations = targets[..., :3]
        pinch = hand_centers.mean(1, keepdim=True)
        distances = (locations[:, None] - hand_centers[:, :, None]).square().sum(-1)
        distance, closest = distances.min(1)
        covered = _held_region(locations, pinch, height_origin) & (
            distance <= (OBJECT_RADIUS_MM / (1000 * POSITION_SCALE_M)) ** 2
        )

    selected = hand_logits.gather(1, closest)
    positive = F.softplus(-selected)
    # A labeled background peak can compete with the held cube across either lattice.
    false_peak = detected.logits.masked_fill(occupied, -torch.inf).amax(1, keepdim=True)
    rank = F.softplus(false_peak - selected + HELD_RANK_MARGIN)
    estimate = hand_hypotheses.gather(1, closest[..., None].expand_as(targets))
    pose = F.smooth_l1_loss(estimate, targets, beta=0.08, reduction="none")
    regression = 8 * pose[..., :3].mean(-1) + pose[..., 3:].mean(-1)
    positives = (positive + rank + regression).masked_fill(~covered, 0).sum()

    background = ~occupied[:, -hand_count:]
    negative = F.softplus(hand_logits) * hand_logits.sigmoid().square()
    hand_negative = negative.masked_fill(~background, 0).sum() / background.sum().clamp_min(1)
    return positives / covered.sum().clamp_min(1) + hand_negative


def _hand_negative_loss(
    detected: _Detections,
    targets: Tensor,
    occupied: Tensor,
    hand_count: int,
    height_origin: Tensor,
    metrics: dict[str, float] | None,
) -> Tensor:
    """Calibrate the strongest false held proposal in each clearly non-held frame."""
    hand = slice(-hand_count, None)
    with torch.no_grad():
        pinch = detected.centers[:, hand].mean(1, keepdim=True)
        locations = targets[..., :3]
        non_held = ~_held_region(locations, pinch, height_origin).any(-1)
        refined = detected.hypotheses[:, hand, :3]
        distance_sq = (refined[:, :, None] - locations[:, None]).square().sum(-1).amin(-1)
        radius_sq = (OBJECT_RADIUS_MM / (1000 * POSITION_SCALE_M)) ** 2
        # A refined hypothesis can approach a real cube even if its lattice point is background.
        wrong = (
            non_held[:, None]
            & _held_region(refined, pinch, height_origin)
            & ~occupied[:, hand]
            & (distance_sq > radius_sq)
        )
    hardest = detected.logits[:, hand].masked_fill(~wrong, -torch.inf).amax(-1)
    mined = wrong.any(-1)
    count = mined.sum().clamp_min(1)
    loss = F.softplus(hardest).sum() / count
    if metrics is not None:
        values = torch.stack(
            (
                loss.detach(),
                non_held.sum().float(),
                mined.sum().float(),
                (hardest > 0).sum().float(),
                hardest.detach().masked_fill(~mined, 0).sum() / count,
            )
        ).tolist()
        names = (
            "hand_negative_loss",
            "hand_negative_non_held_frames",
            "hand_negative_mined_frames",
            "hand_negative_positive_logit_frames",
            "hand_negative_mean_max_logit",
        )
        metrics.update(zip(names, values, strict=True))
    return loss


class DenseCubePoseEncoder(ProjectedRGBFeatures):
    """Predict occupancy and a subpixel pose at every candidate center."""

    def __init__(
        self,
        joints: int,
        *,
        held_pose_loss_weight: float = 0.0,
        hand_negative_loss_weight: float = 0.0,
        single_held_peak: bool = False,
    ):
        super().__init__()
        if joints != len(JOINTS):
            raise ValueError("Dense cube detection requires the six SO-101 joint positions")
        self.held_pose_loss_weight = held_pose_loss_weight
        self.hand_negative_loss_weight = hand_negative_loss_weight
        self.single_held_peak = single_held_peak
        floor = torch.cartesian_prod(
            torch.tensor(FLOOR_X_MM) / 1000,
            torch.tensor(FLOOR_Y_MM) / 1000,
            torch.tensor([HALF_CUBE]),
        )
        deltas = torch.tensor(GRIPPER_OFFSETS_MM) / 1000
        hand = torch.cartesian_prod(deltas, deltas, deltas)
        self.register_buffer(
            "floor", (floor - self.position_origin) / POSITION_SCALE_M, persistent=False
        )
        self.register_buffer("hand", hand / POSITION_SCALE_M, persistent=False)
        self.register_buffer(
            "assignments", torch.tensor(list(permutations(range(CUBE_COUNT)))), persistent=False
        )
        self.pinch = PinchKinematics()
        width = 64
        self.rgb_embedding = nn.Linear(self.feature_channels, width)
        self.arm_embedding = nn.Linear(joints, width)
        self.point_embedding = nn.Linear(3, width)
        self.hand_embedding = nn.Parameter(torch.zeros(width))
        self.readout = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.occupancy = nn.Linear(width, 1)
        self.pose = nn.Linear(width, POSE_SIZE)
        nn.init.constant_(self.occupancy.bias, -2.0)

    def _detect(self, cameras: list[Tensor], joints: Tensor) -> _Detections:
        images = torch.stack(cameras, dim=1).flatten(0, 1)
        pinch, _ = self.pinch(joints)
        pinch_center = ((pinch - self.position_origin) / POSITION_SCALE_M).unsqueeze(1)
        hand = pinch_center + self.hand
        centers = torch.cat((self.floor.expand(len(joints), -1, -1), hand), dim=1)
        features = self._sample(self.stem(images), centers[:, None], images.shape[-2:], len(joints))
        with_context = (
            self.rgb_embedding(features[:, 0])
            + self.arm_embedding(joints).unsqueeze(1)
            + self.point_embedding(centers)
        )
        floor_features, hand_features = with_context.split((len(self.floor), len(self.hand)), dim=1)
        context = self.readout(torch.cat((floor_features, hand_features + self.hand_embedding), 1))
        logits = self.occupancy(context).squeeze(-1).float()
        offsets = self.pose(context)
        # Restrict corrections to the local cell to preserve separated peaks.
        extent = 1.2 * OBJECT_RADIUS_MM / (1000 * POSITION_SCALE_M)
        refined = centers + extent * offsets[..., :3].float().tanh()
        hypotheses = torch.cat((refined, offsets[..., 3:]), dim=-1)
        held = None
        if self.single_held_peak:
            held = _held_region(refined.detach(), pinch_center, self.position_origin[2])
        poses = self._peaks(hypotheses, logits, held=held)
        return _Detections(poses, centers, hypotheses, logits)

    @staticmethod
    def _peaks(hypotheses: Tensor, logits: Tensor, *, held: Tensor | None = None) -> Tensor:
        batch = torch.arange(len(logits), device=logits.device)
        positions = hypotheses[..., :3]
        radius_sq = (PEAK_DISTANCE_MM / (1000 * POSITION_SCALE_M)) ** 2
        scores = logits.detach()
        peaks = []
        for _ in range(CUBE_COUNT):
            index = scores.argmax(dim=1)
            chosen = hypotheses[batch, index]
            peaks.append(chosen)
            dist_sq = (positions.detach() - chosen.detach()[:, None, :3]).square().sum(-1)
            suppressed = dist_sq < radius_sq
            if held is not None:
                suppressed = suppressed | (held & held[batch, index][:, None])
            scores = scores.masked_fill(suppressed, -torch.inf)
        poses = torch.stack(peaks, dim=1)
        # Fix the input order for ACT as detector confidences vary between frames.
        order = (poses[..., 0] + 0.27 * poses[..., 1]).argsort(dim=1)
        return poses[batch[:, None], order]

    def forward(self, cameras: list[Tensor], joints: Tensor) -> Tensor:
        return self._detect(cameras, joints).poses

    def predict_with_loss(
        self,
        cameras: list[Tensor],
        joints: Tensor,
        labels: Tensor,
        *,
        metrics: dict[str, float] | None = None,
    ) -> tuple[Tensor, Tensor]:
        detected = self._detect(cameras, joints)
        targets = labels.reshape(-1, CUBE_COUNT, POSE_SIZE)
        with torch.no_grad():
            center_errors = detected.centers[:, :, None] - targets[:, None, :, :3]
            distance_sq, closest = center_errors.square().sum(-1).min(dim=-1)
            radius_sq = (OBJECT_RADIUS_MM / (1000 * POSITION_SCALE_M)) ** 2
            positives = distance_sq <= radius_sq
            sigma = HEATMAP_SIGMA_MM / (1000 * POSITION_SCALE_M)
            heatmap = (-0.5 * distance_sq / sigma**2).exp().masked_fill(~positives, 0)
            matched = targets.gather(1, closest[..., None].expand(-1, -1, POSE_SIZE))

        errors = F.binary_cross_entropy_with_logits(detected.logits, heatmap, reduction="none")
        positive_count = positives.sum().clamp_min(1)
        negative_count = (~positives).sum().clamp_min(1)
        positive_loss = errors.masked_fill(~positives, 0).sum() / positive_count
        focal = detected.logits.sigmoid().square()
        negative_loss = (errors * focal).masked_fill(positives, 0).sum() / negative_count

        pose_errors = F.smooth_l1_loss(detected.hypotheses, matched, beta=0.08, reduction="none")
        position_loss = pose_errors[..., :3].mean(-1).masked_fill(~positives, 0).sum()
        orientation_loss = pose_errors[..., 3:].mean(-1).masked_fill(~positives, 0).sum()
        loss = positive_loss + 2 * negative_loss
        loss = loss + (8 * position_loss + orientation_loss) / positive_count
        if self.held_pose_loss_weight:
            held_loss = _held_pose_loss(
                detected, targets, positives, len(self.hand), self.position_origin[2]
            )
            loss = loss + self.held_pose_loss_weight * held_loss
        if self.hand_negative_loss_weight:
            hand_negative = _hand_negative_loss(
                detected, targets, positives, len(self.hand), self.position_origin[2], metrics
            )
            loss = loss + self.hand_negative_loss_weight * hand_negative
        return detected.poses, loss

    def load_init(self, weights: dict[str, Tensor]) -> None:
        if "coarse.queries" in weights:
            stem = {
                key.removeprefix("stem."): value
                for key, value in weights.items()
                if key.startswith("stem.")
            }
            self.stem.load_state_dict(stem, strict=True)
        else:
            self.load_state_dict(weights, strict=True)
