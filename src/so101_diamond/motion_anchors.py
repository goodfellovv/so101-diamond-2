"""Metric reference points for the ACT motion decoder."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor, nn
from torch.nn import functional as F

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .expert import COMPRESSION_MARGIN, COMPRESSION_SIDES, FIXED_PAD_OFFSET, PAD_EDGE_REACH
from .grasp_frame import orthonormal_axes
from .motion_context import MOTION_OUTPUT_SIZE
from .scene import (
    CUBE_COUNT,
    GOAL_CENTER,
    GOAL_XY,
    GOAL_YAW,
    HALF_CUBE,
    QUADRANTS,
    STAGING_OFFSET,
    TURN_XY,
)

HELD_CUBE_DISTANCE_M = 0.026
HELD_CUBE_MIN_Z_M = 0.030
MIN_YAW_JAW_PROJECTION = 0.25


class MotionAnchors(nn.Module):
    anchor_count = 3 * CUBE_COUNT + 3
    staging_anchor_slice = slice(2 * CUBE_COUNT + 2, 3 * CUBE_COUNT + 2)
    compression_anchor_count = 3 * len(COMPRESSION_SIDES)
    held_placement_anchor_count = CUBE_COUNT

    def __init__(
        self,
        *,
        use_compression_anchors: bool = False,
        use_held_placement_anchors: bool = False,
    ) -> None:
        super().__init__()
        self.use_compression_anchors = use_compression_anchors
        self.use_held_placement_anchors = use_held_placement_anchors
        staging = GOAL_XY + STAGING_OFFSET * QUADRANTS
        table = np.vstack(
            (
                POSITION_ORIGIN_M[:2],
                GOAL_XY,
                staging,
                TURN_XY,
            )
        )
        points = (table - POSITION_ORIGIN_M[:2]) / POSITION_SCALE_M
        self.register_buffer("table", torch.from_numpy(points).float(), persistent=False)
        self.register_buffer(
            "origin", torch.from_numpy(POSITION_ORIGIN_M[:2]).float(), persistent=False
        )
        if use_held_placement_anchors:
            frames = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
            for name, value in (
                ("pose_origin", POSITION_ORIGIN_M),
                ("staging_centers", staging),
                ("staging_frames", frames),
            ):
                self.register_buffer(name, torch.from_numpy(value).float(), persistent=False)

    def _compression_xy(self, centers: Tensor) -> Tensor:
        points = []
        pad_distance = HALF_CUBE + PAD_EDGE_REACH
        for axis, side in COMPRESSION_SIDES:
            outward, pair = (side * centers[..., axis]).topk(2, dim=-1)
            cross = centers[..., 1 - axis].gather(-1, pair).amin(-1) + FIXED_PAD_OFFSET
            start = side * (outward[:, 0] + pad_distance + COMPRESSION_MARGIN)
            goal_extent = abs(GOAL_XY[0, axis] - GOAL_CENTER[axis])
            finish = GOAL_CENTER[axis] + side * (goal_extent + pad_distance)
            retreat = finish + side * COMPRESSION_MARGIN
            along = torch.stack(
                (
                    start,
                    torch.full_like(start, float(finish)),
                    torch.full_like(start, float(retreat)),
                ),
                dim=-1,
            )
            across = cross[:, None].expand_as(along)
            coordinates = (along, across) if axis == 0 else (across, along)
            points.append(torch.stack(coordinates, dim=-1))
        return torch.cat(points, dim=1)

    def _held_placement_xy(
        self, poses: Tensor, pinch: Tensor, pinch_frame: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        centers = poses[..., :3].float() * POSITION_SCALE_M + self.pose_origin
        delta = centers - pinch[:, None]
        lifted = (centers[..., 2] >= HELD_CUBE_MIN_Z_M) & torch.isfinite(poses).all(-1)
        distances = delta.square().sum(-1).masked_fill(~lifted, torch.inf)
        distance, nearest = distances.min(-1)
        held = distance <= HELD_CUBE_DISTANCE_M**2
        batches = torch.arange(len(poses), device=poses.device)
        axes = torch.where(held[:, None], poses[batches, nearest, 3:].float(), 0)
        delta = torch.where(held[:, None], delta[batches, nearest], 0)

        inverse = pinch_frame.transpose(-1, -2)
        cube_axes = orthonormal_axes(axes)
        relative = inverse @ cube_axes.transpose(-1, -2)
        offset = (inverse @ delta[..., None]).squeeze(-1)
        desired = self.staging_frames @ relative.transpose(-1, -2)[:, None]
        jaw = desired[..., :2, 0]
        valid_frame = cube_axes[..., 2, :].square().sum(-1) > 0.99
        jaw_projection = jaw.square().sum(-1)
        available = (held & valid_frame)[:, None] & (jaw_projection > 1e-12)
        x = F.normalize(jaw, dim=-1, eps=1e-6)
        y = torch.stack((-x[..., 1], x[..., 0]), dim=-1)
        shift = offset[:, None, :1] * x + offset[:, None, 1:2] * y
        yaw_valid = available & (jaw_projection >= MIN_YAW_JAW_PROJECTION**2)
        headings = torch.where(yaw_valid[..., None], x, 0)
        return self.staging_centers - shift, available, headings

    def nearest(self, xy: Tensor, anchors: Tensor, scores: Tensor) -> Tensor:
        distances = torch.cdist(xy.float(), anchors.detach())
        if self.use_held_placement_anchors:
            distances = distances.masked_fill(scores.isneginf(), torch.inf)
        return distances.argmin(-1)

    def forward(
        self, output: Tensor, poses: Tensor, pinch: Tensor, *, pinch_frame: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        command, scores, anchors, _ = self.resolve(output, poses, pinch, pinch_frame=pinch_frame)
        return command, scores, anchors

    def resolve(
        self,
        output: Tensor,
        poses: Tensor,
        pinch: Tensor,
        *,
        pinch_frame: Tensor | None = None,
        staging_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        palm = ((pinch[..., :2] - self.origin) / POSITION_SCALE_M).unsqueeze(1)
        cubes = poses[..., :2].float()
        anchors = torch.cat((cubes, palm, self.table.expand(len(poses), -1, -1)), dim=1)
        if self.use_compression_anchors:
            points = self._compression_xy(cubes * POSITION_SCALE_M + self.origin)
            normalized = (points - self.origin) / POSITION_SCALE_M
            anchors = torch.cat((anchors, normalized), dim=1)
        headings = None
        if self.use_held_placement_anchors:
            if pinch_frame is None:
                raise ValueError("Held placement anchors require a measured pinch frame")
            with torch.autocast(pinch.device.type, enabled=False):
                points, available, headings = self._held_placement_xy(
                    poses, pinch.float(), pinch_frame.float()
                )
            anchors = torch.cat((anchors, (points - self.origin) / POSITION_SCALE_M), dim=1)
        anchor_count = anchors.shape[1]
        raw, scores = output.float().split((MOTION_OUTPUT_SIZE, anchor_count), dim=-1)
        if staging_bias is not None:
            stage = self.staging_anchor_slice
            scores = torch.cat(
                (
                    scores[..., : stage.start],
                    scores[..., stage] + staging_bias[:, None].float(),
                    scores[..., stage.stop :],
                ),
                dim=-1,
            )
        if self.use_held_placement_anchors:
            split = anchor_count - self.held_placement_anchor_count
            held_scores = scores[..., split:].masked_fill(~available[:, None], -torch.inf)
            scores = torch.cat((scores[..., :split], held_scores), dim=-1)
        probabilities = scores.softmax(-1)
        picked = F.one_hot(scores.argmax(-1), anchor_count)
        choice = probabilities + (picked - probabilities).detach()
        xy = (choice[..., None] * anchors[:, None]).sum(-2) + raw[..., 8:10]
        commands = torch.cat((raw[..., :8], xy, raw[..., 10:]), dim=-1)
        return commands, scores, anchors, headings
