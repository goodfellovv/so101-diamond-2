"""Score four signed jaw directions using a goal and the frozen RGB pose estimate."""

import math
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .placement_routing import STAGING_CENTERS
from .scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE

FORMAT = "so101_goal_signed_grasp_v1"
FEATURES = 23
CONFIDENCE = 0.75
MARGIN = 0.20
MAX_POSE_ERROR_M = 0.020
MIN_ASSOCIATION_MARGIN_M = 0.008
MIN_DIRECTION_DOT = math.cos(math.radians(25))


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def q_receipt(checkpoint: Path) -> dict[str, str]:
    paths = sorted(
        path for path in checkpoint.iterdir() if path.is_file()
        and (path.name in ("model.safetensors", "config.json") or path.name.startswith("policy_preprocessor"))
    )
    if not {"model.safetensors", "config.json", "policy_preprocessor.json"} <= {
        path.name for path in paths
    }:
        raise ValueError(f"Expected complete frozen Q checkpoint at {checkpoint}")
    return {path.name: sha256_file(path) for path in paths}


def centers(poses):
    return POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]


def associate(poses, target):
    """Require a unique estimated cube near the reference point."""
    if poses.shape != (CUBE_COUNT, 9) or not np.isfinite(poses).all():
        return None
    displacement = centers(poses)[:, :len(target)] - target
    distances = np.linalg.norm(displacement, axis=-1)
    first, second = np.argsort(distances)[:2]
    if distances[first] > MAX_POSE_ERROR_M or distances[second] - distances[first] < MIN_ASSOCIATION_MARGIN_M:
        return None
    return int(first)


def candidate_features(pose, joints, slot):
    """The feature order is shared by the frozen-encoder fitter and runtime."""
    if pose.shape != (9,) or joints.shape != (6,) or not np.isfinite(pose).all() or not np.isfinite(joints).all():
        return None
    center = POSITION_ORIGIN_M + POSITION_SCALE_M * pose[:3]
    normal = np.cross(pose[3:6], pose[6:9])
    if (
        abs(center[2] - HALF_CUBE) > 0.007 or np.linalg.norm(normal) < 0.5
        or normal[2] < 0.96 * np.linalg.norm(normal)
    ):
        return None
    axis = pose[3:5].astype(float)
    norm = np.linalg.norm(axis)
    if norm < 0.75:
        return None
    axis /= norm
    perpendicular = np.array([-axis[1], axis[0]])
    directions = np.stack((axis, -axis, perpendicular, -perpendicular))
    goal = STAGING_CENTERS[slot]
    yaw = GOAL_YAW[slot]
    yaw_delta = yaw - math.atan2(axis[1], axis[0])
    c, s = math.cos(yaw_delta), math.sin(yaw_delta)
    transfer = directions @ np.array([[c, s], [-s, c]])
    # Jaw headings at pickup and at the corresponding blue-up placement.
    common = np.r_[
        joints / np.pi,
        pose[:3],
        axis,
        (goal - center[:2]) / POSITION_SCALE_M,
        (goal - POSITION_ORIGIN_M[:2]) / POSITION_SCALE_M,
        math.cos(yaw), math.sin(yaw),
    ]
    reach = np.column_stack((
        directions @ (center[:2] / max(0.01, np.linalg.norm(center[:2]))),
        transfer @ (goal / max(0.01, np.linalg.norm(goal))),
    ))
    features = np.column_stack((np.broadcast_to(common, (4, len(common))), directions, transfer, reach))
    return directions, features.astype(np.float32)


def direction_class(directions, target):
    scores = directions @ target
    best = int(scores.argmax())
    return best if scores[best] >= MIN_DIRECTION_DOT else None


class SignedGraspHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(),
                                   nn.Linear(16, 1))

    def forward(self, features):
        return self.score(features).squeeze(-1)


def load_head(path: Path, checkpoint: Path, device):
    import json

    head = SignedGraspHead()
    with safe_open(path, framework="pt", device="cpu") as model:
        metadata = model.metadata() or {}
        if metadata.get("format") != FORMAT or json.loads(metadata["frozen_q"]) != q_receipt(checkpoint):
            raise ValueError("Signed grasp head requires the same frozen RGB Q used in fitting")
        head.load_state_dict({name: model.get_tensor(name) for name in model.keys()})
    return head.to(device).eval()


@torch.inference_mode()
def choose_direction(head, features):
    device = next(head.parameters()).device
    p = head(torch.from_numpy(features).to(device)).softmax(-1).cpu().numpy()
    best, other = np.argsort(p)[-2:][::-1]
    confident = np.isfinite(p).all() and p[best] >= CONFIDENCE and p[best] - p[other] >= MARGIN
    return (int(best) if confident else None), p
