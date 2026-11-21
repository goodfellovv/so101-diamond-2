"""Geometry labels available during simulation recording."""

import numpy as np

from .scene import CUBE_COUNT, GOAL_CENTER

CUBE_POSE = "diamond.cube_pose"
POSE_SIZE = 9
POSITION_SCALE_M = 0.10
POSITION_ORIGIN_M = np.r_[GOAL_CENTER, 0.04]
POSE_COLUMNS = [
    f"cube{cube}_{column}"
    for cube in range(CUBE_COUNT)
    for column in ("x", "y", "z", "xx", "xy", "xz", "yx", "yy", "yz")
]


def encode_cube_poses(positions: np.ndarray, orientations: np.ndarray) -> np.ndarray:
    positions = (positions - POSITION_ORIGIN_M) / POSITION_SCALE_M
    axes = orientations[:, :, :2].swapaxes(1, 2).reshape(CUBE_COUNT, 6)
    return np.column_stack((positions, axes)).ravel().astype(np.float32)
