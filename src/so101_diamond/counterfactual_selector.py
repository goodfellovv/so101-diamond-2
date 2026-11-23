"""Sensor-only numeric features for the counterfactual actor selector."""

import numpy as np

FEATURE_SCHEMA = "so101_counterfactual_selector_v1"
FEATURE_NAMES = (
    "q_shoulder_pan",
    "q_shoulder_lift",
    "q_elbow_flex",
    "q_wrist_flex",
    "q_wrist_roll",
    "q_jaw",
    "pinch_height_m",
    "log1p_rejection_streak",
    "log1p_ticks_since_rgb_progress",
    "q_plan_x",
    "q_plan_y",
    "q_plan_z",
    "q_plan_jaw",
    "q_plan_pose_logit_margin",
    "q_plan_tool_up",
    "q_plan_log_duration",
    "q_plan_xy_spread",
    "q_plan_nearest_cube_xy_distance",
    "q_pose_blue_up_fraction",
)
HEADS = ("gain", "harm")


def selector_features(
    q, q_commands, q_poses, pinch_height_m, rejection_streak, ticks_since_rgb_progress
) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    commands = np.asarray(q_commands, dtype=np.float64)
    poses = np.asarray(q_poses, dtype=np.float64)
    timing = np.asarray(
        [pinch_height_m, rejection_streak, ticks_since_rgb_progress], dtype=np.float64
    )
    if (
        q.shape != (6,)
        or commands.shape not in ((6, 20), (6, 25))
        or poses.shape != (4, 9)
        or timing.shape != (3,)
        or np.any(timing[1:] < 0)
        or not all(np.isfinite(values).all() for values in (q, commands, poses, timing))
    ):
        raise ValueError("Invalid measured joints, timing, or frozen Q prediction shapes")

    first = commands[0]
    endpoint = first[8:11]
    tool_up = np.cross(first[11:14], first[14:17])
    plan_up = tool_up[2] / max(np.linalg.norm(tool_up), 1e-6)
    pose_up = np.cross(poses[:, 3:6], poses[:, 6:9])
    blue_up = pose_up[:, 2] / np.maximum(np.linalg.norm(pose_up, axis=1), 1e-6)
    spread = np.linalg.norm(commands[:, 8:10] - endpoint[:2], axis=1).mean()
    nearest = np.linalg.norm(poses[:, :2] - endpoint[:2], axis=1).min()
    return np.asarray(
        [
            *q,
            timing[0],
            *np.log1p(timing[1:]),
            *endpoint,
            first[2],
            first[0] - first[1],
            plan_up,
            np.clip(first[17], 0, np.log1p(320)),
            spread,
            nearest,
            (blue_up >= 0.9).mean(),
        ],
        dtype=np.float32,
    )
