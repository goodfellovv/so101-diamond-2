"""Freeze an RGB+joint yaw estimate for a single explicit held placement trial."""

import json

import numpy as np
import torch
from safetensors import safe_open
from scipy.spatial.transform import Rotation

from so101_diamond.carried_pose import CarriedPose
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.macro_rollout import decode_motion
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import GOAL_YAW
from so101_diamond.sim import IMAGE_SIZE

HELD_CONFIDENCE = 0.90
ORIENTATION_CONFIDENCE = 0.70
MIN_UP_ALIGNMENT = 0.90
STAGING_RADIUS_M = 0.020


def load_estimator(path, device):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            meta.get("input") != "rgb+q"
            or meta.get("orientation") != "cubic24"
            or int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
        ):
            raise ValueError("Expected a native-resolution RGB+q cubic24 checkpoint")
        model = CarriedPose(
            rotation_classes=True, geometry_scorer=json.loads(meta.get("geometry_scorer", "false"))
        )
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    model.to(device).eval()

    @torch.inference_mode()
    def estimate(observation):
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        images = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
        joints = torch.as_tensor(observation[STATE], device=device)[None]
        pinch, pinch_frame = model.pinch(joints)
        held, _, logits = model.heads(model.crop(images, pinch), joints)
        if not torch.isfinite(held).all() or not torch.isfinite(logits).all():
            return None, {"status": "nonfinite"}
        probability, index = logits[0].float().softmax(-1).max(-1)
        relative = model.orientations[index]
        alignment = (pinch_frame[0] @ relative)[2, 2].item()
        heading = relative[0, :2].cpu().numpy()
        report = {
            "held_confidence": held.sigmoid().item(),
            "orientation_confidence": probability.item(),
            "orientation_class": index.item(),
            "blue_up_alignment": alignment,
        }
        if report["held_confidence"] < HELD_CONFIDENCE:
            return None, report | {"status": "held_uncertain"}
        if report["orientation_confidence"] < ORIENTATION_CONFIDENCE:
            return None, report | {"status": "orientation_uncertain"}
        if alignment < MIN_UP_ALIGNMENT or np.linalg.norm(heading) < 1e-6:
            return None, report | {"status": "not_upright"}
        return heading, report | {
            "status": "active",
            "relative_yaw_deg": float(np.rad2deg(np.arctan2(heading[1], heading[0]))),
        }

    return estimate


class FrozenGoalYaw:
    def __init__(self, relative_heading, slot):
        goal = Rotation.from_rotvec([0, 0, GOAL_YAW[slot]]).as_matrix()
        self.heading = goal[:2, :2] @ relative_heading
        self.center = STAGING_CENTERS[slot]
        self.modified_commands = 0

    def __call__(self, prediction, limits, remaining):
        try:
            motion = decode_motion(
                prediction[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True
            )
        except ValueError:
            return prediction
        if motion.frame[2, 2] < MIN_UP_ALIGNMENT:
            return prediction
        if np.linalg.norm(motion.position[:2] - self.center) > STAGING_RADIUS_M:
            return prediction
        x, y = motion.frame[:2, 0]
        target_x, target_y = self.heading
        delta = np.arctan2(x * target_y - y * target_x, x * target_x + y * target_y)
        if abs(delta) < 1e-6:
            return prediction
        rotation = Rotation.from_rotvec([0, 0, delta]).as_matrix()
        adjusted = prediction.copy()
        adjusted[11:17] = (prediction[11:17].reshape(2, 3) @ rotation.T).ravel()
        self.modified_commands += 1
        return adjusted
