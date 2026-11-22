"""Sensor-only yaw correction for the paired held-release diagnostic."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import STAGING_CENTERS, decode_motion
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import GOAL_YAW
from so101_diamond.sim import IMAGE_SIZE

_GOAL_FRAMES = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1]).as_matrix()
_MAX_SLOT_DISTANCE_M = 0.020
_MAX_ENDPOINT_SHIFT_M = 0.006
_MIN_UP = 0.90


def corrected_pose(position, frame, offset, relative, *, compensate):
    nominal = position + frame @ offset
    distances = np.linalg.norm(STAGING_CENTERS - nominal[:2], axis=-1)
    slot = int(distances.argmin())
    if distances[slot] > _MAX_SLOT_DISTANCE_M:
        return None, "outside_staging"
    heading = (_GOAL_FRAMES[slot] @ relative.T)[:2, 0]
    if np.linalg.norm(heading) < 1e-6:
        return None, "vertical_heading"
    jaw = frame[:2, 0]
    yaw = np.arctan2(jaw[0] * heading[1] - jaw[1] * heading[0], jaw @ heading)
    updated_frame = Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ frame
    updated_position = position
    if compensate:
        shift = nominal - (position + updated_frame @ offset)
        norm = np.linalg.norm(shift)
        updated_position = position + shift * min(1.0, _MAX_ENDPOINT_SHIFT_M / max(norm, 1e-9))
    final_cube_xy = (updated_position + updated_frame @ offset)[:2]
    if np.linalg.norm(STAGING_CENTERS - final_cube_xy, axis=-1).argmin() != slot:
        return None, "would_change_slot"
    return (updated_position, updated_frame, slot, float(np.rad2deg(yaw))), "applied"


def load_adjustment(path, device, *, compensate=False):
    import torch
    from safetensors import safe_open

    from so101_diamond import carried_pose
    from so101_diamond.held_orientation import CAMERA_KEYS, STATE

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if meta.get("input") != "rgb+q" or meta.get("orientation") != "cubic24":
            raise ValueError("Expected an RGB+q cubic24 carried-pose checkpoint")
        if int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE:
            raise ValueError("The pilot requires the native 144-pixel observation size")
        geometry_scorer = json.loads(meta.get("geometry_scorer", "false"))
        options = {"geometry_scorer": True} if geometry_scorer else {}
        model = carried_pose.CarriedPose(rotation_classes=True, **options)
        model.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})
    model.to(device).eval()

    @torch.inference_mode()
    def adjust(prediction, state, observe, limits, remaining):
        if state[-1] > 0.25:
            return prediction, "jaw_open", None
        try:
            motion = decode_motion(prediction[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True)
        except ValueError:
            return prediction, "invalid_act_motion", None
        if motion.frame[2, 2] < _MIN_UP:
            return prediction, "tool_not_upright", None

        observation = observe()
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
        joints = torch.as_tensor(observation[STATE], device=device)[None]
        pinch, pinch_frame = model.pinch(joints)
        held, offset, classes = model.heads(model.crop(rgb, pinch), joints)
        held_confidence = held.sigmoid().item()
        confidence, selected = classes.float().softmax(-1).max(-1)
        class_confidence = confidence.item()
        trace = {
            "held_confidence": held_confidence if np.isfinite(held_confidence) else None,
            "class_confidence": class_confidence if np.isfinite(class_confidence) else None,
            "orientation_class": selected.item(),
        }
        if not held_confidence >= 0.90:
            return prediction, "held_uncertain", trace
        if not class_confidence >= 0.70:
            return prediction, "orientation_uncertain", trace
        relative = model.orientations[selected]
        if (pinch_frame @ relative)[0, 2, 2].item() < _MIN_UP:
            return prediction, "cube_not_blue_up", trace
        if not torch.isfinite(offset).all():
            return prediction, "invalid_offset", trace
        corrected, reason = corrected_pose(
            motion.position, motion.frame, offset[0].cpu().numpy(), relative[0].cpu().numpy(),
            compensate=compensate,
        )
        if corrected is None:
            return prediction, reason, trace
        position, frame, slot, yaw_deg = corrected
        result = prediction.copy()
        result[11:17] = frame[:, :2].T.ravel()
        if compensate:
            result[8:11] = (position - POSITION_ORIGIN_M) / POSITION_SCALE_M
        return result, reason, {
            **trace,
            "slot": slot,
            "yaw_delta_deg": yaw_deg,
            "endpoint_shift_mm": float(1000 * np.linalg.norm(position - motion.position)),
        }

    return adjust, {"geometry_scorer": geometry_scorer, "render_size": IMAGE_SIZE}
