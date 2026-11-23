"""Identify a two-staged-cube hold using the robot's cameras and joints."""

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .scene import CUBE_COUNT

STAGED_MIN = 0.75
UNSTAGED_MAX = 0.25
HELD_MIN = 0.90
CLOSED_JAW_MAX_RAD = 0.25
BLUE_UP_POSTERIOR_MIN = 0.70
BLUE_UP_DOT_MIN = 0.90


def staged_pair(scores: np.ndarray) -> list[int] | None:
    if scores.shape != (CUBE_COUNT,):
        return None
    staged = scores >= STAGED_MIN
    if staged.sum() == 2 and np.all(scores[~staged] <= UNSTAGED_MAX):
        return np.flatnonzero(staged).tolist()
    return None


def load_stage_two_gate(
    slots_path: str, carried_path: str, device: str, *, require_geometry: bool = False
) -> Callable[[dict[str, np.ndarray]], dict | None]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    from .carried_pose import CarriedPose
    from .held_orientation import CAMERA_KEYS, STATE
    from .sim import IMAGE_SIZE
    from .staged_slots import StagedSlots

    with safe_open(slots_path, framework="pt", device="cpu") as checkpoint:
        if (checkpoint.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Expected trained staged-slot weights")
    with safe_open(carried_path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
    if (
        meta.get("input") != "rgb+q"
        or meta.get("orientation") != "cubic24"
        or int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
    ):
        raise ValueError("Expected native-resolution RGB carried rotation weights")

    slots = StagedSlots()
    slots.load_state_dict(load_file(slots_path))
    slots.to(device).eval()
    geometry = json.loads(meta.get("geometry_scorer", "false"))
    if require_geometry and not geometry:
        raise ValueError("Blue-up gating requires the geometric carried rotation weights")
    carried = CarriedPose(rotation_classes=True, geometry_scorer=geometry)
    carried.load_state_dict(load_file(carried_path))
    carried.to(device).eval()

    @torch.inference_mode()
    def gate(observation: dict[str, np.ndarray]) -> dict | None:
        jaw = float(observation[STATE][-1])
        if not jaw <= CLOSED_JAW_MAX_RAD:
            return None
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        joints = torch.from_numpy(observation[STATE]).unsqueeze(0).to(device)
        scores = slots(images, joints).softmax(-1)[0, :, 2].cpu().numpy()
        pair = staged_pair(scores)
        if pair is None:
            return None
        pinch, frame = carried.pinch(joints)
        held_logit, _, classes = carried.heads(carried.crop(images, pinch), joints)
        held = held_logit.sigmoid().item()
        if not held >= HELD_MIN:
            return None
        probabilities = classes.float().softmax(-1)[0]
        confidence, selected = probabilities.max(dim=-1)
        confidence = confidence.item()
        blue_up_dots = (carried.orientations[:, :, 2] * frame[0, 2]).sum(dim=-1)
        blue_up_dot = blue_up_dots[selected].item()
        blue_up_mass = torch.where(blue_up_dots >= BLUE_UP_DOT_MIN, probabilities, 0).sum().item()
        return {
            "predicted_staged_slots": pair,
            "staged_probabilities": scores.tolist(),
            "held_probability": held,
            "jaw_rad": jaw,
            "orientation_confidence": confidence if np.isfinite(confidence) else None,
            "predicted_blue_up_dot": blue_up_dot if np.isfinite(blue_up_dot) else None,
            "blue_up_posterior": blue_up_mass if np.isfinite(blue_up_mass) else None,
            "blue_up_eligible": blue_up_mass >= BLUE_UP_POSTERIOR_MIN,
        }

    return gate


@dataclass
class StageTwoPrimarySwitch:
    actor: tuple
    gate: Callable[[dict[str, np.ndarray]], dict | None]
    require_blue_up: bool = False
    first_held_observation: dict | None = None
    activation: dict | None = None
    blue_up_rejections: int = 0

    def maybe_activate(self, step: int, observation: dict[str, np.ndarray]) -> bool:
        if self.activation is not None:
            return False
        evidence = self.gate(observation)
        if evidence is None:
            return False
        held = {"step": step, **evidence}
        if self.first_held_observation is None:
            self.first_held_observation = held
        if self.require_blue_up and not evidence["blue_up_eligible"]:
            self.blue_up_rejections += 1
            return False
        self.activation = held
        return True

    def report(self) -> dict:
        return {
            "first_held_observation": self.first_held_observation,
            "activation": self.activation,
            "blue_up_rejections": self.blue_up_rejections,
        }
