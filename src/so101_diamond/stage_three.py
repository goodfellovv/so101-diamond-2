"""Sensor-only entry and bounded execution for the last-cube ACT specialist."""

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .scene import CUBE_COUNT

STAGE_PROBABILITY_MIN = 0.75
VACANCY_PROBABILITY_MAX = 0.25
HELD_PROBABILITY_MIN = 0.90
ENTRY_JAW_MAX_RAD = 0.25
RELEASE_JAW_MIN_RAD = 0.28
DEFAULT_TIMEOUT_TICKS = 160


def staged_mask(scores: np.ndarray) -> list[int] | None:
    """Accept three confident staged slots and one confidently unstaged slot."""
    selected = np.flatnonzero(scores >= STAGE_PROBABILITY_MIN).tolist()
    if len(selected) == CUBE_COUNT - 1 and scores.min() <= VACANCY_PROBABILITY_MAX:
        return selected
    return None


def load_stage_three_gate(
    slots_path: str, carried_path: str, device: str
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
        metadata = checkpoint.metadata() or {}
    if (
        metadata.get("input") != "rgb+q"
        or metadata.get("orientation") != "cubic24"
        or int(metadata.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
    ):
        raise ValueError("Expected native-resolution RGB carried rotation weights")
    slots = StagedSlots()
    slots.load_state_dict(load_file(slots_path))
    slots.to(device).eval()
    carried = CarriedPose(
        rotation_classes=True,
        geometry_scorer=json.loads(metadata.get("geometry_scorer", "false")),
    )
    carried.load_state_dict(load_file(carried_path))
    carried.to(device).eval()

    @torch.inference_mode()
    def gate(observation: dict[str, np.ndarray]) -> dict | None:
        jaw = float(observation[STATE][-1])
        if not jaw <= ENTRY_JAW_MAX_RAD:
            return None
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(device)
        joints = torch.from_numpy(observation[STATE]).unsqueeze(0).to(device)
        scores = slots(images, joints).softmax(-1)[0, :, 2].cpu().numpy()
        mask = staged_mask(scores)
        if mask is None:
            return None
        held_logit, _ = carried(images, joints)
        held = held_logit.sigmoid().item()
        if not held >= HELD_PROBABILITY_MIN:
            return None
        return {
            "predicted_staged_slots": mask,
            "staged_probabilities": scores.tolist(),
            "held_probability": held,
            "jaw_rad": jaw,
        }

    return gate


@dataclass
class StageThreeRouting:
    actor: tuple
    gate: Callable[[dict], dict | None]
    motions_per_query: int
    timeout_ticks: int
    first_activation: dict | None = None
    end_step: int | None = None
    end_reason: str | None = None
    eligible_query_checks: int = 0

    @property
    def active(self) -> bool:
        return self.first_activation is not None and self.end_step is None

    def select(self, step: int, observation: dict) -> bool:
        if self.first_activation is None:
            self.eligible_query_checks += 1
            evidence = self.gate(observation)
            if evidence is not None:
                self.first_activation = {"step": step, **evidence}
        return self.active

    def finish(self, step: int, reason: str) -> None:
        if self.active:
            self.end_step = step
            self.end_reason = reason

    def advance(self, step: int, jaw: float) -> bool:
        if jaw >= RELEASE_JAW_MIN_RAD:
            self.finish(step, "jaw_opened")
        elif step - self.first_activation["step"] >= self.timeout_ticks:
            self.finish(step, "timeout")
        return not self.active

    def report(self, step: int) -> dict:
        self.finish(step, "episode_end")
        return {
            "eligible_query_checks": self.eligible_query_checks,
            "first_activation": self.first_activation,
            "end_step": self.end_step,
            "end_reason": self.end_reason,
        }
