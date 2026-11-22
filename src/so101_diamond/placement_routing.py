"""Gate assembly specialist handoffs with RGB poses and measured robot geometry."""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .cube_labels import POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE, QUADRANTS, STAGING_OFFSET, TURN_XY
from .waypoint_labels import TaskPhase

PLACEMENT_TICK_LIMIT = 160
TURN_TICK_LIMIT = 480
LIFT_RECOVERY_TICK_LIMIT = 600
LIFT_RECOVERY_REJECTIONS = 4
LIFT_RECOVERY_HEIGHT_M = 0.055
LIFT_RECOVERY_RADIUS_M = 0.026
LATE_ASSEMBLY_TICK_LIMIT = 480
LATE_ASSEMBLY_STAGE_YAW_DEG = 18.0
SPECIALIST_RETRY_DELAY = 40
PLACEMENT_RETRY_DELAY = SPECIALIST_RETRY_DELAY
STAGING_CENTERS = GOAL_XY + STAGING_OFFSET * QUADRANTS
STAGED_XY_TOLERANCE_M = 0.011


def _centers(poses: np.ndarray) -> np.ndarray:
    return POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]


def _near_elevated(
    poses: np.ndarray, pinch: np.ndarray, *, height: float, radius: float
) -> np.ndarray:
    centers = _centers(poses)
    return (centers[:, 2] >= height) & (np.linalg.norm(centers - pinch, axis=-1) <= radius)


def _blue_normal(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blue = np.cross(poses[:, 3:6], poses[:, 6:9])
    norm = np.linalg.norm(blue, axis=-1)
    valid = np.isfinite(poses).all(-1) & (norm > 1e-6)
    return valid, blue[:, 2], norm


def _blue_status(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid, z, norm = _blue_normal(poses)
    return valid, z >= 0.90 * norm


def _staging_alignment(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if poses.shape != (CUBE_COUNT, POSE_SIZE) or not np.isfinite(poses).all():
        return None
    centers = _centers(poses)
    if np.any(np.abs(centers[:, 2] - HALF_CUBE) > 0.007):
        return None
    normals = np.cross(poses[:, 3:6], poses[:, 6:9])
    magnitude = np.linalg.norm(normals, axis=-1)
    if np.any((magnitude < 1e-6) | (normals[:, 2] < 0.90 * magnitude)):
        return None
    distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
    slots = distances.argmin(axis=-1)
    if len(np.unique(slots)) != CUBE_COUNT:
        return None
    x_axes = poses[:, 3:5].astype(np.float64)
    yaw = np.arctan2(x_axes[:, 1], x_axes[:, 0])
    error = (yaw - GOAL_YAW[slots] + np.pi) % (2 * np.pi) - np.pi
    return distances[np.arange(CUBE_COUNT), slots], np.abs(error)


def estimated_cubes_staged(poses: np.ndarray, *, yaw_tolerance_deg: float | None = None) -> bool:
    alignment = _staging_alignment(poses)
    if alignment is None:
        return False
    distances, yaw_error = alignment
    return not np.any(distances > STAGED_XY_TOLERANCE_M) and (
        yaw_tolerance_deg is None or bool(np.all(yaw_error <= np.deg2rad(yaw_tolerance_deg)))
    )


@dataclass
class _TimedRouting:
    name: ClassVar[str]
    tick_limit: ClassVar[int]
    started_at: int | None = None
    retry_at: int = 0
    intervals: list[dict] = field(default_factory=list)

    def timed_out(self, steps: int) -> bool:
        return self.started_at is not None and steps - self.started_at >= self.tick_limit

    def finish(self, step: int, reason: str) -> None:
        assert self.started_at is not None
        self.intervals.append({"start_step": self.started_at, "end_step": step, "reason": reason})
        self.started_at = None
        if reason == "timeout":
            self.retry_at = step + SPECIALIST_RETRY_DELAY

    def report(self, step: int) -> dict:
        if self.started_at is not None:
            self.finish(step, "episode_end")
        return {
            f"{self.name}_handoffs": len(self.intervals),
            f"{self.name}_timeouts": sum(
                window["reason"] == "timeout" for window in self.intervals
            ),
            f"{self.name}_intervals": self.intervals,
        }


class _SpecialistRouting(_TimedRouting):
    task_phase: ClassVar[TaskPhase]
    blue_up: ClassVar[bool]

    @staticmethod
    def release_clearance(pinch: np.ndarray, jaw: float) -> bool:
        return jaw >= 0.28 and pinch[2] >= 0.055

    def released(self, poses: np.ndarray, pinch: np.ndarray, jaw: float) -> bool:
        return (
            self.release_clearance(pinch, jaw)
            and np.isfinite(poses).all()
            and not _near_elevated(poses, pinch, height=0.030, radius=0.026).any()
        )

    def can_enter(
        self, steps: int, phase: int, poses: np.ndarray, pinch: np.ndarray, jaw: float
    ) -> bool:
        if steps < self.retry_at or phase != self.task_phase or not jaw <= 0.25:
            return False
        near = _near_elevated(poses, pinch, height=0.055, radius=0.020)
        return bool(np.any(near & self._matches_orientation(poses)))

    def _matches_orientation(self, poses: np.ndarray) -> np.ndarray:
        valid, blue_up = _blue_status(poses)
        return valid & (blue_up == self.blue_up)


class PlacementRouting(_SpecialistRouting):
    name = "placement"
    task_phase = TaskPhase.PLACE
    blue_up = True
    tick_limit = PLACEMENT_TICK_LIMIT


@dataclass
class TurnRouting(_SpecialistRouting):
    name = "turn"
    task_phase = TaskPhase.TURN
    blue_up = False
    tick_limit = TURN_TICK_LIMIT
    second_turn_enabled: bool = False
    second_turn_step: int | None = None

    def _matches_orientation(self, poses: np.ndarray) -> np.ndarray:
        if not self.second_turn_enabled:
            return super()._matches_orientation(poses)
        valid, z, norm = _blue_normal(poses)
        return valid & (z <= -0.90 * norm)

    @staticmethod
    def side_release_clearance(pinch: np.ndarray, jaw: float) -> bool:
        return jaw >= 0.28 and pinch[2] >= 0.040

    def side_released(self, poses: np.ndarray, pinch: np.ndarray, jaw: float) -> bool:
        if not self.side_release_clearance(pinch, jaw):
            return False
        centers = _centers(poses)
        station = np.linalg.norm(centers[:, :2] - TURN_XY, axis=-1) <= 0.018
        resting = np.abs(centers[:, 2] - HALF_CUBE) <= 0.008
        valid, z, norm = _blue_normal(poses)
        side = np.abs(z) <= 0.22 * norm
        return bool(np.any(valid & station & resting & side))

    def released(self, poses: np.ndarray, pinch: np.ndarray, jaw: float) -> bool:
        if not super().released(poses, pinch, jaw):
            return False
        centers = _centers(poses)
        station = (centers[:, 2] <= 0.026) & (
            np.linalg.norm(centers[:, :2] - TURN_XY, axis=-1) <= 0.020
        )
        valid, blue_up = _blue_status(poses)
        return bool(np.any(station & valid & blue_up))

    def finish(self, step: int, reason: str) -> None:
        super().finish(step, reason)
        if self.second_turn_enabled:
            self.intervals[-1]["second_turn_step"] = self.second_turn_step
        self.second_turn_step = None


class LateAssemblyRouting(_TimedRouting):
    name = "late_assembly"
    tick_limit = LATE_ASSEMBLY_TICK_LIMIT

    def can_enter(self, step: int, poses: np.ndarray, pinch: np.ndarray, jaw: float) -> bool:
        if step < self.retry_at or not (jaw >= 0.28 and pinch[2] >= 0.045):
            return False
        alignment = _staging_alignment(poses)
        if alignment is None:
            return False
        distances, yaw_error = alignment
        staged = (distances <= STAGED_XY_TOLERANCE_M) & (
            yaw_error <= np.deg2rad(LATE_ASSEMBLY_STAGE_YAW_DEG)
        )
        needs_rotation = (distances <= 0.020) & (yaw_error >= np.deg2rad(20))
        return bool(staged.sum() == CUBE_COUNT - 1 and np.all(staged | needs_rotation))


@dataclass
class LiftRecoveryRouting(_TimedRouting):
    name = "lift_recovery"
    tick_limit = LIFT_RECOVERY_TICK_LIMIT
    rejection_streak: int = 0
    first_rgb_lift_step: int | None = None
    previous_pinch_height: float | None = None
    height_refreshes: int = 0

    def record_motion(self, *, rejected: bool) -> None:
        if self.started_at is None and self.first_rgb_lift_step is None:
            self.rejection_streak = self.rejection_streak + 1 if rejected else 0

    def can_enter(self, step: int) -> bool:
        return (
            self.first_rgb_lift_step is None
            and self.rejection_streak >= LIFT_RECOVERY_REJECTIONS
            and step >= self.retry_at
        )

    def start(self, step: int, pinch_height: float) -> None:
        self.started_at = step
        self.rejection_streak = 0
        self.previous_pinch_height = pinch_height

    @staticmethod
    def can_observe_lift(pinch: np.ndarray, jaw: float) -> bool:
        return jaw <= 0.25 and pinch[2] >= LIFT_RECOVERY_HEIGHT_M - LIFT_RECOVERY_RADIUS_M

    def observe_lift(self, step: int, poses: np.ndarray, pinch: np.ndarray, jaw: float) -> bool:
        if self.first_rgb_lift_step is None and self.can_observe_lift(pinch, jaw):
            if _near_elevated(
                poses, pinch, height=LIFT_RECOVERY_HEIGHT_M, radius=LIFT_RECOVERY_RADIUS_M
            ).any():
                self.first_rgb_lift_step = step
        return self.first_rgb_lift_step is not None

    def refresh_on_ascent(self, height: float, jaw: float) -> bool:
        previous = self.previous_pinch_height
        self.previous_pinch_height = height
        if previous is not None and previous < LIFT_RECOVERY_HEIGHT_M <= height and jaw <= 0.25:
            self.height_refreshes += 1
            return True
        return False

    def report(self, step: int) -> dict:
        return {
            **super().report(step),
            "first_rgb_lift_step": self.first_rgb_lift_step,
            "lift_recovery_height_refreshes": self.height_refreshes,
        }
