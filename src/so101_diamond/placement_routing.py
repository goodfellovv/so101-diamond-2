"""Gate ACT placement handoffs with RGB poses and measured robot geometry."""

from dataclasses import dataclass, field

import numpy as np

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .waypoint_labels import TaskPhase

PLACEMENT_TICK_LIMIT = 160
PLACEMENT_RETRY_DELAY = 40


def _near_elevated(
    poses: np.ndarray, pinch: np.ndarray, *, height: float, radius: float
) -> np.ndarray:
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]
    return (centers[:, 2] >= height) & (np.linalg.norm(centers - pinch, axis=-1) <= radius)


@dataclass
class PlacementRouting:
    started_at: int | None = None
    retry_at: int = 0
    intervals: list[dict] = field(default_factory=list)

    def timed_out(self, steps: int) -> bool:
        return self.started_at is not None and steps - self.started_at >= PLACEMENT_TICK_LIMIT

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
        if steps < self.retry_at or phase != TaskPhase.PLACE or not jaw <= 0.25:
            return False
        near = _near_elevated(poses, pinch, height=0.055, radius=0.020)
        blue = np.cross(poses[:, 3:6], poses[:, 6:9])
        norm = np.linalg.norm(blue, axis=-1)
        valid = np.isfinite(poses).all(-1) & (norm > 1e-6)
        return bool(np.any(near & valid & (blue[:, 2] >= 0.90 * norm)))

    def finish(self, step: int, reason: str) -> None:
        assert self.started_at is not None
        self.intervals.append({"start_step": self.started_at, "end_step": step, "reason": reason})
        self.started_at = None
        if reason == "timeout":
            self.retry_at = step + PLACEMENT_RETRY_DELAY

    def report(self, step: int) -> dict:
        if self.started_at is not None:
            self.finish(step, "episode_end")
        return {
            "placement_handoffs": len(self.intervals),
            "placement_timeouts": sum(window["reason"] == "timeout" for window in self.intervals),
            "placement_intervals": self.intervals,
        }
