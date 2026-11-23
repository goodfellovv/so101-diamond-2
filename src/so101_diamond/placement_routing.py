"""Gate assembly specialist handoffs with RGB poses and measured robot geometry."""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .cube_labels import POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE, QUADRANTS, STAGING_OFFSET, TURN_XY
from .waypoint_labels import TaskPhase

PLACEMENT_TICK_LIMIT = 160
TURN_TICK_LIMIT = 480
SPECIALIST_HOLD_HEIGHT_M = 0.055
SPECIALIST_HOLD_RADIUS_M = 0.020
LIFT_RECOVERY_TICK_LIMIT = 600
LIFT_RECOVERY_REJECTIONS = 4
LIFT_RECOVERY_HEIGHT_M = 0.055
LIFT_RECOVERY_RADIUS_M = 0.026
CALIBRATED_LIFT_HEIGHT_M = 0.065
CALIBRATED_LIFT_JAW_RANGE_RAD = (0.14, 0.42)
LATE_ASSEMBLY_TICK_LIMIT = 480
ASSEMBLY_RECOVERY_TICK_LIMIT = 800
MIDPOINT_RECOVERY_TICK_LIMIT = 400
MIDPOINT_CONFIRM_MAX_GAP_TICKS = 50
ASSEMBLY_RECOVERY_STALL_TICKS = 500
ASSEMBLY_RECOVERY_REJECTIONS = 4
SPECIALIST_RETRY_DELAY = 40
PLACEMENT_RETRY_DELAY = SPECIALIST_RETRY_DELAY
STAGING_CENTERS = GOAL_XY + STAGING_OFFSET * QUADRANTS
STAGED_XY_TOLERANCE_M = 0.011
STAGED_HEIGHT_TOLERANCE_M = 0.007
STAGED_YAW_TOLERANCE_DEG = 18.0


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


def _staging_slot_errors(
    poses: np.ndarray, centers: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
    slots = distances.argmin(axis=-1)
    x_axes = poses[:, 3:5].astype(np.float64)
    yaw = np.arctan2(x_axes[:, 1], x_axes[:, 0])
    error = (yaw - GOAL_YAW[slots] + np.pi) % (2 * np.pi) - np.pi
    return slots, distances[np.arange(len(poses)), slots], np.abs(error)


def _staging_alignment(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if poses.shape != (CUBE_COUNT, POSE_SIZE) or not np.isfinite(poses).all():
        return None
    centers = _centers(poses)
    if np.any(np.abs(centers[:, 2] - HALF_CUBE) > STAGED_HEIGHT_TOLERANCE_M):
        return None
    normals = np.cross(poses[:, 3:6], poses[:, 6:9])
    magnitude = np.linalg.norm(normals, axis=-1)
    if np.any((magnitude < 1e-6) | (normals[:, 2] < 0.90 * magnitude)):
        return None
    slots, distances, yaw_error = _staging_slot_errors(poses, centers)
    if len(np.unique(slots)) != CUBE_COUNT:
        return None
    return distances, yaw_error


def estimated_cubes_staged(poses: np.ndarray, *, yaw_tolerance_deg: float | None = None) -> bool:
    alignment = _staging_alignment(poses)
    if alignment is None:
        return False
    distances, yaw_error = alignment
    return not np.any(distances > STAGED_XY_TOLERANCE_M) and (
        yaw_tolerance_deg is None or bool(np.all(yaw_error <= np.deg2rad(yaw_tolerance_deg)))
    )


def _estimated_staged_slots(poses: np.ndarray) -> tuple[frozenset[int], bool]:
    valid_poses = poses[np.isfinite(poses).all(axis=-1)]
    if not len(valid_poses):
        return frozenset(), False
    centers = _centers(valid_poses)
    valid, blue_up = _blue_status(valid_poses)
    resting = np.abs(centers[:, 2] - HALF_CUBE) <= STAGED_HEIGHT_TOLERANCE_M
    slots, distances, yaw_error = _staging_slot_errors(valid_poses, centers)
    nearby = resting & (distances <= STAGED_XY_TOLERANCE_M)
    staged = valid & blue_up & nearby & (yaw_error <= np.deg2rad(STAGED_YAW_TOLERANCE_DEG))
    unambiguous = not np.any(np.bincount(slots[nearby], minlength=CUBE_COUNT) > 1)
    return frozenset(int(slot) for slot in slots[staged]), unambiguous


def estimated_staged_count(poses: np.ndarray) -> int:
    slots, _ = _estimated_staged_slots(poses)
    return len(slots)


def near_grasp_centers(centers: np.ndarray, pinch: np.ndarray, target: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(centers[:, :2] - pinch[:2], axis=1) <= 0.014) & (
        np.linalg.norm(centers[:, :2] - target[:2], axis=1) <= 0.014
    )


def rgb_staged_grasp_slot(poses: np.ndarray, pinch: np.ndarray, target: np.ndarray) -> int | None:
    """Identify a nearby, clearly staged cube from the current RGB pose estimate."""
    if poses.shape != (CUBE_COUNT, POSE_SIZE) or not np.isfinite(poses).all():
        return None
    if _near_elevated(poses, pinch, height=0.030, radius=0.026).any():
        return None
    centers = _centers(poses)
    slots, distances, yaw_error = _staging_slot_errors(poses, centers)
    valid, normal_z, normal_length = _blue_normal(poses)
    resting = np.abs(centers[:, 2] - HALF_CUBE) <= 0.004
    near_slot = resting & (distances <= 0.011)
    counts = np.bincount(slots[near_slot], minlength=CUBE_COUNT)
    good = (
        near_slot
        & valid
        & (normal_z >= 0.98 * normal_length)
        & (distances <= 0.006)
        & (yaw_error <= np.deg2rad(15))
        & (counts[slots] == 1)
        & near_grasp_centers(centers, pinch, target)
    )
    selected = slots[good]
    return int(selected[0]) if len(selected) == 1 else None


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
        if not self._entry_context(steps, phase, jaw):
            return False
        near = _near_elevated(
            poses, pinch, height=SPECIALIST_HOLD_HEIGHT_M, radius=SPECIALIST_HOLD_RADIUS_M
        )
        return bool(np.any(near & self._matches_orientation(poses)))

    def _entry_context(self, steps: int, phase: int, jaw: float) -> bool:
        return steps >= self.retry_at and phase == self.task_phase and jaw <= 0.25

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

    def can_observe_entry(self, steps: int, phase: int, pinch: np.ndarray, jaw: float) -> bool:
        # A lower pinch cannot be within the hold radius of any sufficiently elevated cube.
        return (
            self.started_at is None
            and self._entry_context(steps, phase, jaw)
            and pinch[2] >= SPECIALIST_HOLD_HEIGHT_M - SPECIALIST_HOLD_RADIUS_M
            and bool(np.isfinite(pinch).all())
        )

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
            yaw_error <= np.deg2rad(STAGED_YAW_TOLERANCE_DEG)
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
    start_at_reset: bool = False
    calibrated_handoff: bool = False

    def record_motion(self, *, rejected: bool) -> None:
        if self.started_at is None and self.first_rgb_lift_step is None:
            self.rejection_streak = self.rejection_streak + 1 if rejected else 0

    def can_enter(self, step: int) -> bool:
        if self.start_at_reset and step == 0 and self.first_rgb_lift_step is None:
            return True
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
    def can_observe_lift(
        pinch: np.ndarray, jaw: float, *, require_raised_pinch: bool = False
    ) -> bool:
        min_height = LIFT_RECOVERY_HEIGHT_M
        if not require_raised_pinch:
            min_height -= LIFT_RECOVERY_RADIUS_M
        return jaw <= 0.25 and pinch[2] >= min_height

    def can_observe_classifier(self, pinch: np.ndarray, jaw: float) -> bool:
        if self.calibrated_handoff:
            low, high = CALIBRATED_LIFT_JAW_RANGE_RAD
            return low <= jaw <= high and pinch[2] >= CALIBRATED_LIFT_HEIGHT_M
        return self.can_observe_lift(pinch, jaw, require_raised_pinch=True)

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
        threshold = CALIBRATED_LIFT_HEIGHT_M if self.calibrated_handoff else LIFT_RECOVERY_HEIGHT_M
        if (
            previous is not None
            and previous < threshold <= height
            and (self.calibrated_handoff or jaw <= 0.25)
        ):
            self.height_refreshes += 1
            return True
        return False

    def report(self, step: int) -> dict:
        return {
            **super().report(step),
            "first_rgb_lift_step": self.first_rgb_lift_step,
            "lift_recovery_height_refreshes": self.height_refreshes,
        }


@dataclass
class AssemblyRecoveryRouting(_TimedRouting):
    name = "assembly_recovery"
    tick_limit: int = field(default=ASSEMBLY_RECOVERY_TICK_LIMIT, kw_only=True)
    peak_staged: int = 0
    last_progress_at: int = 0
    rejection_streak: int = 0
    started_for: str | None = None
    stall_before_first_stage: bool = False

    def observe_progress(self, step: int, poses: np.ndarray) -> int:
        count = estimated_staged_count(poses)
        if count > self.peak_staged:
            self.peak_staged = count
            self.last_progress_at = step
        return count

    def record_motion(self, *, rejected: bool) -> None:
        if self.started_at is None:
            self.rejection_streak = self.rejection_streak + 1 if rejected else 0

    def trigger(self, step: int) -> str | None:
        if self.started_at is not None or step < self.retry_at:
            return None
        if self.rejection_streak >= ASSEMBLY_RECOVERY_REJECTIONS:
            return "rejections"
        if self.stall_before_first_stage and self.peak_staged:
            return None
        if step - self.last_progress_at >= ASSEMBLY_RECOVERY_STALL_TICKS:
            return "stalled"
        return None

    def start(self, step: int, trigger: str) -> None:
        self.started_at = self.last_progress_at = step
        self.rejection_streak = 0
        self.started_for = trigger

    def finish(self, step: int, reason: str) -> None:
        super().finish(step, reason)
        self.intervals[-1]["trigger"] = self.started_for
        self.last_progress_at = step
        self.rejection_streak = 0
        self.retry_at = step + SPECIALIST_RETRY_DELAY
        self.started_for = None


@dataclass
class MidpointRecoveryRouting(_TimedRouting):
    name = "midpoint_recovery"
    tick_limit: int = MIDPOINT_RECOVERY_TICK_LIMIT
    stall_ticks: int = ASSEMBLY_RECOVERY_STALL_TICKS
    confirm_gap_ticks: int = 0
    intercept_rejections: bool = False
    use_midpoint_exit_poses: bool = False
    exit_observer: "MidpointRecoveryRouting | None" = field(init=False, default=None, repr=False)
    previous_slots: frozenset[int] | None = None
    previous_step: int = -1
    confirmed_slots: frozenset[int] = frozenset()
    entry_slots: frozenset[int] = frozenset()
    last_progress_at: int = 0
    clear_reads: int = 0
    blocked_reads: int = 0
    specialist_vetoes: int = 0
    gap_confirmations: int = 0
    gap_handoffs: int = 0
    rejection_triggers: int = 0
    rejection_entries: int = 0
    _entry_trigger: str = "stalled"
    _previous_unique: bool = False
    _confirmed_unique: bool = False
    _recent_clear: tuple[int, frozenset[int]] | None = None
    _confirmed_by_gap: bool = False

    def __post_init__(self) -> None:
        if self.tick_limit < 1:
            raise ValueError("Midpoint recovery ticks must be positive")
        if self.stall_ticks < 1:
            raise ValueError("Midpoint stall ticks must be positive")
        if not 0 <= self.confirm_gap_ticks <= MIDPOINT_CONFIRM_MAX_GAP_TICKS:
            raise ValueError(
                f"Midpoint confirmation gap must be 0–{MIDPOINT_CONFIRM_MAX_GAP_TICKS} ticks"
            )

    def veto_specialist(self) -> None:
        self.previous_slots = None
        self._recent_clear = None
        self._previous_unique = False
        self._confirmed_unique = False
        self.specialist_vetoes += 1
        if self.exit_observer is not None:
            self.exit_observer.veto_specialist()

    def _matches_recent_clear(
        self, step: int, slots: frozenset[int] | None, released: bool
    ) -> bool:
        previous = self._recent_clear
        if not slots:
            self._recent_clear = None
            return False
        if released:
            self._recent_clear = step, slots
        elif previous is not None and (
            slots != previous[1] or step - previous[0] > self.confirm_gap_ticks
        ):
            self._recent_clear = None
        return (
            released
            and previous is not None
            and slots == previous[1]
            and 0 < step - previous[0] <= self.confirm_gap_ticks
        )

    def observe(
        self, step: int, poses: np.ndarray, pinch: np.ndarray, jaw: float
    ) -> frozenset[int] | None:
        finite = bool(np.isfinite(poses).all())
        held = finite and _near_elevated(poses, pinch, height=0.030, radius=0.026).any()
        released = _SpecialistRouting.release_clearance(pinch, jaw) and finite and not held
        visible, unique = None, False
        if finite and not held and (released or self.confirm_gap_ticks):
            visible, unique = _estimated_staged_slots(poses)
        slots = visible if released else None
        self.clear_reads += int(released)
        self.blocked_reads += int(not released)
        consecutive = (
            slots is not None and slots == self.previous_slots and step > self.previous_step
        )
        self.previous_slots, self.previous_step = slots, step
        # The study adds an unambiguous gap match to the original consecutive test.
        gap_match = self.confirm_gap_ticks and self._matches_recent_clear(
            step, visible if unique else None, released
        )
        self._confirmed_by_gap = bool(gap_match and not consecutive)
        self._confirmed_unique = self._confirmed_by_gap or bool(
            consecutive and unique and self._previous_unique
        )
        self._previous_unique = slots is not None and unique
        self.gap_confirmations += int(self._confirmed_by_gap)
        if slots is None or not (consecutive or self._confirmed_by_gap):
            return None
        if slots - self.confirmed_slots:
            self.last_progress_at = step
        self.confirmed_slots = slots
        return slots

    def can_enter(
        self, step: int, slots: frozenset[int] | None, *, trigger: str = "stalled"
    ) -> bool:
        if (
            self.started_at is not None
            or slots is None
            or len(slots) not in (1, 2)
            or step < self.retry_at
        ):
            return False
        if trigger == "rejections":
            return self.intercept_rejections and self._confirmed_unique
        return step - self.last_progress_at >= self.stall_ticks

    def start(self, step: int, slots: frozenset[int], *, trigger: str = "stalled") -> None:
        self.started_at = step
        self.entry_slots = slots
        self._entry_trigger = trigger
        self.gap_handoffs += int(self._confirmed_by_gap)
        self.rejection_entries += int(trigger == "rejections")
        if self.use_midpoint_exit_poses:
            self.exit_observer = MidpointRecoveryRouting(confirm_gap_ticks=self.confirm_gap_ticks)

    def finish(self, step: int, reason: str) -> None:
        super().finish(step, reason)
        self.intervals[-1].update(
            entry_slots=sorted(self.entry_slots),
            last_confirmed_slots=sorted(self.confirmed_slots),
        )
        if self.intercept_rejections:
            self.intervals[-1]["trigger"] = self._entry_trigger
        if self.exit_observer is not None:
            self.intervals[-1].update(
                exit_pose_head="midpoint",
                last_exit_confirmed_slots=sorted(self.exit_observer.confirmed_slots),
            )
            self.exit_observer = None
        self.last_progress_at = step

    def report(self, step: int) -> dict:
        return {
            **super().report(step),
            **(
                {
                    "midpoint_recovery_rejection_triggers": self.rejection_triggers,
                    "midpoint_recovery_rejection_entries": self.rejection_entries,
                }
                if self.intercept_rejections
                else {}
            ),
            "midpoint_recovery_confirmation": {
                "clear_reads": self.clear_reads,
                "blocked_reads": self.blocked_reads,
                "specialist_vetoes": self.specialist_vetoes,
                "gap_confirmations": self.gap_confirmations,
                "gap_handoffs": self.gap_handoffs,
            },
        }
