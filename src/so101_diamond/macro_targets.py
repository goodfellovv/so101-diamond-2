"""Index recorded actuator motions by their originating LeRobot frames."""

import logging
from pathlib import Path

import numpy as np
import torch

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .motion_context import (
    GRASP_FRAME_INDEX,
    HISTORY_COUNT,
    HISTORY_WIDTH,
    JOINT_TARGET_SIZE,
    MOTION_OUTPUT_SIZE,
    MOTION_ROLE_INDEX,
    PLACEMENT_YAW_GATE_INDEX,
    PLACEMENT_YAW_RESIDUAL_INDEX,
    QUERY_BOUNDARY_INDEX,
)
from .pinch_kinematics import PinchKinematics
from .waypoint_labels import TaskPhase

MACRO_TARGET = "diamond.motion_macros"
MACRO_COMMAND_MULTIPLIER = "diamond.motion_command_multiplier"
MACRO_JOINT_TARGET = "diamond.motion_joint_target"
MACRO_STAGING_APPROACH = "diamond.staging_approach"
_ROLE_FOR_PHASE = {
    TaskPhase.IDLE: 0,
    TaskPhase.STAGE: 0,
    TaskPhase.PICK: 1,
    TaskPhase.TURN: 2,
    TaskPhase.PLACE: 3,
    TaskPhase.COMPRESS: 4,
}
MOTION_ROLE_COUNT = len(set(_ROLE_FOR_PHASE.values()))
TURN_MOTION_ROLE = _ROLE_FOR_PHASE[TaskPhase.TURN]
_HELD_PLACEMENT_KINDS = (0, 0, 1, 0, 1, 1)  # Carry, refine, descend, open, escape, retract.


def _held_placement_starts(kind, episode, roles, targets, steps):
    """Locate complete, confirmed held-placement motion sequences."""
    starts = []
    pattern = _HELD_PLACEMENT_KINDS
    if len(kind) < len(pattern):
        return starts
    windows = np.lib.stride_tricks.sliding_window_view(kind, len(pattern))
    for first in np.flatnonzero((windows == pattern).all(axis=1)):
        last = first + len(pattern) - 1
        phase = roles[first : last + 1]
        jaw = targets[first : first + 4, 2]
        height_m = targets[first : first + 3, 10] * POSITION_SCALE_M
        if (
            episode[first] == episode[last]
            and phase[0, 0] >= 0
            and np.all(phase == (phase[0, 0], TaskPhase.PLACE))
            and min(steps[first : first + 2]) >= 2
            and abs(jaw[0] - jaw[1]) < 0.001
            and jaw[3] >= 0.28
            and jaw[3] - jaw[1] >= 0.06
            and np.all(np.diff(height_m) < -0.005)
        ):
            starts.append(first)
    return starts


def _held_replan_boundaries(kind, episode, roles, targets, steps):
    """Identify the teacher's closed-jaw refinements, descent, and opening."""
    boundaries = np.zeros(len(kind), dtype=np.bool_)
    for first in _held_placement_starts(kind, episode, roles, targets, steps):
        boundaries[first + 1 : first + 4] = True
    return boundaries


class MacroTargets:
    def __init__(
        self,
        path: Path | str,
        chunk_size: int,
        *,
        boundary_priority: bool = False,
        spatial: bool = False,
        active_phases: np.ndarray | None = None,
        query_boundaries: bool = True,
        grasp_frame_anchor: bool = False,
        phase_motion_heads: bool = False,
        placement_yaw_anchor: bool = False,
        turn_frame_anchor: bool = False,
        joint_fallback: bool = False,
        recovery_weight: float = 1.0,
        motion_phase_weights: list[float] | None = None,
        held_replan_boundary_weight: float = 1.0,
        track_goal_approaches: bool = False,
        track_goal_yaw: bool = False,
    ) -> None:
        with np.load(path, allow_pickle=False) as file:
            self.start = file["start"]
            self.stop = file["stop"]
            self.episode = file["episode_index"]
            kind = file["kind"]
            steps = file["steps"]
            settle = file["settle"]
            params = file["params"]
            prehistory = file["prehistory"] if "prehistory" in file else None
        n = len(kind)
        if (
            n < 1
            or params.shape != (n, 13)
            or any(a.shape != (n,) for a in (self.start, self.stop, self.episode, steps, settle))
            or self.start[0] != 0
            or not np.array_equal(self.start[1:], self.stop[:-1])
            or np.any(self.stop <= self.start)
            or np.any(np.diff(self.episode) < 0)
            or np.any(kind > 1)
            or np.any(steps < 0)
            or np.any(settle < 0)
            or not np.isfinite(params).all()
        ):
            raise ValueError("Motion labels must cover the recorded frames in episode order")
        if prehistory is not None and (
            prehistory.shape != (self.episode[-1] + 1, HISTORY_COUNT, HISTORY_WIDTH)
            or prehistory.dtype != np.float32
        ):
            raise ValueError("Initial motion history must contain one row per episode")
        self.prehistory = prehistory
        self.episode_weights = (
            np.where(np.any(prehistory[..., -1] > 0, axis=1), recovery_weight, 1).astype(np.float32)
            if prehistory is not None and recovery_weight != 1
            else None
        )
        self.episode_start = np.searchsorted(self.episode, np.arange(self.episode[-1] + 1))
        joint = kind == 0
        cartesian = kind == 1
        if np.any(params[cartesian, 12] <= 0):
            raise ValueError("Cartesian motion speeds must be positive")
        self.joint_targets = None
        if joint_fallback:
            if not spatial:
                raise ValueError("Joint target fallback requires spatial motions")
            self.joint_targets = np.zeros((n, JOINT_TARGET_SIZE), dtype=np.float32)
            self.joint_targets[joint] = params[joint, :JOINT_TARGET_SIZE]

        self.targets = np.zeros((n, MOTION_OUTPUT_SIZE), dtype=np.float32)
        self.targets[np.arange(n), kind] = 1
        if spatial:
            with torch.inference_mode():
                joints = torch.from_numpy(params[joint, :6]).float()
                pos, frame = PinchKinematics()(joints)
            self.targets[joint, 2] = params[joint, 5]
            self.targets[joint, 8:11] = (pos.numpy() - POSITION_ORIGIN_M) / POSITION_SCALE_M
            self.targets[joint, 11:17] = frame[:, :, :2].transpose(1, 2).reshape(-1, 6).numpy()
        else:
            self.targets[joint, 2:8] = params[joint, :6]
        self.targets[cartesian, 8:11] = (
            params[cartesian, :3] - POSITION_ORIGIN_M
        ) / POSITION_SCALE_M
        frames = params[cartesian, 3:12].reshape(-1, 3, 3)
        self.targets[cartesian, 11:17] = frames[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)
        self.targets[joint, 17] = np.log1p(steps[joint])
        self.targets[:, 18] = np.log1p(settle)
        self.targets[cartesian, 19] = np.log(params[cartesian, 12])
        self.learned_query_boundaries = active_phases is not None and query_boundaries
        self.grasp_frame_anchor = grasp_frame_anchor
        self.phase_motion_heads = phase_motion_heads
        self.turn_frame_anchor = turn_frame_anchor
        self.placement_yaw_anchor = placement_yaw_anchor or track_goal_yaw
        if grasp_frame_anchor and active_phases is None:
            raise ValueError("Grasp frame targets require aligned active phase labels")
        if phase_motion_heads and active_phases is None:
            raise ValueError("Phase motion heads require aligned active phase labels")
        if turn_frame_anchor and active_phases is None:
            raise ValueError("Turn frame anchors require aligned active phase labels")
        if placement_yaw_anchor and active_phases is None:
            raise ValueError("Placement yaw requires aligned active phase labels")
        if motion_phase_weights is not None and active_phases is None:
            raise ValueError("Motion phase weights require aligned active phase labels")
        if held_replan_boundary_weight != 1 and (active_phases is None or not spatial):
            raise ValueError("Held replan weighting requires aligned spatial PLACE labels")
        if (track_goal_approaches or track_goal_yaw) and (active_phases is None or not spatial):
            raise ValueError("Goal motion supervision requires aligned spatial PLACE labels")
        if placement_yaw_anchor and track_goal_yaw:
            raise ValueError("Motion labels can supervise only one placement yaw head")
        if active_phases is not None:
            if active_phases.shape != (len(self), 2):
                raise ValueError("Motion supervision requires one active cube/phase pair per frame")
            if not spatial and (
                self.learned_query_boundaries
                or grasp_frame_anchor
                or phase_motion_heads
                or placement_yaw_anchor
                or turn_frame_anchor
            ):
                raise ValueError("Active phase gates require spatial motions")
            roles = active_phases[self.start]
        self.command_multipliers = None
        if motion_phase_weights is not None:
            self.command_multipliers = np.asarray(motion_phase_weights, dtype=np.float32)[
                roles[:, 1]
            ]
        self.replan_boundaries = None
        self.replan_weight = held_replan_boundary_weight
        if held_replan_boundary_weight != 1:
            self.replan_boundaries = _held_replan_boundaries(
                kind, self.episode, roles, self.targets, steps
            )
            total = int(self.replan_boundaries.sum())
            if not total:
                raise ValueError("No traced held placement replan boundaries found")
            logging.getLogger(__name__).info(
                "Weighted %d exact held placement boundaries out of %d frames", total, len(self)
            )
        self.goal_approaches = None
        if track_goal_approaches or track_goal_yaw:
            starts = _held_placement_starts(kind, self.episode, roles, self.targets, steps)
            if not starts:
                raise ValueError("No complete held-placement sequences found for desired slots")
            if track_goal_approaches:
                self.goal_approaches = np.zeros(n, dtype=np.bool_)
                for first in starts:
                    self.goal_approaches[first : first + 2] = True
            if track_goal_yaw:
                for first in starts:
                    stop = first + len(_HELD_PLACEMENT_KINDS)
                    self.targets[first:stop, PLACEMENT_YAW_GATE_INDEX] = 1
                logging.getLogger(__name__).info(
                    "Supervising desired staging yaw on %d complete held placements", len(starts)
                )
        if self.learned_query_boundaries:
            boundaries = np.ones(n, dtype=np.float32)
            boundaries[:-1] = (self.episode[:-1] != self.episode[1:]) | (
                roles[:-1] != roles[1:]
            ).any(axis=1)
            self.targets[:, QUERY_BOUNDARY_INDEX] = boundaries
        if grasp_frame_anchor:
            self.targets[:, GRASP_FRAME_INDEX] = roles[:, 1] == TaskPhase.PICK
        if phase_motion_heads or turn_frame_anchor:
            phase_roles = np.array([_ROLE_FOR_PHASE[phase] for phase in TaskPhase])
            self.targets[:, MOTION_ROLE_INDEX] = phase_roles[roles[:, 1]]
        if placement_yaw_anchor:
            self.targets[:, PLACEMENT_YAW_GATE_INDEX] = roles[:, 1] == TaskPhase.PLACE
        self.steps, self.settle = steps, settle
        self.boundary_priority = boundary_priority
        self.offsets = np.arange(chunk_size)
        self.discount = np.power(0.85, self.offsets).astype(np.float32)

    def __len__(self) -> int:
        return int(self.stop[-1])

    def chunk(self, indices: torch.Tensor) -> torch.Tensor:
        target, _, _ = self.supervision(indices)
        return target

    def _motion_rows(self, frames: np.ndarray):
        if np.any(frames < 0) or np.any(frames >= len(self)):
            raise ValueError("Motion supervision received an out-of-range frame index")
        current = np.searchsorted(self.stop, frames, side="right")
        next_motion = current[:, None] + self.offsets
        rows = next_motion.clip(max=len(self.targets) - 1)
        valid = (next_motion < len(self.targets)) & (
            self.episode[rows] == self.episode[current, None]
        )
        return current, rows, valid

    def goal_approach_targets(self, indices: torch.Tensor) -> torch.Tensor:
        _, rows, valid = self._motion_rows(indices.numpy())
        return torch.from_numpy(self.goal_approaches[rows] & valid)

    def supervision(
        self, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        frames = indices.numpy()
        current, rows, valid = self._motion_rows(frames)
        target = self.targets[rows]
        elapsed = frames - self.start[current]
        target[:, 0, 17] = np.log1p(np.maximum(0, self.steps[current] - elapsed))
        target[:, 0, 18] = np.log1p(np.minimum(self.settle[current], self.stop[current] - frames))
        at_start, inside = (10.0, 0.4) if self.boundary_priority else (4.0, 1.0)
        emphasis = np.where(elapsed == 0, at_start, inside).astype(np.float32)
        if self.episode_weights is not None:
            emphasis *= self.episode_weights[self.episode[current]]
        weight = valid * self.discount * emphasis[:, None]
        multiplier = None
        if self.command_multipliers is not None:
            multiplier = np.where(valid, self.command_multipliers[rows], 0)
        if self.replan_boundaries is not None:
            if multiplier is None:
                multiplier = valid.astype(np.float32)
            exact_query = (elapsed == 0) & self.replan_boundaries[current]
            multiplier[exact_query, 0] *= self.replan_weight
        if multiplier is not None:
            multiplier = torch.from_numpy(multiplier)
        joints = None
        if self.joint_targets is not None:
            joints = torch.from_numpy(np.where(valid[..., None], self.joint_targets[rows], 0))
        weighted = torch.from_numpy(np.concatenate((target, weight[..., None]), axis=-1))
        return weighted, multiplier, joints

    def history(self, indices: torch.Tensor) -> torch.Tensor:
        current = np.searchsorted(self.stop, indices.numpy(), side="right")
        episodes = self.episode[current]
        rows = current[:, None] - np.arange(HISTORY_COUNT, 0, -1)
        before_episode = rows - self.episode_start[episodes, None]
        valid = before_episode >= 0
        values = self.targets[rows.clip(min=0)] * valid[..., None]
        records = np.concatenate((values, valid[..., None]), axis=-1)
        if self.prehistory is not None:
            positions = (before_episode + HISTORY_COUNT).clip(0, HISTORY_COUNT - 1)
            prior = self.prehistory[episodes[:, None], positions]
            records = np.where(valid[..., None], records, prior)
        if self.learned_query_boundaries:
            records[..., QUERY_BOUNDARY_INDEX] = 0
        if self.grasp_frame_anchor:
            records[..., GRASP_FRAME_INDEX] = 0
        if self.phase_motion_heads or self.turn_frame_anchor:
            records[..., MOTION_ROLE_INDEX] = 0
        if self.placement_yaw_anchor:
            records[..., PLACEMENT_YAW_GATE_INDEX : PLACEMENT_YAW_RESIDUAL_INDEX + 1] = 0
        return torch.from_numpy(records)
