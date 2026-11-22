"""Index recorded actuator motions by their originating LeRobot frames."""

from pathlib import Path

import numpy as np
import torch

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .motion_context import HISTORY_COUNT, HISTORY_WIDTH, MOTION_OUTPUT_SIZE
from .pinch_kinematics import PinchKinematics

MACRO_TARGET = "diamond.motion_macros"


class MacroTargets:
    def __init__(
        self,
        path: Path | str,
        chunk_size: int,
        *,
        boundary_priority: bool = False,
        spatial: bool = False,
        joint_fallback: bool = False,
    ) -> None:
        if joint_fallback and not spatial:
            raise ValueError("Learned joint fallback requires spatial targets")
        self.joint_fallback = joint_fallback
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
        self.episode_start = np.searchsorted(self.episode, np.arange(self.episode[-1] + 1))
        joint = kind == 0
        cartesian = kind == 1
        if np.any(params[cartesian, 12] <= 0):
            raise ValueError("Cartesian motion speeds must be positive")

        self.targets = np.zeros((n, MOTION_OUTPUT_SIZE), dtype=np.float32)
        self.targets[np.arange(n), kind] = 1
        if spatial:
            with torch.inference_mode():
                joints = torch.from_numpy(params[joint, :6]).float()
                pos, frame = PinchKinematics()(joints)
            self.targets[joint, 2] = params[joint, 5]
            if joint_fallback:
                self.targets[joint, 3:8] = params[joint, :5]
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
        self.steps, self.settle = steps, settle
        self.boundary_priority = boundary_priority
        self.offsets = np.arange(chunk_size)
        self.discount = np.power(0.85, self.offsets).astype(np.float32)

    def __len__(self) -> int:
        return int(self.stop[-1])

    def chunk(self, indices: torch.Tensor) -> torch.Tensor:
        frames = indices.numpy()
        if np.any(frames < 0) or np.any(frames >= len(self)):
            raise ValueError("Motion supervision received an out-of-range frame index")
        current = np.searchsorted(self.stop, frames, side="right")
        next_motion = current[:, None] + self.offsets
        rows = next_motion.clip(max=len(self.targets) - 1)
        valid = (next_motion < len(self.targets)) & (
            self.episode[rows] == self.episode[current, None]
        )
        target = self.targets[rows]
        elapsed = frames - self.start[current]
        target[:, 0, 17] = np.log1p(np.maximum(0, self.steps[current] - elapsed))
        target[:, 0, 18] = np.log1p(np.minimum(self.settle[current], self.stop[current] - frames))
        at_start, inside = (10.0, 0.4) if self.boundary_priority else (4.0, 1.0)
        emphasis = np.where(elapsed == 0, at_start, inside).astype(np.float32)
        weight = valid * self.discount * emphasis[:, None]
        return torch.from_numpy(np.concatenate((target, weight[..., None]), axis=-1))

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
        if self.joint_fallback:
            # History represents the completed pose, independent of its execution path.
            records[..., 3:8] = 0
        return torch.from_numpy(records)
