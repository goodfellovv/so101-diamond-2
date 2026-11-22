"""SO-101 joint interpolation and Cartesian inverse kinematics."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scene import JOINTS

SPEED = np.array([2.4, 2.0, 2.2, 2.3, 3.5, 4.5])
IK_ROTATION_RESIDUAL = 0.26
RECOVERY_ROTATION_RESIDUAL = 0.335


class MotionFailure(RuntimeError):
    """A requested motion could not be executed."""


@dataclass(frozen=True)
class JointMove:
    """Absolute joint targets in radians and durations in control frames."""

    target: np.ndarray
    steps: int
    settle: int


@dataclass(frozen=True)
class PoseMove:
    """Pinch pose and gripper target reached by joint interpolation."""

    position: np.ndarray
    frame: np.ndarray
    gripper: float
    steps: int
    settle: int


@dataclass(frozen=True)
class CartesianLine:
    """Pinch endpoint and frame in robot coordinates, with speed in metres per second."""

    position: np.ndarray
    frame: np.ndarray
    speed: float
    settle: int


type Motion = JointMove | PoseMove | CartesianLine


def line_steps(start: np.ndarray, end: np.ndarray, frequency: int, speed: float) -> int:
    return max(2, int(np.ceil(np.linalg.norm(end - start) * frequency / speed)))


class MotionController:
    """Convert motion parameters to servo commands using robot feedback and kinematics."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        initial: np.ndarray,
        nominal: np.ndarray,
        frequency: int,
        read_pinch: Callable[[], np.ndarray],
        send: Callable[[np.ndarray], object],
    ):
        self.model = model
        self.target = initial.astype(float)
        self.nominal = nominal
        self.frequency = frequency
        self.read_pinch = read_pinch
        self.send = send
        self.kinematics = mujoco.MjData(model)
        self.site = model.site("pinch").id
        self.joint_addresses = [model.joint(name).qposadr[0] for name in JOINTS]
        self.arm_addresses = self.joint_addresses[:5]
        actuators = [model.actuator(name).id for name in JOINTS]
        self.arm_bounds = model.actuator_ctrlrange[actuators[:5]].T
        self.gripper_bounds = model.actuator_ctrlrange[actuators[-1]]

    def forward_pose(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return the pinch position, rotation and gripper angle for robot joints."""
        joints = np.asarray(joints, dtype=np.float64)
        if joints.shape != (len(JOINTS),) or not np.isfinite(joints).all():
            raise ValueError("Expected six finite joint angles")
        data = self.kinematics
        data.qpos[self.joint_addresses] = joints
        mujoco.mj_kinematics(self.model, data)
        position = data.site_xpos[self.site].copy()
        frame = data.site_xmat[self.site].reshape(3, 3).copy()
        return position, frame, float(joints[-1])

    def joint_path_above_table(self, target: np.ndarray, measured: np.ndarray) -> bool:
        """Screen the interpolated joint path from issued and measured robot joints."""
        model, data = self.model, self.kinematics
        table = model.geom("table").id
        shoulder = model.joint(JOINTS[0]).bodyid[0]
        base = model.body_rootid[shoulder]
        bodies = model.geom_bodyid
        collidable = (model.geom_contype & model.geom_conaffinity[table]) | (
            model.geom_conaffinity & model.geom_contype[table]
        )
        robot = np.flatnonzero(
            (model.body_rootid[bodies] == base) & (bodies != base) & (collidable != 0)
        ).tolist()
        if not robot:
            return False
        for start in (self.target, measured):
            delta = target - start
            # Smoothstep changes the timing, and follows this same path in joint space.
            segments = max(1, int(np.ceil(np.abs(delta).max() / 0.035)))
            for fraction in np.linspace(0, 1, segments + 1):
                data.qpos[self.joint_addresses] = start + fraction * delta
                mujoco.mj_kinematics(model, data)
                if any(
                    mujoco.mj_geomDistance(model, data, table, geom, 0.002, None) < 0.001
                    for geom in robot
                ):
                    return False
        return True

    def _solve(self, position: np.ndarray, rotation: Rotation, initial: np.ndarray) -> np.ndarray:
        return self._solve_frame(position, rotation.as_matrix(), initial)

    def _solve_frame(
        self,
        position: np.ndarray,
        frame: np.ndarray,
        initial: np.ndarray,
        *,
        rotation_residual: float = IK_ROTATION_RESIDUAL,
    ) -> np.ndarray:
        def residual(joints: np.ndarray) -> np.ndarray:
            self.kinematics.qpos[self.arm_addresses] = joints
            mujoco.mj_kinematics(self.model, self.kinematics)
            actual_pos = self.kinematics.site_xpos[self.site]
            actual = self.kinematics.site_xmat[self.site].reshape(3, 3)
            return np.concatenate(((actual_pos - position) * 120, (actual - frame).ravel() * 0.65))

        fallback = np.r_[initial[0], self.nominal[1:4], initial[4]]
        neutral_wrist = np.r_[fallback[:4], 0.0]
        opposite_wrist = np.r_[fallback[:4], -initial[4]]
        bounds = self.arm_bounds
        for guess in (initial, fallback, neutral_wrist, opposite_wrist):
            result = least_squares(
                residual,
                np.clip(guess, *bounds),
                bounds=bounds,
                max_nfev=40,
                ftol=1e-5,
                xtol=1e-5,
                gtol=1e-5,
            )
            error = residual(result.x)
            if np.linalg.norm(error[:3]) <= 0.28 and np.linalg.norm(error[3:]) <= rotation_residual:
                return result.x
        raise MotionFailure(f"Unreachable pinch pose {position.round(3)}")

    def _step(self, action: np.ndarray) -> None:
        self.send(np.asarray(action, dtype=np.float32))

    def _move(self, target: np.ndarray, settle: int = 2, *, steps: int | None = None) -> None:
        start = self.target
        if steps is None:
            span = np.max(np.abs(target - start) / SPEED)
            steps = max(2, int(np.ceil(span * self.frequency * 1.5)))
        for t in np.linspace(0, 1, steps + 1)[1:]:
            self._step(start + (target - start) * (3 * t**2 - 2 * t**3))
        self.target = target
        for _ in range(settle):
            self._step(target)

    def _line(
        self, position: np.ndarray, orientation: Rotation, settle: int = 2, speed: float = 0.15
    ) -> None:
        self._line_frame(position, orientation.as_matrix(), settle, speed)

    def _line_frame(
        self,
        position: np.ndarray,
        frame: np.ndarray,
        settle: int,
        speed: float,
        *,
        limit: int | None = None,
        rotation_residual: float = IK_ROTATION_RESIDUAL,
    ) -> None:
        start = self.read_pinch().copy()
        steps = line_steps(start, position, self.frequency, speed)
        if limit is not None:
            settle = min(settle, max(0, limit - steps))
        fractions = np.linspace(0, 1, steps + 1)[1:]
        for fraction in fractions[:limit]:
            joints = self._solve_frame(
                start + fraction * (position - start),
                frame,
                self.target[:5],
                rotation_residual=rotation_residual,
            )
            self.target = np.r_[joints, self.target[-1]]
            self._step(self.target)
        for _ in range(settle):
            self._step(self.target)

    def execute(
        self, motion: Motion, *, limit: int | None = None, relax_line_rotation: bool = False
    ) -> None:
        """Execute one motion. A limit can replay the prefix of an interrupted line."""
        if isinstance(motion, JointMove):
            self._move(motion.target, motion.settle, steps=motion.steps)
        elif isinstance(motion, PoseMove):
            arm = self._solve_frame(motion.position, motion.frame, self.target[:5])
            gripper = np.clip(motion.gripper, *self.gripper_bounds)
            target = np.r_[arm, gripper]
            span = np.max(np.abs(target - self.target) / SPEED)
            minimum_steps = int(np.ceil(span * self.frequency * 1.5))
            self._move(target, motion.settle, steps=max(motion.steps, minimum_steps))
        else:
            self._line_frame(
                motion.position,
                motion.frame,
                motion.settle,
                motion.speed,
                limit=limit,
                rotation_residual=(
                    RECOVERY_ROTATION_RESIDUAL if relax_line_rotation else IK_ROTATION_RESIDUAL
                ),
            )
