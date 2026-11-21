"""Contact-based demonstration controller used during dataset generation."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scene import GOAL_XY, HALF_CUBE
from .sim import FPS, HOLD_STEPS, HOME, DiamondSim

OPEN = 0.43
CLOSED = 0.10
RELEASE = 0.33
UP = np.array([0.0, 0.0, 1.0])
CLEARANCE = 0.078
GRASP_HEIGHT = 0.020
TURN_XY = np.array([0.294, 0.148])
SPEED = np.array([2.4, 2.0, 2.2, 2.3, 3.5, 4.5])


class ExpertFailure(RuntimeError):
    """The expert could not complete a physical demonstration."""


def gripper_frame(axis: np.ndarray, up: np.ndarray = UP) -> Rotation:
    """The local x axis separates the jaws and the local z axis points up the wrist."""
    axis = axis - up * (axis @ up)
    axis /= np.linalg.norm(axis)
    return Rotation.from_matrix(np.column_stack((axis, np.cross(up, axis), up)))


class Expert:
    def __init__(self, sim: DiamondSim) -> None:
        self.sim = sim
        self.target = sim.state.astype(float)
        self.action_log: list[np.ndarray] = []
        self.placed: list[int] = []
        self.kinematics = mujoco.MjData(sim.model)
        self.site = sim.model.site("pinch").id

    def _solve(self, position: np.ndarray, rotation: Rotation, initial: np.ndarray) -> np.ndarray:
        addresses = self.sim.joint_addresses[:5]
        desired = rotation.as_matrix()
        bounds = self.sim.limits[:5].T

        def residual(joints: np.ndarray) -> np.ndarray:
            self.kinematics.qpos[addresses] = joints
            mujoco.mj_kinematics(self.sim.model, self.kinematics)
            actual_pos = self.kinematics.site_xpos[self.site]
            actual = self.kinematics.site_xmat[self.site].reshape(3, 3)
            return np.concatenate(
                ((actual_pos - position) * 120, (actual - desired).ravel() * 0.65)
            )

        fallback = np.r_[initial[0], HOME[1:4], initial[4]]
        for guess in (initial, fallback):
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
            if np.linalg.norm(error[:3]) <= 0.28 and np.linalg.norm(error[3:]) <= 0.26:
                return result.x
        raise ExpertFailure(f"Unreachable pinch pose {position.round(3)}")

    def _move(self, target: np.ndarray, settle: int = 2) -> None:
        start = self.target
        span = np.max(np.abs(target - start) / SPEED)
        steps = max(2, int(np.ceil(span * FPS * 1.5)))
        for t in np.linspace(0, 1, steps + 1)[1:]:
            self._step(start + (target - start) * (3 * t**2 - 2 * t**3))
        self.target = target
        for _ in range(settle):
            self._step(target)

    def _step(self, action: np.ndarray) -> None:
        action = action.astype(np.float32)
        self.action_log.append(action)
        self.sim.step(action)

    def _gripper(self, value: float, settle: int = 3) -> None:
        self._move(np.r_[self.target[:5], value], settle=settle)

    def _pose(self, pos: np.ndarray, rotation: Rotation, settle: int = 2) -> None:
        joints = self._solve(pos, rotation, self.target[:5])
        self._move(np.r_[joints, self.target[-1]], settle=settle)

    def _line(self, position: np.ndarray, orientation: Rotation, settle: int = 2) -> None:
        """Move along a straight Cartesian segment near the table."""
        start = self.sim.data.site_xpos[self.site].copy()
        steps = max(2, int(np.ceil(np.linalg.norm(position - start) * FPS / 0.15)))
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            joints = self._solve(
                start + fraction * (position - start), orientation, self.target[:5]
            )
            self.target = np.r_[joints, self.target[-1]]
            self._step(self.target)
        for _ in range(settle):
            self._step(self.target)

    def _held_pose(self, idx: int) -> tuple[np.ndarray, Rotation]:
        pinch = self.sim.data.site_xpos[self.site]
        grip = Rotation.from_matrix(self.sim.data.site_xmat[self.site].reshape(3, 3))
        return (
            grip.inv().apply(self.sim.cube_positions[idx] - pinch),
            grip.inv() * self.sim.cube_rotations[idx],
        )

    def _pick(
        self, idx: int, cube_position: np.ndarray, orientation: Rotation
    ) -> tuple[np.ndarray, Rotation]:
        self._gripper(OPEN)
        self._pose(np.r_[cube_position[:2], CLEARANCE], orientation)
        cube_position = cube_position - 0.003 * orientation.as_matrix()[:, 0]
        self._pose(np.r_[cube_position[:2], 0.045], orientation)
        self._line(cube_position, orientation, settle=4)
        self._gripper(CLOSED, settle=8)
        self._line(np.r_[cube_position[:2], CLEARANCE], orientation, settle=3)
        if self.sim.cube_positions[idx, 2] < 0.060:
            raise ExpertFailure(f"Cube {idx} slipped during lift")
        return self._held_pose(idx)

    def _pick_frame(self, idx: int, slot: int) -> tuple[np.ndarray, Rotation]:
        actual_rot = self.sim.cube_rotations[idx]
        cube_rotation = actual_rot.as_matrix()
        close_axes = cube_rotation[:, np.abs(cube_rotation[2]) < 0.15].T
        pick_pos = np.r_[self.sim.cube_positions[idx, :2], GRASP_HEIGHT]
        initial = self.target[:5]
        options = []
        for axis in np.concatenate((close_axes, -close_axes), axis=0):
            pick_frame = gripper_frame(axis)
            predicted_place = self.sim.goal_rotations[slot] * actual_rot.inv() * pick_frame
            try:
                above = self._solve(np.r_[pick_pos[:2], CLEARANCE], pick_frame, initial)
                self._solve(pick_pos, pick_frame, above)
                place = self._solve(np.r_[GOAL_XY[slot], CLEARANCE], predicted_place, above)
            except ExpertFailure:
                continue
            score = np.max(np.abs(above - initial)) + 0.5 * np.max(np.abs(place - above))
            axis_xy = predicted_place.as_matrix()[:2, 0]
            along = (GOAL_XY[:slot] - GOAL_XY[slot]) @ axis_xy
            if np.any(np.abs(along) > 0.024):
                score += 15
            if np.any(along > 0.024):
                score -= 6
            options.append((score, pick_frame))
        if not options:
            raise ExpertFailure(f"No feasible top-down grasp for cube {idx}")
        return pick_pos, min(options, key=lambda option: option[0])[1]

    def _place(self, idx: int, slot: int) -> None:
        for attempt in range(2):
            pos, pickup = self._pick_frame(idx, slot)
            try:
                offset, rotation = self._pick(idx, pos, pickup)
            except ExpertFailure:
                if attempt == 1:
                    raise
            else:
                break
        desired = self.sim.goal_rotations[slot] * rotation.inv()
        orient = gripper_frame(desired.as_matrix()[:, 0])
        xy = self._placement_xy(slot)
        self._pose(np.r_[xy, CLEARANCE] - orient.apply(offset), orient)
        offset, rotation = self._held_pose(idx)
        desired = self.sim.goal_rotations[slot] * rotation.inv()
        orient = gripper_frame(desired.as_matrix()[:, 0])
        self._pose(np.r_[xy, 0.052] - orient.apply(offset), orient)
        axis = orient.as_matrix()[:2, 0]
        neighbors = GOAL_XY[:slot] - GOAL_XY[slot]
        neighbor_in_jaw_path = np.any(
            (np.abs(neighbors @ axis) < 0.038)
            & (np.abs(neighbors @ np.array([-axis[1], axis[0]])) < 0.023)
        )
        height = 0.033 if neighbor_in_jaw_path else HALF_CUBE + 0.0005
        drop_xy = xy - (0.0043 * axis if neighbor_in_jaw_path else 0)
        release_point = np.r_[drop_xy, height] - orient.apply(offset)
        self._line(release_point, orient, settle=5)
        self._gripper(RELEASE, settle=4)
        escape = release_point - 0.003 * orient.as_matrix()[:, 0]
        self._line(escape + 0.003 * UP, orient)
        self._line(np.r_[escape[:2], CLEARANCE], orient, settle=4)
        actual = self.sim.cube_positions[idx]
        if np.linalg.norm(actual[:2] - xy) > 0.007 or abs(actual[2] - HALF_CUBE) > 0.004:
            raise ExpertFailure(f"Cube {idx} missed slot {slot}: {actual.round(4)}")

    def run(self) -> bool:
        # Stable ordering makes behavior cloning less ambiguous for identical cubes.
        for slot, idx in enumerate(np.lexsort(self.sim.cube_positions[:, :2].T[::-1])):
            if self.sim.cube_rotations[idx].as_matrix()[2, 2] < 0.96:
                self._turn_blue_up(idx)
            self._place(idx, slot)
            self.placed.append(idx)
        if not self.sim.goal_reached():
            self._tighten()
        self._gripper(OPEN, settle=HOLD_STEPS)
        return self.sim.succeeded

    def _placement_xy(self, slot: int) -> np.ndarray:
        center = GOAL_XY[slot].copy()
        for prior_slot, idx in enumerate(self.placed):
            direction = GOAL_XY[slot] - GOAL_XY[prior_slot]
            if np.count_nonzero(np.abs(direction) > 0.001) != 1:
                continue
            axis = int(np.argmax(np.abs(direction)))
            sign = np.sign(direction[axis])
            projected_extent = (
                HALF_CUBE * np.abs(self.sim.cube_rotations[idx].as_matrix()[axis]).sum()
            )
            neighbor_edge = sign * self.sim.cube_positions[idx, axis] + projected_extent
            clearance = max(0, neighbor_edge + HALF_CUBE + 0.0008 - sign * center[axis])
            center[axis] += sign * clearance
        return center

    def _tighten(self) -> None:
        goal_center = GOAL_XY.mean(axis=0)
        for slot, idx in enumerate(self.placed):
            sides = np.sign(GOAL_XY[slot] - goal_center)
            for axis, side in enumerate(sides):
                cube_xy = self.sim.cube_positions[idx, :2].copy()
                error = side * (cube_xy[axis] - GOAL_XY[slot, axis])
                if not 0.0017 < error < 0.012:
                    continue
                outward = np.zeros(3)
                outward[axis] = side
                orient = gripper_frame(outward)
                start = np.r_[cube_xy, GRASP_HEIGHT] + (HALF_CUBE + 0.020) * outward
                finish = start - (error + 0.0006) * outward
                self._pose(np.r_[start[:2], CLEARANCE], orient)
                self._gripper(CLOSED)
                self._pose(start, orient)
                self._pose(finish, orient)
                self._pose(np.r_[finish[:2], CLEARANCE], orient)

    def _turn_blue_up(self, idx: int) -> None:
        for _ in range(2):
            rotation = self.sim.cube_rotations[idx].as_matrix()
            if rotation[2, 2] > 0.96:
                return
            for attempt in range(2):
                try:
                    self._quarter_turn(idx, self.sim.cube_rotations[idx].as_matrix())
                except ExpertFailure:
                    if attempt == 1:
                        raise
                else:
                    break
        if self.sim.cube_rotations[idx].as_matrix()[2, 2] < 0.96:
            raise ExpertFailure(f"Cube {idx} did not land blue side up")

    def _quarter_turn(self, idx: int, rotation: np.ndarray) -> None:
        blue = rotation[:, 2]
        pickup_xy = self.sim.cube_positions[idx, :2].copy()
        pickup = np.r_[pickup_xy, GRASP_HEIGHT]
        radial_xy = TURN_XY - self.sim.model.body("shoulder").pos[:2]
        radial = np.r_[radial_xy / np.linalg.norm(radial_xy), 0]
        tangent = np.cross(UP, radial)
        axes = rotation[:, (np.abs(rotation[2]) < 0.15) & (np.abs(blue @ rotation) < 0.15)].T
        options = []
        for axis in np.concatenate((axes, -axes), axis=0):
            grasp = gripper_frame(axis)
            blue_in_gripper = grasp.inv().apply(blue)
            for sign in (-1, 1):
                horizontal = gripper_frame(sign * tangent, -radial)
                if abs(blue[2]) < 0.15 and horizontal.apply(blue_in_gripper)[2] < 0.9:
                    continue
                upright = gripper_frame(sign * tangent)
                try:
                    initial = self._solve(np.r_[pickup_xy, CLEARANCE], grasp, self.target[:5])
                    carry = self._solve(np.r_[TURN_XY, CLEARANCE], upright, initial)
                    tilt = self._solve(np.r_[TURN_XY, 0.070], horizontal, carry)
                    self._solve(np.r_[TURN_XY, 0.018], horizontal, tilt)
                except ExpertFailure:
                    continue
                cost = np.linalg.norm(initial - self.target[:5]) + np.linalg.norm(carry - initial)
                options.append((cost, grasp, upright, horizontal))
        if not options:
            raise ExpertFailure(f"Cube {idx} has no reachable quarter-turn")
        _, grasp, upright, horizontal = min(options, key=lambda item: item[0])

        self._pick(idx, pickup, grasp)
        self._pose(np.r_[TURN_XY, CLEARANCE], upright)
        intermediate = Rotation.from_rotvec(-np.pi / 4 * tangent) * upright
        self._pose(np.r_[TURN_XY, 0.079], intermediate)
        self._pose(np.r_[TURN_XY, 0.070], horizontal)
        offset, _ = self._held_pose(idx)
        self._pose(np.r_[TURN_XY, 0.018] - horizontal.apply(offset), horizontal, settle=5)
        self._gripper(RELEASE, settle=6)
        self._pose(np.r_[TURN_XY, 0.064] - 0.014 * radial, horizontal, settle=4)
        self._pose(np.r_[TURN_XY, 0.081], intermediate, settle=2)
        self._pose(np.r_[TURN_XY, 0.078], upright, settle=3)
        if np.linalg.norm(self.sim.cube_positions[idx, :2] - TURN_XY) > 0.018:
            raise ExpertFailure(f"Cube {idx} left the turning area")
