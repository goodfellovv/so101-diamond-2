"""Contact-based demonstration controller used during dataset generation."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scene import CUBE_COUNT, GOAL_CENTER, GOAL_XY, HALF_CUBE, QUADRANTS, STAGING_OFFSET, TURN_XY
from .sim import ANGLE_TOLERANCE, FPS, HOLD_STEPS, HOME, DiamondSim

OPEN = 0.43
CLOSED = 0.10
RELEASE = 0.33
UP = np.array([0.0, 0.0, 1.0])
CLEARANCE = 0.078
GRASP_HEIGHT = 0.020
PICK_OFFSET = 0.003
STAGING_XY_TOLERANCE = 0.007
STAGING_Z_TOLERANCE = 0.004
PAD_EDGE_REACH = 0.008
FIXED_PAD_OFFSET = 0.0165
NOMINAL_PAD_DISTANCE = 0.034
PAD_DISTANCE_PER_RADIAN = 0.074
PICK_ORDER_DIRECTION = np.array([0.646, -0.764])
COMPRESSION_SIDES = ((1, -1), (1, 1), (0, -1), (0, 1))
COMPRESSION_MARGIN = 0.003
SPEED = np.array([2.4, 2.0, 2.2, 2.3, 3.5, 4.5])


class ExpertFailure(RuntimeError):
    """The expert could not complete a physical demonstration."""


def valid_slot_order(order: object) -> bool:
    return (
        isinstance(order, (list, tuple))
        and all(type(slot) is int for slot in order)
        and sorted(order) == list(range(CUBE_COUNT))
    )


def gripper_frame(axis: np.ndarray, up: np.ndarray = UP) -> Rotation:
    """The local x axis separates the jaws and the local z axis points up the wrist."""
    axis = axis - up * (axis @ up)
    axis /= np.linalg.norm(axis)
    return Rotation.from_matrix(np.column_stack((axis, np.cross(up, axis), up)))


def turn_axes(shoulder_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radial_xy = TURN_XY - shoulder_xy
    radial = np.r_[radial_xy / np.linalg.norm(radial_xy), 0]
    return radial, np.cross(UP, radial)


def turn_frames(
    radial: np.ndarray, tangent: np.ndarray, sign: int
) -> tuple[Rotation, Rotation, Rotation]:
    upright = gripper_frame(sign * tangent)
    intermediate = Rotation.from_rotvec(-np.pi / 4 * tangent) * upright
    horizontal = gripper_frame(sign * tangent, -radial)
    return upright, intermediate, horizontal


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
        # The two standard seeds can converge at the same wrist limit.
        neutral_wrist = np.r_[fallback[:4], 0.0]
        opposite_wrist = np.r_[fallback[:4], -initial[4]]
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

    def _line(
        self, position: np.ndarray, orientation: Rotation, settle: int = 2, speed: float = 0.15
    ) -> None:
        """Move along a straight Cartesian segment near the table."""
        start = self.sim.data.site_xpos[self.site].copy()
        steps = max(2, int(np.ceil(np.linalg.norm(position - start) * FPS / speed)))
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
        cube_position = cube_position - PICK_OFFSET * orientation.as_matrix()[:, 0]
        self._pose(np.r_[cube_position[:2], 0.045], orientation)
        self._line(cube_position, orientation, settle=4)
        self._gripper(CLOSED, settle=8)
        self._line(np.r_[cube_position[:2], CLEARANCE], orientation, settle=3)
        if self.sim.cube_positions[idx, 2] < 0.060:
            raise ExpertFailure(f"Cube {idx} slipped during lift")
        return self._held_pose(idx)

    def _blocked_pick(self, idx: int, joints: np.ndarray) -> bool:
        # Test the open fingers at pickup depth against the current objects.
        self.kinematics.qpos[:] = self.sim.data.qpos
        self.kinematics.qpos[self.sim.joint_addresses] = np.r_[joints, OPEN]
        mujoco.mj_fwdPosition(self.sim.model, self.kinematics)
        other_cubes = set(self.sim.cubes) - {self.sim.cubes[idx]}
        background = (0, *self.sim.cubes)
        for contact in self.kinematics.contact:
            left, right = self.sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if (left in other_cubes and right not in background) or (
                right in other_cubes and left not in background
            ):
                return True
        return False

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
                offset = PICK_OFFSET * pick_frame.as_matrix()[:, 0]
                pickup = self._solve(pick_pos - offset, pick_frame, above)
                blocked = self._blocked_pick(idx, pickup)
                place = self._solve(
                    np.r_[self._staging_xy(slot), CLEARANCE], predicted_place, above
                )
            except ExpertFailure:
                continue
            score = np.max(np.abs(above - initial)) + 0.5 * np.max(np.abs(place - above))
            wrist_margin = np.min(np.abs(place[4] - self.sim.limits[4]))
            options.append(((blocked, wrist_margin < 0.035, score), pick_frame))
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
        self._place_held(idx, slot, offset, rotation)

    def _place_held(self, idx: int, slot: int, offset: np.ndarray, rotation: Rotation) -> None:
        desired = self.sim.goal_rotations[slot] * rotation.inv()
        orient = gripper_frame(desired.as_matrix()[:, 0])
        xy = self._staging_xy(slot)
        self._pose(np.r_[xy, CLEARANCE] - orient.apply(offset), orient)
        offset, rotation = self._held_pose(idx)
        desired = self.sim.goal_rotations[slot] * rotation.inv()
        orient = gripper_frame(desired.as_matrix()[:, 0])
        self._pose(np.r_[xy, 0.052] - orient.apply(offset), orient)
        release_point = np.r_[xy, HALF_CUBE + 0.0005] - orient.apply(offset)
        self._line(release_point, orient, settle=5)
        self._gripper(RELEASE, settle=4)
        escape = release_point - 0.003 * orient.as_matrix()[:, 0]
        self._line(escape + 0.003 * UP, orient)
        self._line(np.r_[escape[:2], CLEARANCE], orient, settle=4)
        actual = self.sim.cube_positions[idx]
        if (
            np.linalg.norm(actual[:2] - xy) > STAGING_XY_TOLERANCE
            or abs(actual[2] - HALF_CUBE) > STAGING_Z_TOLERANCE
        ):
            raise ExpertFailure(f"Cube {idx} missed slot {slot}: {actual.round(4)}")

    def _staged(self, idx: int, slot: int) -> bool:
        position = self.sim.cube_positions[idx]
        rotation_error = (
            self.sim.goal_rotations[slot].inv() * self.sim.cube_rotations[idx]
        ).magnitude()
        dof = int(self.sim.cube_joints[idx].dofadr[0])
        linear = self.sim.data.qvel[dof : dof + 3]
        angular = self.sim.data.qvel[dof + 3 : dof + 6]
        return (
            np.linalg.norm(position[:2] - self._staging_xy(slot)) <= STAGING_XY_TOLERANCE
            and abs(position[2] - HALF_CUBE) <= STAGING_Z_TOLERANCE
            and rotation_error <= 1.5 * ANGLE_TOLERANCE
            and np.linalg.norm(linear) <= 0.01
            and np.linalg.norm(angular) <= 0.25
        )

    def _stage(self, idx: int, slot: int) -> None:
        for _ in range(2):
            if self.sim.cube_rotations[idx].as_matrix()[2, 2] < 0.96:
                self._turn_blue_up(idx)
            self._place(idx, slot)
            for _ in range(8):
                if self._staged(idx, slot):
                    return
                self._step(self.target)
            if self._staged(idx, slot):
                return
        raise ExpertFailure(f"Cube {idx} did not settle correctly in slot {slot}")

    def run(self, *, slot_order: tuple[int, ...] | None = None) -> bool:
        # The projection separates grid cells even when their x or y values overlap.
        order = np.argsort(self.sim.cube_positions[:, :2] @ PICK_ORDER_DIRECTION)
        if slot_order is not None and not valid_slot_order(slot_order):
            raise ValueError(f"Expected a permutation of slots 0 to {CUBE_COUNT - 1}")
        slots = range(CUBE_COUNT) if slot_order is None else slot_order
        for slot, idx in zip(slots, order, strict=True):
            self._stage(idx, slot)
            self.placed.append(idx)
        if slot_order is not None:
            by_slot = dict(zip(slots, self.placed, strict=True))
            self.placed = [by_slot[slot] for slot in range(CUBE_COUNT)]
        for slot in slots:
            idx = self.placed[slot]
            if not self._staged(idx, slot):
                self._stage(idx, slot)
        if any(not self._staged(idx, slot) for slot, idx in enumerate(self.placed)):
            raise ExpertFailure("A staged cube moved during recovery")
        self._compress()
        self._gripper(OPEN, settle=HOLD_STEPS)
        return self.sim.succeeded

    @staticmethod
    def _staging_xy(slot: int) -> np.ndarray:
        return GOAL_XY[slot] + STAGING_OFFSET * QUADRANTS[slot]

    def _compress(self) -> None:
        for axis, side in COMPRESSION_SIDES:
            self._push_pair(axis, side)
        # More passes can disturb already-squared cubes. Correct the largest remaining
        # outward offset and reevaluate after each push.
        for _ in range(4):
            if self.sim.goal_reached():
                break
            offsets = self.sim.cube_positions[self.placed, :2] - GOAL_XY

            outward_offsets = [
                max(side * offsets[QUADRANTS[:, axis] == side, axis])
                for axis, side in COMPRESSION_SIDES
            ]
            index = int(np.argmax(outward_offsets))
            if outward_offsets[index] <= 0.0008:
                break
            self._push_pair(*COMPRESSION_SIDES[index], speed=0.03)

    def _push_pair(self, axis: int, side: int, speed: float = 0.05) -> None:
        """Close the gap by pushing a pair with the two pads from outside."""
        paired = np.asarray(self.placed)[QUADRANTS[:, axis] == side]
        positions = self.sim.cube_positions[paired]
        cross_axis = 1 - axis
        axes = np.eye(3)
        orientation = gripper_frame(axes[cross_axis])
        pad_distance = HALF_CUBE + PAD_EDGE_REACH
        centers = positions[:, cross_axis]
        gap = abs(centers[1] - centers[0])
        opening = 0.20 + (gap - NOMINAL_PAD_DISTANCE) / PAD_DISTANCE_PER_RADIAN
        self._gripper(float(np.clip(opening, 0.13, 0.45)))
        start = np.r_[GOAL_CENTER, HALF_CUBE + 0.001]
        start[cross_axis] = centers.min() + FIXED_PAD_OFFSET
        start[axis] = side * (max(side * positions[:, axis]) + pad_distance + COMPRESSION_MARGIN)
        finish = start.copy()
        goal_extent = abs(GOAL_XY[0, axis] - GOAL_CENTER[axis])
        finish[axis] = GOAL_CENTER[axis] + side * (goal_extent + pad_distance)
        retreat = COMPRESSION_MARGIN * side * axes[axis]
        self._pose(np.r_[start[:2], CLEARANCE], orientation)
        self._line(start, orientation)
        self._line(finish, orientation, speed=speed)
        self._line(finish + retreat, orientation)
        self._line(np.r_[(finish + retreat)[:2], CLEARANCE], orientation)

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
        radial, tangent = turn_axes(self.sim.model.body("shoulder").pos[:2])
        wrist_frames = [turn_frames(radial, tangent, sign) for sign in (-1, 1)]
        axes = rotation[:, (np.abs(rotation[2]) < 0.15) & (np.abs(blue @ rotation) < 0.15)].T
        options = []
        for axis in np.concatenate((axes, -axes), axis=0):
            grasp = gripper_frame(axis)
            try:
                initial = self._solve(np.r_[pickup_xy, CLEARANCE], grasp, self.target[:5])
                offset = PICK_OFFSET * grasp.as_matrix()[:, 0]
                pickup_joints = self._solve(pickup - offset, grasp, initial)
            except ExpertFailure:
                continue
            blocked = self._blocked_pick(idx, pickup_joints)
            blue_in_gripper = grasp.inv().apply(blue)
            for upright, intermediate, horizontal in wrist_frames:
                if abs(blue[2]) < 0.15 and horizontal.apply(blue_in_gripper)[2] < 0.9:
                    continue
                try:
                    carry = self._solve(np.r_[TURN_XY, CLEARANCE], upright, initial)
                    tilt = self._solve(np.r_[TURN_XY, 0.070], horizontal, carry)
                    self._solve(np.r_[TURN_XY, 0.018], horizontal, tilt)
                except ExpertFailure:
                    continue
                cost = np.linalg.norm(initial - self.target[:5]) + np.linalg.norm(carry - initial)
                options.append(((blocked, cost), grasp, upright, intermediate, horizontal))
        if not options:
            raise ExpertFailure(f"Cube {idx} has no reachable quarter-turn")
        _, grasp, upright, intermediate, horizontal = min(options, key=lambda item: item[0])

        self._pick(idx, pickup, grasp)
        self._turn_held(idx, radial, upright, intermediate, horizontal)

    def _turn_held(
        self,
        idx: int,
        radial: np.ndarray,
        upright: Rotation,
        intermediate: Rotation,
        horizontal: Rotation,
    ) -> None:
        self._pose(np.r_[TURN_XY, CLEARANCE], upright)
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
