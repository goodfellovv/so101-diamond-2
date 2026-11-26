"""State reset, RGB observations, servo commands and task success in MuJoCo."""

from dataclasses import dataclass, replace

import mujoco
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .scene import (
    CAMERAS,
    CUBE_COUNT,
    GOAL_XY,
    GOAL_YAW,
    HALF_CUBE,
    JOINTS,
    QUADRANTS,
    STAGING_OFFSET,
    TURN_XY,
    make_scene,
)

FPS = 20
IMAGE_SIZE = 144
HOME = np.array([0.0, -0.60, 1.02, 0.70, 0.0, 0.65])
ARM_OFFSETS = np.array([0.65, 0.37, 0.43, 0.60, 1.40, 0.36])
FACE_NAMES = ("blue_up", "blue_down", "blue_side")
PLACEMENT_DOMAINS = ("grid", "continuous")

# Positions in metres. Keep the nominal grasp, staging and turning regions clear.
CONTINUOUS_XY_LOW = (0.139, -0.128)
CONTINUOUS_XY_HIGH = (0.300, 0.121)
CONTINUOUS_REACH = (0.095, 0.270)
SOURCE_CLEARANCE = 0.050
STAGING_CLEARANCE = 0.048
TURN_CLEARANCE = 0.062
_STAGING_XY = GOAL_XY + STAGING_OFFSET * QUADRANTS
FACE_ROTATIONS = Rotation.from_euler(
    "xyz",
    [[0, 0, 0], [180, 0, 0], [90, 0, 0], [-90, 0, 0], [0, 90, 0], [0, -90, 0]],
    degrees=True,
)
POSITION_TOLERANCE = 0.0025
HEIGHT_TOLERANCE = 0.002
ANGLE_TOLERANCE = np.deg2rad(8)
MAX_SEAM = 0.003
NEIGHBORS = np.array([[0, 1], [3, 2], [0, 3], [1, 2]])
SEAM_AXES = np.array([0, 0, 1, 1])
HOLD_STEPS = 15


@dataclass(frozen=True)
class Layout:
    """A reproducible scene before contact settling."""

    arm: np.ndarray
    positions: np.ndarray
    rotations: Rotation
    faces: np.ndarray
    arm_profile: str = "nominal"
    domain: str = "grid"

    @property
    def group(self) -> str:
        if np.any(self.faces == 1):
            return "blue_down"
        if np.any(self.faces >= 2):
            return "blue_side"
        return "blue_up"


@dataclass(frozen=True)
class _GoalAlignment:
    positions: np.ndarray
    orientations: Rotation
    xy_errors: np.ndarray
    z_errors: np.ndarray
    angle_errors: np.ndarray

    @property
    def within_pose_tolerance(self) -> np.ndarray:
        return (
            (self.xy_errors <= POSITION_TOLERANCE)
            & (self.z_errors <= HEIGHT_TOLERANCE)
            & (self.angle_errors <= ANGLE_TOLERANCE)
        )


def sample_layout(seed: int, group: str = "mixed") -> Layout:
    rng = np.random.default_rng(seed)
    if group not in (*FACE_NAMES, "mixed"):
        raise ValueError(f"Unknown layout group {group!r}")
    if group == "mixed":
        group = FACE_NAMES[int(rng.integers(len(FACE_NAMES)))]

    cells = np.array(
        [
            [0.153, -0.112],
            [0.153, -0.054],
            [0.153, 0.011],
            [0.153, 0.077],
            [0.218, -0.102],
            [0.216, 0.090],
            [0.278, -0.096],
            [0.278, 0.091],
        ]
    )
    xy = cells[rng.choice(len(cells), CUBE_COUNT, replace=False)]
    xy += rng.uniform(-0.006, 0.006, size=(CUBE_COUNT, 2))
    faces = np.zeros(CUBE_COUNT, dtype=int)
    index = int(rng.integers(CUBE_COUNT))
    if group == "blue_side":
        faces = rng.choice((0, 0, 2, 3, 4, 5), size=CUBE_COUNT)
        faces[index] = rng.integers(2, 6)
    if group == "blue_down":
        faces = rng.integers(0, 6, size=CUBE_COUNT)
        faces[index] = 1
    yaw = Rotation.from_rotvec(rng.uniform(-np.pi, np.pi, (CUBE_COUNT, 1)) * [0, 0, 1])
    arm = HOME + rng.uniform(-1, 1, len(JOINTS)) * [0.25, 0.17, 0.13, 0.19, 0.62, 0.22]
    return Layout(
        arm,
        np.column_stack((xy, np.full(CUBE_COUNT, HALF_CUBE + 0.0005))),
        yaw * FACE_ROTATIONS[faces],
        faces,
    )


def _continuous_xy(rng: np.random.Generator, shoulder: np.ndarray) -> np.ndarray | None:
    positions = []
    for _ in range(2000):
        point = rng.uniform(CONTINUOUS_XY_LOW, CONTINUOUS_XY_HIGH)
        radius = np.linalg.norm(point - shoulder)
        if not CONTINUOUS_REACH[0] <= radius <= CONTINUOUS_REACH[1]:
            continue
        if np.any(np.linalg.norm(_STAGING_XY - point, axis=1) < STAGING_CLEARANCE):
            continue
        if np.linalg.norm(TURN_XY - point) < TURN_CLEARANCE:
            continue
        if positions and np.any(
            np.linalg.norm(np.asarray(positions) - point, axis=1) < SOURCE_CLEARANCE
        ):
            continue
        positions.append(point)
        if len(positions) == CUBE_COUNT:
            return np.asarray(positions)
    return None


class DiamondSim:
    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        *,
        model: mujoco.MjModel | None = None,
        cameras: tuple[str, ...] = CAMERAS,
    ) -> None:
        if model is None:
            scene, assets = make_scene()
            model = mujoco.MjModel.from_xml_string(scene, assets)
        if not cameras or len(cameras) != len(set(cameras)):
            raise ValueError("Select at least one RGB camera without duplicates")
        for name in cameras:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
                raise ValueError(f"Unknown camera {name!r}")
        max_size = min(model.vis.global_.offwidth, model.vis.global_.offheight)
        if not 1 <= image_size <= max_size:
            raise ValueError(f"Image size must be between 1 and {max_size}")
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.cameras = cameras
        self.renderer = None
        self.render_options = mujoco.MjvOption()
        self.render_options.geomgroup[3:] = 0
        self.substeps = round(1 / (FPS * self.model.opt.timestep))
        self.cubes = [self.model.body(f"cube_{i}").id for i in range(CUBE_COUNT)]
        self.cube_joints = [self.model.joint(f"cube_{i}") for i in range(CUBE_COUNT)]
        self.joint_addresses = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.actions = np.array([self.model.actuator(name).id for name in JOINTS])
        self.limits = self.model.actuator_ctrlrange[self.actions]
        self.goal_rotations = Rotation.from_rotvec(GOAL_YAW[:, None] * [0, 0, 1])
        self.layout = None
        self._hold = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.renderer is not None:
            self.renderer.close()

    def reset(self, seed: int, group: str = "mixed", *, domain: str = "grid") -> None:
        if domain not in PLACEMENT_DOMAINS:
            raise ValueError(f"Unknown placement domain {domain!r}")
        layout = sample_layout(seed, group)
        if domain == "continuous":
            self._reset_continuous(layout, seed)
            return
        if seed % 2:
            layout = self._expanded_arm_pose(layout, seed)
        self.set_layout(layout)

    def _reset_continuous(self, layout: Layout, seed: int) -> None:
        # Keep face, yaw and nominal-arm draws identical across domains.
        rng = np.random.default_rng(seed + 41_200_000 + 100_000 * FACE_NAMES.index(layout.group))
        shoulder = self.model.body("shoulder").pos[:2]
        for _ in range(100):
            xy = _continuous_xy(rng, shoulder)
            if xy is None:
                continue
            candidate = replace(
                layout,
                positions=np.column_stack((xy, layout.positions[:, 2])),
                domain="continuous",
            )
            self.set_layout(candidate, settle_steps=0)
            if self._arm_in_contact():
                continue
            if seed % 2:
                candidate = self._expanded_arm_pose(candidate, seed)
                if candidate.arm_profile != "expanded":
                    continue
            self.set_layout(candidate)
            if not self._arm_in_contact():
                return
        raise RuntimeError(f"Could not sample a contact-free continuous layout for seed {seed}")

    def _arm_in_contact(self) -> bool:
        background = (0, *self.cubes)
        return any(
            any(body not in background for body in self.model.geom_bodyid[[c.geom1, c.geom2]])
            for c in self.data.contact
        )

    def _expanded_arm_pose(self, layout: Layout, seed: int) -> Layout:
        rng = np.random.default_rng(seed + 19_000_000)
        for _ in range(30):
            offset = rng.uniform(-ARM_OFFSETS, ARM_OFFSETS)
            if np.max(np.abs(offset[[0, 4]])) < 0.55:
                continue
            arm = np.clip(layout.arm + offset, self.limits[:, 0], self.limits[:, 1])
            candidate = replace(layout, arm=arm, arm_profile="expanded")
            self.set_layout(candidate, settle_steps=0)
            if not 0.047 < self.data.site("pinch").xpos[2] < 0.22:
                continue
            if not self._arm_in_contact():
                return candidate
        return layout

    def set_layout(self, layout: Layout, *, settle_steps: int = 8) -> None:
        self.layout = layout
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.joint_addresses] = layout.arm
        self.data.ctrl[self.actions] = layout.arm
        for joint, pos, quat in zip(
            self.cube_joints,
            layout.positions,
            layout.rotations.as_quat(scalar_first=True),
            strict=True,
        ):
            q = int(joint.qposadr[0])
            self.data.qpos[q : q + 3] = pos
            self.data.qpos[q + 3 : q + 7] = quat
        mujoco.mj_forward(self.model, self.data)
        if settle_steps:
            mujoco.mj_step(self.model, self.data, nstep=self.substeps * settle_steps)
            mujoco.mj_forward(self.model, self.data)
        self._hold = 0

    @property
    def state(self) -> np.ndarray:
        return self.data.qpos[self.joint_addresses].astype(np.float32)

    @property
    def cube_positions(self) -> np.ndarray:
        return self.data.xpos[self.cubes]

    @property
    def cube_rotations(self) -> Rotation:
        return Rotation.from_matrix(self.data.xmat[self.cubes].reshape(CUBE_COUNT, 3, 3))

    def observe(self, *, renderer: mujoco.Renderer | None = None) -> dict[str, np.ndarray]:
        if renderer is None:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, self.image_size, self.image_size)
            renderer = self.renderer
        observation = {"observation.state": self.state}
        for camera in self.cameras:
            renderer.update_scene(self.data, camera=camera, scene_option=self.render_options)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            observation[f"observation.images.{camera}"] = renderer.render().copy()
        return observation

    def step(self, action: np.ndarray) -> bool:
        action = np.asarray(action)
        if action.shape != (len(JOINTS),) or not np.isfinite(action).all():
            raise ValueError("Expected six finite joint position targets")
        self.data.ctrl[self.actions] = np.clip(action, self.limits[:, 0], self.limits[:, 1])
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        mujoco.mj_forward(self.model, self.data)
        self._hold = self._hold + 1 if self.goal_reached() else 0
        return self.succeeded

    @property
    def succeeded(self) -> bool:
        return self._hold >= HOLD_STEPS

    def _goal_alignment(self) -> _GoalAlignment:
        positions = self.cube_positions
        distances = np.linalg.norm(positions[:, None, :2] - GOAL_XY[None], axis=2)
        cubes, slots = linear_sum_assignment(distances)
        ordered = cubes[np.argsort(slots)]
        positions = positions[ordered]
        orientations = self.cube_rotations[ordered]
        return _GoalAlignment(
            positions,
            orientations,
            distances[ordered, np.arange(CUBE_COUNT)],
            np.abs(positions[:, 2] - HALF_CUBE),
            (self.goal_rotations.inv() * orientations).magnitude(),
        )

    def goal_pose_metrics(self) -> dict[str, int | float]:
        alignment = self._goal_alignment()
        return {
            "cubes_within_pose_tolerance": int(alignment.within_pose_tolerance.sum()),
            "max_center_error_m": float(np.hypot(alignment.xy_errors, alignment.z_errors).max()),
            "max_orientation_error_deg": float(np.rad2deg(alignment.angle_errors.max())),
        }

    def goal_reached(self) -> bool:
        alignment = self._goal_alignment()
        if not alignment.within_pose_tolerance.all():
            return False

        positions = alignment.positions
        left, right = NEIGHBORS.T
        radii = HALF_CUBE * np.abs(alignment.orientations.as_matrix()).sum(axis=2)
        seams = (
            positions[right, SEAM_AXES]
            - positions[left, SEAM_AXES]
            - radii[right, SEAM_AXES]
            - radii[left, SEAM_AXES]
        )
        if np.any(seams > MAX_SEAM):
            return False

        # Success requires a released and settled assembly.
        for joint in self.cube_joints:
            i = int(joint.dofadr[0])
            if np.linalg.norm(self.data.qvel[i : i + 3]) > 0.01:
                return False
            if np.linalg.norm(self.data.qvel[i + 3 : i + 6]) > 0.25:
                return False
        for contact in self.data.contact:
            left, right = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if (
                left in self.cubes
                and right not in (0, *self.cubes)
                or right in self.cubes
                and left not in (0, *self.cubes)
            ):
                return False
        return True
