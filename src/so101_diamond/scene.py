"""Compile the tabletop scene around the pinned SO-101 MuJoCo model."""

from importlib.resources import files
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
RGB_CAMERAS = {
    "overhead": ((0.201, 0.0, 0.53), (0.201, 0.0, 0.0), 41),
    "oblique": ((0.36, -0.38, 0.33), (0.213, 0.0, 0.014), 47),
}
CAMERAS = tuple(RGB_CAMERAS)
CUBE_COUNT = 4
CUBE_SIZE = 0.030
HALF_CUBE = CUBE_SIZE / 2
GAP = 0.001
GOAL_CENTER = np.array([0.247, 0.0])
QUADRANTS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
GOAL_XY = GOAL_CENTER + (HALF_CUBE + GAP / 2) * QUADRANTS
GOAL_YAW = np.deg2rad([0, 90, 180, -90])
POSITION_TOLERANCE = 0.0025
HEIGHT_TOLERANCE = 0.002
ANGLE_TOLERANCE = np.deg2rad(8)
MAX_SEAM = 0.003
NEIGHBORS = np.array([[0, 1], [3, 2], [0, 3], [1, 2]])
SEAM_AXES = np.array([0, 0, 1, 1])
STAGING_OFFSET = np.array([0.007, 0.010])
TURN_XY = np.array([0.294, 0.148])

# Distinct physical face colors let two cameras infer orientation from visible adjacent faces.
FACE_COLORS = (
    "0.12 0.62 0.41 1",  # +X
    "0.80 0.37 0.18 1",  # -X
    "0.55 0.34 0.72 1",  # +Y
    "0.87 0.80 0.68 1",  # -Y
    "0.025 0.20 0.83 1",  # +Z
    "0.72 0.22 0.33 1",  # -Z
)


def _robot_files() -> tuple[ET.Element, dict[str, bytes]]:
    folder = files("so101_diamond").joinpath("assets", "robot")
    root = ET.fromstring(folder.joinpath("so101.xml").read_bytes())
    names = [mesh.attrib["file"] for mesh in root.findall("asset/mesh")]
    return root, {name: folder.joinpath(name).read_bytes() for name in names}


def camera_axes(pos: tuple, look_at: tuple) -> np.ndarray:
    backwards = np.subtract(pos, look_at, dtype=float)
    backwards /= np.linalg.norm(backwards)
    right = np.cross([1, 0, 0], backwards)
    right /= np.linalg.norm(right)
    up = np.cross(backwards, right)
    return np.stack((right, up, backwards))


def _camera(world: ET.Element, name: str, pos: tuple, look_at: tuple, fovy: float) -> None:
    axes = camera_axes(pos, look_at)
    xyaxes = " ".join(map(str, axes[:2].ravel()))
    ET.SubElement(
        world, "camera", name=name, pos=" ".join(map(str, pos)), xyaxes=xyaxes, fovy=str(fovy)
    )


def make_scene() -> tuple[str, dict[str, bytes]]:
    robot, assets = _robot_files()
    robot.set("model", "so101_diamond")
    robot.find("compiler").set("meshdir", "")
    option = robot.find("option")
    option.attrib.update(timestep="0.0025", iterations="30")
    visual = robot.find("visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="640")
    ET.SubElement(visual, "quality", shadowsize="1024", offsamples="2")
    ET.SubElement(
        visual,
        "headlight",
        ambient="0.45 0.45 0.45",
        diffuse="0.55 0.55 0.55",
        specular="0.12 0.12 0.12",
    )

    assets_xml = robot.find("asset")
    # The diagonal between two opposite corners divides the face into equal halves.
    # A shallow prism gives MuJoCo a valid convex hull for the painted triangle.
    triangle = [(HALF_CUBE, HALF_CUBE), (-HALF_CUBE, HALF_CUBE), (HALF_CUBE, -HALF_CUBE)]
    vertices = " ".join(
        f"{x} {y} {z}" for z in (HALF_CUBE - 0.00008, HALF_CUBE + 0.00002) for x, y in triangle
    )
    ET.SubElement(assets_xml, "mesh", name="corner_triangle", vertex=vertices)

    world = robot.find("worldbody")
    world.find("body[@name='base']").set("pos", "0 0 0.05")
    ET.SubElement(
        world,
        "geom",
        name="mount",
        type="box",
        pos="0.012 0 0.0248",
        size="0.047 0.051 0.0248",
        rgba="0.21 0.23 0.24 1",
    )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="plane",
        size="0.75 0.75 0.03",
        rgba="0.32 0.34 0.36 1",
        friction="0.88 0.005 0.0001",
    )
    ET.SubElement(
        world,
        "light",
        name="key",
        pos="0.05 -0.4 0.65",
        dir="0.2 0.45 -1",
        diffuse="0.65 0.64 0.60",
        castshadow="true",
    )
    _camera(world, "overhead", *RGB_CAMERAS["overhead"])
    _camera(world, "goal_top", (0.247, 0.0, 0.23), (0.247, 0.0, 0.0), 21)
    _camera(world, "oblique", *RGB_CAMERAS["oblique"])
    _add_goal_marks(world)
    for idx in range(CUBE_COUNT):
        _add_cube(world, idx)

    robot.find("actuator/position[@name='gripper']").set("forcerange", "-0.48 0.48")
    gripper = world.find(".//body[@name='gripper']")
    # The scene's cameras are fixed. The stock wrist-camera mount interferes
    # with side-facing grasps close to the base.
    gripper.remove(gripper.find("body[@name='camera_mount']"))
    _add_gripper_pads(gripper)
    ET.SubElement(gripper, "site", name="pinch", pos="0.007 0 -0.098", size="0.001", group="3")
    return ET.tostring(robot, encoding="unicode"), assets


def _add_goal_marks(world: ET.Element) -> None:
    for idx, quadrant in enumerate(QUADRANTS):
        x, y = GOAL_CENTER + 0.037 * quadrant
        ET.SubElement(
            world,
            "geom",
            name=f"goal_mark_{idx}",
            type="box",
            pos=f"{x} {y} 0.0002",
            size="0.0025 0.0025 0.0002",
            rgba="0.65 0.66 0.65 1",
            contype="0",
            conaffinity="0",
            mass="0",
        )


def _add_cube(world: ET.Element, idx: int) -> None:
    cube = ET.SubElement(world, "body", name=f"cube_{idx}", pos=f"0.18 {0.05 * idx} {HALF_CUBE}")
    ET.SubElement(cube, "freejoint", name=f"cube_{idx}")
    size = f"{HALF_CUBE} {HALF_CUBE} {HALF_CUBE}"
    ET.SubElement(
        cube,
        "geom",
        name=f"cube_{idx}",
        type="box",
        size=size,
        mass="0.024",
        friction="0.92 0.005 0.0001",
        rgba="0 0 0 0",
        group="3",
    )
    for face, color in enumerate(FACE_COLORS):
        axis = face // 2
        pos = np.zeros(3)
        pos[axis] = HALF_CUBE - 0.00008
        if face % 2:
            pos[axis] *= -1
        dims = np.full(3, HALF_CUBE - 0.00002)
        dims[axis] = 0.000075
        ET.SubElement(
            cube,
            "geom",
            name=f"cube_{idx}_face_{face}",
            type="box",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, dims)),
            rgba=color,
            contype="0",
            conaffinity="0",
            mass="0",
        )
    ET.SubElement(
        cube,
        "geom",
        name=f"cube_{idx}_triangle",
        type="mesh",
        mesh="corner_triangle",
        rgba="1.0 0.82 0.025 1",
        contype="0",
        conaffinity="0",
        mass="0",
    )


def _add_gripper_pads(gripper: ET.Element) -> None:
    """Flat, high-friction pads mounted at the tips of the two stock jaws."""
    moving = gripper.find("body[@name='moving_jaw_so101_v1']")
    for body, keep in (
        (gripper, {"fixed_jaw_box1", "fixed_jaw_box2"}),
        (moving, {"moving_jaw_box1"}),
    ):
        for geom in body.findall("geom"):
            if (
                geom.get("class", "").startswith("collision_gripper")
                and geom.get("name") not in keep
            ):
                body.remove(geom)

    pad = {
        "class": "collision_gripper",
        "type": "box",
        "size": "0.0015 0.008 0.006",
        "friction": "1.8 0.004 0.0002",
        "solref": "0.004 1",
        "rgba": "0.12 0.13 0.13 1",
        "group": "2",
    }
    ET.SubElement(gripper, "geom", name="fixed_pad", pos="-0.0095 0 -0.098", **pad)
    nominal_angle = 0.20
    joint_rotation = Rotation.from_rotvec([np.pi / 2, 0, 0]) * Rotation.from_rotvec(
        [0, 0, nominal_angle]
    )
    joint_pos = np.fromstring(moving.attrib["pos"], sep=" ")
    local_center = joint_rotation.inv().apply(np.array([0.0245, 0, -0.098]) - joint_pos)
    local_rotation = joint_rotation.inv().as_quat(scalar_first=True)
    ET.SubElement(
        moving,
        "geom",
        name="moving_pad",
        pos=" ".join(map(str, local_center)),
        quat=" ".join(map(str, local_rotation)),
        **pad,
    )
