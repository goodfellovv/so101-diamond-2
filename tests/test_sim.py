import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond.learning import _observation_setup
from so101_diamond.scene import (
    GOAL_XY,
    GOAL_YAW,
    HALF_CUBE,
    OPTIMIZED_CAMERAS,
    QUADRANTS,
    STAGING_OFFSET,
    TURN_XY,
)
from so101_diamond.sim import (
    FACE_NAMES,
    HOME,
    SOURCE_CLEARANCE,
    STAGING_CLEARANCE,
    TURN_CLEARANCE,
    DiamondSim,
    Layout,
    sample_layout,
)


def test_checkpoint_camera_setup_controls_rendered_observations():
    keys = tuple(f"observation.images.{camera}" for camera in OPTIMIZED_CAMERAS)
    image = SimpleNamespace(shape=(3, 224, 224))
    config = SimpleNamespace(image_features=dict.fromkeys(keys, image))
    cameras, image_size = _observation_setup(config)
    with DiamondSim(image_size, cameras=cameras) as sim:
        renderer = Mock()
        renderer.scene.flags = {}
        renderer.render.return_value = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        observation = sim.observe(renderer=renderer)

    assert tuple(observation) == ("observation.state", *keys)
    assert all(observation[key].shape == (224, 224, 3) for key in keys)
    assert [call.kwargs["camera"] for call in renderer.update_scene.call_args_list] == list(cameras)


class GoalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = DiamondSim()

    def set_goal(self, permutation: np.ndarray, turn_first: bool = False):
        arm = HOME.copy()
        arm[0] = 1.35
        positions = np.column_stack((GOAL_XY[permutation], np.full(4, HALF_CUBE)))
        yaw = GOAL_YAW[permutation].copy()
        if turn_first:
            yaw[0] += np.pi / 2
        rotations = Rotation.from_rotvec(yaw[:, None] * [0, 0, 1])
        self.sim.set_layout(Layout(arm, positions, rotations, np.zeros(4, dtype=int)))

    def test_goal_accepts_any_cube_order(self):
        self.set_goal(np.array([3, 0, 2, 1]))
        self.assertTrue(self.sim.goal_reached())

    def test_blue_up_with_one_wrong_corner_is_a_failure(self):
        self.set_goal(np.arange(4), turn_first=True)
        self.assertFalse(self.sim.goal_reached())
        metrics = self.sim.goal_pose_metrics()
        self.assertEqual(metrics["cubes_within_pose_tolerance"], 3)
        self.assertAlmostEqual(metrics["max_orientation_error_deg"], 90, places=2)

    def test_centers_in_tolerance_with_a_wide_seam_are_a_failure(self):
        self.set_goal(np.arange(4))
        layout = self.sim.layout
        positions = layout.positions.copy()
        positions[:, 0] += 0.002 * np.array([-1, 1, 1, -1])
        self.sim.set_layout(replace(layout, positions=positions))
        self.assertFalse(self.sim.goal_reached())
        self.assertEqual(self.sim.goal_pose_metrics()["cubes_within_pose_tolerance"], 4)

    def test_reset_is_reproducible(self):
        self.sim.reset(72, "blue_down")
        reference = self.sim.data.qpos.copy()
        self.sim.reset(392, "blue_up")
        self.sim.reset(72, "blue_down")
        np.testing.assert_array_equal(self.sim.data.qpos, reference)

    def test_expanded_initial_arm_pose_is_reproducible(self):
        self.sim.reset(12101, "blue_up")
        self.assertEqual(self.sim.layout.arm_profile, "expanded")
        nominal = sample_layout(12101, "blue_up").arm
        actual = self.sim.layout.arm.copy()
        self.assertGreaterEqual(np.max(np.abs(actual[[0, 4]] - nominal[[0, 4]])), 0.55)
        self.sim.reset(12101, "blue_up")
        np.testing.assert_array_equal(self.sim.layout.arm, actual)

    def test_grid_is_the_default_domain(self):
        self.sim.reset(12101, "blue_up")
        state = self.sim.data.qpos.copy()
        self.sim.reset(12101, "blue_up", domain="grid")
        self.assertEqual(self.sim.layout.domain, "grid")
        np.testing.assert_array_equal(self.sim.data.qpos, state)

    def test_continuous_layouts_preserve_groups_ranges_and_clearances(self):
        staging = GOAL_XY + STAGING_OFFSET * QUADRANTS
        for group in FACE_NAMES:
            for seed, arm_profile in ((1000, "nominal"), (1001, "expanded")):
                with self.subTest(group=group, seed=seed):
                    self.sim.reset(seed, group, domain="continuous")
                    layout = self.sim.layout
                    self.assertEqual(layout.domain, "continuous")
                    self.assertEqual(layout.group, group)
                    self.assertEqual(layout.arm_profile, arm_profile)
                    self.assertFalse(self.sim._arm_in_contact())
                    xy = layout.positions[:, :2]
                    gaps = np.linalg.norm(xy[:, None, :] - xy[None], axis=2)
                    np.fill_diagonal(gaps, np.inf)
                    self.assertGreaterEqual(gaps.min(), SOURCE_CLEARANCE)
                    self.assertGreaterEqual(
                        np.linalg.norm(xy[:, None, :] - staging[None], axis=2).min(),
                        STAGING_CLEARANCE,
                    )
                    self.assertGreaterEqual(
                        np.linalg.norm(xy - TURN_XY, axis=1).min(), TURN_CLEARANCE
                    )

                    state = self.sim.data.qpos.copy()
                    self.sim.reset(seed, group, domain="continuous")
                    np.testing.assert_array_equal(self.sim.data.qpos, state)
