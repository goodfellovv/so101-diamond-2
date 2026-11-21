import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond.scene import GOAL_XY, GOAL_YAW, HALF_CUBE
from so101_diamond.sim import HOME, DiamondSim, Layout, sample_layout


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
