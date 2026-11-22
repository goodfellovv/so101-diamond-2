import unittest
from math import log

from scripts.probe_coherent_grasp import _ambiguous_cubes, _grasp_log_probability


class CoherentGraspProbeTest(unittest.TestCase):
    def test_only_ambiguous_cube_choices_are_considered(self):
        self.assertEqual(_ambiguous_cubes([0.9, 2.1, 0.1, 1.4, -1.0], 4, 1.0), (1, 3))
        self.assertEqual(_ambiguous_cubes([0.9, 2.6, 0.1, 1.4, -1.0], 4, 1.0), ())
        self.assertEqual(_ambiguous_cubes([0.9, 2.1, 0.1, 1.4, 1.9], 4, 1.0), ())
        self.assertEqual(_ambiguous_cubes([0.9, float("nan"), 0.1, 1.4, -1.0], 4, 1.0), ())

    def test_first_grasp_must_reference_the_candidate_cube(self):
        anchors = [[0.0, 2.0, 2.0], [0.0, 4.0, 2.0], [5.0, 1.0, 0.0]]
        self.assertIsNotNone(_grasp_log_probability([-1, 1, 1], [-1, 1, -1], anchors, 1))
        self.assertIsNone(_grasp_log_probability([-1, 1, 1], [-1, 1, -1], anchors, 0))
        self.assertIsNone(_grasp_log_probability([-1, 1, 1], [1, -1, -1], anchors, 1))

    def test_log_probability_includes_other_anchor_classes(self):
        no_anchor = float("-inf")
        result = _grasp_log_probability([1], [-1], [[2.0, 2.0, no_anchor]], 0)
        self.assertAlmostEqual(result, -log(2.0))


if __name__ == "__main__":
    unittest.main()
