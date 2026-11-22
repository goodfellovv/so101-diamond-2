from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from so101_diamond.held_placement_eval import _PlacementScore
from so101_diamond.sim import HOLD_STEPS


class HeldPlacementScoreTest(TestCase):
    def test_success_requires_same_vacant_slot_released_and_original_cube_untouched(self):
        def contact(left, right):
            return SimpleNamespace(geom1=left, geom2=right)

        table = [contact(0, 1), contact(0, 2)]
        sim = SimpleNamespace(
            cubes=[10, 11, 12, 13],
            model=SimpleNamespace(
                geom_bodyid=np.array([0, 10, 11, 12, 13, 20]),
                geom=lambda name: SimpleNamespace(id=0),
            ),
            data=SimpleNamespace(contact=[*table, contact(1, 5)]),
        )
        slots = {0: 1, 1: 0}
        probe = SimpleNamespace(sim=sim, _staged=lambda cube, slot: slots.get(cube) == slot)
        score = _PlacementScore(probe, cube=0, occupied={0: 1})

        self.assertFalse(score.observe())
        self.assertEqual(score.hold, 0)
        sim.data.contact = table
        self.assertFalse(score.observe())
        slots[0] = 3
        for _ in range(HOLD_STEPS - 1):
            self.assertFalse(score.observe())
        self.assertTrue(score.observe())
        self.assertEqual(score.slot, 3)

        sim.data.contact = [*table, contact(2, 5)]
        self.assertFalse(score.observe())
        self.assertTrue(score.disturbed)
        sim.data.contact = table
        self.assertFalse(score.observe())
