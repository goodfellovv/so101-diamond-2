from unittest import TestCase

import numpy as np

from so101_diamond.joint_history import JointHistory
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.sim import DiamondSim


class RecoverySnapshotTest(TestCase):
    def test_restore_recovers_the_integration_state(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            history = JointHistory()
            history.reset(sim.state)
            start = _snapshot(sim, history, 0, "stall", 0)

            sim.step(sim.limits[:, 1])
            self.assertFalse(np.array_equal(_integration(sim), start.integration))
            _restore(sim, start)

            np.testing.assert_array_equal(_integration(sim), start.integration)
            np.testing.assert_array_equal(sim.state, history.samples()[-1])
