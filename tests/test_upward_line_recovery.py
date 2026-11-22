from unittest import TestCase
from unittest.mock import patch

import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _MacroRollout
from so101_diamond.motion import CartesianLine, MotionFailure
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.sim import DiamondSim


def _line_prediction(target: np.ndarray) -> np.ndarray:
    prediction = np.zeros(MOTION_OUTPUT_SIZE)
    prediction[1] = 1
    prediction[8:11] = (target - POSITION_ORIGIN_M) / POSITION_SCALE_M
    prediction[11:17] = [1, 0, 0, 0, 1, 0]
    prediction[19] = np.log(0.1)
    return prediction


class UpwardLineRecoveryTest(TestCase):
    def test_partial_line_retries_from_actual_upward_segment_and_reobserves(self):
        with DiamondSim() as sim:
            sim.reset(0, "blue_up")
            rollout = _MacroRollout(
                sim,
                0,
                "blue_up",
                100,
                True,
                "first-lift",
                True,
                spatial=True,
                recover_upward_line=True,
            )
            initial_position = np.array([0.22, 0.03, 0.020])
            partial_position = np.array([0.22, 0.03, 0.053])
            prediction = _line_prediction(np.array([0.225, 0.03, 0.071]))
            partial_command = rollout.last_command.astype(float)
            partial_command[0] += 0.01
            retry_starts = []

            def execute(motion, *, relax_line_rotation=False):
                if not relax_line_rotation:
                    rollout._send(partial_command)
                    raise MotionFailure("partial line")
                retry_starts.append(rollout.controller.target.copy())
                rollout._send(partial_command)

            with (
                patch.object(
                    rollout, "_read_pinch", side_effect=[initial_position, partial_position]
                ),
                patch.object(rollout.controller, "execute", side_effect=execute) as execute_mock,
            ):
                self.assertIsNone(rollout.run_predictions(np.stack((prediction, prediction))))

            self.assertEqual(execute_mock.call_count, 2)
            original, retry = [call.args[0] for call in execute_mock.call_args_list]
            self.assertIsInstance(retry, CartesianLine)
            self.assertIs(original, retry)
            np.testing.assert_array_equal(retry_starts[0], partial_command)
            self.assertEqual(rollout.steps, 2)
            self.assertEqual(rollout.macros, 1)
            self.assertEqual(rollout.line_recovery_attempts, 1)
            self.assertEqual(rollout.controller_failures, 0)
            _, effective_frame, _ = rollout.controller.forward_pose(partial_command)
            record = rollout.motion_history.observe()[-1]
            np.testing.assert_allclose(record[8:11], prediction[8:11], atol=1e-6)
            np.testing.assert_allclose(
                record[11:17], effective_frame[:, :2].T.reshape(-1), atol=1e-6
            )
            self.assertAlmostEqual(float(record[19]), prediction[19], places=6)

    def test_disabled_downward_low_and_distant_lines_keep_original_failure_path(self):
        for enabled, current, target in (
            (False, [0.22, 0.03, 0.053], [0.22, 0.03, 0.071]),
            (True, [0.22, 0.03, 0.060], [0.22, 0.03, 0.055]),
            (True, [0.22, 0.03, 0.043], [0.22, 0.03, 0.049]),
            (True, [0.22, 0.03, 0.053], [0.26, 0.03, 0.060]),
        ):
            with self.subTest(enabled=enabled, current=current, target=target), DiamondSim() as sim:
                sim.reset(0, "blue_up")
                rollout = _MacroRollout(
                    sim,
                    0,
                    "blue_up",
                    100,
                    True,
                    "first-lift",
                    True,
                    spatial=True,
                    recover_upward_line=enabled,
                )
                with (
                    patch.object(rollout, "_read_pinch", return_value=np.array(current)),
                    patch.object(
                        rollout.controller, "execute", side_effect=MotionFailure("line")
                    ) as execute,
                ):
                    rollout.run_motion(_line_prediction(np.array(target)))
                self.assertEqual(execute.call_count, 1)
                self.assertEqual(rollout.line_recovery_attempts, 0)
                self.assertEqual(rollout.controller_failures, 1)
