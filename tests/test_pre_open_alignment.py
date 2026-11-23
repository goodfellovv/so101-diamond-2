from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.pre_open_alignment import PreOpenTrial, Readout, alignment_target
from so101_diamond.motion import JointMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS


class PreOpenAlignmentTest(TestCase):
    @staticmethod
    def reading():
        offset = np.array([0.002, -0.001, -0.004])
        frame = Rotation.from_rotvec([0, 0, np.deg2rad(5)]).as_matrix()
        center = np.r_[STAGING_CENTERS[0] + [0.004, 0], 0.016]
        return Readout(
            center - frame @ offset,
            frame,
            offset,
            np.eye(3),
            np.array([0.10, 0.95, 0.98, 0.93]),
            0.95,
            0.93,
        )

    def test_recenter_preserves_height_and_corrects_signed_cube_yaw(self):
        readout = self.reading()
        opening = SimpleNamespace(position=readout.pinch, frame=readout.frame)
        reason, target = alignment_target(readout, opening)
        self.assertEqual(reason, "eligible")
        slot, position, frame, yaw = target
        self.assertEqual(slot, 0)
        self.assertAlmostEqual(yaw, -5)
        np.testing.assert_allclose(position + frame @ readout.offset, [*STAGING_CENTERS[0], 0.016])
        np.testing.assert_allclose(frame @ readout.cube_frame, np.eye(3), atol=1e-7)

    def test_skip_when_rgb_disagrees_with_native_slot_or_correction_too_large(self):
        readout = self.reading()
        opening = SimpleNamespace(
            position=readout.pinch + np.r_[STAGING_CENTERS[1] - STAGING_CENTERS[0], 0],
            frame=readout.frame,
        )
        self.assertEqual(alignment_target(readout, opening), ("queued_slot_disagrees", None))
        opening.position = readout.pinch
        farther = replace(readout, pinch=readout.pinch + [0.01, 0, 0])
        self.assertEqual(alignment_target(farther, opening), ("correction_exceeds_bounds", None))
        ambiguous = replace(readout, staged=np.array([0.50, 0.95, 0.98, 0.93]))
        self.assertEqual(alignment_target(ambiguous, opening), ("ambiguous_vacancy", None))

    def test_paired_alignment_has_equal_extra_ticks_and_opening_cannot_undo_it(self):
        readout = self.reading()
        reference, prediction = self.reference()
        for mode in ("settle", "alignment"):
            with self.subTest(mode=mode):
                rollout = self.rollout()
                probe = PreOpenTrial(mode, Mock(return_value=readout), reference=reference)
                with patch.object(probe, "_fork", return_value=reference.report["fork"]):
                    handled = probe.execute(rollout, prediction)
                issued = [call.args[0] for call in rollout.controller.execute.call_args_list]
                self.assertEqual(probe.report["extra_ticks"], 8)
                self.assertEqual(handled, mode == "alignment")
                if mode == "settle":
                    self.assertEqual(len(issued), 1)
                    np.testing.assert_array_equal(issued[0].target, [0, 0, 0, 0, 0, 0.1])
                else:
                    self.assertEqual(len(issued), 2)
                    np.testing.assert_array_equal(issued[1].target[:5], reference.plan.target[:5])
                    self.assertAlmostEqual(issued[1].target[-1], 0.33)
                    self.assertEqual((issued[1].steps, issued[1].settle), (6, 2))

    def test_fork_mismatch_does_not_change_command_or_time(self):
        reference, prediction = self.reference()
        rollout = self.rollout()
        probe = PreOpenTrial("alignment", Mock(), reference=reference)
        with patch.object(probe, "_fork", return_value={"integration_sha256": "different"}):
            self.assertFalse(probe.execute(rollout, prediction))
        self.assertEqual(probe.report["decision"], "fork_mismatch")
        self.assertEqual(probe.report["extra_ticks"], 0)
        rollout.controller.execute.assert_not_called()

    def test_interruption_records_elapsed_ticks_and_support_without_opening(self):
        reference, prediction = self.reference()
        rollout = self.rollout()
        probe = PreOpenTrial("alignment", Mock(), reference=reference)
        rollout.limit = 3

        def interrupted(_move):
            rollout.steps = rollout.limit
            rollout.lift_score.pad_support.return_value = np.zeros(4, dtype=int)
            probe.observe_tick(rollout)
            raise RuntimeError("interrupted at horizon")

        rollout.controller.execute.side_effect = interrupted
        with (
            patch.object(probe, "_fork", return_value=reference.report["fork"]),
            self.assertRaisesRegex(RuntimeError, "interrupted at horizon"),
        ):
            probe.execute(rollout, prediction)
        self.assertEqual(probe.report["decision"], "alignment_interrupted")
        self.assertEqual(probe.report["extra_ticks"], 3)
        self.assertTrue(probe.report["alignment_horizon_ended"])
        self.assertTrue(probe.report["support_changed"])
        self.assertFalse(probe.monitor_support)
        rollout.controller.execute.assert_called_once()

    @staticmethod
    def reference():
        reference = PreOpenTrial("untouched", Mock())
        reference.plan = JointMove(np.array([0.02, 0, 0, 0, 0, 0.1]), 6, 2)
        reference.report.update(decision="eligible", fork={"integration_sha256": "same"})
        prediction = np.zeros(MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE)
        prediction[0] = 1
        prediction[2] = 0.33
        prediction[[11, 15]] = 1
        prediction[17:19] = np.log1p([6, 2])
        return reference, prediction

    @staticmethod
    def rollout():
        rollout = SimpleNamespace(
            sim=SimpleNamespace(limits=np.array([[-3.0, 3.0]] * 6), observe=Mock(return_value={})),
            lift_score=SimpleNamespace(pad_support=Mock(return_value=np.array([3, 0, 0, 0]))),
            last_command=np.array([0, 0, 0, 0, 0, 0.1]),
            motion_history=Mock(),
            steps=0,
            limit=100,
            _bounded_joint_move=lambda motion: motion,
            _sample_progress=Mock(),
        )

        def execute(move):
            rollout.steps += move.steps + move.settle
            rollout.last_command = move.target.copy()

        rollout.controller = SimpleNamespace(
            execute=Mock(side_effect=execute),
            forward_pose=lambda q: (np.zeros(3), np.eye(3), q[-1]),
        )
        return rollout
