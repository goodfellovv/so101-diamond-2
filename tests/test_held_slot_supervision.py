from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.utils.constants import OBS_STATE

from so101_diamond.macro_targets import MACRO_HELD_PLACEMENT_SLOT, MACRO_TARGET
from so101_diamond.modeling_diamond_act import _held_slot_anchor_targets, _held_slot_metrics
from so101_diamond.processor_diamond_act import _use_training_labels
from so101_diamond.waypoint_labels import TaskPhase


class HeldSlotSupervisionTest(TestCase):
    def test_first_approach_only_and_unchanged_motion_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(
                root / "macros.npz",
                start=[0, 2, 4, 7],
                stop=[2, 4, 7, 9],
                episode_index=[0, 0, 1, 1],
                kind=[0, 0, 0, 0],
                steps=[2, 2, 3, 2],
                settle=[0, 0, 0, 0],
                params=np.zeros((4, 13)),
            )
            phases = np.array([[1, TaskPhase.PLACE]] * 4 + [[2, TaskPhase.PLACE]] * 5)
            np.save(root / "phases.npy", phases.astype(np.int8))
            slot_path = root / "slots.npz"
            labels = np.array([[1, 2], [-1, -1]], dtype=np.int8)
            np.savez(slot_path, labels=labels, start=[0, 4], stop=[4, 9])
            config = SimpleNamespace(
                waypoint_labels_path=None,
                joint_history_path=None,
                active_phase_labels_path=root / "phases.npy",
                pose_memory_path=None,
                motion_labels_path=root / "macros.npz",
                chunk_size=3,
                use_motion_history=False,
                use_spatial_motions=False,
            )
            batch = {"index": torch.tensor([0, 1, 2, 4, 8]), OBS_STATE: torch.zeros(5, 6)}
            preprocessor = SimpleNamespace()
            _use_training_labels(preprocessor, config)
            ordinary = preprocessor.to_transition(batch)[TransitionKey.COMPLEMENTARY_DATA]
            config.held_placement_slot_labels_path = slot_path
            _use_training_labels(preprocessor, config)
            labeled = preprocessor.to_transition(batch)[TransitionKey.COMPLEMENTARY_DATA]

            self.assertNotIn(MACRO_HELD_PLACEMENT_SLOT, ordinary)
            torch.testing.assert_close(labeled[MACRO_TARGET], ordinary[MACRO_TARGET])
            expected = torch.full((5, 3), -1)
            expected[:2, 0] = 2
            torch.testing.assert_close(labeled[MACRO_HELD_PLACEMENT_SLOT], expected)

            np.savez(slot_path, labels=labels, start=[0, 5], stop=[5, 9])
            with self.assertRaisesRegex(ValueError, "recorded episode boundaries"):
                _use_training_labels(preprocessor, config)
            labels[0, 0] = 0
            np.savez(slot_path, labels=labels, start=[0, 4], stop=[4, 9])
            with self.assertRaisesRegex(ValueError, "recorded first PLACE approaches"):
                _use_training_labels(preprocessor, config)

    def test_anchor_replacement_requires_a_finite_held_score_and_a_labeled_command(self):
        masked = -torch.inf
        scores = torch.tensor(
            [[[3, 1, 0, 0, 2, 0], [0, 2, masked, masked, masked, masked],
              [0, 1, 0, 0, 2, 0], [1, 0, 3, 0, 2, 0]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        nearest = torch.tensor([[0, 1, 1, 0]])
        slots = torch.tensor([[2, 1, -1, 0]])
        weights = torch.tensor([[1, 1, 1, 0]])
        targets, labeled, supervised = _held_slot_anchor_targets(scores, nearest, slots, weights)
        torch.testing.assert_close(targets, torch.tensor([[4, 1, 1, 0]]))
        torch.testing.assert_close(labeled, torch.tensor([[True, True, False, False]]))
        torch.testing.assert_close(supervised, torch.tensor([[True, False, False, False]]))
        ce = torch.nn.functional.cross_entropy(scores.transpose(1, 2), targets, reduction="none")
        (ce * weights).sum().backward()
        self.assertTrue(torch.isfinite(ce).all())
        self.assertTrue(torch.isfinite(scores.grad).all())

        metrics = _held_slot_metrics(scores, targets, slots, ce, labeled, supervised)
        self.assertEqual(metrics["held_slot_unavailable_commands"], 1)
        self.assertEqual(metrics["held_slot_global_accuracy"], 0)
        self.assertEqual(metrics["held_slot_within_held_accuracy"], 1)

        slots.fill_(-1)
        targets, labeled, supervised = _held_slot_anchor_targets(scores, nearest, slots, weights)
        torch.testing.assert_close(targets, nearest)
        metrics = _held_slot_metrics(scores, targets, slots, ce, labeled, supervised)
        self.assertTrue(all(value == 0 for value in metrics.values()))

        for invalid in (-2, 4):
            slots[0, 0] = invalid
            with self.assertRaisesRegex(ValueError, "valid placement slot"):
                _held_slot_anchor_targets(scores, nearest, slots, weights)
