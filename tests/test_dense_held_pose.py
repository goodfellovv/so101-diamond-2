from unittest import TestCase

import torch

from so101_diamond.dense_pose import (
    DenseCubePoseEncoder,
    _Detections,
    _held_pose_loss,
    _held_region,
)


class DenseHeldPoseTest(TestCase):
    def test_single_held_peak_keeps_global_order_and_original_local_suppression(self):
        centers = torch.tensor(
            [
                [
                    [-0.23, 0, 0.4],
                    [0.23, 0, 0.4],
                    [-0.21, 0, 0.4],
                    [-0.35, 0.2, -0.25],
                    [-0.32, 0.2, -0.25],
                    [0.40, -0.30, -0.25],
                    [0.68, 0.25, -0.25],
                ]
            ]
        )
        hypotheses = torch.cat((centers, torch.zeros(1, 7, 6)), dim=-1)
        logits = torch.tensor([[10.0, 9.0, 8.0, 12.0, 11.0, 7.0, 6.0]])
        pinch = torch.tensor([[[0.0, 0.0, 0.4]]])
        held = _held_region(centers, pinch, torch.tensor(0.04))
        original = DenseCubePoseEncoder._peaks(hypotheses, logits)
        without_hold = DenseCubePoseEncoder._peaks(hypotheses, logits, held=torch.zeros_like(held))
        single = DenseCubePoseEncoder._peaks(hypotheses, logits, held=held)

        self.assertTrue(torch.equal(original, hypotheses[:, [3, 0, 1, 5]]))
        self.assertTrue(torch.equal(without_hold, original))
        self.assertTrue(torch.equal(single, hypotheses[:, [3, 0, 5, 6]]))

    def test_refines_covered_hand_candidate_and_ranks_against_false_peaks(self):
        centers = torch.tensor(
            [
                [
                    [0.1, 0.0, -0.25],
                    [0.2, 0.0, -0.25],
                    [0.3, 0.0, -0.25],
                    [-0.08, 0.0, 0.4],
                    [0.0, 0.0, 0.4],
                    [0.08, 0.0, 0.4],
                ]
            ]
        )
        targets = torch.zeros(1, 4, 9)
        targets[0, :, :3] = torch.tensor(
            [[0.02, 0.0, 0.4], [0.1, 0.0, -0.25], [0.8, 0.7, -0.25], [0.8, -0.7, -0.25]]
        )
        targets[..., 3] = targets[..., 7] = 1
        hypotheses = torch.cat((centers, torch.zeros(1, 6, 6)), -1).requires_grad_()
        logits = torch.tensor([[10.0, 3.0, -3.0, 0.0, -1.0, 0.0]], requires_grad=True)
        detected = _Detections(hypotheses[:, :4], centers, hypotheses, logits)
        occupied = torch.tensor([[True, False, False, False, True, True]])
        loss = _held_pose_loss(detected, targets, occupied, 3, torch.tensor(0.04))
        loss.backward()

        self.assertLess(logits.grad[0, 4].item(), 0)
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertGreater(logits.grad[0, 3].item(), 0)
        torch.testing.assert_close(logits.grad[0, [0, 2, 5]], torch.zeros(3))
        self.assertNotEqual(hypotheses.grad[0, 4, 0].item(), 0)
        self.assertNotEqual(hypotheses.grad[0, 4, 3].item(), 0)
        torch.testing.assert_close(hypotheses.grad[0, [0, 1, 2, 3, 5]], torch.zeros(5, 9))

    def test_no_covered_hold_still_trains_hand_background(self):
        for target_z in (0.4, -0.25):
            with self.subTest(target_z=target_z):
                centers = torch.tensor(
                    [[[0.4, 0.0, -0.25], [-0.02, 0.0, 0.4], [0.0, 0.0, 0.4], [0.02, 0.0, 0.4]]]
                )
                targets = torch.zeros(1, 4, 9)
                targets[0, :, :3] = torch.tensor(
                    [[0.2, 0.0, target_z], [0.8, 0.7, -0.25], [0.8, -0.7, -0.25], [1, 0, -0.25]]
                )
                hypotheses = torch.zeros(1, 4, 9, requires_grad=True)
                logits = torch.ones(1, 4, requires_grad=True)
                detected = _Detections(hypotheses, centers, hypotheses, logits)
                occupied = torch.zeros(1, 4, dtype=torch.bool)
                loss = _held_pose_loss(detected, targets, occupied, 3, torch.tensor(0.04))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertEqual(logits.grad[0, 0].item(), 0)
                self.assertTrue((logits.grad[0, 1:] > 0).all())
                torch.testing.assert_close(hypotheses.grad, torch.zeros_like(hypotheses))
