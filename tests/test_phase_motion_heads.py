from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from so101_diamond.macro_targets import MOTION_ROLE_COUNT, MacroTargets
from so101_diamond.modeling_diamond_act import _select_phase_motion
from so101_diamond.motion_anchors import MotionAnchors
from so101_diamond.motion_context import (
    GRASP_FRAME_INDEX,
    HISTORY_COUNT,
    HISTORY_WIDTH,
    MOTION_OUTPUT_SIZE,
    MOTION_ROLE_INDEX,
    QUERY_BOUNDARY_INDEX,
)
from so101_diamond.waypoint_labels import TaskPhase


class PhaseMotionHeadTest(TestCase):
    def test_role_labels_cover_future_motions_and_never_enter_history(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macros.npz"
            count = len(TaskPhase)
            starts = np.arange(count)
            params = np.zeros((count, 13))
            params[:, :6] = [0.1, -0.6, 1.0, 0.7, -0.3, 0.43]
            prehistory = np.zeros((1, HISTORY_COUNT, HISTORY_WIDTH), dtype=np.float32)
            prehistory[..., MOTION_ROLE_INDEX] = MOTION_ROLE_COUNT - 1
            prehistory[..., -1] = 1
            np.savez(
                path,
                start=starts,
                stop=starts + 1,
                episode_index=np.zeros(count, dtype=int),
                kind=np.zeros(count, dtype=int),
                steps=np.ones(count, dtype=int),
                settle=np.zeros(count, dtype=int),
                params=params,
                prehistory=prehistory,
            )
            phases = np.column_stack((np.zeros(count, dtype=int), [int(p) for p in TaskPhase]))
            targets = MacroTargets(
                path,
                count,
                spatial=True,
                active_phases=phases,
                grasp_frame_anchor=True,
                phase_motion_heads=True,
            )
            indices = torch.from_numpy(starts)
            first_chunk = targets.chunk(indices[:1]).numpy()[0]
            np.testing.assert_array_equal(first_chunk[:, MOTION_ROLE_INDEX], [0, 0, 1, 2, 3, 4])
            np.testing.assert_array_equal(first_chunk[:, GRASP_FRAME_INDEX], [0, 0, 1, 0, 0, 0])
            np.testing.assert_array_equal(first_chunk[:, QUERY_BOUNDARY_INDEX], np.ones(count))
            history = targets.history(indices).numpy()
            np.testing.assert_array_equal(history[..., MOTION_ROLE_INDEX], 0)

    def test_teacher_and_neural_gates_route_each_motion_with_all_anchor_logits(self):
        width = MOTION_OUTPUT_SIZE + MotionAnchors.anchor_count
        experts = torch.arange(2 * MOTION_ROLE_COUNT * width).reshape(
            1, 2, MOTION_ROLE_COUNT, width
        )
        logits = torch.zeros(1, 2, MOTION_ROLE_COUNT, dtype=experts.dtype)
        logits[0, 0, 2] = 1
        logits[0, 1, 4] = 1
        output = torch.cat((experts.flatten(-2), logits), dim=-1)

        selected, scores = _select_phase_motion(output, torch.tensor([[3, 0]]))
        torch.testing.assert_close(selected[0, 0], experts[0, 0, 3])
        torch.testing.assert_close(selected[0, 1], experts[0, 1, 0])
        torch.testing.assert_close(scores, logits)

        selected, _ = _select_phase_motion(output)
        torch.testing.assert_close(selected[0, 0], experts[0, 0, 2])
        torch.testing.assert_close(selected[0, 1], experts[0, 1, 4])
