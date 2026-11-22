from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.geometry_boundary_labels import (
    GOAL_FRAMES,
    STAGING_CENTERS,
    _confirmation_frames,
)
from so101_diamond.macro_rollout import _MacroRollout
from so101_diamond.macro_targets import MacroTargets
from so101_diamond.motion_context import (
    GRASP_FRAME_INDEX,
    HISTORY_COUNT,
    HISTORY_WIDTH,
    MOTION_OUTPUT_SIZE,
    QUERY_BOUNDARY_INDEX,
)


class QueryBoundaryTest(TestCase):
    def test_geometry_confirms_new_lift_and_release_without_relabeling_existing_stage(self):
        count = 12
        centers = np.broadcast_to(
            [
                [0.32, 0.11, 0.015],
                [*STAGING_CENTERS[1], 0.015],
                [0.20, -0.11, 0.015],
                [0.30, -0.11, 0.015],
            ],
            (count, 4, 3),
        ).copy()
        centers[1:5, 0, 2] = 0.070
        centers[6:, 0] = [*STAGING_CENTERS[0], 0.015]
        orientation = np.repeat(np.eye(3)[None], 4, axis=0)
        orientation[1] = GOAL_FRAMES[1]
        axes = orientation[..., :2].transpose(0, 2, 1).reshape(4, 6)
        poses = np.concatenate(
            ((centers - POSITION_ORIGIN_M) / POSITION_SCALE_M, np.tile(axes, (count, 1, 1))),
            axis=-1,
        )
        pinch = np.tile([0.32, 0.11, 0.078], (count, 1))
        arms = np.zeros((count, 6))
        arms[:, -1] = 0.35
        arms[1:5, -1] = 0.15
        lifts, stages = _confirmation_frames(poses, arms, pinch)
        np.testing.assert_array_equal(lifts, [3])
        np.testing.assert_array_equal(stages, [9])
        lifts, stages = _confirmation_frames(poses[1:5], arms[1:5], pinch[1:5])
        self.assertEqual(lifts.size, 0)
        self.assertEqual(stages.size, 0)

    def test_boundary_labels_use_phase_cube_and_episode_but_stay_out_of_history(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macro.npz"
            starts = np.arange(6) * 2
            params = np.zeros((6, 13))
            params[:, :6] = [0.1, -0.6, 1.0, 0.7, -0.3, 0.43]
            prior = np.zeros((2, HISTORY_COUNT, HISTORY_WIDTH), dtype=np.float32)
            prior[..., QUERY_BOUNDARY_INDEX] = 1
            prior[..., GRASP_FRAME_INDEX] = 1
            prior[..., -1] = 1
            np.savez(
                path,
                start=starts,
                stop=starts + 2,
                episode_index=[0, 0, 0, 0, 1, 1],
                kind=np.zeros(6, dtype=int),
                steps=np.full(6, 2),
                settle=np.zeros(6, dtype=int),
                params=params,
                prehistory=prior,
            )
            roles = np.array([[0, 2], [0, 2], [0, 3], [1, 3], [1, 3], [1, 3]], dtype=np.int8)
            labels = MacroTargets(
                path,
                2,
                spatial=True,
                active_phases=roles.repeat(2, axis=0),
                grasp_frame_anchor=True,
            )
            baseline = MacroTargets(path, 2, spatial=True)
            frames = torch.from_numpy(starts)
            enabled = labels.chunk(frames).numpy()
            plain = baseline.chunk(frames).numpy()

            np.testing.assert_array_equal(enabled[:, 0, QUERY_BOUNDARY_INDEX], [0, 1, 1, 1, 0, 1])
            np.testing.assert_array_equal(enabled[:, 0, GRASP_FRAME_INDEX], [1, 1, 0, 0, 0, 0])
            np.testing.assert_array_equal(plain[:, 0, QUERY_BOUNDARY_INDEX], np.zeros(6))
            np.testing.assert_array_equal(plain[:, 0, GRASP_FRAME_INDEX], np.zeros(6))
            np.testing.assert_array_equal(
                labels.history(frames).numpy()[..., [QUERY_BOUNDARY_INDEX, GRASP_FRAME_INDEX]],
                np.zeros((6, HISTORY_COUNT, 2)),
            )
            self.assertEqual(enabled[3, 1, -1], 0)

            geometry = Path(directory) / "geometry.npz"
            events = np.array([1, 0, 0, 0, 2, 0], dtype=np.uint8)
            metadata = dict(start=starts, stop=starts + 2, episode_index=[0, 0, 0, 0, 1, 1])
            np.savez(geometry, **metadata, events=events)
            with_geometry = MacroTargets(
                path,
                2,
                spatial=True,
                active_phases=roles.repeat(2, axis=0),
                grasp_frame_anchor=True,
                geometry_boundary_labels_path=geometry,
            )
            np.testing.assert_array_equal(
                with_geometry.chunk(frames).numpy()[:, 0, QUERY_BOUNDARY_INDEX], np.ones(6)
            )
            torch.testing.assert_close(with_geometry.history(frames), labels.history(frames))
            metadata["stop"] = starts + 3
            np.savez(geometry, **metadata, events=events)
            with self.assertRaisesRegex(ValueError, "match the macro intervals"):
                MacroTargets(
                    path,
                    2,
                    spatial=True,
                    active_phases=roles.repeat(2, axis=0),
                    geometry_boundary_labels_path=geometry,
                )

    def test_refresh_follows_the_flagged_motion_and_only_truncates_when_enabled(self):
        for enabled, logits, executions in (
            (False, [-1, 1, -1], 3),
            (True, [-1, 1, -1], 2),
            (True, [-1, -1, 1], 3),
        ):
            with self.subTest(enabled=enabled, logits=logits):
                rollout = _MacroRollout.__new__(_MacroRollout)
                rollout.learned_query_boundaries = enabled
                rollout.queries = rollout.boundary_refreshes = 0
                rollout.controller_failures = rollout.gripper_recoveries = 0
                rollout.line_recovery_attempts = 0
                rollout.joint_target_recoveries = 0
                rollout.run_motion = Mock(return_value=None)
                predictions = np.zeros((len(logits), MOTION_OUTPUT_SIZE))
                predictions[:, QUERY_BOUNDARY_INDEX] = logits

                self.assertIsNone(rollout.run_predictions(predictions))
                self.assertEqual(rollout.run_motion.call_count, executions)
                self.assertEqual(rollout.queries, 1)
                self.assertEqual(rollout.boundary_refreshes, int(executions < len(logits)))
                for index, call in enumerate(rollout.run_motion.call_args_list):
                    np.testing.assert_array_equal(call.args[0], predictions[index])
