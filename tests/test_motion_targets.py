from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import mujoco
import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.utils.constants import OBS_STATE

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_targets import (
    MACRO_COMMAND_MULTIPLIER,
    MACRO_JOINT_TARGET,
    MACRO_TARGET,
    MacroTargets,
)
from so101_diamond.motion_context import MOTION_HISTORY, QUERY_BOUNDARY_INDEX
from so101_diamond.processor_diamond_act import _use_training_labels
from so101_diamond.sim import DiamondSim
from so101_diamond.waypoint_labels import TaskPhase


class MotionTargetTest(TestCase):
    def test_supervision_stop_masks_future_and_post_cut_motion_targets(self):
        indices = torch.tensor([0, 2, 3, 5, 6])
        phases = np.zeros((7, 2), dtype=np.int8)
        labels = dict(
            start=[0, 2, 3, 5, 6],
            stop=[2, 3, 5, 6, 7],
            episode_index=[0, 0, 1, 1, 1],
            kind=[0] * 5,
            steps=[2, 1, 2, 1, 1],
            settle=[0] * 5,
            params=np.ones((5, 13)),
        )
        options = dict(spatial=True, active_phases=phases, joint_fallback=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macros.npz"
            np.savez(path, **labels)
            full = MacroTargets(path, 3, **options)
            np.savez(path, **labels, supervision_stop=[3, 6])
            cut = MacroTargets(path, 3, **options)
            expected = torch.tensor(
                [
                    [True, True, False],
                    [True, False, False],
                    [True, True, False],
                    [True, False, False],
                    [False, False, False],
                ]
            )
            target, _, joints = cut.supervision(indices)
            torch.testing.assert_close(target[..., -1] > 0, expected)
            torch.testing.assert_close(joints.ne(0).any(-1), expected)
            torch.testing.assert_close(
                target[:2][expected[:2]], full.chunk(indices[:2])[expected[:2]]
            )
            torch.testing.assert_close(cut.history(indices), full.history(indices))
            self.assertEqual(target[3, 0, QUERY_BOUNDARY_INDEX], 1)
            for stops in ([2, 3], [3, 4], [5, 6]):
                np.savez(path, **labels, supervision_stop=stops)
                with self.assertRaisesRegex(ValueError, "macro ends within their own episodes"):
                    MacroTargets(path, 3, **options)

    def test_joint_endpoint_labels_align_without_changing_spatial_targets_or_history(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            params = np.zeros((4, 13))
            params[:, :6] = np.arange(24).reshape(4, 6) / 20
            params[1, 12] = 0.1
            np.savez(
                root / "macros.npz",
                start=[0, 2, 3, 4],
                stop=[2, 3, 4, 5],
                episode_index=[0, 0, 0, 1],
                kind=[0, 1, 0, 0],
                steps=[2, 1, 1, 1],
                settle=[0, 0, 0, 0],
                params=params,
            )
            np.save(root / "phases.npy", np.array([[0, TaskPhase.PICK]] * 5, dtype=np.int8))
            config = SimpleNamespace(
                waypoint_labels_path=None,
                joint_history_path=None,
                active_phase_labels_path=root / "phases.npy",
                pose_memory_path=None,
                motion_labels_path=root / "macros.npz",
                chunk_size=3,
                use_motion_history=True,
                use_spatial_motions=True,
                use_phase_motion_heads=True,
                use_grasp_frame_anchor=True,
                use_learned_query_boundaries=True,
                use_held_placement_yaw_anchor=True,
            )
            batch = {"index": torch.tensor([1, 3, 4]), OBS_STATE: torch.zeros(3, 6)}
            preprocessor = SimpleNamespace()
            _use_training_labels(preprocessor, config)
            ordinary = preprocessor.to_transition(batch)
            config.use_joint_target_head = True
            _use_training_labels(preprocessor, config)
            fallback = preprocessor.to_transition(batch)

        original = ordinary[TransitionKey.COMPLEMENTARY_DATA]
        extended = fallback[TransitionKey.COMPLEMENTARY_DATA]
        self.assertNotIn(MACRO_JOINT_TARGET, original)
        expected = torch.zeros(3, 3, 5)
        expected[0, 0] = torch.from_numpy(params[0, :5]).float()
        expected[0, 2] = expected[1, 0] = torch.from_numpy(params[2, :5]).float()
        expected[2, 0] = torch.from_numpy(params[3, :5]).float()
        torch.testing.assert_close(extended[MACRO_JOINT_TARGET], expected)
        torch.testing.assert_close(extended[MACRO_TARGET], original[MACRO_TARGET])
        torch.testing.assert_close(
            fallback[TransitionKey.OBSERVATION][MOTION_HISTORY],
            ordinary[TransitionKey.OBSERVATION][MOTION_HISTORY],
        )

    def test_phase_multipliers_follow_future_macros_without_changing_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            phases = [TaskPhase.PICK, TaskPhase.PLACE, TaskPhase.COMPRESS, TaskPhase.IDLE]
            labels = np.column_stack((np.zeros(6), np.repeat(phases, [2, 1, 2, 1]))).astype(np.int8)
            labels[1, 1] = TaskPhase.PLACE  # The first command keeps its starting phase.
            np.save(root / "phases.npy", labels)
            np.savez(
                root / "macros.npz",
                start=[0, 2, 3, 5],
                stop=[2, 3, 5, 6],
                episode_index=[0, 0, 0, 1],
                kind=[0, 0, 0, 0],
                steps=[2, 1, 2, 1],
                settle=[0, 0, 0, 0],
                params=np.zeros((4, 13)),
            )
            config = SimpleNamespace(
                waypoint_labels_path=None,
                joint_history_path=None,
                active_phase_labels_path=root / "phases.npy",
                pose_memory_path=None,
                motion_labels_path=root / "macros.npz",
                chunk_size=3,
                use_motion_history=True,
                use_spatial_motions=False,
            )
            preprocessor = SimpleNamespace()
            batch = {"index": torch.tensor([1, 3, 5]), OBS_STATE: torch.zeros(3, 6)}
            _use_training_labels(preprocessor, config)
            baseline = preprocessor.to_transition(batch)[TransitionKey.COMPLEMENTARY_DATA]
            config.motion_phase_weights = [1, 1, 1, 1, 1.5, 0.2]
            _use_training_labels(preprocessor, config)
            weighted = preprocessor.to_transition(batch)[TransitionKey.COMPLEMENTARY_DATA]
            self.assertNotIn(MACRO_COMMAND_MULTIPLIER, baseline)
            torch.testing.assert_close(weighted[MACRO_TARGET], baseline[MACRO_TARGET])
            torch.testing.assert_close(
                weighted[MACRO_COMMAND_MULTIPLIER],
                torch.tensor([[1, 1.5, 0.2], [0.2, 0, 0], [1, 0, 0]]),
            )

            np.save(config.active_phase_labels_path, labels[:-1])
            with self.assertRaisesRegex(ValueError, "one active cube/phase pair per frame"):
                _use_training_labels(preprocessor, config)
            config.active_phase_labels_path = None
            with self.assertRaisesRegex(ValueError, "require motion and active phase label files"):
                _use_training_labels(preprocessor, config)

    def test_processor_selects_spatial_motion_targets(self):
        joints = np.array([0.1, -0.6, 1.0, 0.7, -0.3, 0.43])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macro.npz"
            params = np.zeros((1, 13))
            params[0, :6] = joints
            np.savez(
                path,
                start=[0],
                stop=[6],
                episode_index=[0],
                kind=[0],
                steps=[4],
                settle=[2],
                params=params,
            )
            config = SimpleNamespace(
                waypoint_labels_path=None,
                joint_history_path=None,
                active_phase_labels_path=None,
                pose_memory_path=None,
                motion_labels_path=path,
                chunk_size=1,
                use_motion_history=False,
                use_spatial_motions=True,
            )
            preprocessor = SimpleNamespace()
            _use_training_labels(preprocessor, config)
            transition = preprocessor.to_transition({"index": torch.tensor([0])})
            actual = transition[TransitionKey.COMPLEMENTARY_DATA][MACRO_TARGET][0, 0].numpy()

        with DiamondSim() as sim:
            sim.data.qpos[sim.joint_addresses] = joints
            mujoco.mj_kinematics(sim.model, sim.data)
            site = sim.data.site("pinch")
            expected = (site.xpos - POSITION_ORIGIN_M) / POSITION_SCALE_M
            axes = site.xmat.reshape(3, 3)[:, :2].T.reshape(-1)
            np.testing.assert_allclose(actual[8:11], expected, atol=1e-6)
            np.testing.assert_allclose(actual[11:17], axes, atol=1e-6)
        self.assertAlmostEqual(float(actual[2]), joints[-1], places=6)

    def test_recovery_history_starts_from_measured_commands(self):
        from so101_diamond.motion_context import HISTORY_WIDTH

        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.npz"
            params = np.zeros((3, 13))
            params[0, :6] = 0.15
            before = np.zeros((2, 2, HISTORY_WIDTH), dtype=np.float32)
            before[0, :, -1] = 1
            before[0, :, 2] = [0.1, 0.2]
            np.savez(
                path,
                start=[0, 1, 2],
                stop=[1, 2, 3],
                episode_index=[0, 0, 1],
                kind=[0, 0, 0],
                steps=[1, 1, 1],
                settle=[0, 0, 0],
                params=params,
                prehistory=before,
            )
            indices = torch.tensor([0, 1, 2])
            targets = MacroTargets(path, 1)
            actual = targets.history(indices).numpy()
            baseline_weights = targets.chunk(indices)[:, 0, -1].numpy()
            weighted = MacroTargets(path, 1, recovery_weight=3)
            recovery_weights = weighted.chunk(indices)[:, 0, -1].numpy()

        np.testing.assert_array_equal(actual[0], before[0])
        np.testing.assert_array_equal(actual[1, 0], before[0, 1])
        np.testing.assert_allclose(actual[1, 1, 2:8], 0.15)
        np.testing.assert_array_equal(actual[2], before[1])
        np.testing.assert_allclose(recovery_weights, baseline_weights * [3, 3, 1])
