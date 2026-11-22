from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import mujoco
import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_targets import MACRO_TARGET
from so101_diamond.processor_diamond_act import _use_training_labels
from so101_diamond.sim import DiamondSim


class MotionTargetTest(TestCase):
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
        from so101_diamond.macro_targets import MacroTargets
        from so101_diamond.motion_context import HISTORY_WIDTH

        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.npz"
            params = np.zeros((3, 13))
            params[0, :6] = 0.15
            before = np.zeros((2, 2, HISTORY_WIDTH), dtype=np.float32)
            before[..., -1] = 1
            before[:, :, 2] = [[0.1, 0.2], [0.3, 0.4]]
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
            actual = MacroTargets(path, 1).history(torch.tensor([0, 1, 2])).numpy()

        np.testing.assert_array_equal(actual[0], before[0])
        np.testing.assert_array_equal(actual[1, 0], before[0, 1])
        np.testing.assert_allclose(actual[1, 1, 2:8], 0.15)
        np.testing.assert_array_equal(actual[2], before[1])

    def test_learned_fallback_supervises_angles_without_changing_spatial_history(self):
        from so101_diamond.macro_targets import MacroTargets

        joints = np.array([0.1, -0.6, 1.0, 0.7, -0.3, 0.43])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fallback.npz"
            params = np.zeros((2, 13))
            params[:, :6] = joints
            np.savez(
                path,
                start=[0, 5],
                stop=[5, 10],
                episode_index=[0, 0],
                kind=[0, 0],
                steps=[3, 3],
                settle=[2, 2],
                params=params,
            )
            spatial = MacroTargets(path, 1, spatial=True)
            learned = MacroTargets(path, 1, spatial=True, joint_fallback=True)
            frames = torch.tensor([0, 5])
            np.testing.assert_array_equal(spatial.chunk(frames).numpy()[0, 0, 3:8], np.zeros(5))
            np.testing.assert_allclose(learned.chunk(frames).numpy()[0, 0, 3:8], joints[:5])
            np.testing.assert_array_equal(
                learned.history(frames).numpy(), spatial.history(frames).numpy()
            )
