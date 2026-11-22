import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation

from scripts.init_turn_head import extend_head
from so101_diamond.expert import gripper_frame
from so101_diamond.macro_targets import TURN_MOTION_ROLE, MacroTargets
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE, MOTION_ROLE_INDEX
from so101_diamond.scene import TURN_XY
from so101_diamond.turn_frame import TURN_FRAME_CLASSES, TurnFrameAnchor
from so101_diamond.waypoint_labels import TaskPhase

SHOULDER_XY = np.array([0.0388353, 0.0])


class TurnFrameTest(TestCase):
    def test_hits_all_six_directed_teacher_frames_and_rejects_out_of_family(self):
        model = TurnFrameAnchor(SHOULDER_XY)
        direction = TURN_XY - SHOULDER_XY
        radial = np.r_[direction / np.linalg.norm(direction), 0]
        tangent = np.cross([0, 0, 1], radial)
        references = []
        for sign in (-1, 1):
            upright = gripper_frame(sign * tangent)
            references.extend(
                (
                    upright,
                    Rotation.from_rotvec(-np.pi / 4 * tangent) * upright,
                    gripper_frame(sign * tangent, -radial),
                )
            )
        matrices = torch.tensor(
            np.stack([r.as_matrix().T for r in references]), dtype=torch.float32
        )
        torch.testing.assert_close(model.frames, matrices)

        target = torch.zeros(1, 9, MOTION_OUTPUT_SIZE)
        target[..., 8:10] = model.center
        target[0, :6, 11:17] = matrices[:, :2].flatten(-2)
        target[0, 6, 11:17] = target[0, 0, 11:17]
        target[0, 7, 11:17] = target[0, 0, 11:17]
        target[0, 7, 8] += 0.4
        extra = (Rotation.from_rotvec(-np.pi / 8 * tangent) * references[0]).as_matrix().T
        target[0, 8, 11:17] = torch.tensor(extra[:2].flatten())
        turn = torch.ones(1, 9, dtype=torch.bool)
        turn[0, 6] = False
        torch.testing.assert_close(
            model.labels(target, turn), torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0, 0]])
        )

    def test_free_and_outside_station_untouched_and_snap_changes_frame_only(self):
        model = TurnFrameAnchor(SHOULDER_XY)
        commands = torch.arange(3 * MOTION_OUTPUT_SIZE, dtype=torch.float32).reshape(1, 3, -1)
        commands[0, :2, 8:10] = model.center
        logits = torch.zeros(1, 3, TURN_FRAME_CLASSES)
        logits[0, :, 1] = 3
        logits[0, 1, 0] = 4
        output = model(commands, logits)
        self.assertTrue(torch.equal(output[0, 1:], commands[0, 1:]))
        self.assertTrue(torch.equal(output[..., :11], commands[..., :11]))
        self.assertTrue(torch.equal(output[..., 17:], commands[..., 17:]))
        torch.testing.assert_close(output[0, 0, 11:17], model.frames[0, :2].flatten())

    def test_residual_recovers_exact_fk_frame_in_the_world_rotation_convention(self):
        model = TurnFrameAnchor(SHOULDER_XY)
        rotvec = np.array([0.073, -0.065, 0.104])
        delta = Rotation.from_rotvec(rotvec).as_matrix()
        target_frame = delta @ model.frames[4].numpy().T
        target = torch.zeros(1, 1, MOTION_OUTPUT_SIZE)
        target[..., 8:10] = model.center
        target[..., 11:17] = torch.tensor(target_frame.T[:2].flatten())
        classes = model.labels(target, torch.ones(1, 1, dtype=torch.bool))
        self.assertEqual(classes.item(), 5)
        residual = model.residual_targets(target, classes)
        expected = rotvec * np.sin(np.linalg.norm(rotvec)) / np.linalg.norm(rotvec)
        torch.testing.assert_close(residual[0, 0], torch.tensor(expected, dtype=torch.float32))

        commands = target.clone()
        commands[..., 11:17] = 0
        logits = torch.nn.functional.one_hot(classes, TURN_FRAME_CLASSES).float()
        result = model(commands, logits, residual)
        torch.testing.assert_close(result, target, atol=1e-6, rtol=1e-6)

    def test_residual_caps_rotation_and_preserves_free_and_away_outputs(self):
        model = TurnFrameAnchor(SHOULDER_XY)
        commands = torch.arange(3 * MOTION_OUTPUT_SIZE, dtype=torch.float32).reshape(1, 3, -1)
        commands[0, :2, 8:10] = model.center
        logits = torch.zeros(1, 3, TURN_FRAME_CLASSES)
        logits[0, [0, 2], 1] = 1
        residual = torch.zeros(1, 3, 3)
        zero_residual = model(commands, logits, residual)
        torch.testing.assert_close(zero_residual, model(commands, logits))
        residual[..., 1] = -999
        bounded = model(commands, logits, residual)
        expected = (
            Rotation.from_euler("y", -25, degrees=True).as_matrix() @ model.frames[0].numpy().T
        )
        torch.testing.assert_close(
            bounded[0, 0, 11:17], torch.tensor(expected.T[:2].flatten(), dtype=torch.float32)
        )
        self.assertTrue(torch.equal(bounded[:, 1:], commands[:, 1:]))

    def test_warmstart_copies_existing_rows_and_initializes_the_missing_outputs(self):
        with TemporaryDirectory() as directory:
            for has_turn, width in ((False, 35), (True, 187)):
                with self.subTest(has_turn=has_turn):
                    source = Path(directory) / f"source-{width}"
                    destination = Path(directory) / f"target-{width}"
                    source.mkdir()
                    config = {"use_spatial_motions": True, "use_turn_frame_anchor": has_turn}
                    (source / "config.json").write_text(json.dumps(config))
                    weight = torch.arange(width * 4, dtype=torch.float32).reshape(width, 4)
                    bias = torch.arange(width, dtype=torch.float32)
                    save_file(
                        {"model.action_head.weight": weight, "model.action_head.bias": bias},
                        source / "model.safetensors",
                    )
                    extend_head(source, destination, residual=True)

                    updated = load_file(destination / "model.safetensors")
                    out_w = updated["model.action_head.weight"]
                    out_b = updated["model.action_head.bias"]
                    torch.testing.assert_close(out_w[:width], weight)
                    torch.testing.assert_close(out_b[:width], bias)
                    extra = [0.0] * 3 if has_turn else [0.0] + [-4.0] * 6 + [0.0] * 3
                    torch.testing.assert_close(out_w[width:], torch.zeros(len(extra), 4))
                    torch.testing.assert_close(out_b[width:], torch.tensor(extra))
                    settings = json.loads((destination / "config.json").read_text())
                    self.assertTrue(settings["use_turn_frame_anchor"])
                    self.assertTrue(settings["use_turn_frame_residual"])

    def test_macro_start_turn_label_excludes_nested_pick_and_stays_out_of_history(self):
        model = TurnFrameAnchor(SHOULDER_XY)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macros.npz"
            params = np.zeros((2, 13))
            params[:, :3] = [*TURN_XY, 0.078]
            params[:, 3:12] = model.frames[0].numpy().T.flatten()
            params[:, 12] = 0.15
            np.savez(
                path,
                start=[0, 2],
                stop=[2, 4],
                episode_index=[0, 0],
                kind=[1, 1],
                steps=[2, 2],
                settle=[0, 0],
                params=params,
            )
            phase = np.array(
                [[0, TaskPhase.TURN], [0, TaskPhase.PICK], [0, TaskPhase.PICK], [0, TaskPhase.TURN]]
            )
            options = dict(spatial=True, query_boundaries=False, active_phases=phase)
            turn_targets = MacroTargets(path, 2, **options, turn_frame_anchor=True)
            baseline = MacroTargets(path, 2, **options)
            chunk = turn_targets.chunk(torch.tensor([0]))
            roles = chunk[..., MOTION_ROLE_INDEX].long()
            torch.testing.assert_close(
                model.labels(chunk, roles == TURN_MOTION_ROLE), torch.tensor([[1, 0]])
            )
            torch.testing.assert_close(
                baseline.chunk(torch.tensor([0]))[..., MOTION_ROLE_INDEX], torch.zeros(1, 2)
            )
            history = turn_targets.history(torch.tensor([2]))
            torch.testing.assert_close(history[..., MOTION_ROLE_INDEX], torch.zeros(1, 2))
