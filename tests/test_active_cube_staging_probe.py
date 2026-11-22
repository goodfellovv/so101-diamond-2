from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import NormalizationMode
from lerobot.processor import NormalizerProcessorStep
from lerobot.utils.constants import OBS_STATE
from scipy.spatial.transform import Rotation

from scripts.probe_active_cube_staging import _ActiveCubeProbe, _validate_primary, run
from so101_diamond import macro_rollout
from so101_diamond.cube_labels import encode_cube_poses
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE
from so101_diamond.waypoint_labels import TaskPhase

CLEAR_PINCH = np.array([0.22, 0.0, 0.08])


def _scene(*, layout="partial"):
    positions = np.column_stack((STAGING_CENTERS, np.full(CUBE_COUNT, HALF_CUBE)))
    errors = np.zeros(CUBE_COUNT)
    if layout != "full":
        positions[[1, 3], 0] = 0.153
    if layout == "native_full":
        positions[[1, 3], :2] = STAGING_CENTERS[[1, 3]]
        errors[-1] = np.deg2rad(22)
    if layout == "duplicate":
        positions[1, :2] = positions[0, :2] + [0.002, 0.002]
    if layout == "held":
        positions[1] = CLEAR_PINCH
    if layout == "tilted":
        errors[0] = np.deg2rad(16)
    yaw = GOAL_YAW + errors
    frames = Rotation.from_rotvec(yaw[:, None] * [0, 0, 1]).as_matrix()
    encoded = encode_cube_poses(positions, frames).reshape(1, CUBE_COUNT, -1)
    return torch.from_numpy(encoded)


def _inputs(*, phase=TaskPhase.PICK, top=0, jaw=0.33):
    logits = torch.arange(CUBE_COUNT + 1 + len(TaskPhase), dtype=torch.float32)[None]
    logits[0, top] = 10
    logits[0, CUBE_COUNT + 1 + phase] = 20
    joints = torch.tensor([[0.2, -0.4, 0.8, -0.5, 0.9, jaw]])
    return logits, joints


def _fk(pinch=CLEAR_PINCH):
    def forward(joints):
        assert joints.shape == (1, 6)
        return joints.new_tensor(pinch)[None], None

    return forward


@pytest.mark.parametrize("phase", [TaskPhase.PICK, TaskPhase.STAGE])
def test_masks_only_staged_logits_when_active_cube_is_already_staged(phase):
    logits, joints = _inputs(phase=phase)
    probe = _ActiveCubeProbe(staged_yaw_tolerance_deg=30)
    output = probe.gate(logits, _scene(), joints, _fk())
    assert torch.isneginf(output[0, [0, 2]]).all()
    assert torch.equal(output[0, [1, 3]], logits[0, [1, 3]])
    assert torch.equal(output[0, CUBE_COUNT:], logits[0, CUBE_COUNT:])
    assert logits.isfinite().all()
    assert probe.activations == 1 and probe.masked_logits == 2


@pytest.mark.parametrize(
    ("layout", "phase", "top", "jaw", "pinch"),
    [
        ("partial", TaskPhase.PLACE, 0, 0.33, CLEAR_PINCH),
        ("partial", TaskPhase.PICK, 1, 0.33, CLEAR_PINCH),
        ("partial", TaskPhase.PICK, CUBE_COUNT, 0.33, CLEAR_PINCH),
        ("partial", TaskPhase.PICK, 0, 0.27, CLEAR_PINCH),
        ("partial", TaskPhase.PICK, 0, 0.33, [0.22, 0.0, 0.05]),
        ("held", TaskPhase.PICK, 0, 0.33, CLEAR_PINCH),
        ("duplicate", TaskPhase.PICK, 0, 0.33, CLEAR_PINCH),
        ("tilted", TaskPhase.PICK, 0, 0.33, CLEAR_PINCH),
        ("full", TaskPhase.PICK, 0, 0.33, CLEAR_PINCH),
        ("native_full", TaskPhase.PICK, 0, 0.33, CLEAR_PINCH),
    ],
)
def test_keeps_logits_outside_the_gate(layout, phase, top, jaw, pinch):
    logits, joints = _inputs(phase=phase, top=top, jaw=jaw)
    probe = _ActiveCubeProbe(staged_yaw_tolerance_deg=30)
    assert probe.gate(logits, _scene(layout=layout), joints, _fk(pinch)) is logits
    assert probe.activations == 0


def test_nonfinite_pose_preserves_logits():
    logits, joints = _inputs()
    poses = _scene()
    poses[0, -1, 1] = torch.nan
    assert _ActiveCubeProbe(30).gate(logits, poses, joints, _fk()) is logits


class _Actor:
    def __init__(self):
        self.active_target = torch.nn.Identity()
        self.pinch_kinematics = _fk()
        self.config = SimpleNamespace(
            robot_state_feature=SimpleNamespace(shape=(6,)),
            normalization_mapping={"STATE": NormalizationMode.IDENTITY},
        )

    def _geometry(self, batch, poses):
        return self.active_target(batch["logits"])


def _normalizer(mode=NormalizationMode.IDENTITY):
    return SimpleNamespace(steps=[NormalizerProcessorStep(features={}, norm_map={"STATE": mode})])


def test_requires_native_radians_from_saved_normalizer():
    with pytest.raises(ValueError, match="raw SO-101 joint positions in radians"):
        _validate_primary(_Actor(), _normalizer(NormalizationMode.MEAN_STD))


def test_runs_native_eval_once_and_only_hooks_first_primary(monkeypatch):
    loaded = []

    def load(checkpoint, device):
        actor = _Actor()
        loaded.append(actor)
        return actor, _normalizer(), None

    def evaluate():
        logits, joints = _inputs()
        batch = {OBS_STATE: joints, "logits": logits}
        for _ in range(2):
            macro_rollout._load_act("same", "cpu")
        primary, specialist = loaded
        assert not torch.equal(primary._geometry(batch, _scene()), logits)
        assert specialist._geometry(batch, _scene()) is logits
        assert not primary.active_target._forward_hooks
        return {"overall": {"successes": 0}}

    reports = []
    monkeypatch.setattr(macro_rollout, "_load_act", load)
    monkeypatch.setattr(macro_rollout, "evaluate_macro", evaluate)
    monkeypatch.setattr(
        macro_rollout, "run_cli", lambda args: reports.append(macro_rollout.evaluate_macro())
    )

    run(SimpleNamespace(checkpoint="same", staged_yaw_tolerance_deg=30))
    assert reports == [
        {
            "overall": {"successes": 0},
            "active_cube_staging_probe": {"gate_activations": 1, "masked_logits": 2},
        }
    ]
    assert macro_rollout.evaluate_macro is evaluate
    assert "_geometry" not in vars(loaded[0])
