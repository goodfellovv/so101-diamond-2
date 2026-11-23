"""CPU tests of the train-only placement selector and both loss owners."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools/runpod"))
    return (
        importlib.import_module("index_retained_stage_progress"),
        importlib.import_module("fit_retained_stage_progress"),
    )


def test_selector_requires_old_slot_identity_and_first_fifteen_stable_ticks(tools):
    index, _ = tools
    n = 84
    states = np.full((n, 4), -1, dtype=np.int8)
    # Three independent PLACE segments. The middle one moves the previous cube,
    # even though the occupied-slot count later looks correct again.
    states[:28, 0] = 0
    states[10:28, 1] = 1
    states[28:56, 0] = 0
    states[32:34, 0] = 3
    states[38:56, 1] = 1
    states[56:, 0], states[56:, 1] = 0, 2
    states[66:, 2] = 1
    starts = np.array([0, 6, 10, 28, 34, 38, 56, 60, 66])
    ends = np.r_[starts[1:], n]
    ep = np.repeat(np.arange(3), 3)
    phase = np.repeat([[1, index.TaskPhase.PLACE]], n, axis=0).astype(np.int8)
    labels, events = index.select_commands(
        starts,
        ends,
        ep,
        phase,
        states,
        [(1, "grid", "a"), (2, "grid", "b"), (3, "continuous", "c")],
    )
    np.testing.assert_array_equal(labels, [2, 2, 0, 0, 0, 0, 3, 3, 0])
    assert [(row["family"], row["stage"], row["first_staged"]) for row in events] == [
        (1, 2, 10),
        (3, 3, 66),
    ]
    assert json.loads(json.dumps(events)) == events
    states[80, 2] = -1
    labels, _ = index.select_commands(
        starts,
        ends,
        ep,
        phase,
        states,
        [(1, "grid", "a"), (2, "grid", "b"), (3, "continuous", "c")],
    )
    np.testing.assert_array_equal(labels, [2, 2, 0, 0, 0, 0, 0, 0, 0])


def test_staged_assignment_does_not_equate_nearby_wrong_yaw_with_placed(tools):
    index, _ = tools
    poses = np.zeros((2, 4, 9), dtype=np.float32)
    yaw = index.GOAL_YAW
    poses[..., :3] = (
        np.c_[index.STAGING_CENTERS, np.full(4, index.HALF_CUBE)] - index.POSITION_ORIGIN_M
    ) / index.POSITION_SCALE_M
    poses[..., 3], poses[..., 4] = np.cos(yaw), np.sin(yaw)
    poses[..., 6], poses[..., 7] = -np.sin(yaw), np.cos(yaw)
    poses[1, 1, 3:9] = [1, 0, 0, 0, 1, 0]
    np.testing.assert_array_equal(index.staging_assignments(poses), [[0, 1, 2, 3], [0, -1, 2, 3]])


def test_native_expert_loss_and_anchor_do_not_share_rows(tools):
    _, fit = tools
    from lerobot.utils.constants import OBS_STATE

    from so101_diamond.macro_targets import MACRO_TARGET, RETAINED_STAGE_PROGRESS
    from so101_diamond.modeling_diamond_act import DiamondACTPolicy

    class Anchors:
        def resolve(self, output, *_arguments, **_kwargs):
            return output[..., :20], output[..., 20 : fit.COMMAND_ROWS], None, None

        def nearest(self, xy, *_arguments):
            return torch.zeros(xy.shape[:-1], dtype=torch.long)

    head = nn.Linear(3, fit.COMMAND_ROWS + fit.JOINT_TARGET_SIZE)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    objective = fit.RetainedObjective(head)
    with torch.no_grad():
        head.weight[8] = torch.tensor([0.5, 2.0, 200.0])
    state = torch.eye(3).unsqueeze(0)
    policy = SimpleNamespace(
        model=lambda _: (head(state), None),
        motion_anchors=Anchors(),
        pinch_kinematics=lambda _: (None, None),
        _staging_bias=lambda _: None,
        grasp_frame=None,
        turn_frame=None,
        desired_staging_anchor_bias=None,
        _retained_progress_objective=objective,
        config=SimpleNamespace(
            image_features=(),
            use_phase_motion_heads=False,
            use_joint_target_head=True,
            use_repair_pickup_cue=False,
            use_world_cardinal_placement_yaw=False,
            use_held_placement_yaw_anchor=False,
        ),
    )
    targets = torch.zeros(1, 3, 21)
    targets[0, :, 1] = 1
    targets[0, :, 8] = torch.tensor([2.0, 900.0, 9000.0])
    targets[0, :, -1] = torch.tensor([0.25, 0.1, 0.0])
    loss, stats = DiamondACTPolicy._motion_loss(
        policy,
        {
            OBS_STATE: state,
            MACRO_TARGET: targets,
            RETAINED_STAGE_PROGRESS: torch.tensor([[2, 0, 3]], dtype=torch.uint8),
        },
        None,
    )
    expected_expert = 1 + np.log(2) + 0.15 * np.log(fit.COMMAND_ROWS - 20)
    expected_anchor = 2 / len(fit.LEARNED_ROWS)
    assert stats["retained_expert_loss"] == pytest.approx(expected_expert)
    assert stats["retained_expert_unweighted_loss"] == pytest.approx(expected_expert)
    assert stats["retained_q_anchor_loss"] == pytest.approx(expected_anchor)
    assert stats["retained_q_anchor_unweighted_loss"] == pytest.approx(expected_anchor)
    assert stats["retained_q_rows"] == stats["retained_expert_stage2_rows"] == 1
    assert stats["retained_q_mass"] == pytest.approx(0.1)
    assert stats["retained_expert_stage2_mass"] == pytest.approx(0.25)
    assert stats["retained_expert_stage3_rows"] == 0
    assert loss.item() == pytest.approx(expected_expert + expected_anchor)
    loss.backward()
    assert head.weight.grad[8, 0].item() == pytest.approx(-2 / 3)
    assert head.weight.grad[8, 1].item() == pytest.approx(1 / len(fit.LEARNED_ROWS))
    assert torch.count_nonzero(head.weight.grad[:, 2]).item() == 0
    assert all("retained_q" not in key for key in head.state_dict())


def test_only_active_rows_can_change_and_checkpoints_check_buffers(tools, tmp_path):
    _, fit = tools
    from safetensors.torch import save_file

    policy = nn.Module()
    policy.config = SimpleNamespace(
        use_motion_macros=True,
        use_motion_history=True,
        use_spatial_motions=True,
        use_joint_target_head=True,
        use_learned_query_boundaries=True,
        use_grasp_frame_anchor=True,
    )
    policy.motion_anchors = object()
    policy.model = nn.Module()
    policy.model.backbone = nn.BatchNorm1d(3)
    policy.model.decoder = nn.Dropout(0.5)
    head = nn.Linear(3, fit.COMMAND_ROWS + fit.JOINT_TARGET_SIZE)
    policy.model.action_head = head
    reference = tmp_path / "reference.safetensors"
    candidate = tmp_path / "candidate.safetensors"
    save_file(policy.state_dict(), reference)

    fit.freeze_native_q(policy)
    policy.train()
    assert not policy.training
    assert head.training
    assert not policy.model.backbone.training
    assert not policy.model.decoder.training
    head(torch.ones(1, 3)).sum().backward()
    assert torch.where(head.bias.grad != 0)[0].tolist() == list(fit.LEARNED_ROWS)
    with torch.no_grad():
        head.bias[fit.LEARNED_ROWS[0]] += 1
    save_file(policy.state_dict(), candidate)
    fit.check_weights(reference, candidate)

    policy.model.backbone.running_mean[0] = 1
    save_file(policy.state_dict(), candidate)
    with pytest.raises(ValueError, match="running_mean"):
        fit.check_weights(reference, candidate)
