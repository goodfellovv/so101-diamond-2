from itertools import permutations
from types import SimpleNamespace

import torch
from lerobot.utils.constants import OBS_STATE

from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.modeling_diamond_act import DiamondACTPolicy
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.waypoint_labels import TaskPhase


def geometry(probability, *, training, active_query=None):
    config = SimpleNamespace(
        active_target_teacher_probability=probability,
        use_joint_history=False,
        use_pose_memory=False,
        use_motion_history=False,
    )
    classes = CUBE_COUNT + 1
    logits = torch.zeros(2, classes + len(TaskPhase))
    logits[0, 0] = 2.0
    logits[1, CUBE_COUNT] = 2.0
    logits.requires_grad_()
    policy = SimpleNamespace(
        config=config, training=training, active_target=lambda _: logits, goal_geometry=None
    )
    poses = torch.arange(2 * CUBE_COUNT * POSE_SIZE, dtype=torch.float32)
    poses = poses.reshape(2, CUBE_COUNT, POSE_SIZE)
    features, _ = DiamondACTPolicy._geometry(
        policy, {OBS_STATE: torch.zeros(2, 6)}, poses, active_query=active_query
    )
    start = CUBE_COUNT * POSE_SIZE
    target = features[:, start : start + POSE_SIZE]
    selection = features[:, start + POSE_SIZE : start + POSE_SIZE + classes]
    return poses, logits, target, selection


def test_default_selection_is_soft_and_hard_inference_uses_predictions():
    poses, logits, target, selection = geometry(None, training=False)
    expected = logits[:, : CUBE_COUNT + 1].softmax(dim=1)
    torch.testing.assert_close(selection, expected)
    torch.testing.assert_close(target, (expected[:, :CUBE_COUNT, None] * poses).sum(1))

    poses, _, target, selection = geometry(1.0, training=False, active_query=torch.tensor([2, 1]))
    torch.testing.assert_close(selection.argmax(1), torch.tensor([0, CUBE_COUNT]))
    torch.testing.assert_close(target[0], poses[0, 0])
    torch.testing.assert_close(target[1], torch.zeros_like(target[1]))


def test_teacher_can_supply_the_selection_and_act_updates_its_logits():
    query = torch.tensor([2, 1])
    poses, logits, target, selection = geometry(1.0, training=True, active_query=query)
    torch.testing.assert_close(selection.argmax(1), query)
    torch.testing.assert_close(target, poses[torch.arange(2), query])

    gradient = torch.autograd.grad(target.sum(), logits)[0]
    assert gradient[:, : CUBE_COUNT + 1].abs().sum() > 0


def test_teacher_body_ids_are_matched_to_rgb_pose_queries():
    labels = torch.arange(2 * CUBE_COUNT * POSE_SIZE, dtype=torch.float32)
    labels = labels.reshape(2, CUBE_COUNT, POSE_SIZE)
    poses = labels[:, [2, 0, 3, 1]]
    assignments = torch.tensor(list(permutations(range(CUBE_COUNT))))
    policy = SimpleNamespace(pose_encoder=SimpleNamespace(assignments=assignments))
    active = torch.tensor([[1, TaskPhase.PICK], [-1, TaskPhase.COMPRESS]])

    query, phase = DiamondACTPolicy._match_active_target(policy, poses, labels, active)

    torch.testing.assert_close(query, torch.tensor([3, CUBE_COUNT]))
    torch.testing.assert_close(phase, active[:, 1])
