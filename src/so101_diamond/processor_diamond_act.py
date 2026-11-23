"""Carry training labels through the standard ACT processing pipeline."""

from functools import partial

import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import load_pretrained_policy_processors
from lerobot.processor.converters import batch_to_transition

from .cube_labels import CUBE_POSE
from .joint_history import HISTORY_AGES, JOINT_HISTORY
from .macro_targets import (
    MACRO_COMMAND_MULTIPLIER,
    MACRO_JOINT_TARGET,
    MACRO_STAGING_APPROACH,
    MACRO_TARGET,
    MacroTargets,
)
from .motion_context import DESIRED_STAGING_SLOT, MOTION_HISTORY
from .pose_memory import POSE_HISTORY, read_sidecar
from .repair_pickup_cue import CUE_WIDTH, MACRO_PICKUP_APPROACH, REPAIR_PICKUP_CUE
from .scene import CUBE_COUNT
from .waypoint_labels import ACTIVE_PHASE_LABEL, WAYPOINT_LABEL, TaskPhase

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def _rgb_stats(config, dataset_stats):
    stats = dict(dataset_stats or {})
    for image in config.image_features:
        stats[image] = {"mean": RGB_MEAN, "std": RGB_STD}
    return stats


def _batch_with_training_labels(
    batch,
    waypoint_labels=None,
    joint_history=None,
    active_phases=None,
    pose_memory=None,
    motion_targets=None,
    motion_history=False,
    desired_slots=None,
    pickup_cues=None,
):
    transition = batch_to_transition(batch)
    if CUBE_POSE in batch:
        transition[TransitionKey.COMPLEMENTARY_DATA][CUBE_POSE] = batch[CUBE_POSE]
    if "index" in batch and any(
        labels is not None
        for labels in (
            waypoint_labels,
            joint_history,
            active_phases,
            pose_memory,
            motion_targets,
            desired_slots,
            pickup_cues,
        )
    ):
        indices = batch["index"].reshape(-1).to(device="cpu", dtype=torch.long)
        if desired_slots is not None:
            transition[TransitionKey.OBSERVATION][DESIRED_STAGING_SLOT] = desired_slots[indices]
        if motion_targets is not None:
            target, multiplier, joints = motion_targets.supervision(indices)
            complementary = transition[TransitionKey.COMPLEMENTARY_DATA]
            complementary[MACRO_TARGET] = target
            if pickup_cues is not None:
                frame_cues, pickup_macros = pickup_cues
                _, rows, valid = motion_targets._motion_rows(indices.numpy())
                complementary[MACRO_PICKUP_APPROACH] = torch.from_numpy(pickup_macros[rows] & valid)
                transition[TransitionKey.OBSERVATION][REPAIR_PICKUP_CUE] = frame_cues[indices]
            if multiplier is not None:
                complementary[MACRO_COMMAND_MULTIPLIER] = multiplier
            if joints is not None:
                complementary[MACRO_JOINT_TARGET] = joints
            if getattr(motion_targets, "goal_approaches", None) is not None:
                complementary[MACRO_STAGING_APPROACH] = motion_targets.goal_approach_targets(
                    indices
                )
            if motion_history:
                transition[TransitionKey.OBSERVATION][MOTION_HISTORY] = motion_targets.history(
                    indices
                )
        if waypoint_labels is not None:
            transition[TransitionKey.COMPLEMENTARY_DATA][WAYPOINT_LABEL] = waypoint_labels[indices]
        if active_phases is not None:
            transition[TransitionKey.COMPLEMENTARY_DATA][ACTIVE_PHASE_LABEL] = active_phases[
                indices
            ]
        if joint_history is not None:
            transition[TransitionKey.OBSERVATION][JOINT_HISTORY] = joint_history[indices]
        if pose_memory is not None:
            transition[TransitionKey.OBSERVATION][POSE_HISTORY] = pose_memory[indices]
    observation = transition[TransitionKey.OBSERVATION]
    history = observation.get(JOINT_HISTORY) if observation is not None else None
    if history is not None and history.ndim == 2:
        observation[JOINT_HISTORY] = history.unsqueeze(0)
    return transition


def _load_pickup_cues(path, motions, active_phases, desired_slots):
    with np.load(path, allow_pickle=False) as file:
        cues, stops, close, slots = (
            file[key] for key in ("cue", "episode_stops", "first_closed", "desired_slot")
        )
    expected = motions.stop[np.r_[motions.episode[1:] != motions.episode[:-1], True]]
    if stops.dtype.kind not in "iu" or not np.array_equal(stops, expected):
        raise ValueError("Pickup cue episodes differ from the motion sidecar")
    starts = np.r_[0, stops[:-1]]
    count = len(stops)
    if (
        cues.shape != (count, CUE_WIDTH)
        or cues.dtype != np.float32
        or not np.isfinite(cues).all()
        or not np.isin(cues[:, 3], (0, 1)).all()
        or np.any(cues[cues[:, 3] == 0] != 0)
        or close.dtype.kind not in "iu"
        or close.shape != (count,)
        or np.any((close < starts) | (close > stops))
        or slots.dtype != np.int8
        or not np.array_equal(slots, desired_slots[starts].numpy())
    ):
        raise ValueError("Invalid or misaligned first-frame pickup cues")
    frame_cues = np.zeros((len(motions), CUE_WIDTH), dtype=np.float32)
    for start, end, cue in zip(starts, close, cues, strict=True):
        frame_cues[start:end] = cue
    phases = active_phases.numpy()[motions.start]
    pickup = (phases[:, 0] >= 0) & (phases[:, 1] == TaskPhase.PICK)
    pickup &= motions.start < close[motions.episode]
    return torch.from_numpy(frame_cues), pickup


def _use_training_labels(preprocessor, config):
    labels = None
    if config.waypoint_labels_path is not None:
        array = np.load(config.waypoint_labels_path, allow_pickle=False)
        joints = config.action_feature.shape[0]
        if array.ndim != 2 or array.shape[1] != joints + 1 or array.dtype != np.float32:
            raise ValueError(
                "Waypoint labels must be a float32 array of joint targets and duration"
            )
        labels = torch.from_numpy(array)
    history = None
    if config.joint_history_path is not None:
        array = np.load(config.joint_history_path, allow_pickle=False)
        shape = (len(HISTORY_AGES), config.robot_state_feature.shape[0])
        if array.ndim != 3 or array.shape[1:] != shape or array.dtype != np.float32:
            raise ValueError("Joint history must be a float32 array of older joint observations")
        if labels is not None and len(array) != len(labels):
            raise ValueError("Joint history and waypoint labels must cover the same dataset")
        history = torch.from_numpy(array)
    active_phases = None
    if config.active_phase_labels_path is not None:
        array = np.load(config.active_phase_labels_path, allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != 2 or array.dtype != np.int8:
            raise ValueError("Active phase labels must contain int8 body and phase IDs")
        if any(feature is not None and len(array) != len(feature) for feature in (labels, history)):
            raise ValueError("Active phase labels must cover the same dataset as other sidecars")
        if (
            np.any(array[:, 0] < -1)
            or np.any(array[:, 0] >= CUBE_COUNT)
            or np.any(array[:, 1] < 0)
            or np.any(array[:, 1] >= len(TaskPhase))
        ):
            raise ValueError("Active phase labels contain an unknown body or phase ID")
        active_phases = torch.from_numpy(array)
    pose_memory = None
    if config.pose_memory_path is not None:
        pose_memory = read_sidecar(
            config.pose_memory_path, config.pose_encoder_init, config.pose_encoder
        )
        if any(
            feature is not None and len(pose_memory) != len(feature)
            for feature in (labels, history, active_phases)
        ):
            raise ValueError("Pose memory must cover the same dataset as other sidecars")
    motion_targets = None
    motion_phase_weights = getattr(config, "motion_phase_weights", None)
    held_replan_weight = getattr(config, "held_replan_boundary_weight", 1.0)
    if motion_phase_weights is not None and (
        config.motion_labels_path is None or active_phases is None
    ):
        raise ValueError("Motion phase weights require motion and active phase label files")
    if held_replan_weight != 1 and (config.motion_labels_path is None or active_phases is None):
        raise ValueError("Held replan weighting requires motion and active phase label files")
    if config.motion_labels_path is not None:
        track_goal_approaches = bool(getattr(config, "desired_staging_anchor_loss_weight", 0))
        query_boundaries = getattr(config, "use_learned_query_boundaries", False)
        grasp_frame_anchor = getattr(config, "use_grasp_frame_anchor", False)
        phase_motion_heads = getattr(config, "use_phase_motion_heads", False)
        placement_yaw_anchor = getattr(config, "use_held_placement_yaw_anchor", False) or getattr(
            config, "use_world_cardinal_placement_yaw", False
        )
        turn_frame_anchor = getattr(config, "use_turn_frame_anchor", False)
        motion_phases = None
        if (
            query_boundaries
            or grasp_frame_anchor
            or phase_motion_heads
            or placement_yaw_anchor
            or turn_frame_anchor
            or motion_phase_weights is not None
            or held_replan_weight != 1
            or track_goal_approaches
        ):
            if active_phases is None:
                raise ValueError("Spatial motion gates require aligned active phase labels")
            motion_phases = active_phases.numpy()
        motion_targets = MacroTargets(
            config.motion_labels_path,
            config.chunk_size,
            boundary_priority=config.use_motion_history,
            spatial=config.use_spatial_motions,
            active_phases=motion_phases,
            query_boundaries=query_boundaries,
            grasp_frame_anchor=grasp_frame_anchor,
            phase_motion_heads=phase_motion_heads,
            placement_yaw_anchor=placement_yaw_anchor,
            turn_frame_anchor=turn_frame_anchor,
            joint_fallback=getattr(config, "use_joint_target_head", False),
            recovery_weight=getattr(config, "recovery_macro_weight", 1.0),
            motion_phase_weights=motion_phase_weights,
            held_replan_boundary_weight=held_replan_weight,
            track_goal_approaches=track_goal_approaches,
        )
        if any(
            feature is not None and len(feature) != len(motion_targets)
            for feature in (labels, history, active_phases)
        ):
            raise ValueError("Motion labels must cover the same dataset as other sidecars")
    desired_slots = None
    if slot_path := getattr(config, "desired_staging_slot_path", None):
        if motion_targets is None:
            raise ValueError("Desired staging slot labels require motion labels")
        values = np.load(slot_path, allow_pickle=False)
        if (
            values.shape != (len(motion_targets),)
            or values.dtype != np.int8
            or np.any((values < 0) | (values >= CUBE_COUNT))
        ):
            raise ValueError("Expected one int8 desired staging slot in [0, 3] per recorded frame")
        episodes = motion_targets.episode
        episode_starts = motion_targets.start[1:][episodes[1:] != episodes[:-1]]
        changes = np.flatnonzero(values[1:] != values[:-1]) + 1
        if not np.isin(changes, episode_starts).all():
            raise ValueError("Desired staging slots must remain constant within each episode")
        desired_slots = torch.from_numpy(values)
    pickup_cues = None
    if pickup_path := getattr(config, "repair_pickup_cues_path", None):
        pickup_cues = _load_pickup_cues(pickup_path, motion_targets, active_phases, desired_slots)
    preprocessor.to_transition = partial(
        _batch_with_training_labels,
        waypoint_labels=labels,
        joint_history=history,
        active_phases=active_phases,
        pose_memory=pose_memory,
        motion_targets=motion_targets,
        motion_history=config.use_motion_history,
        desired_slots=desired_slots,
        pickup_cues=pickup_cues,
    )


def make_diamond_act_pre_post_processors(config, dataset_stats=None):
    if config.imagenet_rgb:
        dataset_stats = _rgb_stats(config, dataset_stats)
    preprocessor, postprocessor = make_act_pre_post_processors(config, dataset_stats)
    _use_training_labels(preprocessor, config)
    return preprocessor, postprocessor


def make_diamond_act_pre_post_processors_from_pretrained(
    *,
    config,
    pretrained_path,
    revision,
    preprocessor_overrides,
    postprocessor_overrides,
    preprocessor_config_filename,
    postprocessor_config_filename,
    **_,
):
    # Resuming or evaluating keeps saved statistics unless a caller supplies new ones.
    normalizer = (preprocessor_overrides or {}).get("normalizer_processor", {})
    if config.imagenet_rgb and normalizer.get("stats") is not None:
        preprocessor_overrides = {
            **preprocessor_overrides,
            "normalizer_processor": {
                **normalizer,
                "stats": _rgb_stats(config, normalizer["stats"]),
            },
        }
    preprocessor, postprocessor = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    _use_training_labels(preprocessor, config)
    return preprocessor, postprocessor
