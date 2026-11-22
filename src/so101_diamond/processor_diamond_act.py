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
from .macro_targets import MACRO_COMMAND_MULTIPLIER, MACRO_JOINT_TARGET, MACRO_TARGET, MacroTargets
from .motion_context import MOTION_HISTORY
from .pose_memory import POSE_HISTORY, read_sidecar
from .scene import CUBE_COUNT
from .slot_labels import SLOT_LABEL, read_slot_labels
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
    active_slots=None,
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
            active_slots,
            pose_memory,
            motion_targets,
        )
    ):
        indices = batch["index"].reshape(-1).to(device="cpu", dtype=torch.long)
        if active_slots is not None:
            slots, bounds = active_slots
            episode = torch.searchsorted(bounds[1:], indices, right=True)
            recorded_episode = batch["episode_index"].reshape(-1).cpu()
            recorded_frame = batch["frame_index"].reshape(-1).cpu()
            if (
                torch.any((indices < 0) | (indices >= len(slots)))
                or not torch.equal(episode, recorded_episode)
                or not torch.equal(indices - bounds[episode], recorded_frame)
            ):
                raise ValueError("Active slot labels do not match the recorded episode frames")
            transition[TransitionKey.COMPLEMENTARY_DATA][SLOT_LABEL] = slots[indices]
        if motion_targets is not None:
            target, multiplier, joints = motion_targets.supervision(indices)
            complementary = transition[TransitionKey.COMPLEMENTARY_DATA]
            complementary[MACRO_TARGET] = target
            if multiplier is not None:
                complementary[MACRO_COMMAND_MULTIPLIER] = multiplier
            if joints is not None:
                complementary[MACRO_JOINT_TARGET] = joints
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
    active_slots = None
    if slot_path := getattr(config, "active_slot_labels_path", None):
        if active_phases is None:
            raise ValueError("Active slot labels require aligned active phase labels")
        slots, bounds = read_slot_labels(slot_path, active_phases.numpy())
        active_slots = torch.from_numpy(slots), torch.from_numpy(bounds)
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
    if motion_phase_weights is not None and (
        config.motion_labels_path is None or active_phases is None
    ):
        raise ValueError("Motion phase weights require motion and active phase label files")
    if config.motion_labels_path is not None:
        query_boundaries = getattr(config, "use_learned_query_boundaries", False)
        grasp_frame_anchor = getattr(config, "use_grasp_frame_anchor", False)
        phase_motion_heads = getattr(config, "use_phase_motion_heads", False)
        placement_yaw_anchor = getattr(config, "use_held_placement_yaw_anchor", False)
        turn_frame_anchor = getattr(config, "use_turn_frame_anchor", False)
        motion_phases = None
        if (
            query_boundaries
            or grasp_frame_anchor
            or phase_motion_heads
            or placement_yaw_anchor
            or turn_frame_anchor
            or motion_phase_weights is not None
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
            geometry_boundary_labels_path=getattr(config, "geometry_boundary_labels_path", None),
            grasp_frame_anchor=grasp_frame_anchor,
            phase_motion_heads=phase_motion_heads,
            placement_yaw_anchor=placement_yaw_anchor,
            turn_frame_anchor=turn_frame_anchor,
            joint_fallback=getattr(config, "use_joint_target_head", False),
            recovery_weight=getattr(config, "recovery_macro_weight", 1.0),
            motion_phase_weights=motion_phase_weights,
        )
        if any(
            feature is not None and len(feature) != len(motion_targets)
            for feature in (labels, history, active_phases)
        ):
            raise ValueError("Motion labels must cover the same dataset as other sidecars")
    preprocessor.to_transition = partial(
        _batch_with_training_labels,
        waypoint_labels=labels,
        joint_history=history,
        active_phases=active_phases,
        active_slots=active_slots,
        pose_memory=pose_memory,
        motion_targets=motion_targets,
        motion_history=config.use_motion_history,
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
