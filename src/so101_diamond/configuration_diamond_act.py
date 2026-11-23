"""LeRobot registration for ACT with cube-pose supervision."""

import math
from dataclasses import dataclass

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig

from .waypoint_labels import TaskPhase


@PreTrainedConfig.register_subclass("diamond_act")
@dataclass
class DiamondACTConfig(ACTConfig):
    pose_loss_weight: float = 0.75
    pose_encoder_init: str | None = None
    pose_encoder: str = "coarse"
    dense_held_pose_loss_weight: float = 0.0
    dense_single_held_peak: bool = False
    imagenet_rgb: bool = False
    # Radians per model output unit, in the order of the dataset's joints.
    # The SO-101 preset uses about 0.15 seconds of nominal arm motion per unit.
    residual_action_scale: list[float] | None = None
    action_modes: int = 1
    mode_loss_weight: float = 0.15
    waypoint_loss_weight: float = 0.0
    waypoint_labels_path: str | None = None
    pinch_loss_weight: float = 0.0
    active_target_loss_weight: float = 0.0
    active_phase_labels_path: str | None = None
    active_target_teacher_probability: float | None = None
    use_joint_history: bool = False
    joint_history_path: str | None = None
    use_motion_macros: bool = False
    use_motion_history: bool = False
    use_spatial_motions: bool = False
    use_desired_staging_slot: bool = False
    desired_staging_slot_path: str | None = None
    desired_staging_anchor_loss_weight: float = 0.0
    use_learned_staging_goal: bool = False
    staging_goal_labels_path: str | None = None
    staging_goal_loss_weight: float = 0.5
    staging_goal_anchor_scale: float = 4.0
    staging_goal_confidence: float = 0.75
    use_joint_target_head: bool = False
    use_goal_geometry: bool = False
    use_compression_anchors: bool = False
    use_held_placement_anchors: bool = False
    use_held_placement_yaw_anchor: bool = False
    held_placement_yaw_from_endpoint: bool = False
    use_world_cardinal_placement_yaw: bool = False
    use_learned_query_boundaries: bool = False
    use_grasp_frame_anchor: bool = False
    use_turn_frame_anchor: bool = False
    use_turn_frame_residual: bool = False
    use_phase_motion_heads: bool = False
    motion_labels_path: str | None = None
    recovery_macro_weight: float = 1.0
    motion_phase_weights: list[float] | None = None
    held_replan_boundary_weight: float = 1.0
    use_pose_memory: bool = False
    pose_memory_path: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.pose_loss_weight <= 0:
            raise ValueError("pose_loss_weight must be positive")
        if self.pose_encoder not in ("coarse", "calibrated", "dense"):
            raise ValueError("pose_encoder must be coarse, calibrated or dense")
        if not 0 <= self.dense_held_pose_loss_weight < math.inf:
            raise ValueError("dense_held_pose_loss_weight must be nonnegative and finite")
        if self.dense_held_pose_loss_weight and self.pose_encoder != "dense":
            raise ValueError("Held pose supervision requires the dense pose encoder")
        if self.dense_single_held_peak and self.pose_encoder != "dense":
            raise ValueError("Single held peak suppression requires the dense pose encoder")
        if self.pose_encoder == "dense" and self.normalization_mapping.get("STATE") != (
            NormalizationMode.IDENTITY
        ):
            raise ValueError("Dense pose encoding requires joint positions in radians")
        if self.imagenet_rgb and self.normalization_mapping.get("VISUAL") != (
            NormalizationMode.MEAN_STD
        ):
            raise ValueError("ImageNet RGB requires MEAN_STD visual normalization")

        if self.action_modes < 1:
            raise ValueError("action_modes must be positive")
        if self.action_modes > 1:
            if self.temporal_ensemble_coeff is not None:
                raise ValueError("Action modes require chunk execution without temporal ensembling")
            if not 0 < self.mode_loss_weight < math.inf:
                raise ValueError("mode_loss_weight must be positive and finite")

        if not 0 <= self.waypoint_loss_weight < math.inf:
            raise ValueError("waypoint_loss_weight must be nonnegative and finite")
        if self.waypoint_loss_weight and (
            self.residual_action_scale is None or self.action_modes != 1 or self.use_vae
        ):
            raise ValueError("Waypoint supervision requires residual actions, one mode and no VAE")

        if not 0 <= self.pinch_loss_weight < math.inf:
            raise ValueError("pinch_loss_weight must be nonnegative and finite")
        if not 0 <= self.active_target_loss_weight < math.inf:
            raise ValueError("active_target_loss_weight must be nonnegative and finite")
        if self.active_target_teacher_probability is not None and (
            not self.active_target_loss_weight
            or not 0 <= self.active_target_teacher_probability <= 1
        ):
            raise ValueError(
                "Hard active targets require target supervision and a probability in [0, 1]"
            )
        if self.pinch_loss_weight and not self.waypoint_loss_weight:
            raise ValueError("Pinch supervision requires the waypoint action head")
        if self.use_joint_history and self.residual_action_scale is None:
            raise ValueError("Joint history requires a scale for joint changes")
        if self.joint_history_path and not self.use_joint_history:
            raise ValueError("joint_history_path requires use_joint_history")

        if self.use_spatial_motions and not self.use_motion_macros:
            raise ValueError("Spatial motions require a motion chunk policy")
        if self.use_desired_staging_slot and not self.use_spatial_motions:
            raise ValueError("A desired staging slot requires spatial motions")
        if not 0 <= self.desired_staging_anchor_loss_weight < math.inf:
            raise ValueError("Desired staging anchor loss weight must be finite and nonnegative")
        if self.desired_staging_anchor_loss_weight and not self.use_desired_staging_slot:
            raise ValueError("Desired staging anchor supervision requires explicit slots")
        if self.desired_staging_slot_path and (
            not self.use_desired_staging_slot or not self.motion_labels_path
        ):
            raise ValueError("Desired slot labels require slot conditioning and motion labels")
        if self.use_learned_staging_goal and (
            not self.use_spatial_motions
            or self.use_desired_staging_slot
            or self.normalization_mapping.get("STATE") != NormalizationMode.IDENTITY
        ):
            raise ValueError("Learned staging goals require spatial ACT and measured joints")
        if self.staging_goal_labels_path and (
            not self.use_learned_staging_goal or not self.motion_labels_path
        ):
            raise ValueError("Staging goal labels require the learned goal head and motion labels")
        if not 0 < self.staging_goal_loss_weight < math.inf:
            raise ValueError("Staging goal loss weight must be positive and finite")
        if not 0 <= self.staging_goal_anchor_scale < math.inf:
            raise ValueError("Staging goal anchor scale must be finite and nonnegative")
        if not 0 < self.staging_goal_confidence <= 1:
            raise ValueError("Staging goal confidence must be in (0, 1]")
        if self.use_joint_target_head and not self.use_spatial_motions:
            raise ValueError("Joint target fallback requires spatial motions")
        if self.use_goal_geometry and not self.use_spatial_motions:
            raise ValueError("Goal geometry requires spatial motions")
        if self.use_compression_anchors and not self.use_spatial_motions:
            raise ValueError("Compression anchors require spatial motions")
        if self.use_held_placement_anchors and not self.use_spatial_motions:
            raise ValueError("Held placement anchors require spatial motions")
        if self.use_held_placement_yaw_anchor and not self.use_held_placement_anchors:
            raise ValueError("Placement yaw requires held placement anchors")
        if self.held_placement_yaw_from_endpoint and not self.use_held_placement_yaw_anchor:
            raise ValueError("Endpoint placement yaw requires a held placement yaw anchor")
        if self.use_world_cardinal_placement_yaw and (
            not self.use_spatial_motions or self.use_held_placement_yaw_anchor
        ):
            raise ValueError("World cardinal yaw needs spatial motions without held-relative yaw")
        if self.use_learned_query_boundaries and not self.use_spatial_motions:
            raise ValueError("Learned query boundaries require spatial motions")
        if self.use_grasp_frame_anchor and not self.use_spatial_motions:
            raise ValueError("Grasp frame anchoring requires spatial motions")
        if self.use_turn_frame_anchor and not self.use_spatial_motions:
            raise ValueError("Turn frame anchors require spatial motions")
        if self.use_turn_frame_residual and not self.use_turn_frame_anchor:
            raise ValueError("Turn frame residuals require turn frame anchors")
        if self.use_phase_motion_heads and not self.use_spatial_motions:
            raise ValueError("Phase motion heads require spatial motions")
        if self.use_motion_history and not self.use_motion_macros:
            raise ValueError("Motion history requires a motion chunk policy")
        if self.motion_labels_path and not self.use_motion_macros:
            raise ValueError("motion_labels_path requires use_motion_macros")
        if not 0 < self.recovery_macro_weight < math.inf:
            raise ValueError("Recovery motion weight must be positive and finite")
        if not 1 <= self.held_replan_boundary_weight < math.inf:
            raise ValueError("Held replan boundary weight must be finite and at least one")
        if self.held_replan_boundary_weight != 1 and not self.use_spatial_motions:
            raise ValueError("Held replan boundary weighting requires spatial motions")
        if self.motion_phase_weights is not None:
            if not self.use_motion_macros:
                raise ValueError("motion_phase_weights requires use_motion_macros")
            if (
                len(self.motion_phase_weights) != len(TaskPhase)
                or any(not 0 <= weight < math.inf for weight in self.motion_phase_weights)
                or not any(self.motion_phase_weights)
            ):
                raise ValueError(
                    "motion_phase_weights needs one finite nonnegative weight per TaskPhase "
                    "and at least one positive weight"
                )
        if self.use_motion_macros and (
            self.waypoint_loss_weight
            or self.residual_action_scale is None
            or self.action_modes != 1
            or self.use_vae
            or self.use_pose_memory
            or self.temporal_ensemble_coeff is not None
        ):
            raise ValueError(
                "Motion macros require a single macro head and variable-duration execution"
            )
        if self.pose_memory_path and not self.use_pose_memory:
            raise ValueError("pose_memory_path requires use_pose_memory")
        if self.use_pose_memory:
            if (
                self.pose_encoder not in ("calibrated", "dense")
                or not self.imagenet_rgb
                or (self.normalization_mapping.get("STATE") != NormalizationMode.IDENTITY)
            ):
                raise ValueError(
                    "Pose memory requires calibrated or dense RGB poses and raw joints"
                )
            period = 1 if self.temporal_ensemble_coeff is not None else self.n_action_steps
            if period < 1 or 8 % period:
                raise ValueError("Pose memory requires an observation period dividing eight frames")

        if self.residual_action_scale is not None:
            if not self.residual_action_scale or any(
                scale <= 0 or not math.isfinite(scale) for scale in self.residual_action_scale
            ):
                raise ValueError("residual_action_scale must contain positive finite radians")
            if any(
                self.normalization_mapping.get(feature) != NormalizationMode.IDENTITY
                for feature in ("STATE", "ACTION")
            ):
                raise ValueError("Residual actions require IDENTITY state and action normalization")

    def validate_features(self) -> None:
        super().validate_features()
        if self.residual_action_scale is not None:
            action, state = self.action_feature, self.robot_state_feature
            shape = (len(self.residual_action_scale),)
            if (
                action is None
                or state is None
                or tuple(action.shape) != shape
                or tuple(state.shape) != shape
            ):
                raise ValueError("Residual actions require one scale per state and action joint")
