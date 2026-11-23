"""Condition LeRobot ACT on cube poses inferred by a neural network."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import permutations

import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_pose import CalibratedCubePoseEncoder
from .configuration_diamond_act import DiamondACTConfig
from .cube_labels import CUBE_POSE, POSE_SIZE
from .dense_pose import DenseCubePoseEncoder
from .goal_geometry import GoalGeometry
from .grasp_frame import GraspFrameAnchor
from .joint_history import HISTORY_AGES, JOINT_HISTORY
from .macro_targets import (
    MACRO_COMMAND_MULTIPLIER,
    MACRO_JOINT_TARGET,
    MACRO_STAGING_APPROACH,
    MACRO_TARGET,
    MOTION_ROLE_COUNT,
    RETAINED_STAGE_PROGRESS,
    TURN_MOTION_ROLE,
)
from .motion_anchors import MotionAnchors
from .motion_context import (
    DESIRED_STAGING_SLOT,
    GRASP_FRAME_INDEX,
    HISTORY_COUNT,
    HISTORY_WIDTH,
    JOINT_TARGET_SIZE,
    MOTION_HISTORY,
    MOTION_OUTPUT_SIZE,
    MOTION_ROLE_INDEX,
    PLACEMENT_YAW_GATE_INDEX,
    PLACEMENT_YAW_RESIDUAL_INDEX,
    QUERY_BOUNDARY_INDEX,
)
from .pinch_kinematics import PinchKinematics
from .placement_yaw import apply_placement_yaw, placement_yaw_losses
from .pose_memory import POSE_AGES, POSE_HISTORY, PoseMemory
from .repair_pickup_cue import (
    CUE_WIDTH,
    MACRO_PICKUP_APPROACH,
    PICKUP_OUTPUTS,
    REPAIR_PICKUP_CUE,
    PickupCueProjection,
    apply_pickup_cue,
    pickup_cue_loss,
    pickup_features,
)
from .scene import CAMERAS, CUBE_COUNT
from .turn_frame import (
    TURN_FRAME_CLASSES,
    TURN_FRAME_RESIDUAL_SIZE,
    TurnFrameAnchor,
    split_turn_outputs,
)
from .waypoint_labels import ACTIVE_PHASE_LABEL, WAYPOINT_LABEL, TaskPhase
from .world_cardinal_yaw import (
    WORLD_YAW_OUTPUTS,
    WorldCardinalYawHead,
    apply_world_cardinal_yaw,
    world_cardinal_yaw_loss,
)

DESIRED_ANCHOR_LOGIT_SCALE = 16.0


class CubePoseEncoder(nn.Module):
    """Decode one pose per cube from camera pixels and joint feedback."""

    def __init__(self, joints: int, cameras: int):
        super().__init__()
        width = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, width, 3, stride=2, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.pixel_position = nn.Linear(2, width)
        self.camera_position = nn.Parameter(torch.randn(cameras, width) * 0.02)
        self.joint_embedding = nn.Linear(joints, width)
        self.queries = nn.Parameter(torch.randn(CUBE_COUNT, width) * 0.1)
        self.decoder = nn.TransformerDecoderLayer(width, 4, 2 * width, 0.0, batch_first=True)
        self.readout = nn.Linear(width, POSE_SIZE)
        self.register_buffer(
            "assignments", torch.tensor(list(permutations(range(CUBE_COUNT)))), persistent=False
        )

    def forward(self, cameras: list[Tensor], joints: Tensor) -> Tensor:
        pictures = torch.stack(cameras, dim=1).flatten(0, 1)
        return self.readout(self.decode(pictures, joints, len(cameras)))

    def decode(self, pictures: Tensor, joints: Tensor, views: int) -> Tensor:
        batch = len(joints)
        feature_map = self.stem(pictures)
        width, rows, cols = feature_map.shape[1:]
        tokens = feature_map.flatten(2).transpose(1, 2).reshape(batch, views, rows * cols, width)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, rows, device=feature_map.device, dtype=feature_map.dtype),
            torch.linspace(-1, 1, cols, device=feature_map.device, dtype=feature_map.dtype),
            indexing="ij",
        )
        grid = self.pixel_position(torch.stack((x, y), dim=-1).reshape(-1, 2))
        tokens = tokens + grid[None, None] + self.camera_position[None, :, None].to(tokens)
        queries = self.queries[None] + self.joint_embedding(joints)[:, None]
        return self.decoder(queries, tokens.flatten(1, 2))

    def predict_with_loss(
        self, cameras: list[Tensor], joints: Tensor, labels: Tensor
    ) -> tuple[Tensor, Tensor]:
        poses = self(cameras, joints)
        return poses, self.loss(poses, labels)

    def load_init(self, weights: dict[str, Tensor]) -> None:
        self.load_state_dict(weights, strict=True)

    def loss(self, prediction: Tensor, pose_labels: Tensor) -> Tensor:
        # The cubes are visually identical. Compare the set under all 4! assignments.
        labels = pose_labels.reshape(-1, CUBE_COUNT, POSE_SIZE)[:, self.assignments]
        errors = F.smooth_l1_loss(
            prediction[:, None].expand_as(labels), labels, beta=0.1, reduction="none"
        )
        costs = 5 * errors[..., :3].mean((-1, -2)) + errors[..., 3:].mean((-1, -2))
        return costs.min(dim=1).values.mean()


def make_pose_encoder(
    scheme: str,
    joints: int,
    camera_count: int,
    *,
    dense_held_pose_loss_weight: float = 0.0,
    dense_single_held_peak: bool = False,
) -> CubePoseEncoder | CalibratedCubePoseEncoder | DenseCubePoseEncoder:
    if scheme == "coarse":
        return CubePoseEncoder(joints, camera_count)
    if camera_count != len(CAMERAS):
        raise ValueError("Projected pose encoders require both fixed RGB cameras")
    if scheme == "calibrated":
        return CalibratedCubePoseEncoder(CubePoseEncoder(joints, camera_count))
    if scheme == "dense":
        return DenseCubePoseEncoder(
            joints,
            held_pose_loss_weight=dense_held_pose_loss_weight,
            single_held_peak=dense_single_held_peak,
        )
    raise ValueError(f"Unknown pose encoder {scheme!r}")


def _select_phase_motion(
    output: Tensor, teacher_roles: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    motions = output[..., :-MOTION_ROLE_COUNT].unflatten(-1, (MOTION_ROLE_COUNT, -1))
    logits = output[..., -MOTION_ROLE_COUNT:]
    roles = logits.argmax(-1) if teacher_roles is None else teacher_roles
    indices = roles[..., None, None].expand(*roles.shape, 1, motions.shape[-1])
    return motions.gather(-2, indices).squeeze(-2), logits


class DiamondACTPolicy(ACTPolicy):
    config_class = DiamondACTConfig
    name = "diamond_act"

    def __init__(self, config: DiamondACTConfig, **kwargs):
        if config.robot_state_feature is None or not config.image_features:
            raise ValueError("Diamond ACT requires robot joint positions and RGB images")
        if config.env_state_feature is not None:
            raise ValueError("Diamond ACT computes its own geometry from the camera observations")
        geometry_size = CUBE_COUNT * POSE_SIZE
        if config.use_joint_history:
            geometry_size += len(HISTORY_AGES) * config.robot_state_feature.shape[0]
        if config.use_pose_memory:
            geometry_size += len(POSE_AGES) * CUBE_COUNT * POSE_SIZE
        if config.use_motion_history:
            geometry_size += HISTORY_COUNT * HISTORY_WIDTH
        target_input_size = geometry_size + config.robot_state_feature.shape[0]
        target_logits = CUBE_COUNT + 1 + len(TaskPhase)
        if config.active_target_loss_weight:
            geometry_size += POSE_SIZE + target_logits
        if config.use_goal_geometry:
            geometry_size += GoalGeometry.output_size
        geometry_feature = PolicyFeature(FeatureType.ENV, (geometry_size,))
        model_config = replace(
            config, input_features={**config.input_features, OBS_ENV_STATE: geometry_feature}
        )
        super().__init__(model_config, **kwargs)
        if config.action_modes > 1:
            head = self.model.action_head
            self.model.action_head = nn.Linear(
                head.in_features, config.action_modes * (head.out_features + 1)
            )
        if config.waypoint_loss_weight:
            head = self.model.action_head
            self.model.action_head = nn.Linear(head.in_features, 2 * head.out_features + 1)
        if config.use_motion_macros:
            head = self.model.action_head
            output_size = MOTION_OUTPUT_SIZE
            if config.use_spatial_motions:
                output_size += MotionAnchors.anchor_count
            if config.use_compression_anchors:
                output_size += MotionAnchors.compression_anchor_count
            if config.use_held_placement_anchors:
                output_size += MotionAnchors.held_placement_anchor_count
            if config.use_phase_motion_heads:
                output_size = MOTION_ROLE_COUNT * (output_size + 1)
            if config.use_turn_frame_anchor:
                output_size += TURN_FRAME_CLASSES
            if config.use_turn_frame_residual:
                output_size += TURN_FRAME_RESIDUAL_SIZE
            if config.use_joint_target_head:
                output_size += JOINT_TARGET_SIZE
            if config.use_world_cardinal_placement_yaw:
                self.model.action_head = WorldCardinalYawHead(
                    head.in_features, output_size + WORLD_YAW_OUTPUTS
                )
            else:
                self.model.action_head = nn.Linear(head.in_features, output_size)
            if config.use_repair_pickup_cue:
                self.model.action_head = PickupCueProjection(self.model.action_head)
        # The internal ACT gets a learned geometry token. The saved config declares real inputs.
        self.config = replace(
            config,
            pose_encoder_init=None,
            waypoint_labels_path=None,
            joint_history_path=None,
            active_phase_labels_path=None,
            motion_labels_path=None,
            desired_staging_slot_path=None,
            repair_pickup_cues_path=None,
            motion_phase_weights=None,
            held_replan_boundary_weight=1.0,
            pose_memory_path=None,
        )
        scale = config.residual_action_scale
        self.register_buffer(
            "residual_action_scale",
            torch.tensor(scale, dtype=torch.float32) if scale is not None else None,
            persistent=False,
        )
        self.pose_camera_keys = tuple(config.image_features)
        if config.pose_encoder in ("calibrated", "dense"):
            self.pose_camera_keys = tuple(f"observation.images.{name}" for name in CAMERAS)
            if set(config.image_features) != set(self.pose_camera_keys):
                raise ValueError("Projected pose encoders require overhead and oblique RGB")
        self.pose_encoder = make_pose_encoder(
            config.pose_encoder,
            config.robot_state_feature.shape[0],
            len(self.pose_camera_keys),
            dense_held_pose_loss_weight=config.dense_held_pose_loss_weight,
            dense_single_held_peak=config.dense_single_held_peak,
        )
        self.pinch_kinematics = (
            PinchKinematics() if config.pinch_loss_weight or config.use_motion_macros else None
        )
        self.motion_anchors = None
        if config.use_spatial_motions:
            self.motion_anchors = MotionAnchors(
                use_compression_anchors=config.use_compression_anchors,
                use_held_placement_anchors=config.use_held_placement_anchors,
            )
        self.grasp_frame = GraspFrameAnchor() if config.use_grasp_frame_anchor else None
        self.turn_frame = (
            TurnFrameAnchor(self.pinch_kinematics.shoulder_xy)
            if config.use_turn_frame_anchor
            else None
        )
        self.goal_geometry = GoalGeometry() if config.use_goal_geometry else None
        self.active_target = None
        if config.active_target_loss_weight:
            self.active_target = nn.Sequential(
                nn.Linear(target_input_size, 128), nn.SiLU(), nn.Linear(128, target_logits)
            )
        if config.pose_encoder_init and config.pretrained_path is None:
            self.pose_encoder.load_init(load_file(config.pose_encoder_init))
        if config.use_pose_memory or config.freeze_pose_and_target:
            self.pose_encoder.eval().requires_grad_(False)
        if config.freeze_pose_and_target and self.active_target is not None:
            self.active_target.eval().requires_grad_(False)
        self._pose_memory = None
        if config.use_pose_memory:
            period = 1 if config.temporal_ensemble_coeff is not None else config.n_action_steps
            self._pose_memory = PoseMemory(period)
        self.desired_staging_slot_embedding = None
        if config.use_desired_staging_slot:
            self.desired_staging_slot_embedding = nn.Embedding(CUBE_COUNT, geometry_size)
            nn.init.zeros_(self.desired_staging_slot_embedding.weight)
        self.desired_staging_anchor_bias = None
        if config.desired_staging_anchor_loss_weight:
            self.desired_staging_anchor_bias = nn.Embedding(CUBE_COUNT, CUBE_COUNT)
            nn.init.zeros_(self.desired_staging_anchor_bias.weight)
        self.repair_pickup_geometry = None
        if config.use_repair_pickup_cue:
            self.repair_pickup_geometry = nn.Linear(CUE_WIDTH, geometry_size, bias=False)
            nn.init.zeros_(self.repair_pickup_geometry.weight)

    def get_optim_params(self):
        groups = super().get_optim_params()
        if self.repair_pickup_geometry is not None:
            modules = (self.repair_pickup_geometry, self.model.action_head.pickup)
            params = [p for module in modules for p in module.parameters() if p.requires_grad]
            if params:
                ids = {id(p) for p in params}
                for group in groups:
                    group["params"] = [p for p in group["params"] if id(p) not in ids]
                groups.append({"params": params, "lr": self.config.repair_pickup_cue_lr})
        return groups

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.use_pose_memory or self.config.freeze_pose_and_target:
            self.pose_encoder.eval()
        if self.config.freeze_pose_and_target and self.active_target is not None:
            self.active_target.eval()
        return self

    def reset(self):
        super().reset()
        memory = getattr(self, "_pose_memory", None)
        if memory is not None:
            memory.reset()

    def _pose_precision(self, batch: dict[str, Tensor]):
        if self.config.use_pose_memory:
            return torch.autocast(device_type=batch[OBS_STATE].device.type, enabled=False)
        return nullcontext()

    def _estimate_poses(self, batch: dict[str, Tensor]) -> Tensor:
        with self._pose_precision(batch):
            return self.pose_encoder(
                [batch[key] for key in self.pose_camera_keys], batch[OBS_STATE]
            )

    def _geometry(
        self, batch: dict[str, Tensor], poses: Tensor, *, active_query: Tensor | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        geometry = poses.flatten(1)
        if self.config.use_joint_history:
            if JOINT_HISTORY not in batch:
                raise ValueError("Joint history is required for this checkpoint")
            delta = batch[JOINT_HISTORY] - batch[OBS_STATE].unsqueeze(1)
            geometry = torch.cat((geometry, (delta / self.residual_action_scale).flatten(1)), dim=1)
        if self.config.use_pose_memory:
            if POSE_HISTORY not in batch:
                raise ValueError("Pose memory training requires a matching pose_memory_path")
            geometry = torch.cat((geometry, batch[POSE_HISTORY].flatten(1)), dim=1)
        if self.config.use_motion_history:
            if MOTION_HISTORY not in batch:
                raise ValueError("This policy requires its executed motion history")
            commands = batch[MOTION_HISTORY]
            if self.training:
                values = commands[..., 2:-1]
                values = values + 0.035 * torch.randn_like(values) * commands[..., -1:]
                if self.grasp_frame is not None:
                    values[..., GRASP_FRAME_INDEX - 2] = 0
                if self.config.use_phase_motion_heads or self.turn_frame is not None:
                    values[..., MOTION_ROLE_INDEX - 2] = 0
                if self.config.use_held_placement_yaw_anchor:
                    values[..., PLACEMENT_YAW_GATE_INDEX - 2 : PLACEMENT_YAW_RESIDUAL_INDEX - 1] = 0
                commands = torch.cat((commands[..., :2], values, commands[..., -1:]), dim=-1)
            geometry = torch.cat((geometry, commands.flatten(1)), dim=1)
        target_logits = None
        if self.active_target is not None:
            logits = self.active_target(torch.cat((geometry, batch[OBS_STATE]), dim=1))
            cubes, phases = logits.split((CUBE_COUNT + 1, len(TaskPhase)), dim=1)
            selection = cubes.softmax(dim=1)
            probability = self.config.active_target_teacher_probability
            if probability is not None:
                query = cubes.argmax(dim=1)
                if self.training and active_query is not None and probability:
                    teach = torch.rand(query.shape, device=query.device) < probability
                    query = torch.where(teach, active_query, query)
                hard = F.one_hot(query, num_classes=CUBE_COUNT + 1).to(selection.dtype)
                # Use a discrete context and pass action gradients through the soft selection.
                selection = hard + (selection - selection.detach()) if self.training else hard
            target = (poses * selection[:, :CUBE_COUNT, None]).sum(dim=1)
            geometry = torch.cat((geometry, target, selection, phases.softmax(dim=1)), dim=1)
            target_logits = cubes, phases
        if self.goal_geometry is not None:
            pinch, _ = self.pinch_kinematics(batch[OBS_STATE])
            geometry = torch.cat((geometry, self.goal_geometry(poses, pinch)), dim=1)
        if getattr(self.config, "use_desired_staging_slot", False):
            slots = batch.get(DESIRED_STAGING_SLOT)
            if (
                slots is None
                or slots.shape != (len(geometry),)
                or slots.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                or torch.any((slots < 0) | (slots >= CUBE_COUNT))
            ):
                raise ValueError("Expected one integer desired staging slot in [0, 3] per example")
            embedding = self.desired_staging_slot_embedding(slots.long())
            geometry = geometry + embedding.to(geometry.dtype)
        if getattr(self.config, "use_repair_pickup_cue", False):
            cue = pickup_features(batch.get(REPAIR_PICKUP_CUE), batch[OBS_STATE])
            geometry = geometry + self.repair_pickup_geometry(cue).to(geometry.dtype)
        return geometry, target_logits

    @torch.no_grad()
    def _match_active_target(
        self, poses: Tensor, labels: Tensor, active: Tensor
    ) -> tuple[Tensor, Tensor]:
        # Sidecar ids refer to original bodies. Pose queries have no fixed body identity.
        assignments = self.pose_encoder.assignments
        alternatives = labels.reshape(-1, CUBE_COUNT, POSE_SIZE)[:, assignments, :3]
        distances = (poses[:, None, :, :3] - alternatives).square().sum((-1, -2))
        matched = assignments[distances.argmin(dim=1)]
        active_ids, phase_ids = active.long().unbind(dim=1)
        query = (matched == active_ids[:, None]).long().argmax(dim=1)
        return torch.where(active_ids >= 0, query, CUBE_COUNT), phase_ids

    @staticmethod
    def _active_target_loss(
        labels: tuple[Tensor, Tensor], logits: tuple[Tensor, Tensor]
    ) -> tuple[Tensor, dict]:
        query, phase_ids = labels
        cube_logits, phase_logits = logits
        loss = F.cross_entropy(cube_logits, query) + F.cross_entropy(phase_logits, phase_ids)
        return loss, {
            "active_target_loss": loss.detach().item(),
            "active_cube_accuracy": (cube_logits.argmax(dim=1) == query).float().mean().item(),
            "active_phase_accuracy": (phase_logits.argmax(dim=1) == phase_ids)
            .float()
            .mean()
            .item(),
        }

    def _unpack_modes(self, output: Tensor) -> tuple[Tensor, Tensor]:
        modes = self.config.action_modes
        chunks = output[..., :-modes].unflatten(-1, (modes, -1)).transpose(1, 2)
        # The first decoder token scores the entire mode through decoder self-attention.
        return chunks, output[:, 0, -modes:]

    def _mode_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        output, (mu, log_variance) = self.model(
            {**batch, OBS_IMAGES: [batch[key] for key in self.config.image_features]}
        )
        chunks, logits = self._unpack_modes(output)
        valid = ~batch["action_is_pad"]
        errors = (chunks - batch[ACTION].unsqueeze(1)).abs()
        errors = errors.masked_fill(~valid[:, None, :, None], 0)
        valid_dims = valid.sum(dim=1, keepdim=True) * chunks.shape[-1]
        scores = errors.sum(dim=(2, 3)) / valid_dims.clamp_min(1)
        best_score, best_mode = scores.min(dim=1)
        has_target = valid_dims[:, 0] > 0
        count = has_target.sum().clamp_min(1)
        action_loss = (best_score * has_target).sum() / count
        mode_errors = F.cross_entropy(logits, best_mode, reduction="none")
        mode_loss = (mode_errors * has_target).sum() / count

        loss = action_loss + self.config.mode_loss_weight * mode_loss
        stats = {"l1_loss": action_loss.detach().item(), "mode_loss": mode_loss.detach().item()}
        if mu is not None and log_variance is not None:
            kld = (-0.5 * (1 + log_variance - mu.square() - log_variance.exp())).sum(-1).mean()
            loss = loss + self.config.kl_weight * kld
            stats["kld_loss"] = kld.detach().item()
        return loss, stats

    def _waypoint_chunk(self, output: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        joints = self.config.action_feature.shape[0]
        residuals = output[..., :joints]
        waypoint = output[:, 0, joints:-1]
        log_duration = output[:, 0, -1].float()
        # Zero remaining steps means the next command is already at the waypoint.
        commands_until_waypoint = log_duration.clamp(0, 6).exp()
        command = torch.arange(1, residuals.shape[1] + 1, device=residuals.device)
        progress = (command[None] / commands_until_waypoint[:, None]).clamp(max=1)
        return residuals + progress[..., None] * waypoint[:, None], waypoint, log_duration

    def _waypoint_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if WAYPOINT_LABEL not in batch:
            raise ValueError("Waypoint supervision requires aligned waypoint_labels_path")
        output, _ = self.model(
            {**batch, OBS_IMAGES: [batch[key] for key in self.config.image_features]}
        )
        actions, waypoint, log_duration = self._waypoint_chunk(output)
        valid = ~batch["action_is_pad"]
        errors = (actions - batch[ACTION]).abs().masked_fill(~valid[..., None], 0)
        action_loss = errors.sum() / (valid.sum() * actions.shape[-1]).clamp_min(1)

        labels = batch[WAYPOINT_LABEL]
        target = (labels[:, :-1] - batch[OBS_STATE]) / self.residual_action_scale
        waypoint_errors = (waypoint - target).abs().mean(dim=-1)
        duration_errors = (log_duration - labels[:, -1].log1p()).abs()
        has_target = valid.any(dim=-1)
        count = has_target.sum().clamp_min(1)
        waypoint_loss = waypoint_errors.masked_fill(~has_target, 0).sum() / count
        duration_loss = duration_errors.masked_fill(~has_target, 0).sum() / count
        loss = action_loss + self.config.waypoint_loss_weight * (
            waypoint_loss + 0.25 * duration_loss
        )
        stats = {
            "l1_loss": action_loss.detach().item(),
            "waypoint_loss": waypoint_loss.detach().item(),
            "waypoint_duration_loss": duration_loss.detach().item(),
        }
        if self.pinch_kinematics is not None:
            anchor = batch[OBS_STATE].unsqueeze(1)
            predicted = actions * self.residual_action_scale + anchor
            expert = batch[ACTION] * self.residual_action_scale + anchor
            pinch_loss = self.pinch_kinematics.loss(predicted, expert, valid)
            loss = loss + self.config.pinch_loss_weight * pinch_loss
            stats["pinch_loss"] = pinch_loss.detach().item()
        return loss, stats

    def _motion_loss(self, batch: dict[str, Tensor], poses: Tensor) -> tuple[Tensor, dict]:
        if MACRO_TARGET not in batch:
            raise ValueError("Motion supervision requires aligned motion_labels_path")
        output, _ = self.model(
            {**batch, OBS_IMAGES: [batch[key] for key in self.config.image_features]}
        )
        target = batch[MACRO_TARGET]
        weight = target[..., -1]
        progress = getattr(self, "_retained_progress_objective", None)
        if progress is not None:
            if MACRO_COMMAND_MULTIPLIER in batch:
                raise ValueError("Retained-stage supervision owns the command weights")
            weight, q_anchor_loss, progress_stats = progress(
                output, weight, batch[RETAINED_STAGE_PROGRESS]
            )
        count = weight.sum().clamp_min(1)
        command_weight, command_count = weight, count
        if progress is not None:
            positive_weight = weight.sum()
            command_count = torch.where(positive_weight > 0, positive_weight, 1.0)
        if MACRO_COMMAND_MULTIPLIER in batch:
            command_weight = weight * batch[MACRO_COMMAND_MULTIPLIER]
            command_count = command_weight.sum()
            command_count = torch.where(command_count > 0, command_count, 1.0)
        kind = target[..., :2].argmax(-1)
        joint = kind == 0
        cartesian = ~joint
        command = output.float()
        if self.config.use_repair_pickup_cue:
            command, pickup = command[..., :-PICKUP_OUTPUTS], command[..., -PICKUP_OUTPUTS:]
        if self.config.use_world_cardinal_placement_yaw:
            world_yaw = command[..., -WORLD_YAW_OUTPUTS:]
            command = command[..., :-WORLD_YAW_OUTPUTS]
        if self.config.use_joint_target_head:
            joint_targets = command[..., -JOINT_TARGET_SIZE:]
            command = command[..., :-JOINT_TARGET_SIZE]
        turn_residual = None
        if self.turn_frame is not None:
            command, turn_logits, turn_residual = split_turn_outputs(
                command, with_residual=self.config.use_turn_frame_residual
            )
            turn = target[..., MOTION_ROLE_INDEX].long() == TURN_MOTION_ROLE
        if self.config.use_phase_motion_heads:
            roles = target[..., MOTION_ROLE_INDEX].long()
            command, role_logits = _select_phase_motion(command, roles)
        raw_orientation = command[..., 11:17]
        anchor_loss = command.new_zeros(())
        goal_anchor_stats = {}
        placement_active = None
        if self.motion_anchors is not None:
            pinch, frame = self.pinch_kinematics(batch[OBS_STATE])
            command, scores, anchors, headings = self.motion_anchors.resolve(
                command, poses, pinch, pinch_frame=frame, staging_bias=self._staging_bias(batch)
            )
            nearest = self.motion_anchors.nearest(target[..., 8:10], anchors, scores)
            supported = None
            if self.desired_staging_anchor_bias is not None:
                approach = batch.get(MACRO_STAGING_APPROACH)
                if (
                    approach is None
                    or approach.shape != nearest.shape
                    or approach.dtype != torch.bool
                ):
                    raise ValueError("Goal anchors require aligned held approach supervision")
                stage = self.motion_anchors.staging_anchor_slice
                points = anchors[:, stage].detach().float()
                distance, closest = torch.cdist(target[..., 8:10].float(), points).min(-1)
                slots = batch[DESIRED_STAGING_SLOT].long()[:, None]
                # A local residual must be smaller than half the narrowest slot separation.
                radius = torch.pdist(points[0]).min() / 2
                supported = approach & (closest == slots) & (distance <= radius)
                nearest = torch.where(supported, stage.start + slots, nearest)
            ref = F.cross_entropy(scores.transpose(1, 2), nearest, reduction="none")
            anchor_loss = (ref * command_weight).sum() / command_count
            if supported is not None:
                goal_weight = command_weight * supported
                goal_count = goal_weight.sum()
                goal_count = torch.where(goal_count > 0, goal_count, 1.0)
                goal_loss = (ref * goal_weight).sum() / goal_count
                goal_anchor_stats = {
                    "desired_staging_anchor_loss": goal_loss.detach().item(),
                    "desired_staging_anchor_examples": (goal_weight > 0).sum().item(),
                    "desired_staging_anchor_accuracy": (
                        ((scores.argmax(-1) == nearest) * goal_weight).sum() / goal_count
                    ).item(),
                }
            if self.config.use_held_placement_yaw_anchor:
                gate_loss, residual_loss = placement_yaw_losses(command, target, anchors, headings)
                command, placement_active = apply_placement_yaw(
                    command,
                    scores,
                    headings,
                    endpoint_anchors=anchors
                    if self.config.held_placement_yaw_from_endpoint
                    else None,
                )
        if self.grasp_frame is not None:
            command, grasp_frame_target = self.grasp_frame(
                command, poses, target, suppress=placement_active
            )
        if self.turn_frame is not None and turn_residual is None:
            command = self.turn_frame(command, turn_logits)
        classification = F.cross_entropy(command[..., :2].transpose(1, 2), kind, reduction="none")
        errors = (command - target[..., :-1]).abs()
        center = errors[..., 8:11].mean(-1) * 2
        orientation = errors[..., 11:17].mean(-1)
        if turn_residual is not None:
            raw_error = (raw_orientation - target[..., 11:17]).abs().mean(-1)
            orientation = torch.where(turn, raw_error, orientation)
        pose_error = center + orientation
        if self.motion_anchors is not None:
            joint_motion = pose_error + 2 * errors[..., 2]
        else:
            joint_motion = (errors[..., 2:8] / self.residual_action_scale).mean(-1)
        joint_motion = joint_motion + 0.15 * errors[..., 17]
        cartesian_motion = pose_error + 0.10 * errors[..., 19]
        command_errors = (
            classification
            + joint_motion * joint
            + cartesian_motion * cartesian
            + 0.15 * errors[..., 18]
        )
        command_loss = (command_errors * command_weight).sum() / command_count
        if self.motion_anchors is not None:
            loss = command_loss + 0.15 * anchor_loss
            if supported is not None:
                loss = loss + self.config.desired_staging_anchor_loss_weight * goal_loss
        else:
            pinch_loss = self.pinch_kinematics.loss(
                command[..., 2:8], target[..., 2:8], joint & (weight > 0)
            )
            loss = command_loss + 0.25 * pinch_loss
        stats = {
            "motion_loss": command_loss.detach().item(),
            "motion_kind_accuracy": (
                ((command[..., :2].argmax(-1) == kind) * weight).sum() / count
            ).item(),
        }
        stats.update(goal_anchor_stats)
        if progress is not None:
            selected = weight > 0
            unweighted = ((command_errors + 0.15 * ref) * selected).sum()
            stats.update(progress_stats)
            stats["retained_expert_loss"] = loss.detach().item()
            stats["retained_expert_unweighted_loss"] = (
                unweighted / selected.sum().clamp_min(1)
            ).detach().item()
            return loss + q_anchor_loss, stats
        if self.config.use_repair_pickup_cue:
            if MACRO_PICKUP_APPROACH not in batch or REPAIR_PICKUP_CUE not in batch:
                raise ValueError("Pickup cue training requires the aligned cue sidecar")
            cue = pickup_features(batch[REPAIR_PICKUP_CUE], batch[OBS_STATE])
            cue_loss, cue_stats = pickup_cue_loss(
                pickup, target, batch[MACRO_PICKUP_APPROACH], cue, command_weight
            )
            loss = loss + cue_loss
            stats.update(cue_stats)
        if self.config.use_joint_target_head:
            expected_joints = batch.get(MACRO_JOINT_TARGET)
            if expected_joints is None or expected_joints.shape != joint_targets.shape:
                raise ValueError("Joint fallback supervision requires aligned joint targets")
            arm_scale = self.residual_action_scale[:JOINT_TARGET_SIZE]
            errors_rad = joint_targets - expected_joints
            joint_errors = F.smooth_l1_loss(
                joint_targets / arm_scale, expected_joints / arm_scale, beta=0.1, reduction="none"
            ).mean(-1)
            joint_weight = command_weight * joint
            joint_count = joint_weight.sum().clamp_min(1)
            joint_loss = (joint_errors * joint_weight).sum() / joint_count
            loss = loss + 0.5 * joint_loss
            stats["motion_joint_target_loss"] = joint_loss.detach().item()
            stats["motion_joint_target_mae_rad"] = (
                (errors_rad.abs().mean(-1) * joint_weight).sum() / joint_count
            ).detach().item()
        if self.config.use_phase_motion_heads:
            role_errors = F.cross_entropy(role_logits.transpose(1, 2), roles, reduction="none")
            role_loss = (role_errors * weight).sum() / count
            loss = loss + 0.25 * role_loss
            stats["motion_role_loss"] = role_loss.detach().item()
            stats["motion_role_accuracy"] = (
                ((role_logits.argmax(-1) == roles) * weight).sum() / count
            ).item()
        if self.turn_frame is not None:
            turn_target = self.turn_frame.labels(target, turn)
            turn_errors = F.cross_entropy(
                turn_logits.transpose(1, 2), turn_target, reduction="none"
            )
            turn_loss = (turn_errors * weight).sum() / count
            loss = loss + 0.25 * turn_loss
            stats["motion_turn_frame_loss"] = turn_loss.detach().item()
            if turn_residual is not None:
                residual_target = self.turn_frame.residual_targets(target, turn_target)
                residual_error = F.smooth_l1_loss(
                    turn_residual, residual_target, beta=0.035, reduction="none"
                ).mean(-1)
                residual_weight = weight * (turn_target != 0)
                turn_residual_loss = (
                    residual_error * residual_weight
                ).sum() / residual_weight.sum().clamp_min(1)
                loss = loss + turn_residual_loss
                stats["motion_turn_frame_residual_loss"] = turn_residual_loss.detach().item()
        if self.config.use_held_placement_yaw_anchor:
            loss = loss + 0.25 * (gate_loss + residual_loss)
            stats["motion_placement_yaw_gate_loss"] = gate_loss.detach().item()
            stats["motion_placement_yaw_residual_loss"] = residual_loss.detach().item()
        if self.config.use_world_cardinal_placement_yaw:
            gate, yaw, accuracy = world_cardinal_yaw_loss(world_yaw, target, command_weight)
            loss = loss + 0.25 * (gate + yaw)
            stats["motion_world_yaw_gate_loss"] = gate.detach().item()
            stats["motion_world_yaw_class_loss"] = yaw.detach().item()
            stats["motion_world_yaw_class_accuracy"] = accuracy.detach().item()
        if self.config.use_learned_query_boundaries:
            query_errors = F.binary_cross_entropy_with_logits(
                command[..., QUERY_BOUNDARY_INDEX],
                target[..., QUERY_BOUNDARY_INDEX],
                reduction="none",
            )
            boundary_loss = (query_errors * weight).sum() / count
            loss = loss + 0.25 * boundary_loss
            stats["motion_query_boundary_loss"] = boundary_loss.detach().item()
        if self.grasp_frame is not None:
            grasp_errors = F.binary_cross_entropy_with_logits(
                command[..., GRASP_FRAME_INDEX],
                grasp_frame_target,
                reduction="none",
            )
            grasp_loss = (grasp_errors * weight).sum() / count
            loss = loss + 0.25 * grasp_loss
            stats["motion_grasp_frame_loss"] = grasp_loss.detach().item()
        return loss, stats

    def _staging_bias(self, batch: dict[str, Tensor]) -> Tensor | None:
        if self.desired_staging_anchor_bias is None:
            return None
        slots = batch[DESIRED_STAGING_SLOT].long()
        return DESIRED_ANCHOR_LOGIT_SCALE * self.desired_staging_anchor_bias(slots)

    def predict_motion_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        output, _ = self.predict_motion_chunk_with_poses(batch)
        return output

    def predict_motion_chunk_with_poses(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Return motion predictions with the RGB pose estimates used to make them."""
        output, poses, _ = self.predict_motion_chunk_with_routing(batch)
        return output, poses

    @torch.no_grad()
    def predict_motion_chunk_with_routing(
        self, batch: dict[str, Tensor], *, with_joint_fallback: bool = False
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return motions, RGB poses, and phase logits, optionally appending joint targets."""
        if not self.config.use_motion_macros:
            raise ValueError("This checkpoint predicts direct joint commands")
        self.eval()
        poses = self._estimate_poses(batch)
        geometry, target_logits = self._geometry(batch, poses)
        output, _ = self.model(
            {
                **batch,
                OBS_ENV_STATE: geometry,
                OBS_IMAGES: [batch[key] for key in self.config.image_features],
            }
        )
        if self.config.use_repair_pickup_cue:
            output, pickup = output[..., :-PICKUP_OUTPUTS], output[..., -PICKUP_OUTPUTS:]
        if self.config.use_world_cardinal_placement_yaw:
            world_yaw = output[..., -WORLD_YAW_OUTPUTS:]
            output = output[..., :-WORLD_YAW_OUTPUTS]
        if self.config.use_joint_target_head:
            joint_targets = output[..., -JOINT_TARGET_SIZE:]
            output = output[..., :-JOINT_TARGET_SIZE]
        if self.turn_frame is not None:
            output, turn_logits, turn_residual = split_turn_outputs(
                output, with_residual=self.config.use_turn_frame_residual
            )
        if self.config.use_phase_motion_heads:
            output, _ = _select_phase_motion(output)
        placement_active = None
        if self.motion_anchors is not None:
            pinch, frame = self.pinch_kinematics(batch[OBS_STATE])
            output, scores, anchors, headings = self.motion_anchors.resolve(
                output, poses, pinch, pinch_frame=frame, staging_bias=self._staging_bias(batch)
            )
            if self.config.use_held_placement_yaw_anchor:
                output, placement_active = apply_placement_yaw(
                    output,
                    scores,
                    headings,
                    endpoint_anchors=anchors
                    if self.config.held_placement_yaw_from_endpoint
                    else None,
                )
        if self.config.use_world_cardinal_placement_yaw:
            output, placement_active = apply_world_cardinal_yaw(output, world_yaw)
        if self.grasp_frame is not None:
            output, _ = self.grasp_frame(output, poses, suppress=placement_active)
        if self.turn_frame is not None:
            # The station frame takes precedence over grasp and placement corrections.
            output = self.turn_frame(output, turn_logits, turn_residual)
        if self.config.use_repair_pickup_cue:
            cue = pickup_features(batch.get(REPAIR_PICKUP_CUE), batch[OBS_STATE])
            output = apply_pickup_cue(output, pickup, cue)
        if self.config.use_joint_target_head and with_joint_fallback:
            output = torch.cat((output, joint_targets), dim=-1)
        return output, poses, None if target_logits is None else target_logits[1]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if CUBE_POSE not in batch:
            raise ValueError(
                "Diamond ACT requires cube-pose labels. Record data with diamond collect."
            )
        if self.config.use_repair_pickup_cue and self.training and REPAIR_PICKUP_CUE in batch:
            cue = batch[REPAIR_PICKUP_CUE]
            drop = torch.rand(len(cue), device=cue.device) < self.config.repair_pickup_cue_dropout
            batch = {**batch, REPAIR_PICKUP_CUE: cue.masked_fill(drop[:, None], 0)}
        with self._pose_precision(batch):
            poses, pose_loss = self.pose_encoder.predict_with_loss(
                [batch[key] for key in self.pose_camera_keys], batch[OBS_STATE], batch[CUBE_POSE]
            )
        target_labels = None
        if self.active_target is not None:
            if ACTIVE_PHASE_LABEL not in batch:
                raise ValueError(
                    "Active-target supervision requires aligned active_phase_labels_path"
                )
            target_labels = self._match_active_target(
                poses, batch[CUBE_POSE], batch[ACTIVE_PHASE_LABEL]
            )
        geometry, target_logits = self._geometry(
            batch, poses, active_query=target_labels[0] if target_labels is not None else None
        )
        act_batch = {**batch, OBS_ENV_STATE: geometry}
        if self.residual_action_scale is not None:
            anchor = batch[OBS_STATE].unsqueeze(1)
            # All targets in the chunk are relative to the same observed joint state.
            act_batch[ACTION] = (batch[ACTION] - anchor) / self.residual_action_scale
        if self.config.use_motion_macros:
            action_loss, stats = self._motion_loss(act_batch, poses)
            if getattr(self, "_retained_progress_objective", None) is not None:
                return action_loss, stats
        elif self.config.waypoint_loss_weight:
            action_loss, stats = self._waypoint_loss(act_batch)
        elif self.config.action_modes > 1:
            action_loss, stats = self._mode_loss(act_batch)
        else:
            action_loss, stats = super().forward(act_batch)
        loss = action_loss + self.config.pose_loss_weight * pose_loss
        stats["pose_loss"] = pose_loss.detach().item()
        if target_logits is not None:
            assert target_labels is not None
            target_loss, target_stats = self._active_target_loss(target_labels, target_logits)
            loss = loss + self.config.active_target_loss_weight * target_loss
            stats.update(target_stats)
        return loss, stats

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        pose_memory: PoseMemory | None = None,
        pose_slots: list[int] | None = None,
    ) -> Tensor:
        self.eval()
        poses = self._estimate_poses(batch)
        if self._pose_memory is not None:
            memory = self._pose_memory if pose_memory is None else pose_memory
            batch = {**batch, POSE_HISTORY: memory.update(poses, pose_slots)}
        geometry, _ = self._geometry(batch, poses)
        actions = super().predict_action_chunk({**batch, OBS_ENV_STATE: geometry})
        if self.config.waypoint_loss_weight:
            actions, _, _ = self._waypoint_chunk(actions)
        elif self.config.action_modes > 1:
            chunks, logits = self._unpack_modes(actions)
            rows = torch.arange(len(chunks), device=chunks.device)
            actions = chunks[rows, logits.argmax(dim=1)]
        if self.residual_action_scale is not None:
            anchor = batch[OBS_STATE].unsqueeze(1)
            actions = actions * self.residual_action_scale + anchor
        return actions
