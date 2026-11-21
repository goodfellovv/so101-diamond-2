"""Condition LeRobot ACT on cube poses inferred by a neural network."""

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
from .scene import CAMERAS, CUBE_COUNT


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
    scheme: str, joints: int, camera_count: int
) -> CubePoseEncoder | CalibratedCubePoseEncoder:
    coarse = CubePoseEncoder(joints, camera_count)
    if scheme == "calibrated":
        if camera_count != len(CAMERAS):
            raise ValueError("The calibrated pose encoder requires both fixed RGB cameras")
        return CalibratedCubePoseEncoder(coarse)
    if scheme != "coarse":
        raise ValueError(f"Unknown pose encoder {scheme!r}")
    return coarse


class DiamondACTPolicy(ACTPolicy):
    config_class = DiamondACTConfig
    name = "diamond_act"

    def __init__(self, config: DiamondACTConfig, **kwargs):
        if config.robot_state_feature is None or not config.image_features:
            raise ValueError("Diamond ACT requires robot joint positions and RGB images")
        if config.env_state_feature is not None:
            raise ValueError("Diamond ACT computes its own geometry from the camera observations")
        geometry_feature = PolicyFeature(FeatureType.ENV, (CUBE_COUNT * POSE_SIZE,))
        model_config = replace(
            config, input_features={**config.input_features, OBS_ENV_STATE: geometry_feature}
        )
        super().__init__(model_config, **kwargs)
        if config.action_modes > 1:
            head = self.model.action_head
            self.model.action_head = nn.Linear(
                head.in_features, config.action_modes * (head.out_features + 1)
            )
        # The internal ACT gets a learned geometry token. The saved config declares real inputs.
        self.config = replace(config, pose_encoder_init=None)
        scale = config.residual_action_scale
        self.register_buffer(
            "residual_action_scale",
            torch.tensor(scale, dtype=torch.float32) if scale is not None else None,
            persistent=False,
        )
        self.pose_camera_keys = tuple(config.image_features)
        if config.pose_encoder == "calibrated":
            self.pose_camera_keys = tuple(f"observation.images.{name}" for name in CAMERAS)
            if set(config.image_features) != set(self.pose_camera_keys):
                raise ValueError("The calibrated pose encoder requires overhead and oblique RGB")
        self.pose_encoder = make_pose_encoder(
            config.pose_encoder, config.robot_state_feature.shape[0], len(self.pose_camera_keys)
        )
        if config.pose_encoder_init and config.pretrained_path is None:
            self.pose_encoder.load_init(load_file(config.pose_encoder_init))

    def _estimate_poses(self, batch: dict[str, Tensor]) -> Tensor:
        return self.pose_encoder([batch[key] for key in self.pose_camera_keys], batch[OBS_STATE])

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

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if CUBE_POSE not in batch:
            raise ValueError(
                "Diamond ACT requires cube-pose labels. Record data with diamond collect."
            )
        poses, pose_loss = self.pose_encoder.predict_with_loss(
            [batch[key] for key in self.pose_camera_keys], batch[OBS_STATE], batch[CUBE_POSE]
        )
        act_batch = {**batch, OBS_ENV_STATE: poses.flatten(1)}
        if self.residual_action_scale is not None:
            anchor = batch[OBS_STATE].unsqueeze(1)
            # All targets in the chunk are relative to the same observed joint state.
            act_batch[ACTION] = (batch[ACTION] - anchor) / self.residual_action_scale
        if self.config.action_modes > 1:
            action_loss, stats = self._mode_loss(act_batch)
        else:
            action_loss, stats = super().forward(act_batch)
        return action_loss + self.config.pose_loss_weight * pose_loss, {
            **stats,
            "pose_loss": pose_loss.detach().item(),
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        poses = self._estimate_poses(batch)
        actions = super().predict_action_chunk({**batch, OBS_ENV_STATE: poses.flatten(1)})
        if self.config.action_modes > 1:
            chunks, logits = self._unpack_modes(actions)
            rows = torch.arange(len(chunks), device=chunks.device)
            actions = chunks[rows, logits.argmax(dim=1)]
        if self.residual_action_scale is not None:
            anchor = batch[OBS_STATE].unsqueeze(1)
            actions = actions * self.residual_action_scale + anchor
        return actions
