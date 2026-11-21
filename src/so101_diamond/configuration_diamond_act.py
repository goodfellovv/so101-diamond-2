"""LeRobot registration for ACT with cube-pose supervision."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("diamond_act")
@dataclass
class DiamondACTConfig(ACTConfig):
    pose_loss_weight: float = 0.75
    pose_encoder_init: str | None = None
    pose_encoder: str = "coarse"

    def __post_init__(self):
        super().__post_init__()
        if self.pose_loss_weight <= 0:
            raise ValueError("pose_loss_weight must be positive")
        if self.pose_encoder not in ("coarse", "calibrated"):
            raise ValueError("pose_encoder must be coarse or calibrated")
