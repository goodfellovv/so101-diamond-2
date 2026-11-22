"""Estimate a carried cube and its pose from RGB crops around the gripper."""

import torch
from torch import Tensor, nn

from .held_orientation import HeldOrientation
from .scene import JOINTS

OFFSET_SCALE_M = 0.02


class CarriedPose(HeldOrientation):
    """Return a carried logit and pinch-frame position in metres plus two directed axes."""

    def __init__(self, *, q_only: bool = False):
        super().__init__()
        self.q_only = q_only
        width = self.head[0].in_features
        if q_only:
            self.encoder = nn.Identity()
            width = 2 * len(JOINTS)
        self.head = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 10))

    def classify(self, crops: Tensor | None, joints: Tensor) -> tuple[Tensor, Tensor]:
        features = [joints.sin(), joints.cos()]
        if not self.q_only:
            if crops is None:
                raise ValueError("The RGB model requires two gripper crops")
            features.insert(0, self.encoder(crops.flatten(0, 1)).reshape(len(joints), -1))
        output = self.head(torch.cat(features, dim=-1))
        pose = torch.cat((output[:, 1:4] * OFFSET_SCALE_M, output[:, 4:]), dim=-1)
        return output[:, 0], pose

    def forward(self, images: Tensor | None, joints: Tensor) -> tuple[Tensor, Tensor]:
        if self.q_only:
            return self.classify(None, joints)
        if images is None:
            raise ValueError("The RGB model requires two camera images")
        pinch, _ = self.pinch(joints)
        return self.classify(self.crop(images, pinch), joints)
