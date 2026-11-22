"""Estimate a carried cube and its pose from RGB crops around the gripper."""

import torch
from scipy.spatial.transform import Rotation
from torch import Tensor, nn

from .held_orientation import HeldOrientation
from .projected_faces import ProjectedFaceClassifier
from .scene import JOINTS

OFFSET_SCALE_M = 0.02


class CarriedPose(HeldOrientation):
    """Return a carried logit and pinch-frame position in metres plus two directed axes."""

    def __init__(
        self, *, q_only: bool = False, rotation_classes: bool = False, geometry_scorer: bool = False
    ):
        super().__init__()
        if geometry_scorer and (q_only or not rotation_classes):
            raise ValueError("The geometric scorer requires RGB and 24 signed rotations")
        self.q_only = q_only
        self.rotation_classes = rotation_classes
        width = self.head[0].in_features
        if q_only:
            self.encoder = nn.Identity()
            width = 2 * len(JOINTS)
        orientations = (
            torch.tensor(Rotation.create_group("O").as_matrix(), dtype=torch.float32)
            if rotation_classes
            else None
        )
        self.register_buffer("orientations", orientations, persistent=False)
        size = len(orientations) if orientations is not None else 6
        self.geometry = None
        if geometry_scorer:
            self.geometry = ProjectedFaceClassifier(orientations)
            size = 0
        self.head = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 4 + size))

    def heads(self, crops: Tensor | None, joints: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = [joints.sin(), joints.cos()]
        if not self.q_only:
            if crops is None:
                raise ValueError("The RGB model requires two gripper crops")
            features.insert(0, self.encoder(crops.flatten(0, 1)).reshape(len(joints), -1))
        output = self.head(torch.cat(features, dim=-1))
        center, axes = output[:, 1:4] * OFFSET_SCALE_M, output[:, 4:]
        if self.geometry is not None:
            pinch, frame = self.pinch(joints)
            axes = self.geometry(self, crops, pinch, frame, center.detach())
        return output[:, 0], center, axes

    def classify(self, crops: Tensor | None, joints: Tensor) -> tuple[Tensor, Tensor]:
        held, center, axes = self.heads(crops, joints)
        if self.orientations is not None:
            frame = self.orientations[axes.argmax(dim=-1)]
            axes = frame[:, :, :2].transpose(-1, -2).flatten(-2)
        return held, torch.cat((center, axes), dim=-1)

    def forward(self, images: Tensor | None, joints: Tensor) -> tuple[Tensor, Tensor]:
        if self.q_only:
            return self.classify(None, joints)
        if images is None:
            raise ValueError("The RGB model requires two camera images")
        pinch, _ = self.pinch(joints)
        return self.classify(self.crop(images, pinch), joints)
