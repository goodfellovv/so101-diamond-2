"""Differentiable forward kinematics for the simulation's SO-101 pinch site."""

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor, nn
from torch.nn import functional as F

from .scene import JOINTS, make_scene


class PinchKinematics(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        xml, assets = make_scene()
        model = mujoco.MjModel.from_xml_string(xml, assets)
        self.shoulder_xy = model.body("shoulder").pos[:2].copy()
        pinch = model.site("pinch")
        bodies = [int(pinch.bodyid[0])]
        while parent := int(model.body_parentid[bodies[-1]]):
            bodies.append(parent)
        base, *arm = bodies[::-1]
        joints = [model.joint(name).id for name in JOINTS[:-1]]
        if (
            list(model.jnt_bodyid[joints]) != arm
            or not np.all(model.jnt_pos[joints] == 0)
            or not np.all(model.jnt_axis[joints] == [0, 0, 1])
            or not np.all(model.qpos0[model.jnt_qposadr[joints]] == 0)
        ):
            raise ValueError("Unexpected SO-101 kinematic chain")
        for name, array in (
            ("offsets", model.body_pos[[base, *arm]]),
            (
                "frames",
                Rotation.from_quat(model.body_quat[[base, *arm]], scalar_first=True).as_matrix(),
            ),
            ("site", pinch.pos),
        ):
            self.register_buffer(name, torch.tensor(array, dtype=torch.float32), persistent=False)

    def forward(self, angles: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(angles.device.type, enabled=False):
            angles = angles[..., : len(JOINTS) - 1].float()
            cos, sin = angles.cos(), angles.sin()
            zero, one = torch.zeros_like(cos), torch.ones_like(cos)
            hinges = torch.stack(
                (cos, -sin, zero, sin, cos, zero, zero, zero, one), dim=-1
            ).unflatten(-1, (3, 3))
            position, frame = self.offsets[0], self.frames[0]
            for i, hinge in enumerate(hinges.unbind(dim=-3), start=1):
                position = position + (frame @ self.offsets[i])
                frame = frame @ self.frames[i] @ hinge
            return position + frame @ self.site, frame

    def loss(
        self,
        predicted: Tensor,
        target: Tensor,
        valid: Tensor,
        *,
        sample_weight: Tensor | None = None,
    ) -> Tensor:
        position, frame = self(predicted)
        with torch.no_grad():
            expected, axes = self(target)
            # The grip and table contacts demand higher precision below 45 mm.
            contact_weight = 1 + 2 * torch.sigmoid((0.045 - expected[..., 2]) / 0.010)
        center = F.smooth_l1_loss(position, expected, beta=0.004, reduction="none") / 0.030
        orientation = F.smooth_l1_loss(frame, axes, beta=0.08, reduction="none")
        per_step = center.mean(-1) + 0.5 * orientation.mean((-1, -2))
        errors = (per_step * contact_weight).masked_fill(~valid, 0)
        if sample_weight is None:
            return errors.sum() / valid.sum().clamp_min(1)
        weights = sample_weight.masked_fill(~valid, 0)
        count = weights.sum()
        return (errors * weights).sum() / torch.where(count > 0, count, 1.0)
