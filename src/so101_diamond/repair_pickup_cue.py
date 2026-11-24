"""Make a measured RGB pickup candidate available to the learned ACT decoder."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M

REPAIR_PICKUP_CUE = "observation.repair_pickup_cue"
MACRO_PICKUP_APPROACH = "diamond.repair_pickup_approach"
CUE_WIDTH = 4
PICKUP_OUTPUTS = 3
PICKUP_CLOSED_BIAS = -4.0
PICKUP_CLOSED_JAW_RAD = 0.25
MAX_CUE_RESIDUAL = 0.015 / POSITION_SCALE_M
CUE_PRESENT_MIN = 0.90
CUE_SLOT_RADIUS_M = 0.020
CUE_HEIGHT_M = 0.007


class PickupCueProjection(nn.Module):
    def __init__(self, motion: nn.Linear):
        super().__init__()
        self.motion = motion
        self.pickup = nn.Linear(
            motion.in_features,
            PICKUP_OUTPUTS,
            device=motion.weight.device,
            dtype=motion.weight.dtype,
        )
        nn.init.zeros_(self.pickup.weight)
        with torch.no_grad():
            self.pickup.bias.copy_(self.pickup.bias.new_tensor([PICKUP_CLOSED_BIAS, 0, 0]))

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.cat((self.motion(inputs), self.pickup(inputs)), dim=-1)


def pickup_features(cue: Tensor | None, state: Tensor) -> Tensor:
    """Convert valid world-metre coordinates to the ACT position units."""
    if cue is None:
        return state.new_zeros((len(state), CUE_WIDTH))
    if cue.shape != (len(state), CUE_WIDTH) or not cue.is_floating_point():
        raise ValueError("Expected float pickup cue [x, y, z, valid] per RGB observation")
    valid = (cue[:, 3] == 1) & torch.isfinite(cue).all(-1) & (state[:, -1] > PICKUP_CLOSED_JAW_RAD)
    position = (cue[:, :3] - cue.new_tensor(POSITION_ORIGIN_M)) / POSITION_SCALE_M
    features = torch.cat((position, valid[:, None].to(cue.dtype)), dim=-1)
    return features.masked_fill(~valid[:, None], 0)


def pickup_cue_loss(logits: Tensor, target: Tensor, approach: Tensor, cue: Tensor, weight: Tensor):
    if approach.shape != weight.shape or approach.dtype != torch.bool:
        raise ValueError("Expected exact PICK approach labels aligned to macro targets")
    cue_delta = target[..., 8:10] - cue[:, None, :2]
    available = (cue[:, None, 3] > 0) & (weight > 0)
    positive = approach & (cue_delta.norm(dim=-1) <= MAX_CUE_RESIDUAL)
    groups = torch.stack((available & positive, available & ~positive))
    weights = weight * groups
    total = weights.sum((1, 2))
    gate_errors = F.binary_cross_entropy_with_logits(
        logits[..., 0], positive.float(), reduction="none"
    )
    gate = ((gate_errors * weights).sum((1, 2)) / total.clamp_min(1e-6)).sum()
    gate = gate / (total > 0).sum().clamp_min(1)
    xy = F.smooth_l1_loss(logits[..., 1:], cue_delta, beta=0.05, reduction="none").mean(-1)
    position = (xy * weights[0]).sum() / total[0].clamp_min(1e-6)
    selected = pickup_selected(logits)
    return 0.25 * gate + position, {
        "repair_pickup_gate_loss": gate.detach().item(),
        "repair_pickup_xy_loss": position.detach().item(),
        "repair_pickup_positive": int(groups[0].sum()),
        "repair_pickup_negative": int(groups[1].sum()),
        "repair_pickup_positive_selected": int((groups[0] & selected).sum()),
        "repair_pickup_negative_selected": int((groups[1] & selected).sum()),
    }


def pickup_selected(logits: Tensor) -> Tensor:
    delta = logits[..., 1:]
    return (
        (logits[..., 0] > 0)
        & torch.isfinite(logits).all(-1)
        & (delta.norm(dim=-1) <= MAX_CUE_RESIDUAL)
    )


def apply_pickup_cue(command: Tensor, logits: Tensor, cue: Tensor) -> Tensor:
    delta = logits[..., 1:]
    active = (cue[:, None, 3] > 0) & pickup_selected(logits)
    xy = torch.where(active[..., None], cue[:, None, :2] + delta, command[..., 8:10])
    return torch.cat((command[..., :8], xy.to(command.dtype), command[..., 10:]), dim=-1)


def load_pickup_observer(checkpoint, device):
    """Use the frozen RGB seating observer identically for training and probe cues."""
    from safetensors import safe_open

    from .seating_observer import SeatingCrop, SeatingObserver

    crop, model = SeatingCrop().to(device), SeatingObserver().to(device).eval()
    with safe_open(checkpoint, framework="pt", device="cpu") as file:
        if (file.metadata() or {}).get("format") != "seating_observer_v1":
            raise ValueError("Expected a static seating observer checkpoint")
        model.load_state_dict({key: file.get_tensor(key) for key in file.keys()}, strict=True)

    @torch.inference_mode()
    def observe(rgb: Tensor, q: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Return world XYZ and validity, plus the raw presence confidence."""
        rgb, q, slots = rgb.to(device), q.to(device), slots.to(device).long()
        prediction = model(crop(rgb, slots), q, slots)
        probability = prediction.present.sigmoid()
        delta = prediction.delta_xyz_m
        valid = (
            (probability >= CUE_PRESENT_MIN)
            & torch.isfinite(delta).all(-1)
            & (delta[:, :2].norm(dim=-1) <= CUE_SLOT_RADIUS_M)
            & (delta[:, 2].abs() <= CUE_HEIGHT_M)
            & (q[:, -1] > PICKUP_CLOSED_JAW_RAD)
        )
        center = model.centers[slots] + delta
        cue = torch.cat((center, valid[:, None].float()), dim=-1)
        return cue.masked_fill(~valid[:, None], 0).cpu(), probability.cpu()

    return observe
