"""Learn the need for an open-jaw retreat and its Cartesian motion parameters."""

from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from .placement_routing import STAGING_CENTERS
from .scene import HALF_CUBE
from .staged_slots import StagedSlots

FORMAT = "so101_rgb_clearance_v1"
FEATURES = 111
RISK_THRESHOLD = 0.80


def load_observer(path: Path, device: str) -> StagedSlots:
    observer = StagedSlots()
    with safe_open(path, framework="pt", device="cpu") as file:
        if (file.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Expected the frozen staged-slot RGB observer")
        observer.load_state_dict({name: file.get_tensor(name) for name in file.keys()})
    return observer.to(device).eval()


@torch.inference_mode()
def observable_features(
    observer: StagedSlots,
    rgb: Tensor,
    q: Tensor,
    joint_history: Tensor,
    motion_history: Tensor,
    proposal: Tensor,
    role: Tensor,
    *,
    probabilities: Tensor | None = None,
) -> Tensor:
    """Encode occupancy and command geometry from images and robot measurements."""
    origin = q.new_tensor(POSITION_ORIGIN_M)
    centers = q.new_tensor(STAGING_CENTERS)
    pinch, _ = observer.pinch(q)
    target = proposal[:, 8:11] * POSITION_SCALE_M + origin
    segment = target - pinch
    offset = centers[None] - pinch[:, None, :2]
    denominator = segment[:, :2].square().sum(-1, keepdim=True).clamp_min(1e-6)
    fraction = ((offset * segment[:, None, :2]).sum(-1) / denominator).clamp(0, 1)
    distance = (offset - fraction[..., None] * segment[:, None, :2]).norm(dim=-1)
    height = pinch[:, 2:3] + fraction * segment[:, 2:3]
    if probabilities is None:
        probabilities = observer(rgb, q).softmax(-1)
    slot_features = torch.stack(
        (probabilities[..., 1:].sum(-1), probabilities[..., 2], distance / 0.040,
         (height - 2 * HALF_CUBE) / 0.030),
        dim=-1,
    )
    return torch.cat(
        (q / torch.pi, (joint_history - q[:, None]).flatten(1),
         motion_history.flatten(1), proposal, role[:, None],
         (pinch - origin) / POSITION_SCALE_M, slot_features.flatten(1)),
        dim=-1,
    ).clamp(-4, 4)


def encode_action(height: Tensor, speed: Tensor, settle: Tensor) -> Tensor:
    return torch.stack(((height - 0.075) / 0.020, speed / 0.150 - 1.0, settle / 5.0), dim=-1)


def decode_action(action: Tensor) -> Tensor:
    height, speed, settle = action.unbind(-1)
    return torch.stack((0.075 + 0.020 * height, 0.150 * (1 + speed), 5 * settle), dim=-1)


class ClearanceHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.risk = nn.Linear(16, 1)
        self.motion = nn.Linear(16, 3)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.shared(values)
        return self.risk(hidden).squeeze(-1), self.motion(hidden)
