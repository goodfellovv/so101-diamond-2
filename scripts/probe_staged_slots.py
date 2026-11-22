"""Score slot observations on exact, restored native first-held and pre-open fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from probe_mid_dagger import _load_start
from safetensors.torch import load_file

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import IMAGE_SIZE, DiamondSim
from so101_diamond.staged_slots import StagedSlots, slot_metrics, slot_targets


@torch.inference_mode()
def evaluate(model, fixtures, device, size):
    rows, logits, labels = [], [], []
    with DiamondSim(image_size=size) as sim:
        for fixture in fixtures:
            manifest = fixture / "generation.json" if fixture.is_dir() else fixture
            data = json.loads(manifest.read_text())
            if data.get("split") not in ("validation", "test"):
                raise ValueError(f"Expected a held-out native fixture manifest in {manifest}")
            for row in data["episodes"]:
                if row["event"] != "native_held_release" or not 0 <= row["held_cube"] < CUBE_COUNT:
                    raise ValueError(f"Expected a native held state in {manifest}")
                _load_start(
                    sim, manifest, row, staged_counts=range(CUBE_COUNT), held_cube=row["held_cube"]
                )
                staged = np.isin(np.arange(CUBE_COUNT), row["occupied_slots"])
                centers = sim.cube_positions
                xy = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
                height = np.abs(centers[:, 2] - HALF_CUBE)
                expected = slot_targets(xy, height, staged)
                obs = sim.observe()
                rgb = np.stack([obs[key] for key in CAMERA_KEYS])
                images = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).to(device)
                q = torch.from_numpy(obs[STATE]).unsqueeze(0).to(device)
                prediction = model(images, q)[0].cpu()
                logits.append(prediction)
                labels.append(torch.from_numpy(expected))
                rows.append(
                    dict(
                        seed=row["seed"],
                        domain=row["domain"],
                        capture=row.get("capture", "pre-open"),
                        target=expected.tolist(),
                        probabilities=prediction.softmax(-1).tolist(),
                    )
                )
    if not rows:
        raise ValueError("No native fixture observations")
    return {
        "frames": len(rows),
        **slot_metrics(torch.stack(logits), torch.stack(labels)),
        "episodes": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = StagedSlots().to(args.device).eval()
    model.load_state_dict(load_file(args.checkpoint), strict=True)
    report = evaluate(model, args.fixtures, args.device, IMAGE_SIZE)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
