"""Add a closed pickup cue branch to a spatial desired-slot ACT checkpoint."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file

from so101_diamond.repair_pickup_cue import CUE_WIDTH, PICKUP_CLOSED_BIAS, PICKUP_OUTPUTS

HEAD = "model.action_head"


def initialize(source: Path, output: Path):
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new checkpoint directory outside the source")
    config = json.loads((source / "config.json").read_text())
    if (
        config.get("type") != "diamond_act"
        or not config.get("use_spatial_motions")
        or not config.get("use_desired_staging_slot")
        or config.get("use_repair_pickup_cue")
        or config.get("normalization_mapping", {}).get("STATE") != "IDENTITY"
    ):
        raise ValueError("Expected spatial desired-slot ACT with measured joint positions")
    weights = source / "model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as file:
        metadata = file.metadata()
        tensors = {key: file.get_tensor(key) for key in file.keys()}
    weight, bias = (tensors.pop(f"{HEAD}.{name}") for name in ("weight", "bias"))
    geometry = tensors["model.encoder_env_state_input_proj.weight"]
    if weight.ndim != 2 or bias.shape != weight.shape[:1] or geometry.ndim != 2:
        raise ValueError("Unexpected spatial ACT projection shapes")
    tensors[f"{HEAD}.motion.weight"] = weight
    tensors[f"{HEAD}.motion.bias"] = bias
    tensors[f"{HEAD}.pickup.weight"] = weight.new_zeros((PICKUP_OUTPUTS, weight.shape[1]))
    tensors[f"{HEAD}.pickup.bias"] = bias.new_tensor([PICKUP_CLOSED_BIAS, 0, 0])
    tensors["repair_pickup_geometry.weight"] = geometry.new_zeros((geometry.shape[1], CUE_WIDTH))
    config["use_repair_pickup_cue"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        ready = Path(work) / "checkpoint"
        shutil.copytree(source, ready, ignore=shutil.ignore_patterns(weights.name))
        (ready / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, ready / weights.name, metadata=metadata)
        ready.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    initialize(args.source, args.output)
