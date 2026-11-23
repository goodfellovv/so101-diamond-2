"""Build one inference-only Diamond ACT checkpoint from two compatible checkpoints."""

import argparse
import json
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open

CONFIG = "config.json"
WEIGHTS = "model.safetensors"
PROCESSORS = ("policy_preprocessor.json", "policy_postprocessor.json")
TRAINING_FIELDS = {
    "optimizer_lr",
    "optimizer_lr_backbone",
    "optimizer_weight_decay",
    "optimizer_fused",
    "pretrained_path",
    "pretrained_revision",
    "recovery_macro_weight",
    "motion_phase_weights",
    "held_replan_boundary_weight",
    "motion_command_horizon",
}
OPTIONAL_DEFAULTS = {
    "active_target_teacher_probability": None,  # None uses soft selection at inference.
    "use_world_cardinal_placement_yaw": False,
}
NORMALIZATION_STATS = {
    "IDENTITY": (),
    "MEAN_STD": ("mean", "std"),
    "MIN_MAX": ("min", "max"),
    "QUANTILES": ("q01", "q99"),
    "QUANTILE10": ("q10", "q90"),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _inference_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    if config.get("type") != "diamond_act" or config.get("use_peft"):
        raise ValueError(f"Expected a full Diamond ACT checkpoint at {path.parent}")
    signature = OPTIONAL_DEFAULTS | {
        key: value for key, value in config.items() if key not in TRAINING_FIELDS
    }
    for feature_map in ("input_features", "output_features"):
        # The ACT assembles image tokens in the checkpoint's feature order.
        signature[feature_map] = list(signature[feature_map].items())
    return signature


def _verify_config(base: Path, candidate: Path) -> None:
    reference = _inference_config(base / CONFIG)
    proposed = _inference_config(candidate / CONFIG)
    differences = reference.keys() ^ proposed.keys() | {
        key for key in reference.keys() & proposed.keys() if reference[key] != proposed[key]
    }
    if differences:
        raise ValueError(f"Inference config differs for {', '.join(sorted(differences))}")


def _active_stats(step: dict) -> list[str] | None:
    if step.get("registry_name") not in ("normalizer_processor", "unnormalizer_processor"):
        return None
    config = step["config"]
    return [
        f"{feature}.{stat}"
        for feature, details in config["features"].items()
        for stat in NORMALIZATION_STATS[config["norm_map"].get(details["type"], "IDENTITY")]
    ]


def _verify_processors(base: Path, candidate: Path) -> set[str]:
    files = set(PROCESSORS)
    for name in PROCESSORS:
        pipeline = json.loads((base / name).read_text())
        if pipeline != json.loads((candidate / name).read_text()):
            raise ValueError(f"Processor configuration differs for {name}")
        for step in pipeline["steps"]:
            filename = step.get("state_file")
            if filename is None:
                continue
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"Expected a local processor asset filename in {name}")
            left, right = base / filename, candidate / filename
            if not left.is_file() or not right.is_file():
                raise FileNotFoundError(f"Missing processor asset {filename}")
            files.add(filename)
            keys = _active_stats(step)
            if keys is None:
                if _sha256(left) != _sha256(right):
                    raise ValueError(f"Stateful processor differs in {filename}")
            elif keys:
                with safe_open(left, framework="np") as a, safe_open(right, framework="np") as b:
                    for key in keys:
                        if key not in a.keys() or key not in b.keys():
                            raise ValueError(f"Missing processor statistic {key} in {filename}")
                        x, y = a.get_tensor(key), b.get_tensor(key)
                        if x.dtype != y.dtype or not np.array_equal(x, y):
                            raise ValueError(f"Processor statistic {key} differs in {filename}")
    return files


def _blend(base: Path, candidate: Path, output: Path, coefficient: float) -> int:
    import torch
    from safetensors.torch import save_file

    tensors = {}
    with (
        safe_open(base, framework="pt", device="cpu") as a,
        safe_open(candidate, framework="pt", device="cpu") as b,
    ):
        if not a.keys() or set(a.keys()) != set(b.keys()):
            raise ValueError("Checkpoint tensor names differ or are empty")
        for key in a.keys():
            left, right = a.get_tensor(key), b.get_tensor(key)
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError(f"Tensor shape or dtype differs for {key}")
            if left.is_floating_point():
                if coefficient == 1:
                    value = left.clone()
                elif coefficient == 0:
                    value = right.clone()
                else:
                    value = (coefficient * left.float() + (1 - coefficient) * right.float()).to(
                        left.dtype
                    )
                if not torch.isfinite(value).all():
                    raise ValueError(f"Interpolation produced non-finite values for {key}")
            else:
                if not torch.equal(left, right):
                    raise ValueError(f"Non-floating tensor differs for {key}")
                value = left.clone()
            tensors[key] = value
        metadata = a.metadata()
    save_file(tensors, output, metadata=metadata)
    return len(tensors)


def interpolate(base: Path, candidate: Path, output: Path, coefficient: float = 0.5) -> dict:
    if not 0 <= coefficient <= 1:
        raise ValueError("Base coefficient must be in [0, 1]")
    base, candidate = base.resolve(), candidate.resolve()
    output = output.parent.resolve() / output.name
    if output.is_relative_to(base) or output.is_relative_to(candidate):
        raise ValueError("Output must be outside the source checkpoints")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    _verify_config(base, candidate)
    assets = {CONFIG, *_verify_processors(base, candidate)}
    files = sorted(assets | {WEIGHTS})
    sources = {
        role: {"path": str(root), "sha256": {name: _sha256(root / name) for name in files}}
        for role, root in (("base", base), ("candidate", candidate))
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        pending = Path(directory) / "checkpoint"
        pending.mkdir()
        for name in sorted(assets):
            shutil.copyfile(base / name, pending / name)
        count = _blend(base / WEIGHTS, candidate / WEIGHTS, pending / WEIGHTS, coefficient)
        for source in sources.values():
            if any(
                _sha256(Path(source["path"]) / name) != digest
                for name, digest in source["sha256"].items()
            ):
                raise ValueError(
                    f"Source checkpoint changed during interpolation: {source['path']}"
                )
        provenance = {
            "base_coefficient": coefficient,
            "candidate_coefficient": 1 - coefficient,
            "sources": sources,
            "tensor_count": count,
            "model_sha256": _sha256(pending / WEIGHTS),
            "inference_only": True,
        }
        (pending / "interpolation.json").write_text(json.dumps(provenance, indent=2) + "\n")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        pending.rename(output)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-coefficient", type=float, default=0.5)
    args = parser.parse_args()
    result = interpolate(args.base, args.candidate, args.output, args.base_coefficient)
    print(f"Interpolated {result['tensor_count']} tensors into {args.output}")


if __name__ == "__main__":
    main()
