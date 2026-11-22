"""Fit a scalar orientation temperature on the recorded geometric model validation split."""

import argparse
import json
from math import exp, log
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize_scalar
from torch.nn import functional as F
from torch.utils.data import DataLoader
from train_carried_pose import _cubic_targets, _load

from so101_diamond.carried_pose import CarriedPose
from so101_diamond.grasp_frame import orthonormal_axes
from so101_diamond.sim import IMAGE_SIZE

TEMPERATURE_BOUNDS = (0.05, 20.0)


@torch.inference_mode()
def orientation_data(model, validation, device, batch_size):
    logits, labels, correct_frame = [], [], []
    for crops, joints, carried, expected in DataLoader(validation, batch_size=batch_size):
        if not carried.any():
            continue
        images = crops[carried].to(device).float() / 255
        _, _, scores = model.heads(images, joints[carried].to(device))
        frames = orthonormal_axes(expected[carried, 3:].to(device)).transpose(-1, -2)
        logits.append(scores.cpu().double())
        labels.append(_cubic_targets(frames, model.orientations).cpu())
        predicted = model.orientations[scores.argmax(-1)]
        cosine = ((predicted * frames).sum((1, 2)) - 1) / 2
        correct_frame.append((cosine.clamp(-1, 1).arccos().rad2deg() <= 8).cpu())
    if not logits:
        raise ValueError("No physically carried frames in the original validation split")
    scores = torch.cat(logits)
    if not torch.isfinite(scores).all():
        raise ValueError("Orientation logits must be finite")
    return scores, torch.cat(labels), torch.cat(correct_frame)


def fit_temperature(logits, labels):
    def objective(log_temperature):
        return F.cross_entropy(logits / exp(log_temperature), labels).item()

    result = minimize_scalar(
        objective, bounds=tuple(map(log, TEMPERATURE_BOUNDS)), method="bounded"
    )
    if not result.success:
        raise RuntimeError(f"Temperature fit failed: {result.message}")
    return exp(result.x) if result.fun < objective(0) else 1.0


def metrics(logits, labels, within_8):
    confidence, chosen = logits.softmax(-1).max(-1)
    correct = chosen == labels
    bins = (confidence * 15).long().clamp_max(14)
    error = torch.bincount(bins, weights=confidence - correct.double(), minlength=15)
    thresholds = {}
    for cutoff in (0.5, 0.7, 0.8, 0.9, 0.95):
        accepted = confidence >= cutoff
        total = int(accepted.sum())
        valid = int((accepted & correct).sum())
        thresholds[str(cutoff)] = {
            "accepted": total, "correct_class": valid, "incorrect_class": total - valid,
            "class_precision": valid / total if total else None,
            "full_frame_within_8_deg": int((accepted & within_8).sum()),
        }
    return {
        "nll": F.cross_entropy(logits, labels).item(),
        "ece_15_bins": error.abs().sum().item() / len(labels),
        "correct_class": int(correct.sum()),
        "full_frame_within_8_deg": int(within_8.sum()),
        "thresholds": thresholds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="new safetensors weights file")
    parser.add_argument("labels", type=Path, help="original frame-aligned contact labels")
    parser.add_argument("roots", type=Path, nargs="+", help="original video roots in label order")
    parser.add_argument("--model-report", type=Path, help="defaults to the input's sibling JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    report = args.output.with_suffix(".json")
    if args.output.suffix != ".safetensors" or args.output.exists() or report.exists():
        parser.error("Choose a new .safetensors path and sibling JSON")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    source_report = args.model_report or args.checkpoint.with_suffix(".json")
    recorded = json.loads(source_report.read_text())
    split = {key: recorded[key] for key in ("train_seeds", "validation_seeds")}
    if not split["validation_seeds"]:
        raise ValueError("The model report has no validation seeds")
    frames, remainder = divmod(recorded["validation"]["frames"], len(split["validation_seeds"]))
    if remainder or frames < 1:
        raise ValueError("Expected a fixed sampled frame count per validation episode")
    args.frames_per_episode = frames
    args.seed = recorded["seed"]
    args.validation_fraction = 0.20
    args.q_only, args.render_size, args.video_backend = False, None, "torchcodec"

    with safe_open(args.checkpoint, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if (
            metadata.get("input") != "rgb+q"
            or metadata.get("orientation") != "cubic24"
            or json.loads(metadata.get("geometry_scorer", "false")) is not True
            or int(metadata.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
            or recorded.get("input") != "rgb+q"
            or recorded.get("orientation") != "cubic24"
            or recorded.get("geometry_scorer") is not True
            or recorded.get("render_size", IMAGE_SIZE) != IMAGE_SIZE
        ):
            raise ValueError("Expected a native 144-pixel geometric RGB+q rotation checkpoint")
        tensors = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
    model = CarriedPose(rotation_classes=True, geometry_scorer=True)
    model.load_state_dict(tensors)
    model.to(args.device).eval()
    _, validation, _ = _load(model, args, expected_validation_split=split)
    logits, labels, within_8 = orientation_data(model, validation, args.device, args.batch_size)
    if (len(validation), len(labels)) != (
        recorded["validation"]["frames"], recorded["validation"]["carried"]
    ):
        raise ValueError("Sampled validation counts differ from the training report")

    temperature = fit_temperature(logits, labels)
    scaled = logits / temperature
    if not torch.equal(logits.argmax(-1), scaled.argmax(-1)):
        raise RuntimeError("Temperature scaling changed the selected orientation")
    summary = {
        "source_checkpoint": str(args.checkpoint), "source_report": str(source_report),
        "validation_seeds": split["validation_seeds"], "sample_seed": args.seed,
        "frames_per_episode": frames, "sampled_frames": len(validation),
        "physically_carried_frames": len(labels), "orientation_temperature": temperature,
        "source_full_frame_within_8_deg": recorded["validation"]["orientation_within_8_deg"],
        "bounds": TEMPERATURE_BOUNDS, "orientation_argmax_unchanged": True,
        "before": metrics(logits, labels, within_8), "after": metrics(scaled, labels, within_8),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        pending = Path(temporary) / args.output.name
        save_file(tensors, pending, metadata=metadata | {
            "orientation_temperature": json.dumps(temperature, allow_nan=False),
        })
        pending.replace(args.output)
    report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Orientation temperature {temperature:.6f}; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
