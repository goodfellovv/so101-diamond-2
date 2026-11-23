"""Fit a slot feasibility scorer on physically verified held starts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from so101_diamond.carried_pose import CarriedPose
from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.sim import IMAGE_SIZE
from so101_diamond.slot_feasibility import SlotFeasibility, feasibility_features


def load_carried(path: Path, device: str) -> CarriedPose:
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            meta.get("input") != "rgb+q"
            or meta.get("orientation") != "cubic24"
            or int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
        ):
            raise ValueError("Expected a native-resolution RGB carried rotation head")
        model = CarriedPose(
            rotation_classes=True,
            geometry_scorer=json.loads(meta.get("geometry_scorer", "false")),
        )
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return model.to(device).eval()


def load_staged(path: Path, device: str):
    from so101_diamond.staged_slots import StagedSlots

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        if (checkpoint.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Expected trained staged-slot weights")
        model = StagedSlots()
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return model.to(device).eval()


@torch.inference_mode()
def load_data(
    path: Path, split: str, device: str, carried, staged, *,
    act_path: bool, require_positive: bool = True,
):
    with np.load(path, allow_pickle=False) as file:
        if file["split"].item() != split:
            raise ValueError(f"Unexpected split in {path}")
        native = "source_root" not in file
        seeds, status, joints = (file[key] for key in ("seed", "slot_status", "q"))
        reference = file["q_slot"] if act_path else None
        keep = file["keep_q_verified"] if act_path else None
        if (
            seeds.ndim != 1
            or not len(seeds)
            or seeds.dtype.kind not in "iu"
            or status.shape != (len(seeds), CUBE_COUNT)
            or not np.isin(status, (-1, 0, 1)).all()
            or (
                require_positive
                and not act_path
                and split == "validation"
                and not np.all((status == 1).any(axis=1))
            )
            or joints.shape != (len(seeds), len(JOINTS))
            or joints.dtype != np.float32
            or not np.isfinite(joints).all()
        ):
            raise ValueError(f"Invalid slot supervision in {path}")
        if reference is not None and (
            reference.shape != (len(seeds),)
            or reference.dtype.kind not in "iu"
            or not np.all((reference >= 0) & (reference < CUBE_COUNT))
            or keep.shape != reference.shape
            or keep.dtype != np.bool_
        ):
            raise ValueError(f"Invalid source command slots in {path}")
        if reference is not None:
            # The reference action keeps the complete Q continuation.
            status[np.arange(len(seeds)), reference] = keep
        cameras = file["rgb"] if carried is not None or staged is not None else None
        if cameras is not None and (
            cameras.shape != (len(seeds), len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3)
            or cameras.dtype != np.uint8
        ):
            raise ValueError(f"Unexpected RGB shape or dtype in {path}")
    features = []
    for start in range(0, len(seeds), 64):
        rows = slice(start, start + 64)
        q = torch.from_numpy(joints[rows]).to(device)
        rgb = None
        if cameras is not None:
            rgb = torch.from_numpy(cameras[rows]).permute(0, 1, 4, 2, 3).to(device)
        planned = None
        if reference is not None:
            planned = torch.as_tensor(reference[rows], dtype=torch.long, device=device)
        features.append(feasibility_features(
            q, rgb, carried=carried, staged=staged, reference_slots=planned
        ).cpu())
    return torch.cat(features), torch.from_numpy(status), seeds, native, reference


def evaluate(scores: torch.Tensor, status: torch.Tensor) -> dict:
    possible = status == 1
    chosen = scores.argmax(-1)
    best = status.gather(1, chosen[:, None]).squeeze(-1)
    results = {
        "fixtures": len(scores),
        "top_slot_verified": int((best == 1).sum()),
        "top_slot_failed": int((best == 0).sum()),
        "top_slot_occupied": int((best == -1).sum()),
        "feasible": int(possible.sum()),
        "teacher_failed": int((status == 0).sum()),
        "occupied": int((status == -1).sum()),
    }
    results["thresholds"] = {}
    for cutoff in (0.5, 0.7, 0.85):
        accept = scores >= cutoff
        results["thresholds"][str(cutoff)] = {
            "feasible": int((accept & possible).sum()),
            "teacher_failed": int((accept & (status == 0)).sum()),
            "occupied": int((accept & (status == -1)).sum()),
        }
    return results


def evaluate_reroutes(
    scores: torch.Tensor, status: torch.Tensor, source: np.ndarray, *, cutoff: float = 0.75
) -> dict:
    source = torch.as_tensor(source, dtype=torch.long)
    original = scores.gather(-1, source[:, None]).squeeze(-1)
    alternatives = scores.scatter(1, source[:, None], -torch.inf)
    better, alternate = alternatives.max(dim=1)
    accepted = (original < 0.5) & (better >= cutoff) & (better - original >= 0.25)
    chosen = torch.where(accepted, alternate, source)
    control = status.gather(1, source[:, None]).squeeze(-1) == 1
    candidate = status.gather(1, chosen[:, None]).squeeze(-1) == 1
    return {
        "baseline_verified": int(control.sum()),
        "candidate_verified": int(candidate.sum()),
        "locked": int(accepted.sum()),
        "gains": int((candidate & ~control).sum()),
        "losses": int((control & ~candidate).sum()),
    }


def fit_scorer(x, truth, row_weights, device, epochs, *, progress=True):
    torch.manual_seed(2026)
    model = SlotFeasibility(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batches = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, truth, row_weights), batch_size=48, shuffle=True
    )
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for rows, target, weight in batches:
            errors = F.binary_cross_entropy_with_logits(
                model(rows.to(device)), target.to(device), reduction="none"
            ).mean(dim=-1)
            denominator = weight.sum().item()
            loss = (errors * weight.to(device)).sum() / denominator
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * denominator
        losses.append(total / row_weights.sum().item())
        if progress and (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}/{epochs}, train loss {losses[-1]:.4f}", flush=True)
    return model, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("train", nargs="+", type=Path)
    parser.add_argument("--carried", type=Path)
    parser.add_argument("--staged", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--native-weight", type=float, default=1.0)
    parser.add_argument("--act-path", action="store_true", help="rank ACT path outcomes")
    args = parser.parse_args()
    report = args.output.with_suffix(".json")
    if args.epochs < 1 or args.output.suffix != ".safetensors" or (
        args.output.exists() or report.exists()
    ):
        parser.error("Choose positive epochs and a new .safetensors output")
    if not 1.0 <= args.native_weight < math.inf:
        parser.error("--native-weight must be finite and at least one")
    device = args.device
    carried = load_carried(args.carried, device) if args.carried else None
    staged = load_staged(args.staged, device) if args.staged else None
    validation_x, validation_y, validation_seeds, _, reference = load_data(
        args.validation, "validation", device, carried, staged, act_path=args.act_path
    )
    features, labels, weights, training_seeds = [], [], [], set()
    for path in args.train:
        input_rows, outcomes, ids, native, _ = load_data(
            path, "train", device, carried, staged, act_path=args.act_path
        )
        if overlap := training_seeds.intersection(ids):
            raise ValueError(f"Training seeds overlap at {path}: {sorted(overlap)[:5]}")
        training_seeds.update(ids.tolist())
        features.append(input_rows)
        labels.append(outcomes)
        weights.append(torch.full((len(ids),), args.native_weight if native else 1.0))
    if training_seeds.intersection(validation_seeds):
        raise ValueError("Train and validation seeds overlap")

    x = torch.cat(features)
    truth = (torch.cat(labels) == 1).float()
    row_weights = torch.cat(weights)
    model, losses = fit_scorer(x, truth, row_weights, device, args.epochs)
    with torch.no_grad():
        scores = model(validation_x.to(device)).sigmoid().cpu()
    result = {
        "input_features": x.shape[-1],
        "native_weight": args.native_weight,
        "act_path": args.act_path,
        "training_rows": len(x),
        "train_seeds": sorted(training_seeds),
        "train_loss": losses,
        "validation": evaluate(scores, validation_y),
        "validation_rows": [
            {"seed": int(seed), "score": row.tolist(), "status": outcome.tolist()}
            for seed, row, outcome in zip(validation_seeds, scores, validation_y, strict=True)
        ],
    }
    if reference is not None:
        result["recorded_reroute_outcomes"] = evaluate_reroutes(scores, validation_y, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.cpu().state_dict(), args.output, metadata={
        "features": str(x.shape[-1]),
        "carried": json.dumps(carried is not None),
        "staged": json.dumps(staged is not None),
        "act_path": json.dumps(args.act_path),
    })
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["validation"]), flush=True)


if __name__ == "__main__":
    main()
