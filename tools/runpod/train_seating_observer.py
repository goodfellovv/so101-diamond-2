"""Train or evaluate a static seating observer on seed-grouped metric crop archives."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from record_training import write_json
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.seating_observer import (
    MIN_YAW_NORM,
    PATCH_SHAPE,
    SIGNAL_CONFIDENCE,
    VISIBILITY_CONFIDENCE,
    SeatingObserver,
    SeatingPrediction,
    seating_decision,
    seating_loss,
)

FORMAT = "seating_observer_v1"
CLASSES = ("present", "blue_up", "visible", "strict")
OBSERVATION_KINDS = ("primary", "delayed")
FIELDS = {
    "rgb": (np.uint8, PATCH_SHAPE),
    "q": (np.float32, (len(JOINTS),)),
    "slot": (np.int8, ()),
    "seed": (np.int64, ()),
    "split": (np.int8, ()),
    "delta_xyz_m": (np.float32, (3,)),
    "yaw_cos_sin": (np.float32, (2,)),
    **{key: (np.int8, ()) for key in CLASSES},
}
MAX_CROP_BYTES = 512 * (1 << 20)


def load_archive(path):
    def validity(bundle, key, length):
        if key not in bundle.files:
            return np.ones(length, dtype=bool)
        mask = bundle[key]
        if mask.dtype != np.bool_ or mask.shape != (length,):
            raise ValueError(f"{path}: expected bool[{length}] {key}")
        return mask

    with np.load(path, allow_pickle=False) as bundle:
        fields = {key: bundle[key] for key in FIELDS}
        size = len(fields["rgb"])
        for key, (dtype, dimensions) in FIELDS.items():
            values = fields[key]
            if values.dtype != dtype or values.shape != (size, *dimensions):
                raise ValueError(f"{path}: unexpected {key} shape or dtype")
        for key in CLASSES:
            if not np.isin(fields[key], (-1, 0, 1)).all():
                raise ValueError(f"{path}: {key} must contain -1, 0 or 1")
            fields[key] = np.where(validity(bundle, f"{key}_valid", size), fields[key], -1)
        fields["delta_xyz_valid"] = validity(bundle, "delta_xyz_valid", size)
        fields["yaw_valid"] = validity(bundle, "yaw_valid", size)
        kind = bundle.get("kind", np.full(size, -1, dtype=np.int8))
    if kind.shape != (size,):
        raise ValueError(f"{path}: expected one observation kind per row")
    if kind.dtype.kind == "U":
        if not np.isin(kind, OBSERVATION_KINDS).all():
            raise ValueError(f"{path}: unrecognized observation kind")
        kind = kind == OBSERVATION_KINDS[1]
    if not np.isin(kind, (-1, 0, 1)).all():
        raise ValueError(f"{path}: observation kind must be -1, 0, 1, primary or delayed")
    fields["kind"] = kind.astype(np.int8, copy=False)
    if (
        not size
        or not np.isin(fields["split"], (0, 1)).all()
        or not ((fields["slot"] >= 0) & (fields["slot"] < CUBE_COUNT)).all()
        or any(not np.isfinite(fields[key]).all() for key in ("q", "delta_xyz_m", "yaw_cos_sin"))
    ):
        raise ValueError(f"{path}: empty or invalid numeric seating inputs")
    present, blue_up = fields["present"], fields["blue_up"]
    fields["delta_xyz_valid"] &= present == 1
    fields["yaw_valid"] &= (present == 1) & (blue_up == 1)
    norm = np.linalg.norm(fields["yaw_cos_sin"][fields["yaw_valid"]], axis=-1)
    if not np.allclose(norm, 1.0, rtol=0, atol=2e-3):
        raise ValueError(f"{path}: valid yaw labels must be unit vectors")
    if np.any((fields["strict"] == 1) & ((present != 1) | (blue_up != 1))):
        raise ValueError(f"{path}: strict positive must have a present blue-up cube")
    return fields


class Rows(Dataset):
    def __init__(self, fields, mask):
        self.rows = np.flatnonzero(mask)
        self.values = {
            key: torch.from_numpy(value)
            for key, value in fields.items()
            if key not in ("split", "seed")
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {key: values[row] for key, values in self.values.items()}


def datasets(paths, *, training):
    byte_count = 0
    for path in paths:
        with ZipFile(path) as archive:
            byte_count += archive.getinfo("rgb.npy").file_size
    if byte_count > MAX_CROP_BYTES:
        raise ValueError("RGB crop archives exceed the 512 MiB in-memory trainer limit")
    shards = [[], []]
    seeds = [set(), set()]
    visibility_classes = set()
    for path in paths:
        fields = load_archive(path)
        for split, group in enumerate(shards):
            mask = fields["split"] == split
            if mask.any():
                group.append(Rows(fields, mask))
                seeds[split].update(fields["seed"][mask].tolist())
                if split == 0:
                    visibility_classes.update(fields["visible"][mask].tolist())
    if seeds[0] & seeds[1]:
        raise ValueError("A scene seed occurs on both sides of the split")
    if not shards[1] or (training and not shards[0]):
        raise ValueError(
            "Both commands require validation rows. Training also requires training rows."
        )
    groups = [ConcatDataset(shard) if shard else None for shard in shards]
    return groups, [sorted(group) for group in seeds], {0, 1} <= visibility_classes


def quantiles(values):
    if not len(values):
        return {"count": 0, "p50": None, "p90": None}
    p50, p90 = torch.quantile(values.float(), torch.tensor([0.5, 0.9])).tolist()
    return {"count": len(values), "p50": p50, "p90": p90}


def metrics(prediction, truth, visibility_trained):
    decision = seating_decision(prediction)
    if not visibility_trained:
        decision.fill_(-1)
    actual = truth["strict"]
    yes, no = actual == 1, actual == 0
    accepted, rejected, abstained = decision == 1, decision == 0, decision < 0
    pose_mask = truth["delta_xyz_valid"]
    yaw_mask = truth["yaw_valid"]
    error = (prediction.delta_xyz_m - truth["delta_xyz_m"]) * 1000
    x, y = prediction.yaw_cos_sin.unbind(-1)
    ref_x, ref_y = truth["yaw_cos_sin"].unbind(-1)
    yaw_error = (ref_x * y - ref_y * x).atan2(ref_x * x + ref_y * y).abs().rad2deg()
    yaw_error = torch.where(prediction.yaw_cos_sin.norm(dim=-1) >= 1e-6, yaw_error, 180.0)

    def count(mask):
        return int(mask.sum())

    def decisions(subset):
        positives, negatives = yes & subset, no & subset
        false_accept, false_reject = count(negatives & accepted), count(positives & rejected)
        decided_negatives, decided_positives = (
            count(negatives & ~abstained),
            count(positives & ~abstained),
        )
        return {
            "strict_positives": count(positives),
            "strict_negatives": count(negatives),
            "strict_unknown": count((actual < 0) & subset),
            "true_acceptances": count(positives & accepted),
            "true_rejections": count(negatives & rejected),
            "false_acceptances": false_accept,
            "false_rejections": false_reject,
            "false_acceptance_rate_among_decided_negatives": (
                false_accept / decided_negatives if decided_negatives else None
            ),
            "false_rejection_rate_among_decided_positives": (
                false_reject / decided_positives if decided_positives else None
            ),
            "abstained_positives": count(positives & abstained),
            "abstained_negatives": count(negatives & abstained),
            "abstained_all": count(subset & abstained),
            "coverage": count(subset & ~abstained) / count(subset) if subset.any() else None,
        }

    return {
        "visibility_trained_with_both_classes": visibility_trained,
        "strict": decisions(torch.ones_like(accepted)),
        "strict_by_slot": {
            str(slot): decisions(truth["slot"] == slot) for slot in range(CUBE_COUNT)
        },
        "strict_by_observation": {
            name: decisions(truth["kind"] == kind)
            for kind, name in enumerate(OBSERVATION_KINDS)
            if (truth["kind"] == kind).any()
        },
        "xy_error_mm": quantiles(error[pose_mask, :2].norm(dim=-1)),
        "z_error_mm": quantiles(error[pose_mask, 2].abs()),
        "signed_yaw_absolute_error_deg": quantiles(yaw_error[yaw_mask]),
        "decided_xy_error_mm": quantiles(error[pose_mask & ~abstained, :2].norm(dim=-1)),
        "decided_signed_yaw_absolute_error_deg": quantiles(yaw_error[yaw_mask & ~abstained]),
        "visibility_known_rows": count(truth["visible"] >= 0),
        "visibility_occluded_rows": count(truth["visible"] == 0),
        "visibility_abstentions_on_known_occluded": count((truth["visible"] == 0) & abstained),
    }


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    losses, outputs, labels = [], [], []
    for cpu_batch in loader:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        with torch.set_grad_enabled(optimizer is not None):
            predicted = model(batch["rgb"], batch["q"], batch["slot"])
            loss, components = seating_loss(predicted, batch)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        recorded = torch.stack((loss.detach(), *components.values())).cpu().numpy()
        if not np.isfinite(recorded).all():
            raise RuntimeError("Nonfinite seating observer loss")
        losses.append(recorded)
        if optimizer is None:
            outputs.append(SeatingPrediction(*(value.cpu() for value in predicted)))
            labels.append(
                {key: value for key, value in cpu_batch.items() if key not in ("rgb", "q")}
            )
    scores = dict(zip(("loss", *components), np.mean(losses, axis=0).tolist(), strict=True))
    if optimizer is not None:
        return scores
    prediction = SeatingPrediction(*(torch.cat(group) for group in zip(*outputs, strict=True)))
    return scores, prediction, {key: torch.cat([row[key] for row in labels]) for key in labels[0]}


def train(args):
    (train_rows, valid_rows), seeds, visibility_trained = datasets(args.samples, training=True)
    torch.manual_seed(args.seed)
    model = SeatingObserver().to(args.device)
    warm_seeds = set()
    if args.warm is not None:
        with safe_open(args.warm, framework="pt", device="cpu") as checkpoint:
            warm_metadata = checkpoint.metadata() or {}
        if warm_metadata.get("format") != FORMAT:
            raise ValueError("Unsupported warm seating observer checkpoint")
        warm_seeds = set(json.loads(warm_metadata["train_seeds"]))
        if warm_seeds.intersection(seeds[1]):
            raise ValueError("Validation overlaps with scenes used by the warm model")
        model.load_state_dict(load_file(args.warm), strict=True)
        visibility_trained |= json.loads(warm_metadata["visibility_trained"])
    args.out.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    training = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True, generator=generator)
    validation = DataLoader(valid_rows, batch_size=args.batch_size)
    metadata = {
        "format": FORMAT,
        "train_seeds": json.dumps(sorted(warm_seeds.union(seeds[0]))),
        "validation_seeds": json.dumps(seeds[1]),
        "visibility_trained": json.dumps(visibility_trained),
    }
    provenance = {
        "train_seeds": seeds[0],
        "validation_seeds": seeds[1],
        "samples": [str(path.resolve()) for path in args.samples],
        "warm_checkpoint": str(args.warm.resolve()) if args.warm else None,
    }
    train_log, val_log, best = [], [], math.inf
    for epoch in range(1, args.epochs + 1):
        train_losses = run_epoch(model, training, args.device, optimizer)
        val_losses, prediction, truth = run_epoch(model, validation, args.device)
        current = val_losses["loss"]
        if current < best:
            best = current
            with TemporaryDirectory(dir=args.out) as work:
                saved = Path(work) / "observer.safetensors"
                state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                save_file(state, saved, metadata=metadata | {"epoch": str(epoch)})
                saved.replace(args.out / saved.name)
        train_log.append({"epoch": epoch, **train_losses})
        val_log.append(
            {"epoch": epoch, **val_losses, **metrics(prediction, truth, visibility_trained)}
        )
        write_json(
            args.out / "train.json", provenance | {"rows": len(train_rows), "epochs": train_log}
        )
        write_json(
            args.out / "validation.json", provenance | {"rows": len(valid_rows), "epochs": val_log}
        )
        print(
            f"epoch {epoch} train {train_losses['loss']:.4f} validation {current:.4f}", flush=True
        )


def evaluate(args):
    (_, rows), seeds, _ = datasets(args.samples, training=False)
    with safe_open(args.checkpoint, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError("Unsupported seating observer checkpoint")
        if set(seeds[1]) & set(json.loads(metadata["train_seeds"])):
            raise ValueError("Validation contains scene seeds used to train the checkpoint")
        state = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
    model = SeatingObserver().to(args.device)
    model.load_state_dict(state, strict=True)
    losses, predicted, truth = run_epoch(
        model, DataLoader(rows, batch_size=args.batch_size), args.device
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.report,
        {
            "diagnostic_only": True,
            "checkpoint": str(args.checkpoint.resolve()),
            "training_epoch": int(metadata["epoch"]),
            "validation_seeds": seeds[1],
            "rows": len(rows),
            "gates": {
                "signal": SIGNAL_CONFIDENCE,
                "visibility": VISIBILITY_CONFIDENCE,
                "yaw_norm": MIN_YAW_NORM,
            },
            "losses": losses,
            **metrics(predicted, truth, json.loads(metadata["visibility_trained"])),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    score = commands.add_parser("evaluate")
    for command in (fit, score):
        command.add_argument("samples", type=Path, nargs="+")
        command.add_argument("--device", default="cuda")
        command.add_argument("--batch-size", type=int, default=64)
        command.add_argument("--threads", type=int, default=2)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--seed", type=int, default=2026)
    fit.add_argument("--lr", type=float, default=3e-4)
    fit.add_argument("--warm", type=Path)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("Batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    if args.command == "train":
        if args.epochs < 1 or not 0 < args.lr < math.inf:
            parser.error("Expected positive epochs and learning rate")
        train(args)
    else:
        if args.report.exists():
            parser.error("Reports must use a new path")
        evaluate(args)


if __name__ == "__main__":
    main()
