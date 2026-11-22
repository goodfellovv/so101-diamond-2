"""Train the staged-slot observer on verified full-reset reference videos."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset
from train_carried_pose import (
    _reference_records,
    _reference_states,
    _validation_seeds,
    _video_batches,
)

from so101_diamond.scene import CUBE_COUNT
from so101_diamond.staged_slots import PATCH_SHAPE, StagedSlots, slot_metrics, slot_targets


def sample_rows(targets, count, rng):
    changes = np.flatnonzero((targets[1:] != targets[:-1]).any(-1)) + 1
    transition = np.zeros(len(targets), dtype=bool)
    transition[(changes[:, None] + np.arange(-3, 4)).clip(0, len(targets) - 1)] = True
    unsettled = (targets == 1).any(-1)
    selected = []
    for mask in (transition, unsettled & ~transition):
        pool = np.flatnonzero(mask)
        selected.extend(rng.choice(pool, min(len(pool), count // 3), replace=False))
    remaining = np.setdiff1d(np.arange(len(targets)), selected)
    selected.extend(
        rng.choice(remaining, min(len(remaining), count - len(selected)), replace=False)
    )
    return np.sort(selected).astype(np.int64)


def _targets(labels, frames):
    staged = labels["staged_cube"]
    xy = labels["staging_xy_error_m"]
    height = labels["cube_height_error_m"]
    if (
        staged.shape != (frames, CUBE_COUNT)
        or staged.dtype != np.int8
        or np.any((staged < -1) | (staged >= CUBE_COUNT))
        or xy.shape != (frames, CUBE_COUNT, CUBE_COUNT)
        or height.shape != staged.shape
        or any(not np.isfinite(array).all() or (array < 0).any() for array in (xy, height))
    ):
        raise ValueError("Invalid frame-aligned staging labels")
    return slot_targets(xy, height, staged >= 0)


@torch.no_grad()
def _load(model, args):
    with np.load(args.labels, allow_pickle=False) as labels:
        records, frames = _reference_records(args.roots, labels)
        targets = _targets(labels, frames)
    frame_limit = sum(
        min(stops[-1], args.frames_per_episode * len(seeds)) for _, _, stops, seeds in records
    )
    if 2 * frame_limit * np.prod(PATCH_SHAPE) >= 1 << 30:
        raise ValueError("Selected camera crops would exceed the 1 GiB cache budget")
    datasets = [[], []]
    provenance = {"train_seeds": [], "validation_seeds": [], "cached_rgb_bytes": 0}
    for root, offset, stops, seeds in records:
        states = _reference_states(root, stops)
        held_out = _validation_seeds(seeds, args.validation_fraction, args.seed)
        indices, validation = [], []
        for seed, start, stop in zip(seeds, np.r_[0, stops[:-1]], stops, strict=True):
            rows = sample_rows(
                targets[offset + start : offset + stop],
                args.frames_per_episode,
                np.random.default_rng([args.seed, seed]),
            )
            indices.extend(start + rows)
            validation.extend([seed in held_out] * len(rows))
            provenance["validation_seeds" if seed in held_out else "train_seeds"].append(seed)
        ids = np.asarray(indices)
        crops = torch.empty((len(ids), *PATCH_SHAPE), dtype=torch.uint8)
        cursor = 0
        for images in _video_batches(root, ids, states, args.video_backend):
            if images.dtype != torch.uint8:
                raise ValueError("Expected uint8 camera frames")
            projected = model.crop(images.to(args.device))
            crops[cursor : cursor + len(images)] = (255 * projected).round().to(torch.uint8).cpu()
            cursor += len(images)
        if cursor != len(ids):
            raise ValueError(f"Expected {len(ids)} video frames, decoded {cursor} in {root}")
        joints, expected = torch.from_numpy(states[ids]), torch.from_numpy(targets[offset + ids])
        mask = torch.tensor(validation, dtype=torch.bool)
        for group, selected in enumerate((~mask, mask)):
            datasets[group].append(
                TensorDataset(crops[selected], joints[selected], expected[selected])
            )
        provenance["cached_rgb_bytes"] += crops.numel()
    return *datasets, provenance


@torch.inference_mode()
def _evaluate(model, loader, device):
    model.eval()
    logits, labels = [], []
    for rgb, q, targets in loader:
        logits.append(model.classify(rgb.to(device).float() / 255, q.to(device)).cpu())
        labels.append(targets)
    predicted, expected = torch.cat(logits), torch.cat(labels)
    return {"frames": len(expected), **slot_metrics(predicted, expected)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .safetensors path")
    parser.add_argument("labels", type=Path, help="NPZ from label_reference_contacts.py")
    parser.add_argument("roots", nargs="+", type=Path, help="raw video roots in label order")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-backend", default="torchcodec")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--frames-per-episode", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.frames_per_episode <= 64 or min(args.epochs, args.batch_size) < 1:
        parser.error("Require 1–64 frames per episode and positive epoch and batch counts")
    if args.seed < 0 or not 0 < args.validation_fraction < 1:
        parser.error("Require a nonnegative seed and a validation fraction between 0 and 1")
    report = args.output.with_suffix(".json")
    if args.output.suffix != ".safetensors" or args.output.exists() or report.exists():
        parser.error("Choose a new .safetensors output path")

    torch.manual_seed(args.seed)
    model = StagedSlots().to(args.device)
    train, validation, provenance = _load(model, args)
    counts = sum(torch.bincount(ds.tensors[-1].long().flatten(), minlength=3) for ds in train)
    if (counts == 0).any():
        raise ValueError(f"All three slot states need training observations: {counts.tolist()}")
    weights = (counts.max() / counts).sqrt().clamp(max=4).to(args.device)
    batches = DataLoader(ConcatDataset(train), batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for rgb, q, targets in batches:
            logits = model.classify(rgb.to(args.device).float() / 255, q.to(args.device))
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets.to(args.device).long().flatten(), weights
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(rgb)
        losses.append(total / len(batches.dataset))
        print(f"epoch {epoch + 1}/{args.epochs}, train loss {losses[-1]:.4f}", flush=True)
    scores = _evaluate(
        model, DataLoader(ConcatDataset(validation), batch_size=args.batch_size), args.device
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.cpu().state_dict(), args.output, metadata={"model": "staged_slots"})
    result = dict(
        seed=args.seed,
        **provenance,
        training_by_state=counts.tolist(),
        train_loss=losses,
        validation=scores,
    )
    report.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(f"Wrote {args.output} and {report}", flush=True)


if __name__ == "__main__":
    main()
