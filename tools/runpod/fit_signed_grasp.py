"""Fit one fixed signed-grasp readout on frozen native Q RGB features."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import SPLIT_SIZE, _load_act
from so101_diamond.macro_rollout import _macro_inputs, _pose_estimates
from so101_diamond.signed_grasp import (
    CONFIDENCE,
    FORMAT,
    MARGIN,
    SignedGraspHead,
    associate,
    candidate_features,
    direction_class,
    q_receipt,
    sha256_file,
)
from so101_diamond.sim import IMAGE_SIZE

UPDATES = 600
BATCH = 64
SEED = 21890
LR = 0.002


def _read(path):
    with np.load(path, allow_pickle=False) as archive:
        schema = {
            "rgb": ((len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
            "q": ((6,), np.float32),
            "seed": ((), np.int64),
            "domain": ((), np.uint8),
            "slot": ((), np.int8),
            "jaw_x_world": ((2,), np.float32),
            "target_xyz_m": ((3,), np.float32),
            "fit": ((), np.bool_),
            "stage": ((), np.uint8),
        }
        data = {key: archive[key] for key in schema}
    count = len(data["seed"])
    for key, (shape, dtype) in schema.items():
        value = data[key]
        if value.shape != (count, *shape) or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid exported signed-grasp array {key}")
    if (
        np.any((data["seed"] < 0) | (data["seed"] >= SPLIT_SIZE))
        or np.any((data["slot"] < 0) | (data["slot"] > 3))
        or not np.isin(data["stage"], (2, 3)).all()
        or not np.isin(data["domain"], (0, 1)).all()
        or not np.allclose(np.linalg.norm(data["jaw_x_world"], axis=1), 1, atol=0.001)
        or set(data["seed"][data["fit"]]) & set(data["seed"][~data["fit"]])
    ):
        raise ValueError("Invalid teacher labels or a non-disjoint physical family split")
    return data


@torch.inference_mode()
def _features(data, checkpoint, device):
    policy, preprocess, _ = _load_act(str(checkpoint), device)
    policy.eval()
    features, labels, indices = [], [], []
    refused = Counter()
    for first in range(0, len(data["rgb"]), 16):
        selected = range(first, min(first + 16, len(data["rgb"])))
        observations = [
            {key: rgb for key, rgb in zip(CAMERA_KEYS, data["rgb"][i], strict=True)}
            | {STATE: data["q"][i]}
            for i in selected
        ]
        inputs = _macro_inputs(preprocess, observations)
        poses = _pose_estimates(policy._estimate_poses(inputs), len(observations))
        for i, estimate in zip(selected, poses, strict=True):
            target = associate(estimate, data["target_xyz_m"][i])
            row = (
                candidate_features(estimate[target], data["q"][i], data["slot"][i])
                if target is not None else None
            )
            label = direction_class(row[0], data["jaw_x_world"][i]) if row is not None else None
            if label is None:
                reason = "association" if target is None else "pose" if row is None else "axis_alignment"
                refused[f"{'fit' if data['fit'][i] else 'holdout'}/{reason}"] += 1
                continue
            features.append(row[1])
            labels.append(label)
            indices.append(i)
    if not features:
        raise ValueError("No training geometry could be associated with native RGB estimates")
    return torch.from_numpy(np.stack(features)), torch.tensor(labels), np.asarray(indices), dict(refused)


@torch.inference_mode()
def _metrics(head, x, y, mask, domains, stages):
    logits = head(x[mask])
    y = y[mask]
    top, index = logits.softmax(-1).topk(2)
    confident = (top[:, 0] >= CONFIDENCE) & (top[:, 0] - top[:, 1] >= MARGIN)
    correct = index[:, 0] == y

    def count(subset):
        return dict(
            rows=int(subset.sum()),
            correct=int((correct & subset).sum()),
            confident=int((confident & subset).sum()),
            confident_correct=int((correct & confident & subset).sum()),
        )

    return dict(
        mean_ce=float(F.cross_entropy(logits, y)),
        **count(torch.ones_like(correct)),
        by_domain={label: count(domains[mask] == i) for i, label in enumerate(("grid", "continuous"))},
        by_stage={str(stage): count(stages[mask] == stage) for stage in (2, 3)},
    )


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _fit(args, output):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    data = _read(args.features)
    x, y, indices, refused = _features(data, args.q, args.encoder_device)
    fit, domains, stages, seeds = (data[key][indices] for key in ("fit", "domain", "stage", "seed"))
    if len(set(seeds[fit])) < 16 or len(set(seeds[~fit])) < 6 or set(domains[~fit]) != {0, 1}:
        raise ValueError("Insufficient associated train or disjoint domain holdout families")
    families = Counter(seeds[fit])
    weights = torch.tensor([1 / families[seed] if used else 0 for seed, used in zip(seeds, fit)], dtype=torch.float32)
    sampler = torch.Generator().manual_seed(SEED)
    head = SignedGraspHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.001)
    losses = []
    for step in range(1, UPDATES + 1):
        ids = torch.multinomial(weights, min(BATCH, int(fit.sum())), replacement=True, generator=sampler)
        loss = F.cross_entropy(head(x[ids]), y[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0:
            losses.append(dict(
                step=step, loss=float(loss.detach()),
                fit=_metrics(head, x, y, fit, domains, stages),
                holdout=_metrics(head, x, y, ~fit, domains, stages),
            ))
            _json(output / "loss.json", losses)
    receipt = q_receipt(args.q)
    data_sha = sha256_file(args.features)
    filename = "signed-grasp.safetensors"
    save_file(head.state_dict(), output / filename, metadata={
        "format": FORMAT,
        "frozen_q": json.dumps(receipt, sort_keys=True),
        "data_sha256": data_sha,
    })
    _json(output / "checkpoints.json", [{"step": UPDATES, "path": filename, "sha256": sha256_file(output / filename)}])
    _json(output / "receipt.json", dict(
        format=FORMAT, data_sha256=data_sha, frozen_q=receipt, seed=SEED, updates=UPDATES,
        batch_size=BATCH, learning_rate=LR, selection="fixed last update", exported=len(data["seed"]),
        accepted=len(indices), rejected=refused,
        fit_families=sorted(set(seeds[fit].tolist())), holdout_families=sorted(set(seeds[~fit].tolist())),
        confidence=CONFIDENCE, margin=MARGIN,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("q", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoder-device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        result = Path(work) / "result"
        result.mkdir()
        _fit(args, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
