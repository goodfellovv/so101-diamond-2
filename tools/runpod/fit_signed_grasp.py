"""Fit one fixed signed-grasp readout on frozen native Q RGB features."""

import argparse
import json
from collections import Counter
from pathlib import Path
from shutil import copytree
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file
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
SAVE_STEPS = (300, 600)
BATCH = 64
SEED = 21890
LR = 0.002
MODEL_FILE = "signed-grasp.safetensors"
STATE_FILES = ("optimizer.pt", "arrays.safetensors", "loss.json")


def _read(path):
    with np.load(path, allow_pickle=False) as archive:
        schema = {
            "rgb": ((len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
            "q": ((6,), np.float32),
            "seed": ((), np.int64),
            "domain": ((), np.int8),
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
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _prepare(args):
    data = _read(args.features)
    x, y, indices, refused = _features(data, args.q, args.encoder_device)
    arrays = {key: torch.from_numpy(data[key][indices]) for key in ("fit", "domain", "stage", "seed")}
    return dict(x=x, y=y, **arrays), len(data["seed"]), refused


def _checkpoint(directory, head, optimizer, sampler, arrays, losses, receipt, step):
    target = directory / f"{step:06d}"
    with TemporaryDirectory(dir=directory) as work:
        result = Path(work) / "checkpoint"
        state = result / "training_state"
        state.mkdir(parents=True)
        save_file(head.state_dict(), result / MODEL_FILE, metadata={
            "format": FORMAT,
            "frozen_q": json.dumps(receipt["frozen_q"], sort_keys=True),
            "data_sha256": receipt["data_sha256"],
        })
        torch.save(optimizer.state_dict(), state / "optimizer.pt")
        save_file(arrays | {"sampler_rng": sampler.get_state(), "torch_rng": torch.get_rng_state()},
                  state / "arrays.safetensors")
        _json(state / "loss.json", losses)
        _json(state / "training_state.json", {
            "step": step,
            "receipt": receipt,
            "samples_seen": losses[-1]["samples_seen"],
            "model_sha256": sha256_file(result / MODEL_FILE),
            "files": {name: sha256_file(state / name) for name in STATE_FILES},
        })
        result.rename(target)
    return target


def _restore_checkpoint(checkpoint, source, schedule):
    state = checkpoint / "training_state"
    saved = json.loads((state / "training_state.json").read_bytes())
    old_receipt = saved["receipt"]
    step = saved["step"]
    if (
        step not in SAVE_STEPS[:-1] or checkpoint.name != f"{step:06d}"
        or any(old_receipt.get(key) != value for key, value in (source | schedule).items())
        or saved["model_sha256"] != sha256_file(checkpoint / MODEL_FILE)
        or saved["files"] != {name: sha256_file(state / name) for name in STATE_FILES}
    ):
        raise ValueError("Resume requires a verified intermediate checkpoint from this exact fit")
    losses = json.loads((state / "loss.json").read_bytes())
    if (
        not losses or losses[-1]["step"] != step
        or saved["samples_seen"] != step * old_receipt["effective_batch_size"]
        or losses[-1]["samples_seen"] != saved["samples_seen"]
    ):
        raise ValueError("Intermediate checkpoint sample accounting differs")
    arrays = load_file(state / "arrays.safetensors", device="cpu")
    rng = arrays.pop("sampler_rng"), arrays.pop("torch_rng")
    return saved, arrays, rng, losses


def _index(output, checkpoints):
    _json(output / "checkpoints.json", [
        {
            "step": int(checkpoint.name),
            "path": str((checkpoint / MODEL_FILE).relative_to(output)),
            "sha256": sha256_file(checkpoint / MODEL_FILE),
            "training_state": str((checkpoint / "training_state").relative_to(output)),
        }
        for checkpoint in checkpoints
    ])


def _fit(args, output):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    source = {"format": FORMAT, "data_sha256": sha256_file(args.features), "frozen_q": q_receipt(args.q)}
    schedule = dict(
        seed=SEED, updates=UPDATES, archive_steps=list(SAVE_STEPS),
        batch_size=BATCH, learning_rate=LR, selection="fixed last update",
        confidence=CONFIDENCE, margin=MARGIN,
    )
    saved, losses, checkpoints = None, [], []
    resume = getattr(args, "resume_checkpoint", None)
    if resume is None:
        arrays, exported, refused = _prepare(args)
    else:
        saved, arrays, rng, losses = _restore_checkpoint(resume, source, schedule)
        exported, refused = (saved["receipt"][key] for key in ("exported", "rejected"))
    x, y = arrays["x"], arrays["y"]
    fit, domains, stages, seeds = (arrays[key].numpy() for key in ("fit", "domain", "stage", "seed"))
    if len(set(seeds[fit])) < 16 or len(set(seeds[~fit])) < 6 or set(domains[~fit]) != {0, 1}:
        raise ValueError("Insufficient associated train or disjoint domain holdout families")
    fit_rows = int(fit.sum())
    batch = min(BATCH, fit_rows)
    receipt = source | schedule | dict(
        exported=exported, accepted=len(y), rejected=refused, effective_batch_size=batch,
        fit_rows=fit_rows, fit_families=sorted(set(seeds[fit].tolist())),
        holdout_families=sorted(set(seeds[~fit].tolist())),
    )
    if saved is not None and receipt != saved["receipt"]:
        raise ValueError("Resumed encoded rows differ from the archived receipt")
    families = Counter(seeds[fit])
    weights = torch.tensor(
        [1 / families[seed] if used else 0 for seed, used in zip(seeds, fit, strict=True)],
        dtype=torch.float32,
    )
    sampler = torch.Generator().manual_seed(SEED)
    head = SignedGraspHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.001)
    directory = output / "checkpoints"
    directory.mkdir()
    first = 1
    if saved is not None:
        head.load_state_dict(load_file(resume / MODEL_FILE, device="cpu"))
        optimizer.load_state_dict(torch.load(
            resume / "training_state" / "optimizer.pt", map_location="cpu", weights_only=True
        ))
        sampler.set_state(rng[0])
        torch.set_rng_state(rng[1])
        first = saved["step"] + 1
        copied = directory / resume.name
        copytree(resume, copied)
        checkpoints.append(copied)
        _json(output / "loss.json", losses)
        _index(output, checkpoints)
    _json(output / "receipt.json", receipt)
    for step in range(first, UPDATES + 1):
        ids = torch.multinomial(weights, batch, replacement=True, generator=sampler)
        loss = F.cross_entropy(head(x[ids]), y[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step in SAVE_STEPS:
            losses.append(dict(
                step=step, loss=float(loss.detach()),
                effective_batch_size=batch, samples_seen=step * batch, epoch=step * batch / fit_rows,
                fit=_metrics(head, x, y, fit, domains, stages),
                holdout=_metrics(head, x, y, ~fit, domains, stages),
            ))
            _json(output / "loss.json", losses)
        if step in SAVE_STEPS:
            checkpoints.append(_checkpoint(directory, head, optimizer, sampler, arrays, losses, receipt, step))
            _index(output, checkpoints)
    (output / MODEL_FILE).hardlink_to(directory / f"{UPDATES:06d}" / MODEL_FILE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("q", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoder-device", default="cuda")
    parser.add_argument("--resume-checkpoint", type=Path, help="Verified step-300 archival checkpoint")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    _fit(args, args.output)


if __name__ == "__main__":
    main()
