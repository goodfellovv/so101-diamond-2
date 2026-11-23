"""Fit a clearance risk and motion head from sealed, family-separated RGB data."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from native_held_release import write_json
from so101_diamond.clearance import (
    FORMAT,
    RISK_THRESHOLD,
    ClearanceHead,
    decode_action,
    encode_action,
    load_observer,
    observable_features,
)

FIELDS = (
    "rgb", "q", "joint_history", "motion_history", "proposal", "role", "seed", "domain",
    "fit", "risk", "teacher_valid", "teacher_position_m", "teacher_speed_m_s",
    "teacher_settle_ticks",
)
CHECKPOINT_STEPS = (100, 300, 600)
RISK_BATCH = 32
MOTION_BATCH = 16


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def batches(sources, observer, device):
    observations, labels = [], {}
    by_family = {}
    for source in sources:
        with np.load(source, allow_pickle=False) as stored:
            data = {key: stored[key] for key in FIELDS}
        n = len(data["seed"])
        if data["rgb"].shape != (n, 2, 144, 144, 3) or data["rgb"].dtype != np.uint8:
            raise ValueError(f"Expected registered camera frames in {source}")
        for domain, seed, fit in zip(data["domain"], data["seed"], data["fit"], strict=True):
            family = (int(domain), int(seed) % 1000000)
            if by_family.setdefault(family, bool(fit)) != bool(fit):
                raise ValueError(f"Physical family in both splits: {family}")
        if not np.isin(data["risk"], (-1, 0, 1)).all() or not np.isin(data["role"], (0, 1)).all():
            raise ValueError("Unexpected risk or actor labels")
        valid = data["teacher_valid"].astype(bool)
        if (valid & (data["risk"] != 1)).any():
            raise ValueError("Only positively labelled risks may carry teacher motion")
        for start in range(0, n, 24):
            part = slice(start, start + 24)
            image = torch.as_tensor(data["rgb"][part], device=device).permute(0, 1, 4, 2, 3)
            inputs = [torch.as_tensor(data[name][part], dtype=torch.float32, device=device)
                      for name in ("q", "joint_history", "motion_history", "proposal", "role")]
            observations.append(observable_features(observer, image, *inputs).clone())
        for key in FIELDS[5:]:
            labels.setdefault(key, []).append(torch.as_tensor(data[key], device=device))
    return torch.cat(observations), {key: torch.cat(parts) for key, parts in labels.items()}


def summarize(head, features, data, target, scope):
    with torch.no_grad():
        logits, motion = head(features)
        predicted = logits.sigmoid() >= RISK_THRESHOLD
        actual = data["risk"] == 1
        valid = scope & (data["risk"] >= 0)
        positives, negatives = valid & actual, valid & ~actual
        has_action = scope & data["teacher_valid"].bool()
        error = (decode_action(motion[has_action]) - decode_action(target[has_action])).abs()
        return dict(
            positives=int(positives.sum()), negatives=int(negatives.sum()),
            true_positive=int((predicted & positives).sum()),
            false_positive=int((predicted & negatives).sum()),
            teacher_actions=int(has_action.sum()),
            action_mae_height_m_speed_m_s_settle_ticks=(error.mean(0).tolist() if len(error) else None),
        )


def save(head, optimizer, step, args, generator, metadata):
    folder = args.output / "checkpoints" / f"{step:06d}"
    folder.mkdir(parents=True)
    weights = folder / "clearance.safetensors"
    pending = weights.with_suffix(".pending")
    save_file({key: tensor.cpu() for key, tensor in head.state_dict().items()}, pending, metadata)
    pending.replace(weights)
    state = folder / "training-state.pt"
    pending = state.with_suffix(".pending")
    torch.save(dict(step=step, optimizer=optimizer.state_dict(), sampler_rng=generator.get_state(),
                    torch_rng=torch.get_rng_state()), pending)
    pending.replace(state)
    return dict(weights=sha(weights), training_state=sha(state))


def fit(args):
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    observer = load_observer(args.staged_slots_checkpoint, args.device)
    x, data = batches(args.inputs, observer, args.device)
    risk = data["risk"]
    fitted = data["fit"].bool()
    motion_valid = data["teacher_valid"].bool()
    actor = data["role"]
    domain = data["domain"]
    pools = [(fitted & scope).nonzero(as_tuple=True)[0]
             for scope in (risk == 1, risk == 0, motion_valid)]
    if not all(len(rows) for rows in pools):
        raise ValueError("Training needs positive and clean boundaries with certified motion targets")
    if not all((~fitted & (risk == label)).any().item() for label in (0, 1)):
        raise ValueError("A held physical-family split needs both risk classes for measurement")
    y = encode_action(data["teacher_position_m"][:, 2].float(),
                      data["teacher_speed_m_s"].float(), data["teacher_settle_ticks"].float())
    if not torch.isfinite(x).all() or not torch.isfinite(y[motion_valid]).all():
        raise ValueError("Nonfinite observable features or teacher motion")
    head = ClearanceHead().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    count = sum(len(rows) for rows in pools[:2])
    metadata = dict(format=FORMAT, staged_slots_sha256=sha(args.staged_slots_checkpoint),
                    inputs=json.dumps({str(path): sha(path) for path in args.inputs}, sort_keys=True))
    args.output.mkdir(parents=True)
    report = dict(
        format=FORMAT, metadata=metadata, random_seed=args.seed, risk_batch_size=RISK_BATCH,
        action_batch_size=MOTION_BATCH, classification_train_rows=count,
        action_train_rows=len(pools[2]), risk_threshold=RISK_THRESHOLD, checkpoints={},
    )

    def sample(pool, size):
        return pool[torch.randint(len(pool), (size,), generator=generator, device=args.device)]

    with (args.output / "train-loss.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("steps", "epochs", "loss", "risk_loss", "motion_loss"))
        for step in range(1, CHECKPOINT_STEPS[-1] + 1):
            ids = torch.cat([sample(pool, RISK_BATCH // 2) for pool in pools[:2]])
            teachers = sample(pools[2], MOTION_BATCH)
            logits, actions = head(x[torch.cat((ids, teachers))])
            classification = F.binary_cross_entropy_with_logits(logits[:RISK_BATCH], risk[ids].float())
            regression = F.smooth_l1_loss(actions[RISK_BATCH:], y[teachers], beta=0.1)
            loss = classification + regression
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0:
                writer.writerow((step, step * RISK_BATCH / count, loss.item(),
                                 classification.item(), regression.item()))
                stream.flush()
                print(f"{step=} {loss.item():.6f}", flush=True)
            if step in CHECKPOINT_STEPS:
                scopes = {"fit": fitted, "held": ~fitted}
                for index, name in enumerate(("grid", "continuous")):
                    for j, role in enumerate(("q", "late_assembly")):
                        scopes[f"held_{name}_{role}"] = ~fitted & (domain == index) & (actor == j)
                report["checkpoints"][str(step)] = dict(
                    sha256=save(head, optimizer, step, args, generator, metadata),
                    metrics={key: summarize(head, x, data, y, scope) for key, scope in scopes.items()},
                )
                write_json(args.output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="cuda")
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
