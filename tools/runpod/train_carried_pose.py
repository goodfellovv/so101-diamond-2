"""Train and validate the pinch-centric carried-cube model on full references."""

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from append_corrections import correction_source
from label_reference_contacts import CONFIRM_TICKS, PADS, TABLE
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from prepare_data import episode_stops
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from so101_diamond.carried_pose import OFFSET_SCALE_M, CarriedPose
from so101_diamond.grasp_frame import orthonormal_axes
from so101_diamond.held_orientation import CAMERA_KEYS, CROP_SIZE, STATE
from so101_diamond.joint_history import _read_dataset
from so101_diamond.macro_labels import _recorded_actions
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME, STATE_SPEC, _integration
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.sim import IMAGE_SIZE, DiamondSim


def carried_frames(bits: np.ndarray, grasped: np.ndarray) -> np.ndarray:
    airborne = (bits & (PADS | TABLE)) == PADS
    stable = airborne.copy()
    for delay in range(1, CONFIRM_TICKS):
        stable[delay:] &= airborne[:-delay]
        stable[:delay] = False
    rows = np.arange(len(grasped))
    return (grasped >= 0) & stable[rows, grasped.clip(min=0)]


def sample_rows(bits, carried, jaw, count, rng):
    changes = np.flatnonzero(
        np.r_[False, (carried[1:] != carried[:-1]) | (np.abs(np.diff(jaw)) > 0.02)]
    )
    transition = np.zeros(len(jaw), dtype=bool)
    transition[(changes[:, None] + np.arange(-3, 4)).clip(0, len(jaw) - 1)] = True
    contact = ((bits & PADS) != 0).any(axis=1)
    buckets = (
        transition,
        ~transition & carried,
        ~transition & ~carried & contact,
        ~transition & ~carried & ~contact,
    )
    chosen = []
    for bucket in buckets:
        pool = np.flatnonzero(bucket)
        chosen.extend(rng.choice(pool, min(len(pool), count // 4), replace=False))
    remaining = np.setdiff1d(np.arange(len(jaw)), chosen)
    chosen.extend(rng.choice(remaining, min(len(remaining), count - len(chosen)), replace=False))
    return np.sort(chosen).astype(np.int64)


def _video_batches(root, indices, states, backend):
    data = LeRobotDataset(
        "local/diamond-carried-pose", root=root, video_backend=backend, return_uint8=True
    )
    for start in range(0, len(indices), 64):
        ids = indices[start : start + 64]
        items = data.__getitems__(ids.tolist())
        if any(
            int(row["index"]) != index or not np.array_equal(row[STATE].numpy(), states[index])
            for row, index in zip(items, ids, strict=True)
        ):
            raise ValueError(f"Decoded frames do not match recorded row order in {root}")
        yield torch.stack([torch.stack([row[key] for key in CAMERA_KEYS]) for row in items])


def _render_rows(root, indices, states, stops, size):
    episodes = json.loads((root / "generation.json").read_text())["episodes"]
    actions = _recorded_actions(root, stops)
    with DiamondSim(image_size=size) as sim:
        for row, start, stop in zip(episodes, np.r_[0, stops[:-1]], stops, strict=True):
            seed = row["seed"]
            sim.reset(seed, row["group"], domain=row["domain"])
            with np.load(root / row["snapshot"], allow_pickle=False) as saved:
                if (
                    saved["state_spec"].item() != int(STATE_SPEC)
                    or saved["goal_hold"].item() != 0
                    or not np.array_equal(saved["state"], _integration(sim))
                ):
                    raise ValueError(f"Initial state differs from snapshot for seed {seed}")
            first, last = np.searchsorted(indices, (start, stop))
            wanted = set(indices[first:last])
            for index in range(start, stop):
                if index in wanted:
                    if not np.array_equal(sim.state, states[index]):
                        raise ValueError(
                            f"Recorded joint positions differ at row {index} in {root}"
                        )
                    observation = sim.observe()
                    yield torch.stack(
                        [torch.from_numpy(observation[key]).permute(2, 0, 1) for key in CAMERA_KEYS]
                    )
                sim.step(actions[index])
            if not sim.succeeded:
                raise ValueError(f"Verification replay failed to assemble seed {seed}")


@torch.no_grad()
def _inputs(root, model, args, indices, states, stops):
    joints = torch.from_numpy(states[indices])
    if args.q_only:
        return torch.empty(len(joints), 0, dtype=torch.uint8), joints
    if args.render_size is None:
        batches = _video_batches(root, indices, states, args.video_backend)
    else:
        replay = _render_rows(root, indices, states, stops, args.render_size)
        batches = (torch.stack(rows) for rows in batched(replay, 16))
    crops = torch.empty(
        (len(indices), len(CAMERA_KEYS), 3, CROP_SIZE, CROP_SIZE), dtype=torch.uint8
    )
    cursor = 0
    for images in batches:
        if images.dtype != torch.uint8:
            raise ValueError("Expected uint8 camera frames")
        span = slice(cursor, cursor + len(images))
        pinch, _ = model.pinch(joints[span].to(args.device))
        crops[span] = (
            (model.crop(images.to(args.device), pinch) * 255).round().to(torch.uint8).cpu()
        )
        cursor = span.stop
    if cursor != len(indices):
        raise ValueError(f"Expected {len(indices)} camera rows in {root}, got {cursor}")
    return crops, joints


def _reference_records(roots, labels):
    records = []
    offset = 0
    for root in roots:
        source, _ = correction_source(root)
        manifest = json.loads((root / "generation.json").read_text())
        features = json.loads((root / "meta/info.json").read_text())["features"]
        if manifest["outcome"] != FULL_REFERENCE_OUTCOME or any(
            features[key]["dtype"] != "video" for key in CAMERA_KEYS
        ):
            raise ValueError(f"Expected a full-reset video source in {root}")
        stops = episode_stops(root, source.episodes, source.frames)
        seeds = [row["seed"] for row in manifest["episodes"]]
        if source.episodes < 2:
            raise ValueError(f"At least two seed-disjoint episodes are required in {root}")
        records.append((root, offset, stops, seeds))
        offset += source.frames
    seeds = np.concatenate([seeds for _, _, _, seeds in records])
    ends = np.concatenate([start + stops for _, start, stops, _ in records])
    if (
        np.unique(seeds).size != len(seeds)
        or not np.array_equal(labels["episode_seed"], seeds)
        or not np.array_equal(labels["episode_stop"], ends)
    ):
        raise ValueError("Contact labels do not match the ordered video roots and episodes")
    return records, offset


def _reference_states(root, stops):
    states, episode_ids = _read_dataset(root)
    if states.shape != (stops[-1], len(JOINTS)) or not np.array_equal(
        episode_ids, np.repeat(np.arange(len(stops)), np.diff(stops, prepend=0))
    ):
        raise ValueError(f"Recorded states are misaligned in {root}")
    return states


def _validation_seeds(seeds, fraction, seed):
    count = min(len(seeds) - 1, max(1, round(fraction * len(seeds))))
    rank = sorted(seeds, key=lambda episode: np.random.default_rng([seed, episode]).random())
    return set(rank[:count])


def _load(model, args, *, expected_validation_split=None):
    with np.load(args.labels, allow_pickle=False) as labels:
        records, offset = _reference_records(args.roots, labels)
        bits = labels["contact_bits"]
        grasped = labels["grasped_cube"]
        poses = labels["grasped_pose_in_pinch"]
    if (
        bits.shape != (offset, CUBE_COUNT)
        or bits.dtype != np.uint8
        or grasped.shape != (offset,)
        or grasped.dtype != np.int8
        or not np.all((-1 <= grasped) & (grasped < CUBE_COUNT))
        or poses.shape != (offset, 9)
        or poses.dtype != np.float32
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Malformed frame-aligned contact data")
    split = {"train_seeds": [], "validation_seeds": []}
    holdouts = []
    for _, _, _, seeds in records:
        held_out = _validation_seeds(seeds, args.validation_fraction, args.seed)
        holdouts.append(held_out)
        for seed in seeds:
            split["validation_seeds" if seed in held_out else "train_seeds"].append(seed)
    validation_only = expected_validation_split is not None
    if validation_only and split != expected_validation_split:
        raise ValueError("Reconstructed episode split differs from the source model report")

    chunks = {1: []} if validation_only else {0: [], 1: []}
    for (root, offset, stops, seeds), held_out in zip(records, holdouts, strict=True):
        states = _reference_states(root, stops)
        indices, carried_all, validation = [], [], []
        for seed, start, stop in zip(seeds, np.r_[0, stops[:-1]], stops, strict=True):
            if validation_only and seed not in held_out:
                continue
            sl = slice(offset + start, offset + stop)
            carried = carried_frames(bits[sl], grasped[sl])
            rng = np.random.default_rng([args.seed, seed])
            rows = sample_rows(
                bits[sl], carried, states[start:stop, -1], args.frames_per_episode, rng
            )
            indices.extend(start + rows)
            carried_all.extend(carried[rows])
            validation.extend([seed in held_out] * len(rows))
        ids = np.asarray(indices)
        crops, joints = _inputs(root, model, args, ids, states, stops)
        targets = torch.from_numpy(poses[offset + ids])
        carried = torch.from_numpy(np.asarray(carried_all))
        validation = torch.as_tensor(validation)
        for group, data in chunks.items():
            select = validation if group else ~validation
            data.append((crops[select], joints[select], carried[select], targets[select]))
    datasets = {
        group: TensorDataset(*(torch.cat(parts) for parts in zip(*data, strict=True)))
        for group, data in chunks.items()
    }
    return datasets.get(0), datasets[1], split


def _cubic_targets(frames, orientations):
    return torch.einsum("bij,kij->bk", frames, orientations).argmax(dim=-1)


def _loss(model, features, carried, expected):
    held, center, orientation = features
    center_error = (center - expected[:, :3]) / OFFSET_SCALE_M
    if model.orientations is None:
        pose_error = torch.cat((center_error, orientation - expected[:, 3:]), dim=1)
        pose_loss = F.smooth_l1_loss(
            pose_error, torch.zeros_like(pose_error), reduction="none"
        ).mean(-1)
    else:
        frames = orthonormal_axes(expected[:, 3:]).transpose(-1, -2)
        closest = _cubic_targets(frames, model.orientations)
        orientation_loss = F.cross_entropy(orientation, closest, reduction="none")
        center_loss = F.smooth_l1_loss(
            center_error, torch.zeros_like(center_error), reduction="none"
        ).mean(-1)
        pose_loss = center_loss + 0.5 * orientation_loss
    return F.binary_cross_entropy_with_logits(held, carried.float()) + (
        pose_loss * carried
    ).sum() / carried.sum().clamp_min(1)


@torch.inference_mode()
def _evaluate(model, loader, device):
    scores, centers, angles, positives = [], [], [], []
    model.eval()
    for crops, joints, carried, expected in loader:
        logits, pose = model.classify(crops.to(device).float() / 255, joints.to(device))
        scores.append(logits.sigmoid().cpu())
        positives.append(carried)
        pose = pose.cpu()[carried]
        expected = expected[carried]
        centers.append((pose[:, :3] - expected[:, :3]).norm(dim=1) * 1000)
        cosine = (
            (orthonormal_axes(pose[:, 3:]) * orthonormal_axes(expected[:, 3:])).sum((1, 2)) - 1
        ) / 2
        angles.append(cosine.clamp(-1, 1).arccos().rad2deg())
    scores, positive = torch.cat(scores), torch.cat(positives)
    thresholds = {}
    for cutoff in (0.5, 0.8, 0.95):
        accepted = scores >= cutoff
        thresholds[str(cutoff)] = {
            "true_positive": int((accepted & positive).sum()),
            "false_positive": int((accepted & ~positive).sum()),
        }
    return {
        "frames": len(positive),
        "carried": int(positive.sum()),
        "thresholds": thresholds,
        "center_within_2p5_mm": int((torch.cat(centers) <= 2.5).sum()),
        "orientation_within_8_deg": int((torch.cat(angles) <= 8).sum()),
        **{
            key: dict(
                zip(
                    ("p50", "p90"),
                    torch.cat(parts).quantile(torch.tensor([0.5, 0.9])).tolist(),
                    strict=True,
                )
            )
            for key, parts in (("center_mm", centers), ("orientation_deg", angles))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new safetensors weights file")
    parser.add_argument("labels", type=Path, help="NPZ from label_reference_contacts.py")
    parser.add_argument("roots", nargs="+", type=Path, help="raw video roots in label order")
    parser.add_argument("--video-backend", default="torchcodec")
    parser.add_argument(
        "--render-size",
        type=int,
        choices=(IMAGE_SIZE, 256),
        help="replay and render sampled RGB observations at this size instead of decoding video",
    )
    parser.add_argument("--q-only", action="store_true")
    parser.add_argument("--rotation-classes", action="store_true", help="learn 24 signed rotations")
    parser.add_argument(
        "--geometry-scorer", action="store_true", help="score signed rotations at projected faces"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--frames-per-episode", type=int, default=48)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.frames_per_episode) < 1 or args.seed < 0:
        parser.error("Require positive training counts and a nonnegative seed")
    if not 0 < args.validation_fraction < 1:
        parser.error("Validation fraction must be between zero and one")
    if args.q_only and args.render_size is not None:
        parser.error("--render-size requires RGB inputs")
    if args.geometry_scorer and (args.q_only or not args.rotation_classes):
        parser.error("--geometry-scorer requires RGB inputs and --rotation-classes")
    report = args.output.with_suffix(".json")
    if args.output.suffix != ".safetensors" or args.output.exists() or report.exists():
        parser.error("Choose a new .safetensors output path")

    torch.manual_seed(args.seed)
    model = CarriedPose(
        q_only=args.q_only,
        rotation_classes=args.rotation_classes,
        geometry_scorer=args.geometry_scorer,
    ).to(args.device)
    train, validation, split = _load(model, args)
    for data in (train, validation):
        carried = data.tensors[2]
        if not carried.any() or carried.all():
            raise ValueError("Each split needs both carried and non-carried frames")

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    batches = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for crops, joints, carried, pose in batches:
            features = model.heads(crops.to(args.device).float() / 255, joints.to(args.device))
            loss = _loss(model, features, carried.to(args.device), pose.to(args.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(joints)
        losses.append(total / len(train))
        print(f"epoch {epoch + 1}/{args.epochs}, train loss {losses[-1]:.4f}", flush=True)
    metrics = _evaluate(model, DataLoader(validation, batch_size=args.batch_size), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_inputs = "q" if args.q_only else "rgb+q"
    render = {} if args.render_size is None else {"render_size": args.render_size}
    geometry = {"geometry_scorer": True} if args.geometry_scorer else {}
    orientation = "cubic24" if args.rotation_classes else "continuous"
    metadata = {
        "input": model_inputs,
        "orientation": orientation,
        **{key: json.dumps(value) for key, value in (render | geometry).items()},
    }
    save_file(model.cpu().state_dict(), args.output, metadata=metadata)
    report.write_text(
        json.dumps(
            dict(
                input=model_inputs,
                orientation=orientation,
                seed=args.seed,
                **render,
                **geometry,
                **split,
                train_loss=losses,
                validation=metrics,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {args.output} and {report}", flush=True)


if __name__ == "__main__":
    main()
