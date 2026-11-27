"""Fine-tune the same LeRobot ACT on matched first-grasp window schedules."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from first_grasp import CHUNK_SIZE, REPO_ID, load_actor, write_json
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

from so101_diamond.sim import FPS

BATCH_SIZE = 16
SUPPLEMENT_PER_BATCH = 4
TRAIN_SEED = 2026
STEPS = 6000


def batches(common, supplement, variant, steps):
    """Use the same base frame indices and the same matched offsets in both branches."""
    rng = np.random.default_rng(TRAIN_SEED)
    base = rng.integers(common, size=(steps, BATCH_SIZE - SUPPLEMENT_PER_BATCH))
    offset = rng.integers(supplement, size=(steps, SUPPLEMENT_PER_BATCH))
    first = common + (supplement if variant == "dagger" else 0)
    return np.hstack((base, first + offset)).tolist()


def open_dataset(path, backend):
    return LeRobotDataset(
        REPO_ID,
        root=path,
        delta_timestamps={"action": [i / FPS for i in range(CHUNK_SIZE)]},
        video_backend=backend,
        return_uint8=True,
    )


def train(args):
    if args.steps < 1:
        raise ValueError("Training requires at least one update")
    torch.manual_seed(TRAIN_SEED)
    actor = load_actor(args.checkpoint, args.device)
    dataset = open_dataset(args.dataset, args.video_backend)
    manifest = json.loads((args.dataset / "pairs.json").read_text())
    common, supplement = manifest["common_frames"], manifest["supplemental_frames"]
    if len(dataset) != common + 2 * supplement or min(common, supplement) <= 0:
        raise ValueError("Dataset does not match the paired frame manifest")
    for pair in manifest["pairs"]:
        expected = pair["frames"]
        for branch in ("control", "dagger"):
            episode = dataset.meta.episodes[pair[f"{branch}_episode"]]
            if episode["length"] != expected:
                raise ValueError(f"Unexpected {branch} episode length in {pair}")

    fit(
        args,
        actor,
        dataset,
        batches(common, supplement, args.variant, args.steps),
        base_window_draws=args.steps * (BATCH_SIZE - SUPPLEMENT_PER_BATCH),
        supplemental_window_draws=args.steps * SUPPLEMENT_PER_BATCH,
    )


def fit(args, actor, dataset, batch_schedule, **training_details):
    policy, preprocess, postprocess = actor
    cuda = args.device == "cuda"
    loader = DataLoader(
        dataset,
        batch_sampler=batch_schedule,
        num_workers=args.workers,
        pin_memory=cuda,
        generator=torch.Generator().manual_seed(TRAIN_SEED),
    )
    preset = policy.config.get_optimizer_preset()
    optimizer = preset.build(policy.get_optim_params())
    policy.train()
    args.output.mkdir(parents=True, exist_ok=False)
    logs = []
    pending = []
    started = time.monotonic()
    for step, batch in enumerate(loader, 1):
        for key in dataset.meta.camera_keys:
            batch[key] = batch[key].to(device=args.device, dtype=torch.float32).div_(255)
        batch = preprocess(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=cuda):
            loss, metrics = policy(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), preset.grad_clip_norm, error_if_nonfinite=True
        )
        optimizer.step()
        pending.append(dict(metrics, loss=loss.item(), grad_norm=grad_norm.item()))
        if step % 100 == 0 or step == args.steps:
            row = dict(
                step=step,
                elapsed_s=time.monotonic() - started,
                **{key: float(np.mean([item[key] for item in pending])) for key in pending[0]},
            )
            print(json.dumps(row), flush=True)
            logs.append(row)
            pending.clear()
    policy.save_pretrained(args.output)
    preprocess.save_pretrained(args.output)
    postprocess.save_pretrained(args.output)
    write_json(
        args.output / "training.json",
        dict(
            variant=args.variant,
            steps=args.steps,
            seed=TRAIN_SEED,
            device=args.device,
            precision="bf16" if cuda else "fp32",
            torch=torch.__version__,
            batch_size=BATCH_SIZE,
            initializer=str(args.checkpoint),
            **training_details,
            logs=logs,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("control", "dagger"))
    for name in ("checkpoint", "dataset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--video-backend", default="torchcodec", choices=("torchcodec", "pyav"))
    train(parser.parse_args())


if __name__ == "__main__":
    main()
