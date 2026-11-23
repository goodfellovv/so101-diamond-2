"""Distill fully executed native ACT query prefixes into the incumbent motion readout."""

import argparse
import json
import math
import shutil
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.functional import smooth_l1_loss

from record_training import write_json
from so101_diamond.cube_labels import POSITION_SCALE_M
from so101_diamond.grasp_frame import orthonormal_axes
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.macro_rollout import _macro_inputs
from so101_diamond.motion_context import MOTION_HISTORY

CAMERAS = ("observation.images.overhead", "observation.images.oblique")
DOMAINS = ("grid", "continuous")
SCHEMA = "so101_paired_native_q_queries_v1"
# Native Q rows 3:8 hold query/grasp gates and unused spatial-PoseMove slots.
TRAIN_ROWS = (0, 1, 2, *range(8, 20))
HEAD_KEYS = {"model.action_head.weight", "model.action_head.bias"}
WEIGHTS = "model.safetensors"
STEPS, BATCH, LR, SEED = 1200, 16, 1e-5, 2341
LOG_EVERY = 100
SHAPES = {
    "rgb": (np.uint8, (2, 144, 144, 3)),
    "joints": (np.float32, (6,)),
    "joint-history": (np.float32, (3, 6)),
    "motion-history": (np.float32, (2, 21)),
    "proposals": (np.float32, (10, 25)),
    "mask": (np.bool_, (10,)),
    "actor": (np.uint8, ()),
}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Queries:
    def __init__(self, root, incumbent):
        self.receipt = json.loads((root / "receipt.json").read_text())
        if (
            self.receipt["schema"] != SCHEMA or self.receipt["split"] != "train"
            or self.receipt["official_score_eligible"] is not False
            or tuple(self.receipt["camera_keys"]) != CAMERAS
            or self.receipt["admission"]["ready"] is not True
        ):
            raise ValueError("Expected training-only native overhead/oblique query receipts")
        source = self.receipt["actors"]["q"]["files"]
        local = {WEIGHTS, "config.json", *(path.name for path in incumbent.glob("policy_*processor*"))}
        if set(source) != local or any(sha(incumbent / name) != source[name] for name in local):
            raise ValueError("The Q weights, config or processors differ from the verified replay source")
        names = ("queries.json", *(f"{key}.npy" for key in SHAPES))
        for name in names:
            expected = self.receipt["files"][name]
            path = root / name
            if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
                raise ValueError(f"Query artifact differs from its receipt: {name}")
        self.rows = json.loads((root / "queries.json").read_text())
        if len(self.rows) != self.receipt["queries"] or not self.rows:
            raise ValueError("The verified query count does not match the manifest")
        self.arrays = {}
        for key, (dtype, shape) in SHAPES.items():
            array = np.load(root / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            if array.shape != (len(self.rows), *shape) or array.dtype != dtype:
                raise ValueError(f"Unexpected native query array layout: {key}")
            self.arrays[key] = array
        self.fit = defaultdict(lambda: defaultdict(list))
        self.holdout = defaultdict(list)
        self._index()

    def _index(self):
        seen, families, partitions = set(), {}, {}
        represented_ticks = 0
        horizons = np.arange(10)
        for i, row in enumerate(self.rows):
            actor, domain, seed = row["actor"], row["domain"], row["seed"]
            partition, spans, tick = row["partition"], row["spans"], row["tick"]
            identity = (domain, row["group"], row["arm_profile"])
            query = (seed, actor, row["query_index"])
            if (
                i != row["index"] or type(seed) is not int or not 0 <= seed < 1_000_000
                or domain not in DOMAINS or actor not in (0, 1) or actor != self.arrays["actor"][i]
                or partition not in ("fit", "q_holdout") or (partition == "q_holdout" and actor != 0)
                or not 1 <= len(spans) <= 6 or query in seen
                or families.setdefault(seed, identity) != identity
                or partitions.setdefault(seed, partition) != partition
                or not np.array_equal(self.arrays["mask"][i], horizons < len(spans))
            ):
                raise ValueError(f"Invalid train-family or executed prefix receipt at row {i}")
            # The native trace numbers macro calls for the whole episode, including other roles.
            first_macro = spans[0]["macro"]
            for offset, span in enumerate(spans):
                if (
                    first_macro < 1 or span["macro"] != first_macro + offset
                    or not 0 <= tick == span["start"] < span["stop"] <= 3600
                ):
                    raise ValueError(f"Invalid executed macro span at row {i}")
                tick = span["stop"]
            represented_ticks += tick - row["tick"]
            seen.add(query)
            if partition == "fit":
                self.fit[actor, domain][seed].append(i)
            else:
                self.holdout[domain].append(i)
        if set(self.fit) != {(actor, domain) for actor in (0, 1) for domain in DOMAINS}:
            raise ValueError("Fit data must cover Q and P108 in both domains")
        admitted = self.receipt["admission"]["per_domain"]
        if any(len(self.fit[1, domain]) != admitted[domain]
               or len(self.fit[0, domain]) != admitted[domain] for domain in DOMAINS):
            raise ValueError("Fit families do not match the verified paired-success admission")
        if set(self.holdout) != set(DOMAINS) or any(
            len({self.rows[i]["seed"] for i in indices}) != 1 for indices in self.holdout.values()
        ):
            raise ValueError("Expected one disjoint Q-preservation family per domain")
        if sorted(seed for seed, part in partitions.items() if part == "q_holdout") != sorted(
            self.receipt["holdout_q_seeds"]
        ) or represented_ticks != self.receipt["represented_servo_frames"]:
            raise ValueError("Holdout families or executed duration differ from the replay receipt")
        for name in ("joints", "joint-history", "motion-history", "proposals"):
            array = self.arrays[name]
            values = array[self.arrays["mask"]] if name == "proposals" else array
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite recorded query values in {name}")

    def sample(self, rng):
        indices = []
        for family in self.fit.values():
            seeds = sorted(family)
            for seed in rng.choice(seeds, size=BATCH // 4):
                indices.append(rng.choice(family[seed]))
        return rng.permutation(indices)

    def batch(self, indices, preprocess, device):
        arrays = {name: self.arrays[name][indices] for name in SHAPES}
        observations = [
            {
                CAMERAS[0]: rgb[0], CAMERAS[1]: rgb[1], "observation.state": q,
                JOINT_HISTORY: joint_history, MOTION_HISTORY: motion_history,
            }
            for rgb, q, joint_history, motion_history in zip(
                arrays["rgb"], arrays["joints"], arrays["joint-history"], arrays["motion-history"],
                strict=True,
            )
        ]
        return _macro_inputs(preprocess, observations), *(
            torch.as_tensor(arrays[name], device=device) for name in ("proposals", "mask", "actor")
        )


def motion_loss(predicted, target):
    """Compare the signed, resolved fields consumed by the active spatial primitive."""
    pose_move = target[:, :2].argmax(-1) == 0

    def error(left, right):
        return smooth_l1_loss(left, right, reduction="none", beta=0.1)

    kind = error(predicted[:, 0] - predicted[:, 1], target[:, 0] - target[:, 1])
    endpoint = error(predicted[:, 8:11], target[:, 8:11]).mean(-1)
    frame = error(
        orthonormal_axes(predicted[:, 11:17]), orthonormal_axes(target[:, 11:17])
    ).mean((-2, -1))
    # Rounded durations and servo limits remain entirely in the native controller.
    pose = 2 * error(predicted[:, 2], target[:, 2]) + 0.15 * error(predicted[:, 17], target[:, 17])
    line = 0.10 * error(predicted[:, 19], target[:, 19])
    settle = 0.15 * error(predicted[:, 18], target[:, 18])
    return kind + endpoint + frame + settle + torch.where(pose_move, pose, line)


def role_losses(prediction, targets, mask, actors):
    errors = motion_loss(prediction[mask], targets[mask])
    roles = actors[:, None].expand_as(mask)[mask]
    return errors[roles == 0].mean(), errors[roles == 1].mean()


def freeze_readout(policy):
    policy.eval().requires_grad_(False)
    head = policy.model.action_head
    head.requires_grad_(True)
    if set(name for name, param in policy.named_parameters() if param.requires_grad) != HEAD_KEYS:
        raise ValueError("Expected the original linear Q readout parameters")
    row_mask = torch.zeros(head.out_features, dtype=torch.bool, device=head.weight.device)
    row_mask[list(TRAIN_ROWS)] = True
    head.weight.register_hook(lambda gradient: gradient.masked_fill(~row_mask[:, None], 0))
    head.bias.register_hook(lambda gradient: gradient.masked_fill(~row_mask, 0))
    return head


def q_control(dataset, policy, preprocess, device, *, verify_warm):
    changes, endpoints, angles, variables = [], [], [], []
    max_raw = 0.0
    with torch.inference_mode():
        for indices in dataset.holdout.values():
            for index in indices:
                batch, target, mask, _ = dataset.batch([index], preprocess, device)
                output, _, _ = policy.predict_motion_chunk_with_routing(batch, with_joint_fallback=True)
                pred, truth = output[mask], target[mask]
                if verify_warm:
                    torch.testing.assert_close(pred, truth, rtol=1e-4, atol=2e-5)
                frozen = [3, 4, 5, 6, 7, *range(20, 25)]
                torch.testing.assert_close(pred[:, frozen], truth[:, frozen], rtol=1e-4, atol=2e-5)
                max_raw = max(max_raw, float((pred - truth).abs().max()))
                kind = truth[:, :2].argmax(-1)
                changes.extend((pred[:, :2].argmax(-1) != kind).cpu().tolist())
                endpoints.extend(((pred[:, 8:11] - truth[:, 8:11]).norm(dim=-1)
                                  * (1000 * POSITION_SCALE_M)).cpu().tolist())
                axes = (orthonormal_axes(pred[:, 11:17]) * orthonormal_axes(truth[:, 11:17]))
                cosine = (axes.sum((-2, -1)) - 1) / 2
                angles.extend(cosine.clamp(-1, 1).acos().rad2deg().cpu().tolist())
                variables.extend((pred[kind == 0, 2] - truth[kind == 0, 2]).abs().cpu().tolist())
    return {
        "macros": len(changes), "kind_changes": sum(changes), "max_raw_delta": max_raw,
        "endpoint_p95_mm": float(np.quantile(endpoints, 0.95)),
        "signed_frame_p95_deg": float(np.quantile(angles, 0.95)),
        "pose_jaw_p95_rad": float(np.quantile(variables, 0.95)) if variables else None,
    }


def save_checkpoint(run, source, policy, optimizer, rng, step, control):
    from lerobot.optim.optimizers import save_optimizer_state
    from lerobot.utils.random_utils import save_rng_state

    destination = run / "policy/checkpoints" / f"{step:06d}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    state = {key: value.detach().cpu().contiguous() for key, value in policy.state_dict().items()}
    with safe_open(source / WEIGHTS, framework="pt", device="cpu") as ref:
        if set(ref.keys()) != set(state):
            raise ValueError("The original native Q state schema changed")
        metadata = ref.metadata()
        for key, value in state.items():
            expected = ref.get_tensor(key)
            if value.dtype != expected.dtype or value.shape != expected.shape:
                raise ValueError(f"The original native Q tensor layout changed for {key}")
            # Ignore only enabled rows. Everything exported outside those rows is exact Q.
            if key in HEAD_KEYS:
                unchanged = [i for i in range(len(value)) if i not in TRAIN_ROWS]
                value, expected = value[unchanged], expected[unchanged]
            if not torch.equal(value.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)):
                raise ValueError(f"Frozen Q tensor drift detected for {key}")
    with TemporaryDirectory(dir=destination.parent) as directory:
        ready = Path(directory) / "checkpoint"
        model = ready / "pretrained_model"
        training = ready / "training_state"
        model.mkdir(parents=True)
        training.mkdir()
        for name in ("config.json", *(path.name for path in source.glob("policy_*processor*"))):
            shutil.copyfile(source / name, model / name)
        save_file(state, model / WEIGHTS, metadata=metadata)
        save_optimizer_state(optimizer, training)
        save_rng_state(training)
        write_json(training / "training_step.json", {"step": step})
        write_json(training / "query_rng.json", rng.bit_generator.state)
        write_json(ready / "q-control.json", control)
        ready.rename(destination)
    marks = run / "checkpoints.json"
    checkpoints = json.loads(marks.read_text())
    checkpoints.append(str(destination.relative_to(run)))
    write_json(marks, checkpoints)


def train(args):
    from so101_diamond.learning import _load_act

    dataset = Queries(args.queries, args.q)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    policy, preprocess, _ = _load_act(str(args.q), args.device)
    cfg = policy.config
    if not (cfg.use_spatial_motions and cfg.use_joint_target_head and cfg.chunk_size == 10
            and not cfg.use_phase_motion_heads):
        raise ValueError("Expected exact spatial incumbent Q with native joint-target suffix")
    head = freeze_readout(policy)
    if head.out_features != 40:
        raise ValueError("Unexpected native Q motion readout size")
    preset = replace(cfg.get_optimizer_preset(), lr=LR, weight_decay=0.0)
    optimizer = preset.build(list(head.parameters()))
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError("Expected Q's native AdamW optimizer")
    # The original method is decorated only to disable gradients at runtime. Its body is
    # evaluated unchanged, so both anchor resolutions remain identical to native inference.
    forward = policy.predict_motion_chunk_with_routing.__wrapped__
    warm = q_control(dataset, policy, preprocess, args.device, verify_warm=True)
    save_steps = (STEPS // 2, STEPS)
    args.run.mkdir(parents=True)
    write_json(args.run / "schedule.json", {
        "steps": STEPS, "batch_size": BATCH, "seed": SEED, "learning_rate": LR,
        "split": "train", "official_score_eligible": False,
        "q_loss_weight": 2, "train_rows": list(TRAIN_ROWS), "save_steps": save_steps,
        "query_receipt_sha256": sha(args.queries / "receipt.json"), "warm_q_control": warm,
        "fit_families": {f"{actor}/{domain}": len(families)
                         for (actor, domain), families in dataset.fit.items()},
    })
    write_json(args.run / "checkpoints.json", [])
    samples, totals = [], np.zeros(3)
    write_json(args.run / "loss.json", samples)
    for step in range(1, STEPS + 1):
        batch, targets, mask, actors = dataset.batch(dataset.sample(rng), preprocess, args.device)
        optimizer.zero_grad(set_to_none=True)
        output, _, _ = forward(policy, batch, with_joint_fallback=True)
        q, p108 = role_losses(output.float(), targets, mask, actors)
        loss = (2 * q + p108) / 3
        values = [float(value.detach()) for value in (loss, q, p108)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite native query loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        totals += values
        if step % LOG_EVERY == 0:
            total, preserve, transfer = (totals / LOG_EVERY).tolist()
            metric = {"steps": step, "samples": step * BATCH, "lr": LR,
                      "loss": total, "q_loss": preserve, "p108_loss": transfer}
            samples.append(metric)
            write_json(args.run / "loss.json", samples)
            print(json.dumps(metric), flush=True)
            totals.fill(0)
        if step in save_steps:
            control = q_control(dataset, policy, preprocess, args.device, verify_warm=False)
            save_checkpoint(args.run, args.q, policy, optimizer, rng, step, control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    parser.add_argument("q", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    if arguments.run.exists():
        parser.error("Choose a new run directory")
    train(arguments)
