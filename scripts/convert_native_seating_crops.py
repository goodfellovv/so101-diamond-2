"""Export native seating crops paired with exactly replayed physical labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_post_place_release import OBJECTIVE
from native_held_release import write_json

from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.macro_labels import _save
from so101_diamond.seating_observer import SeatingCrop

BLUE_UP_DOT_MIN = 0.96
CLASS_LABELS = ("present", "blue_up", "visible", "strict")


def _target_labels(truth):
    labels = dict.fromkeys(CLASS_LABELS, -1) | {
        "delta_xyz_m": np.zeros(3, dtype=np.float32),
        "yaw_cos_sin": np.zeros(2, dtype=np.float32),
        "delta_xyz_valid": False,
        "yaw_valid": False,
    }
    if truth["status"] == "no_exact_tape":
        return labels | {"attribution": "no_exact_tape"}
    cube = truth["released_cube"]
    candidates = truth["target_near_cubes"]
    if truth["target_prior_cube"] is not None:
        attribution = "target_preoccupied"
    elif len(candidates) > 1:
        attribution = "ambiguous_target_cubes"
    elif not candidates:
        attribution = "target_empty"
        labels.update(present=0, strict=0 if cube is not None else -1)
    elif cube is None:
        attribution = "unknown_released_cube"
    elif candidates[0] != cube:
        attribution = "different_cube_at_target"
    else:
        attribution = "released_cube_at_target"
        blue_up = truth["blue_up_dot"] >= BLUE_UP_DOT_MIN
        labels.update(
            present=1,
            blue_up=int(blue_up),
            strict=int(truth["matches_strict_slot"]),
            delta_xyz_m=np.asarray(truth["delta_xyz_m"], dtype=np.float32),
            delta_xyz_valid=True,
        )
        if blue_up and truth["signed_yaw_error_deg"] is not None:
            yaw = np.deg2rad(truth["signed_yaw_error_deg"])
            labels.update(
                yaw_cos_sin=np.asarray([np.cos(yaw), np.sin(yaw)], np.float32), yaw_valid=True
            )
    return labels | {"attribution": attribution}


def _read_cohort(root, scored, crop, device, previous, source_split):
    capture = json.loads((root / "generation.json").read_text())
    report = json.loads(scored.read_text())
    if any(
        r.get("objective") != OBJECTIVE or r.get("split") != source_split for r in (capture, report)
    ):
        raise ValueError(f"Expected a matched native seating {source_split} capture and score")
    collect_metadata = capture["seating_shadow"]
    score_metadata = report["seating_shadow_diagnostic"]
    if (
        tuple(collect_metadata["camera_keys"]) != CAMERA_KEYS
        or score_metadata["criteria"] != collect_metadata
        or any(capture[key] != score_metadata[key] for key in ("domain", "seed_start", "seed_stop"))
    ):
        raise ValueError("Scored seating cohort does not match its capture")
    seeds = set(range(capture["seed_start"], capture["seed_stop"]))
    if seeds & previous or seeds != {row["seed"] for row in capture["trials"]}:
        raise ValueError("Invalid or overlapping native cohort seeds")
    previous.update(seeds)
    seen = set()
    for raw, row in zip(capture["cases"], report["cases"], strict=True):
        if any(row[key] != value for key, value in raw.items()) or raw["seed"] not in seeds:
            raise ValueError("Scored opening does not match its native capture")
        truth = row["truth"]
        for sample, physical in zip(
            raw["seating_samples"], truth["seating_observations"], strict=True
        ):
            kind, tick = sample["kind"], sample["tick"]
            seed, slot = raw["seed"], raw["target"]["slot"]
            key = (seed, raw["opening_tick"], tick)
            if (
                key in seen
                or kind not in ("primary", "delayed")
                or (kind, tick) != (physical["kind"], physical["tick"])
                or slot not in range(4)
            ):
                raise ValueError("Missing, duplicate or unaligned seating sample")
            seen.add(key)
            path = (root / sample["features"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Seating features escape the capture directory")
            with np.load(path, allow_pickle=False) as features:
                images, q = features["rgb"], features["q"]
            if (
                images.ndim != 4
                or images.shape[0] != 2
                or images.shape[-1] != 3
                or images.dtype != np.uint8
                or q.shape != (6,)
                or q.dtype != np.float32
                or not np.isfinite(q).all()
            ):
                raise ValueError(f"Invalid native RGB or joints in {path}")
            patch = (
                crop(
                    torch.from_numpy(images).permute(0, 3, 1, 2)[None].to(device),
                    torch.tensor([slot], dtype=torch.long, device=device),
                )[0]
                .cpu()
                .numpy()
            )
            labels = _target_labels(physical)
            yield labels | {
                "rgb": patch,
                "q": q,
                "slot": np.int8(slot),
                "seed": np.int64(seed),
                "tick": tick,
                "opening_tick": raw["opening_tick"],
                "kind": kind,
                "domain": raw["domain"],
                "arm_profile": str(raw["arm_profile"]),
                "staged_count": np.int8(
                    len(truth["staged_before_open"]) if "staged_before_open" in truth else -1
                ),
                "status": physical["status"],
                "before_status": raw["before_status"],
                "prior_staging_retained": np.int8(physical.get("prior_staging_retained", -1)),
                "pose_identity": physical.get("q_pose_identity", "unscored"),
                "released_cube": np.int8(
                    -1 if physical.get("released_cube") is None else physical["released_cube"]
                ),
                "clear": sample["clear"],
            }


def _scene_partition(seed_rows, source_split, validation_scenes, partition_seed):
    seeds = np.unique(seed_rows)
    if source_split == "validation":
        return np.ones(len(seed_rows), dtype=np.int8), seeds
    if not 1 <= validation_scenes < len(seeds):
        raise ValueError("Select at least one sampled scene on each side of the partition")
    validation = np.random.default_rng(partition_seed).permutation(seeds)[:validation_scenes]
    return np.isin(seed_rows, validation).astype(np.int8), np.sort(validation)


@torch.inference_mode()
def convert(
    output, cohorts, device, source_split="validation", validation_scenes=0, partition_seed=0
):
    crop = SeatingCrop().to(device).eval()
    seeds = set()
    rows = [
        row
        for capture, scored in cohorts
        for row in _read_cohort(capture.resolve(), scored, crop, device, seeds, source_split)
    ]
    if not rows:
        raise ValueError("No native seating samples were captured")
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    arrays["split"], validation = _scene_partition(
        arrays["seed"], source_split, validation_scenes, partition_seed
    )
    for key in CLASS_LABELS:
        arrays[key] = arrays[key].astype(np.int8)
        arrays[f"{key}_valid"] = arrays[key] >= 0
    _save(output, arrays)
    write_json(
        output.with_suffix(".json"),
        {
            "split": source_split,
            "internal_validation_seeds": validation.tolist() if source_split == "train" else [],
            "partition_seed": partition_seed if source_split == "train" else None,
            "training_rows": int((arrays["split"] == 0).sum()),
            "validation_rows": int((arrays["split"] == 1).sum()),
            "sources": [
                {"capture": str(a.resolve()), "scored": str(b.resolve())} for a, b in cohorts
            ],
            "requested_seeds": len(seeds),
            "sampled_seeds": len(set(arrays["seed"].tolist())),
            "rows": len(rows),
            "rows_by_kind": dict(Counter(arrays["kind"].tolist())),
            "rows_by_attribution": dict(Counter(arrays["attribution"].tolist())),
            "class_counts": {key: dict(Counter(arrays[key].tolist())) for key in CLASS_LABELS},
            "valid_labels": {
                key: int(arrays[key].sum()) for key in arrays if key.endswith("_valid")
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CAPTURE", "SCORED"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source-split", choices=("train", "validation"), default="validation")
    parser.add_argument("--validation-scenes", type=int, default=0)
    parser.add_argument("--partition-seed", type=int, default=0)
    args = parser.parse_args()
    if (
        args.output.suffix != ".npz"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
    ):
        parser.error("Choose an unused .npz output and matching .json path")
    if (args.source_split == "train") != (args.validation_scenes > 0) or args.partition_seed < 0:
        parser.error("Choose a positive validation-scene count for train-only native captures")
    convert(
        args.output,
        args.cohort,
        args.device,
        args.source_split,
        args.validation_scenes,
        args.partition_seed,
    )


if __name__ == "__main__":
    main()
