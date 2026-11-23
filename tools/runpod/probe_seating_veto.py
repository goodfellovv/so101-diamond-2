"""Audit a fixed seating veto on old-staged native observations in shadow only."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from record_training import write_json
from safetensors import safe_open
from train_seating_observer import FORMAT, OBSERVATION_KINDS, load_archive

from so101_diamond.scene import CUBE_COUNT
from so101_diamond.seating_observer import SeatingObserver

OLD_STAGED_MIN = 0.75
PRESENT_MIN = 0.90
BLUE_UP_LOW, BLUE_UP_HIGH = 0.10, 0.90
YAW_NORM_MIN, YAW_ERROR_MIN_DEG = 0.50, 30.0
XY_ERROR_MIN_MM = 12.0


def exact_rows(paths, source_split="validation"):
    indexed = {}
    for path in paths:
        report = json.loads(path.read_text())
        if (
            report.get("objective") != "native_post_place_observation_audit"
            or report.get("split") != source_split
            or "seating_shadow_diagnostic" not in report
        ):
            raise ValueError(f"Expected exact scored seating observations in {path}")
        for case in report["cases"]:
            samples = case.get("seating_samples", ())
            truth = case["truth"]
            poses = truth.get("seating_observations", ())
            stage = len(truth["staged_before_open"]) if "staged_before_open" in truth else -1
            slot = case["target"]["slot"]
            for sample, pose in zip(samples, poses, strict=True):
                kind, tick = sample["kind"], sample["tick"]
                key = (case["domain"], case["seed"], tick, slot, kind)
                if (
                    key in indexed
                    or kind not in OBSERVATION_KINDS
                    or slot not in range(CUBE_COUNT)
                    or (kind, tick) != (pose["kind"], pose["tick"])
                    or type(sample["clear"]) is not bool
                ):
                    raise ValueError(f"Invalid or duplicate scored observation {key} in {path}")
                staged = sample["evidence"]["staged"]
                if staged is not None and (
                    len(staged) != CUBE_COUNT or any(not 0 <= val <= 1 for val in staged)
                ):
                    raise ValueError(f"Invalid old staged probabilities for {key}")
                indexed[key] = {
                    "old_staged_probability": None if staged is None else staged[slot],
                    "clear": sample["clear"],
                    "stage": stage,
                    "truth_status": pose["status"],
                    "exact_strict_slot": pose.get("matches_strict_slot"),
                    "prior_staging_retained": pose.get("prior_staging_retained"),
                }
    return indexed


def join_archive(path, archive, indexed, source_split="validation"):
    count = len(archive["seed"])
    with np.load(path, allow_pickle=False) as file:
        domain, tick, stage, clear = (
            file[key] for key in ("domain", "tick", "staged_count", "clear")
        )
    if (
        any(values.shape != (count,) for values in (domain, tick, stage, clear))
        or domain.dtype.kind != "U"
        or tick.dtype.kind not in "iu"
        or stage.dtype.kind not in "iu"
        or clear.dtype != np.bool_
        or (archive["kind"] < 0).any()
        or (source_split == "validation" and (archive["split"] != 1).any())
    ):
        raise ValueError("Expected native validation rows with exact domain, tick, stage and clear")
    remaining = dict(indexed)
    joined = []
    for index in range(count):
        seed, slot = (int(archive[key][index]) for key in ("seed", "slot"))
        kind = OBSERVATION_KINDS[archive["kind"][index]]
        key = (str(domain[index]), seed, int(tick[index]), slot, kind)
        score = remaining.pop(key, None)
        if score is None:
            raise ValueError(f"Missing or duplicate join key {key}")
        if score["clear"] != clear[index] or score["stage"] != stage[index]:
            raise ValueError(f"Scored and archived clear or stage differ for {key}")
        strict = int(archive["strict"][index])
        if strict >= 0 and score["exact_strict_slot"] is not bool(strict):
            raise ValueError(f"Scored and archived strict target truth differ for {key}")
        joined.append(
            dict(zip(("domain", "seed", "tick", "slot", "kind"), key, strict=True))
            | score
            | {"strict_valid": strict >= 0, "strict_truth": None if strict < 0 else bool(strict)}
        )
    if remaining:
        raise ValueError(f"Exact seating report includes {len(remaining)} unmatched samples")
    return joined


def classify(row, present, blue_up, yaw, delta_xy):
    old = row["old_staged_probability"]
    old_accept = row["clear"] and old is not None and old >= OLD_STAGED_MIN
    finite = all(math.isfinite(value) for value in (present, blue_up, *yaw, *delta_xy))
    norm = math.hypot(*yaw) if finite else None
    angle = math.degrees(math.atan2(yaw[1], yaw[0])) if norm else None
    xy_mm = 1000 * math.hypot(*delta_xy) if finite else None
    reasons = []
    if not row["clear"]:
        admission = "not_clear"
    elif old is None:
        admission = "old_score_unknown"
    elif not old_accept:
        admission = "old_not_staged"
    elif not finite:
        admission = "new_prediction_unknown"
    elif present < PRESENT_MIN:
        admission = "new_presence_below_threshold"
    else:
        admission = "eligible"
        if blue_up <= BLUE_UP_LOW:
            reasons.append("blue_not_up")
        if blue_up >= BLUE_UP_HIGH and norm >= YAW_NORM_MIN and abs(angle) >= YAW_ERROR_MIN_DEG:
            reasons.append("large_signed_yaw_error")
        if xy_mm >= XY_ERROR_MIN_MM:
            reasons.append("large_xy_offset")
    return row | {
        "old_accepted": old_accept,
        "admission": admission,
        "would_veto": bool(reasons),
        "veto_reasons": reasons,
        "new_present_probability": present if finite else None,
        "new_blue_up_probability": blue_up if finite else None,
        "new_yaw_norm": norm,
        "new_signed_yaw_deg": angle,
        "new_xy_mm": xy_mm,
    }


def summary(rows):
    counts = defaultdict(int)
    seed_counts = defaultdict(set)
    for row in rows:
        old, veto, truth = row["old_accepted"], row["would_veto"], row["strict_truth"]
        flags = {
            "observations": True,
            "old_accepted": old,
            "veto_eligible": row["admission"] == "eligible",
            "old_false_acceptance": old and truth is False,
            "caught_old_false_acceptance": veto and truth is False,
            "remaining_old_false_acceptance": old and not veto and truth is False,
            "old_strict_acceptance": old and truth is True,
            "healthy_false_veto": veto and truth is True,
            "healthy_retained_false_veto": veto
            and truth is True
            and row["prior_staging_retained"] is True,
            "unknown_truth": truth is None,
            "old_accepted_unknown_truth": old and truth is None,
            "veto_unknown_truth": veto and truth is None,
        }
        for key, active in flags.items():
            counts[key] += int(active)
            if active:
                seed_counts[key].add((row["domain"], row["seed"]))
    return {
        "observations": dict(counts),
        "distinct_seeds": {k: len(seed_counts[k]) for k in counts},
    }


@torch.inference_mode()
def infer(archive, rows, checkpoint, device, batch_size):
    with safe_open(checkpoint, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError("Expected a static seating observer checkpoint")
        if set(archive["seed"].tolist()) & set(json.loads(metadata["train_seeds"])):
            raise ValueError("Native cohort overlaps observer training seeds")
        state = {key: file.get_tensor(key) for key in file.keys()}
    model = SeatingObserver().to(device).eval()
    model.load_state_dict(state, strict=True)
    cases = []
    for offset in range(0, len(rows), batch_size):
        chosen = slice(offset, offset + batch_size)
        prediction = model(
            *(torch.from_numpy(archive[key][chosen]).to(device) for key in ("rgb", "q", "slot"))
        )
        signals = (
            prediction.present.sigmoid(),
            prediction.blue_up.sigmoid(),
            prediction.yaw_cos_sin,
            prediction.delta_xyz_m[:, :2],
        )
        predictions = zip(*(signal.cpu().tolist() for signal in signals), strict=True)
        cases.extend(classify(row, *p) for row, p in zip(rows[chosen], predictions, strict=True))
    return cases, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--internal-train-calibration", action="store_true")
    args = parser.parse_args()
    if args.report.exists() or min(args.batch_size, args.threads) < 1:
        parser.error("Choose a new report path and positive batch size and thread count")
    torch.set_num_threads(args.threads)
    archive = load_archive(args.samples)
    source_split = "train" if args.internal_train_calibration else "validation"
    joined = join_archive(
        args.samples, archive, exact_rows(args.scores, source_split), source_split
    )
    if args.internal_train_calibration:
        held = archive["split"] == 1
        if not held.any() or held.all():
            raise ValueError(
                "Expected a train-only native archive with an internal scene partition"
            )
        if set(archive["seed"][held]) & set(archive["seed"][~held]):
            raise ValueError("Internal calibration shares a scene with training")
        archive = {key: values[held] for key, values in archive.items()}
        joined = [row for row, include in zip(joined, held, strict=True) if include]
    rows, metadata = infer(archive, joined, args.checkpoint, args.device, args.batch_size)

    def grouped(key):
        cohorts = defaultdict(list)
        for row in rows:
            cohorts[key(row)].append(row)
        return {str(k): summary(group) for k, group in sorted(cohorts.items())}

    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.report,
        {
            "objective": "native_seating_veto_shadow",
            "official_score_eligible": False,
            "candidate_changes_actions": False,
            "split": "train_internal_validation"
            if args.internal_train_calibration
            else "validation",
            "samples": str(args.samples.resolve()),
            "scores": [str(path.resolve()) for path in args.scores],
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_epoch": int(metadata["epoch"]),
            "thresholds": {
                "old_staged_min": OLD_STAGED_MIN,
                "new_present_min": PRESENT_MIN,
                "blue_up_low": BLUE_UP_LOW,
                "blue_up_high": BLUE_UP_HIGH,
                "yaw_norm_min": YAW_NORM_MIN,
                "abs_yaw_min_deg": YAW_ERROR_MIN_DEG,
                "xy_min_mm": XY_ERROR_MIN_MM,
            },
            "overall": summary(rows),
            "by_initial_staged_count": grouped(lambda row: row["stage"]),
            "by_observation": grouped(lambda row: row["kind"]),
            "by_domain_seed": grouped(lambda row: f"{row['domain']}:{row['seed']}"),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
