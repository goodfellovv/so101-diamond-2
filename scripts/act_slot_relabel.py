"""Choose teacher targets from measured ACT slot outcomes on the same training fixtures."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import PLACEMENT_DOMAINS


def _validate_scored(row, path):
    q_slot, slots, keep = row["q_slot"], row["slots"], row["keep_q"]
    occupied = set(row["fixture"]["occupied_slots"])
    if (
        type(q_slot) is not int
        or q_slot not in range(CUBE_COUNT)
        or [slot["slot"] for slot in slots] != list(range(CUBE_COUNT))
    ):
        raise ValueError(f"Incomplete ACT slot outcomes in {path}")
    status = [slot["slot_status"] for slot in slots]
    verified = keep["verified_release"]
    released = keep["released_slot"]
    if (
        type(verified) is not bool
        or any(type(value) is not int or value not in (-1, 0, 1) for value in status)
        or {slot for slot, value in enumerate(status) if value == -1} != occupied
        or (q_slot not in occupied and bool(status[q_slot]) != verified)
        or (
            verified
            and (
                type(released) is not int
                or released not in range(CUBE_COUNT)
                or released in occupied
            )
        )
        or any(
            slot["slot_status"] == 1
            and slot["slot"] != q_slot
            and (
                slot.get("directed_success") is not True
                or slot["released_slot"] != slot["slot"]
                or type(slot["steps"]) is not int
                or slot["steps"] < 1
            )
            for slot in slots
        )
    ):
        raise ValueError(f"ACT path and recorded release outcomes disagree in {path}")
    return q_slot, status, verified


def _load(path: Path, checkpoint: str, *, audit_only: bool):
    has_array = path.suffix == ".npz"
    if not has_array and not (audit_only and path.suffix == ".json"):
        raise ValueError("Collection requires an ACT path NPZ and its sibling JSON report")
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text())
    if (
        report.get("objective") != "held_slot_act_counterfactuals"
        or report.get("split") != "train"
        or report.get("checkpoint") != checkpoint
    ):
        raise ValueError(f"Expected training ACT paths for the fixture Q in {report_path}")
    rows, scored = {}, {}
    for row in report["episodes"]:
        fixture = row["fixture"]
        seed = fixture["seed"]
        eligible = row["eligible"]
        if (
            type(seed) is not int
            or seed not in range(SPLIT_SIZE)
            or seed in rows
            or fixture["domain"] not in PLACEMENT_DOMAINS
            or fixture["capture"] != "first-held"
            or not isinstance(row.get("manifest"), str)
            or not row["manifest"]
            or type(eligible) is not bool
            or row["outcome"] != ("scored" if eligible else "no_eligible_gate")
        ):
            raise ValueError(f"Invalid or duplicate ACT path fixture in {report_path}")
        rows[seed] = row
        if eligible:
            scored[seed] = _validate_scored(row, report_path)
    if has_array:
        with np.load(path, allow_pickle=False) as data:
            seed, slot, status, keep = (
                data[key]
                for key in (
                    "seed",
                    "q_slot",
                    "slot_status",
                    "keep_q_verified",
                )
            )
            if (
                data["split"].shape != ()
                or data["split"].item() != "train"
                or seed.ndim != 1
                or seed.dtype.kind not in "iu"
                or len(seed) != len(scored)
                or set(seed.tolist()) != scored.keys()
                or slot.shape != (len(seed),)
                or slot.dtype.kind not in "iu"
                or status.shape != (len(seed), CUBE_COUNT)
                or status.dtype.kind not in "iu"
                or keep.shape != (len(seed),)
                or keep.dtype != np.bool_
                or any(
                    (int(slot[i]), status[i].tolist(), bool(keep[i])) != scored[key]
                    for i, key in enumerate(seed.tolist())
                )
            ):
                raise ValueError(f"ACT path arrays disagree with the scored report in {path}")
    return rows, {
        "path": str(path.resolve()),
        "array_verified": has_array,
        "motions_per_query": report.get("motions_per_query"),
        "refresh_after_redirect": report.get("refresh_after_redirect"),
    }


def _decision(source, row):
    canonical = source["target_slot"]
    if (
        type(canonical) is not int
        or canonical not in range(CUBE_COUNT)
        or canonical in source["occupied_slots"]
    ):
        raise ValueError(f"Invalid canonical target for fixture {source['seed']}")
    candidates = [canonical]
    details = {}
    if row is None:
        rule = "missing_act_path"
    elif not row["eligible"]:
        rule = "no_eligible_gate"
    else:
        q_slot, keep = row["q_slot"], row["keep_q"]
        details = {"q_slot": q_slot, "keep_q_verified": keep["verified_release"]}
        if keep["verified_release"]:
            rule = "keep_without_intended_evidence"
            if keep["released_slot"] == q_slot and row["slots"][q_slot]["slot_status"] == 1:
                candidates.insert(0, q_slot)
                rule = "keep_q_slot"
        else:
            alternatives = [
                item
                for item in row["slots"]
                if (item["slot"] != q_slot and item["slot_status"] == 1)
            ]
            alternatives.sort(
                key=lambda item: (item["slot"] != canonical, item["steps"], item["slot"])
            )
            candidates[:0] = [item["slot"] for item in alternatives]
            rule = "verified_alternate" if alternatives else "no_verified_alternate"
    return {
        "seed": source["seed"],
        "domain": source["domain"],
        "canonical_slot": canonical,
        "teacher_candidates": list(dict.fromkeys(candidates)),
        "rule": rule,
        **details,
    }


def audit(fixtures, path: Path, checkpoint: str, *, audit_only: bool):
    observed, metadata = _load(path, checkpoint, audit_only=audit_only)
    decisions = []
    for manifest, source in fixtures:
        row = observed.get(source["seed"])
        if row is not None and (
            row["fixture"] != source or Path(row["manifest"]).resolve() != manifest.resolve()
        ):
            raise ValueError(f"ACT path seed {source['seed']} disagrees with its exact fixture")
        decisions.append(_decision(source, row))
    counts = Counter(row["rule"] for row in decisions)
    eligible = len(decisions) - counts["missing_act_path"] - counts["no_eligible_gate"]
    return {
        **metadata,
        "split": "train",
        "checkpoint": checkpoint,
        "requested_fixtures": len(decisions),
        "reported_paths": len(observed),
        "matched_fixtures": len(decisions) - counts["missing_act_path"],
        "matched_eligible": eligible,
        "planned_changes": sum(
            row["teacher_candidates"][0] != row["canonical_slot"] for row in decisions
        ),
        "rules": dict(counts),
        "decisions": decisions,
    }
