"""Compare signed pickup profiles from the five sealed native training starts."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest, _PilotRollout, _run_b1
from native_held_release import write_json
from signed_grasp_pilot import SignedGraspPilot, verify

from so101_diamond.recovery import _integration
from so101_diamond.signed_grasp import load_head, sha256_file
from so101_diamond.sim import FACE_NAMES

OFFSETS = {"grid": 886_000, "continuous": 887_000}
SEEDS = {"grid": (886000, 886009, 886020), "continuous": (887003, 887024)}
REPORT_SHA = {
    "grid": "f3728211da68629ba2b653e63d99e66a095eb7eba014c6e46f7ba2045cd66f2a",
    "continuous": "f99f37f31b9827bce838b5f2bb0813789c39548ac119c877e9cfc7604af26e73",
}
ANCHORS_SHA = "987c460142a14c0b160828217459955e02174b7f088e1f958e572b02131be99b"
HEAD_SHA = "39b2c5cedd5e6c5d3066527ee8d2760ef2bf1ab5f761479d705a2c285c7f5efc"
TERMINAL = (
    "success", "steps", "cubes_lifted", "peak_cubes_in_staging_tolerance",
    "peak_cubes_in_goal_tolerance", "cubes_within_pose_tolerance", "staged_cadence_step",
)


class _FullProbe(_PilotRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_integration_sha256 = _digest(_integration(self.sim))

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["reset_integration_sha256"] = self.reset_integration_sha256
        return result


def _inputs(args):
    report_sha = sha256_file(args.paired_report)
    anchor_sha = sha256_file(args.anchors)
    if report_sha != REPORT_SHA[args.domain] or anchor_sha != ANCHORS_SHA:
        raise ValueError("Expected the sealed paired96 Q report and fixed five train anchors")
    if sha256_file(args.head) != HEAD_SHA:
        raise ValueError("Expected the fixed step-600 signed grasp head")
    source = json.loads(args.paired_report.read_bytes())
    original = {r["seed"]: r for r in source["rows"] if r["seed"] in SEEDS[args.domain]}
    anchors = {
        r["seed"]: r for r in json.loads(args.anchors.read_bytes())["pre_pick_anchors"]
        if r["domain"] == args.domain
    }
    if (
        source["split"] != "train" or source["domain"] != args.domain or source["source"] != "3d4f6f1"
        or not source["staged_grasp_recovery"]
        or set(original) != set(SEEDS[args.domain]) or set(original) != set(anchors)
    ):
        raise ValueError("Incomplete sealed training identity coverage")
    roles = ("q", "compression", "recovery", "final-correction")
    observers = {
        "carried_yaw": args.carried_yaw_checkpoint, "slot_feasibility": args.slot_feasibility_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
    }
    for role in (*roles, *observers):
        saved = source["actors"][role]["files"]
        actual = {
            name: sha256_file(args.bundle / role / name if role in roles else observers[role])
            for name in saved
        }
        if actual != saved:
            raise ValueError(f"Native frozen role changed: {role}")
    return original, anchors, dict(paired_report_sha256=report_sha, anchors_sha256=anchor_sha)


def _wave(args, original, factory, pilot=None, *, rollout_class=_FullProbe):
    episodes, settings = [], None
    for group in FACE_NAMES:
        seeds = [seed for seed, row in sorted(original.items()) if row["group"] == group]
        if not seeds:
            continue
        report = _run_b1(
            args, factory, None, None, signed_grasp=pilot, rollout_class=rollout_class, probe_seeds=seeds,
        )
        if settings is None:
            settings = {key: report[key] for key in (
                "domain", "motions_per_query", "staged_checkpoint", "late_assembly_checkpoint",
                "assembly_recovery_checkpoint",
            )}
        episodes.extend(report["episodes"])
    result = settings | dict(
        split="train", seed_offset=args.seed_offset, recover_after_staged_grasp=True,
        episodes=sorted(episodes, key=lambda row: row["seed"]),
    )
    if pilot is not None:
        result["signed_grasp"] = dict(mode="active", profile=pilot.profile)
    return result


def _check_stock(stock, original, anchors):
    if [row["seed"] for row in stock["episodes"]] != sorted(original):
        raise ValueError("A sealed Q control is missing")
    for row in stock["episodes"]:
        seed = row["seed"]
        archived = original[seed]
        q = archived["q"]
        trace = row["repair_pilot"]
        if (
            any(row[key] != archived[key] for key in ("domain", "group", "arm_profile"))
            or any(row[key] != q[key] for key in (*TERMINAL, "reset_integration_sha256"))
            or trace["actuator_sha256"] != q["actuator_sha256"]
            or trace["queries"][0]["observation"] != q["reset_observation_sha256"]
        ):
            raise RuntimeError(f"Current full Q control differs from the sealed run for {seed}")
        anchor = anchors[seed]
        matches = [
            item for item in trace["queries"]
            if item["tick"] == anchor["step"] and item["selected"] == "q"
            and item["observation"] == anchor["native_observation_sha256"]
            and item["actuators_before"] == anchor["native_actuators_before_sha256"]
            and item["chunk"] == anchor["native_chunk_sha256"]
        ]
        if len(matches) != 1:
            raise RuntimeError(f"The frozen offline anchor no longer matches the full Q timeline for {seed}")


def _candidate(before, row, anchor):
    event = row["signed_grasp"]["event"]
    same = False
    selected_after = []
    if event is not None:
        query = event["query_index"]
        native = before["repair_pilot"]["queries"][query]
        same = (
            event["tick"] == anchor["step"] and event["observation"] == anchor["native_observation_sha256"]
            and event["actuators_before"] == anchor["native_actuators_before_sha256"]
            and native["chunk"] == anchor["native_chunk_sha256"] and event["slot"] == anchor["slot"]
        )
        selected_after = [
            {key: item[key] for key in ("tick", "selected")}
            for item in row["repair_pilot"]["queries"][query + 1:query + 6]
        ]
    return {key: row[key] for key in TERMINAL} | dict(
        marker=event, exact_offline_marker_and_goal=same,
        signed_gate_counts=row["signed_grasp"]["counts"], first_roles_after_marker=selected_after,
    )


def _run(args, root, original, anchors, provenance):
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
    )
    head = load_head(args.head, args.bundle / "q", args.device)
    stock = _wave(args, original, factory)
    _check_stock(stock, original, anchors)
    q_path = root / "q.json"
    write_json(q_path, stock)
    cases = {
        row["seed"]: dict(
            q={key: row[key] for key in TERMINAL},
            offline_anchor={key: anchors[row["seed"]][key] for key in ("step", "slot", "protected")},
        )
        for row in stock["episodes"]
    }
    counts = {}
    for profile in ("close", "compensated-lift"):
        pilot = SignedGraspPilot("active", head, factory.args[-1], args.device, profile=profile)
        tested = _wave(args, original, factory, pilot)
        path = root / f"{profile}.json"
        write_json(path, tested)
        verify(q_path, path)
        count = Counter()
        for before, row in zip(stock["episodes"], tested["episodes"], strict=True):
            seed = row["seed"]
            candidate = _candidate(before, row, anchors[seed])
            cases[seed][profile] = candidate
            count.update(dict(
                successes=row["success"], gains=row["success"] and not before["success"],
                losses=before["success"] and not row["success"],
                proposed=candidate["marker"] is not None,
                exact_offline_markers=candidate["exact_offline_marker_and_goal"],
                used_native_compaction=row["staged_cadence_step"] is not None,
            ))
        counts[profile] = dict(count)
    write_json(root / "report.json", dict(
        split="train", official_score_eligible=False, domain=args.domain, provenance=provenance,
        head_sha256=HEAD_SHA, exact_stock_runs=len(cases),
        counts=counts, cases=cases,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("paired_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--device", default="cuda")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result directory")
    vars(args).update(
        split="train", seed_offset=OFFSETS[args.domain], episodes=48, mode="off",
        task="repair", stock_compression="off", compress_after_stage_three=False,
        audit_staged_grasps=False, protect_staged_grasps=False, recover_after_staged_grasp=True,
    )
    original, anchors, provenance = _inputs(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "result"
        root.mkdir()
        _run(args, root, original, anchors, provenance)
        root.rename(args.output)


if __name__ == "__main__":
    main()
