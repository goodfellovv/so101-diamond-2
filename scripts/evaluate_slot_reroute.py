"""Compare the fixed B1 bundle with and without sensor-only slot rerouting."""

import argparse
import json
from pathlib import Path

from carried_yaw_pilot import load_adjustment
from native_held_release import write_json

from so101_diamond.learning import _summary, seeds
from so101_diamond.macro_rollout import (
    STAGED_RELEASE_MIN_JAW_RAD,
    STAGED_RELEASE_MIN_PINCH_Z_M,
    evaluate_macro,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

B1_MAX_STEPS = 3600
CANDIDATE_MAX_STEPS = 7200


class AssemblyReroute:
    def __init__(self, factory, *, refresh_after_redirect=False):
        self.adjust = factory()
        self.decisions = []
        self.redirected_commands = 0
        self.changed_commands = 0
        self.carry_resets = 0
        self.last_redirect = None
        self.refresh_events = []
        self.refresh_after_motion = self._refresh_after_motion if refresh_after_redirect else None

    def observe_jaw(self, jaw):
        self.carry_resets += self.adjust.observe_jaw(jaw)

    def apply(self, prediction, joints, observe, limits, remaining, step):
        adjusted, reason, detail = self.adjust(prediction, joints, observe, limits, remaining)
        redirected = detail.get("rerouted", False) if detail is not None else False
        if detail is not None:
            if decision := detail.get("slot_feasibility"):
                self.decisions.append({"step": step, **decision})
        changed = reason == "applied" and adjusted.tobytes() != prediction.tobytes()
        self.redirected_commands += redirected
        self.changed_commands += changed
        self.last_redirect = (step, self.carry_resets) if redirected and changed else None
        return adjusted

    def _refresh_after_motion(self, start_step, end_step, start_jaw, end_jaw, pending):
        if self.last_redirect != (start_step, self.carry_resets) or (
            max(start_jaw, end_jaw) >= STAGED_RELEASE_MIN_JAW_RAD
        ):
            return False
        self.refresh_events.append({"step": end_step, "discarded_queued_macros": pending})
        return True

    def report(self):
        return {
            "scored_carries": len(self.decisions),
            "locked_carries": sum(row["locked_slot"] is not None for row in self.decisions),
            "redirected_commands": self.redirected_commands,
            "changed_commands": self.changed_commands,
            "carry_resets": self.carry_resets,
            "redirect_refreshes": len(self.refresh_events),
            "discarded_queued_macros": sum(
                event["discarded_queued_macros"] for event in self.refresh_events
            ),
            "refresh_events": self.refresh_events,
            "decisions": self.decisions,
        }


def _validate_coverage(report, domain, expected):
    if (
        report["objective"] != "assembly"
        or report["domain"] != domain
        or [row["seed"] for row in report["episodes"]] != list(expected)
    ):
        raise ValueError(f"Missing or mismatched strict assembly outcomes for {domain}")


def _reroute_counts(episodes):
    rerouting = [row["slot_reroute"] for row in episodes]
    return {
        "episodes_with_lock": sum(row["locked_carries"] > 0 for row in rerouting),
        "episodes_with_redirect": sum(row["redirected_commands"] > 0 for row in rerouting),
        "episodes_with_refresh": sum(row.get("redirect_refreshes", 0) > 0 for row in rerouting),
        "redirect_refreshes": sum(row.get("redirect_refreshes", 0) for row in rerouting),
        "discarded_queued_macros": sum(row.get("discarded_queued_macros", 0) for row in rerouting),
        **{
            key: sum(row[key] for row in rerouting)
            for key in (
                "scored_carries",
                "locked_carries",
                "redirected_commands",
                "changed_commands",
                "carry_resets",
            )
        },
    }


def paired_counts(baseline, candidate, domain, expected):
    for report in (baseline, candidate):
        _validate_coverage(report, domain, expected)
    pairs = list(zip(baseline["episodes"], candidate["episodes"], strict=True))
    conditions = ("domain", "seed", "group", "arm_profile")
    if any(
        first["domain"] != domain or any(first[key] != second[key] for key in conditions)
        for first, second in pairs
    ):
        raise ValueError(f"Unpaired initial conditions in {domain}")
    return {
        "episodes": len(pairs),
        "baseline_successes": sum(a["success"] for a, _ in pairs),
        "candidate_successes": sum(b["success"] for _, b in pairs),
        "gains": sum(b["success"] and not a["success"] for a, b in pairs),
        "losses": sum(a["success"] and not b["success"] for a, b in pairs),
        "baseline_reached_four_stages": sum(
            a["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for a, _ in pairs
        ),
        "candidate_reached_four_stages": sum(
            b["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for _, b in pairs
        ),
        **_reroute_counts(candidate["episodes"]),
    }


def _candidate_counts(report, *, domain, expected, group):
    _validate_coverage(report, domain, expected)
    episodes = report["episodes"]
    if any(
        row["domain"] != domain or (group != "mixed" and row["group"] != group) for row in episodes
    ):
        raise ValueError(f"Candidate coverage disagrees with the requested {domain} conditions")
    successes = sum(row["success"] for row in episodes)
    by_b1_limit = sum(row["success"] and row["steps"] <= B1_MAX_STEPS for row in episodes)
    return {
        "episodes": len(episodes),
        "candidate_successes": successes,
        "candidate_successes_by_3600": by_b1_limit,
        "candidate_successes_after_3600": successes - by_b1_limit,
        "candidate_reached_four_stages": sum(
            row["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for row in episodes
        ),
        **_reroute_counts(episodes),
    }


def _baseline_slice(path, split, domain, expected, primary, b1):
    report = json.loads(path.read_text())
    settings = {key: value for key, value in b1.items() if key != "batch_size"}
    settings.update(
        checkpoint=primary,
        domain=domain,
        max_steps=B1_MAX_STEPS,
        split=split,
        staged_release_min_jaw_rad=STAGED_RELEASE_MIN_JAW_RAD,
        staged_release_min_pinch_z_m=STAGED_RELEASE_MIN_PINCH_Z_M,
    )
    auxiliaries = {"seed_offset", "shards", "episodes", "overall", "groups", "arm_profiles"}
    if set(report) - settings.keys() - auxiliaries or any(
        report.get(key) != value for key, value in settings.items()
    ):
        raise ValueError(f"Expected a strict, unmodified B1 {split} baseline in {path}")
    original = report["episodes"]
    recorded = seeds(split, report["seed_offset"], len(original))
    if [row["seed"] for row in original] != list(recorded) or any(
        row["domain"] != domain
        or row["group"] != FACE_NAMES[i % len(FACE_NAMES)]
        or type(row["success"]) is not bool
        or type(row["peak_cubes_in_staging_tolerance"]) is not int
        or not isinstance(row["arm_profile"], str)
        for i, row in enumerate(original)
    ):
        raise ValueError(f"Invalid seed coverage or episode conditions in {path}")
    if (
        expected.start not in recorded
        or expected.stop > recorded.stop
        or (expected.start - recorded.start) % len(FACE_NAMES)
    ):
        raise ValueError(
            f"Baseline does not cover the requested aligned mixed-group slice in {path}"
        )
    rows = original[expected.start - recorded.start : expected.stop - recorded.start]

    def summarize(episodes):
        return _summary(sum(row["success"] for row in episodes), len(episodes))

    if report["overall"] != summarize(original):
        raise ValueError(f"Baseline summary disagrees with its episode outcomes in {path}")
    report.pop("shards", None)
    return {
        **report,
        "episodes": rows,
        "overall": summarize(rows),
        "groups": {
            key: summarize(group_rows)
            for key in FACE_NAMES
            if (group_rows := [row for row in rows if row["group"] == key])
        },
        "arm_profiles": {
            key: summarize([row for row in rows if row["arm_profile"] == key])
            for key in sorted({row["arm_profile"] for row in rows})
        },
        "seed_offset": expected.start - seeds(split, 0, 1).start,
        "source_baseline": str(path.resolve()),
    }


def evaluate(args, *, requests=None):
    bundle = args.bundle.resolve()
    primary = str(bundle / "q")
    refresh = getattr(args, "refresh_after_redirect", False)
    group = getattr(args, "group", "mixed")
    candidate_only = getattr(args, "candidate_only", False)
    max_steps = getattr(args, "max_steps", B1_MAX_STEPS)
    physical_progress = getattr(args, "physical_cube_progress", False)
    if not 1 <= max_steps <= CANDIDATE_MAX_STEPS:
        raise ValueError(f"max_steps must be between 1 and {CANDIDATE_MAX_STEPS}")
    if max_steps != B1_MAX_STEPS and not candidate_only:
        raise ValueError("Changing the step limit requires candidate-only evaluation")
    if args.baseline_dir is not None and (candidate_only or group != "mixed"):
        raise ValueError("Cached baseline reports require paired mixed-group evaluation")
    b1 = {
        "batch_size": 1,
        "objective": "assembly",
        "motions_per_query": 6,
        "staged_checkpoint": str(bundle / "compression"),
        "staged_motions_per_query": 3,
        "staged_yaw_tolerance_deg": 30,
        "staged_release_gate": "required",
        "recover_gripper": True,
        "recover_upward_line": True,
        "assembly_recovery_checkpoint": str(bundle / "recovery"),
        "assembly_recovery_motions_per_query": 3,
        "assembly_recovery_before_first_stage": True,
        "late_assembly_checkpoint": str(bundle / "final-correction"),
        "late_assembly_motions_per_query": 3,
    }
    offsets = {"grid": args.grid_offset, "continuous": args.continuous_offset}
    domains = PLACEMENT_DOMAINS if args.domain == "both" else (args.domain,)
    if requests is None:
        requests = {
            domain: seeds(args.split, offsets[domain], args.episodes_per_domain)
            for domain in domains
        }
    elif (
        not candidate_only
        or tuple(requests) != domains
        or any(len(requested) != args.episodes_per_domain for requested in requests.values())
    ):
        raise ValueError("Explicit reset requests require complete candidate-only domain coverage")
    baselines = {}
    if args.baseline_dir is not None:
        baselines = {
            domain: _baseline_slice(
                args.baseline_dir / f"{domain}-baseline.json",
                args.split,
                domain,
                requested,
                primary,
                b1,
            )
            for domain, requested in requests.items()
        }
    factory, metadata = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=args.compensate_carried_center,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    evaluate_candidate = evaluate_macro
    if physical_progress:
        from audit_physical_cube_progress import with_physical_progress

        evaluate_candidate = with_physical_progress(evaluate_macro)
    counts, reports = {}, {}
    for domain, requested in requests.items():
        baseline = None
        if not candidate_only:
            baseline = baselines.get(domain)
            if baseline is None:
                baseline = evaluate_macro(
                    primary, args.device, group, requested, B1_MAX_STEPS, domain=domain, **b1
                )
        candidate = evaluate_candidate(
            primary,
            args.device,
            group,
            requested,
            max_steps,
            domain=domain,
            primary_adjustment_factory=lambda: AssemblyReroute(
                factory, refresh_after_redirect=refresh
            ),
            **b1,
        )
        if baseline is None:
            counts[domain] = _candidate_counts(
                candidate, domain=domain, expected=requested, group=group
            )
            reports[domain] = {"candidate": candidate}
        else:
            counts[domain] = paired_counts(baseline, candidate, domain, requested)
            reports[domain] = {"baseline": baseline, "candidate": candidate}
    overall = {key: sum(counts[domain][key] for domain in domains) for key in counts[domains[0]]}
    report = {
        "objective": "assembly",
        "split": args.split,
        "seed_offsets": {domain: offsets[domain] for domain in domains},
        "settings": {
            "primary": primary,
            "group": group,
            "max_steps": max_steps,
            **b1,
            **({"candidate_only": True} if candidate_only else {}),
            **({"physical_cube_progress": "evaluation_only"} if physical_progress else {}),
            "carried_yaw_checkpoint": str(args.carried_yaw_checkpoint),
            "compensate_carried_center": args.compensate_carried_center,
            "reroute_only": True,
            "refresh_after_redirect": refresh,
            "reroute_reset_jaw_rad": STAGED_RELEASE_MIN_JAW_RAD,
            **metadata,
        },
        "domains": counts,
        "overall": overall,
        "reports": reports,
    }
    if physical_progress:
        from audit_physical_cube_progress import by_initial_inversions

        episodes = [row for domain in reports.values() for row in domain["candidate"]["episodes"]]
        report["by_initial_inversions"] = by_initial_inversions(episodes)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="directory containing the four fixed B1 actors")
    parser.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    parser.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--refresh-after-redirect",
        action="store_true",
        help="query fresh RGB and joints after a completed redirect while the same grasp is closed",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="evaluate only the candidate using validated existing domain baseline reports",
    )
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--physical-cube-progress", action="store_true")
    parser.add_argument("--max-steps", type=int, default=B1_MAX_STEPS)
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--domain", choices=("both", *PLACEMENT_DOMAINS), default="both")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--grid-offset", type=int, default=35000)
    parser.add_argument("--continuous-offset", type=int, default=36000)
    parser.add_argument("--episodes-per-domain", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--compensate-carried-center", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    for offset in (args.grid_offset, args.continuous_offset):
        try:
            seeds(args.split, offset, args.episodes_per_domain)
        except ValueError as error:
            parser.error(str(error))
    report = evaluate(args)
    write_json(args.report, report)
    print(json.dumps(report["overall"]), flush=True)


if __name__ == "__main__":
    main()
