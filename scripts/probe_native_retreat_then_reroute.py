"""Replay the certified retreat, finish its active recovery, then requery native B1."""

import json
from pathlib import Path

from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_native_rotation_only_line import _base_parser, _marker, _run, _train_inputs
from probe_native_vertical_retreat import ANCHOR, DOMAIN, SEED, _certify_retreat

from so101_diamond.placement_routing import SPECIALIST_RETRY_DELAY
from so101_diamond.recovery import _integration
from so101_diamond.signed_grasp import sha256_file

RETREAT_REPORT_SHA = "819153c3027a6ea0b59ed6da910bba23e94b5445bba278099775ebefaa589ae6"
STOCK_ACTUATOR_SHA = "a1721d5867d9107f93e6a199763b0f4e58b2bb5f15f95b0d148d29fe47f1e206"
RETREAT_CONTROLS_SHA = "96f5e3d6cf4adfb8404ca03bb263d45d2e98d1d80dc4ac6e0e8f5dec428ed1e4"
EXIT_REASON = "diagnostic_completed_vertical_retreat"
RECOVERY_ROLE = "assembly_recovery"


def _reference(path):
    if sha256_file(path) != RETREAT_REPORT_SHA:
        raise ValueError("Expected the archived, certified retreat-only report")
    reference = json.loads(path.read_bytes())
    case = reference["case"]
    certificate = case["certificate"]
    if (
        reference["teacher"] != "vertical-retreat" or reference["seed"] != SEED
        or reference["split"] != "train" or reference["domain"] != DOMAIN
        or case["status"] != "certified" or not case["full_stock_actuator_parity"]
        or certificate["splice_controls_sha256"] != RETREAT_CONTROLS_SHA
        or certificate["first_native_query"]["selected"] != RECOVERY_ROLE
    ):
        raise ValueError("The matched retreat receipt has the wrong intervention or scope")
    return reference["audit_sha256"], case


def _finish_recovery(rollout, certificate, reference, interval):
    if (
        certificate["post_splice"] != reference["post_splice"]
        or _digest(_integration(rollout.sim)) != reference["terminal_integration_sha256"]
    ):
        raise RuntimeError("The issued retreat prefix or exact terminal momentum differs")
    route = rollout.assembly_recovery_routing
    if route is None or route.started_at != interval["start_step"] or route.started_for != interval["trigger"]:
        raise RuntimeError("The active recovery invocation differs at the certified retreat endpoint")
    previous_count = len(route.intervals)
    route.finish(rollout.steps, EXIT_REASON)
    finished = dict(start_step=interval["start_step"], end_step=rollout.steps,
                    reason=EXIT_REASON, trigger=interval["trigger"])
    if (
        len(route.intervals) != previous_count + 1 or route.intervals[-1] != finished
        or route.started_at is not None or route.started_for is not None
        or route.retry_at != rollout.steps + SPECIALIST_RETRY_DELAY
        or route.rejection_streak != 0 or route.last_progress_at != rollout.steps
    ):
        raise RuntimeError("Native assembly recovery finish/cooldown semantics changed")
    return dict(interval=finished, retry_at=route.retry_at, post_splice_dynamics_match=True)


def _compare(case, reference):
    for field in ("boundary", "stock"):
        # Progress uses tuples in memory and arrays in the archived JSON.
        current = json.dumps(case[field], sort_keys=True)
        archived = json.dumps(reference[field], sort_keys=True)
        if current != archived:
            raise RuntimeError(f"The original exact learned B1 {field} differs")
    original = reference["certificate"]["first_native_query"]
    newer = case["certificate"]["first_native_query"]
    for key in ("tick", "actuators_before", "observation"):
        if newer[key] != original[key]:
            raise RuntimeError(f"Native requery changed the retreat endpoint evidence: {key}")
    old_q = [call for call in original["calls"] if call["actor"] == "q"]
    new_q = [call for call in newer["calls"] if call["actor"] == "q"]
    if not old_q or new_q != old_q or newer["selected"] == RECOVERY_ROLE:
        raise RuntimeError("The primary Q proposal or native recovery cooldown differs")
    return dict(
        same_retreat_rgb_q_and_primary_q_proposal=True,
        stock=case["stock"], retreat_only=reference["candidate"], retreat_then_finish=case["candidate"],
        retreat_only_role=original["selected"], retreat_then_finish_role=newer["selected"],
        retreat_only_first_chunk_sha256=original["chunk"], retreat_then_finish_first_chunk_sha256=newer["chunk"],
    )


def main():
    parser = _base_parser(__doc__)
    parser.add_argument("--retreat-reference", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    if args.domain != DOMAIN:
        parser.error("This probe is restricted to the fixed continuous training case")
    args.motion_kind = "CartesianLine"
    archive, cases = _train_inputs(args)
    reference_audit_sha, reference = _reference(args.retreat_reference)
    passive = {row["seed"]: row for row in cases}
    marker = _marker(passive[SEED], args.motion_kind)
    if (
        args.audit_sha256 != reference_audit_sha or archive[SEED]["q"]["actuator_sha256"] != STOCK_ACTUATOR_SHA
        or marker != reference["marker"] or (marker["tick"], marker["query_index"]) != ANCHOR
    ):
        raise ValueError("The sealed B1 control or exact original retreat boundary differs")
    interval, = [
        item for item in passive[SEED]["assembly_recovery_intervals"]
        if item["start_step"] <= ANCHOR[0] < item["end_step"]
    ]
    prior_certificate = reference["certificate"]
    physical_certificate = {
        key: value for key, value in prior_certificate.items() if key not in ("post_splice", "first_native_query")
    }

    def certify(live, requested, anchor):
        certificate, plan = _certify_retreat(live, requested, anchor)
        if plan is None or certificate != physical_certificate:
            raise RuntimeError("The independently cloned physical retreat certificate differs")
        return certificate, plan

    def finish(live, certificate):
        return _finish_recovery(live, certificate, prior_certificate, interval)

    case = comparison = None
    if not args.preflight_only:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
            feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
        )
        case = _run(
            args, {SEED: archive[SEED]}, factory, {SEED: marker}, passive, certify=certify, after_splice=finish,
        )[SEED]
        comparison = _compare(case, reference)
    write_json(args.output, dict(
        teacher="vertical-retreat-then-native-recovery-finish", split="train", official_score_eligible=False,
        domain=DOMAIN, seed=SEED, preflight_only=args.preflight_only, audit_sha256=args.audit_sha256,
        retreat_report_sha256=RETREAT_REPORT_SHA, stock_full_actuator_sha256=STOCK_ACTUATOR_SHA,
        retreat_controls_sha256=RETREAT_CONTROLS_SHA, expected_physical_certificate=physical_certificate,
        case=case, comparison=comparison,
    ))


if __name__ == "__main__":
    main()
