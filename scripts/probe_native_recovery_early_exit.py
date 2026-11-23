"""Train-only paired diagnosis of ending one exact stuck assembly recovery invocation."""

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

from audit_native_controller_rejections import ROSTER, _observe_native, _Trace
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_compensated_grasp_full import OFFSETS
from probe_native_rotation_only_line import _boundary, _outcome
from probe_native_teacher_pickup import _archive, _check_stock

from so101_diamond import macro_rollout as macro
from so101_diamond.placement_routing import SPECIALIST_RETRY_DELAY
from so101_diamond.recovery import _integration
from so101_diamond.signed_grasp import sha256_file

ROLE = "assembly_recovery"
HOLDS = 8
AFTER = "diagnostic_eight_unchanged_recovery_holds"
SEEDS = {"grid": (886037, 886038, 886039), "continuous": (887037, 887040, 887041)}
PASSIVE_SHA = {
    "grid": "fb24f1a453eb3a886ec3071f3cbce85c6fff3b8d0571c4e5855140f1a789f723",
    "continuous": "63f78742a02d86ea107843520b493348c33ac43090fc0644b946ed77292b0ba2",
}


def _held(record):
    return record["role"] == ROLE and record["exact_hold"] and record["stop"] == record["start"] + 1


def _marker(case):
    current = []
    for held, group in groupby(case["rejections"], key=_held):
        if not held:
            continue
        for event in group:
            if current and event["start"] != current[-1]["stop"]:
                current = []
            current.append(event)
            if len(current) == HOLDS:
                original = case["timing"]["first_exact_hold_run"]
                if original != dict(
                    start=current[0]["start"],
                    confirm=current[0]["start"] + 32,
                    role=ROLE,
                ):
                    raise ValueError(
                        f"First eight holds do not begin the sealed 32-run at {case['seed']}"
                    )
                return current
        current = []
    raise ValueError(f"Archived exact recovery hold prefix missing at {case['seed']}")


def _passive(path, domain):
    if sha256_file(path) != PASSIVE_SHA[domain]:
        raise ValueError("Expected exact passive 12-case train audit")
    proof = json.loads(path.read_bytes())
    cases = proof["cases"]
    if (
        proof["domain"] != domain
        or proof["split"] != "train"
        or proof["official_score_eligible"]
        or proof["full_actuator_parity"] != len(cases)
        or tuple(c["seed"] for c in cases) != ROSTER[domain]
    ):
        raise ValueError("Expected a verified train-only source roster")
    selected = {r["seed"]: r for r in cases if r["seed"] in SEEDS[domain]}
    return selected, {seed: _marker(row) for seed, row in selected.items()}


def _route_state(route):
    return dict(
        started_at=route.started_at,
        started_for=route.started_for,
        retry_at=route.retry_at,
        rejection_streak=route.rejection_streak,
    )


class HoldProbe(_Trace):
    markers = None
    control = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hold_run = []
        self.exit_audit = None

    def run_motion(self, prediction):
        if self.exit_audit is not None:
            return super().run_motion(prediction)
        marker = self.markers[self.seed]
        route = self.assembly_recovery_routing
        start = self.steps
        watched = route is not None and route.started_at is not None
        source = (
            dict(
                boundary=_boundary(self, prediction),
                issuing_query=self.tape[-1],
                route=_route_state(route),
            )
            if watched and marker[0]["start"] <= start < marker[-1]["stop"]
            else None
        )
        count = len(self.rejections)
        result = super().run_motion(prediction)
        record = self.rejections[-1] if len(self.rejections) == count + 1 else None
        if (
            not watched
            or result is not None
            or record is None
            or not _held(record)
            or route.started_at is None
        ):
            self.hold_run.clear()
            return result
        if self.hold_run and self.hold_run[-1]["rejection"]["stop"] != start:
            self.hold_run.clear()
        self.hold_run.append(dict(rejection=record, source=source))
        if source is not None:
            source.update(
                after_tick=self.steps,
                after_actuator_sha256=self.controls.hexdigest(),
                after_integration_sha256=_digest(_integration(self.sim)),
                after_q_sha256=_digest(self.sim.state),
            )
        if len(self.hold_run) != HOLDS:
            return result
        if (
            [r["rejection"] for r in self.hold_run] != marker
            or any(row["source"] is None for row in self.hold_run)
            or len({r["source"]["route"]["started_at"] for r in self.hold_run}) != 1
        ):
            raise RuntimeError(
                f"The observed eighth recovery hold differs from the exact archive at {self.seed}"
            )
        self.exit_audit = dict(holds=self.hold_run, final_route=_route_state(route))
        if self.control is None:
            return result
        if self.exit_audit != self.control[self.seed]:
            raise RuntimeError(
                f"Early exit refused because the raw pre-exit evidence differs at {self.seed}"
            )
        route.finish(self.steps, AFTER)
        interval = route.intervals[-1]
        if (
            interval["end_step"] != self.steps
            or interval["reason"] != AFTER
            or route.started_at is not None
            or route.retry_at != self.steps + SPECIALIST_RETRY_DELAY
            or route.rejection_streak != 0
        ):
            raise RuntimeError("The native recovery finish/cooldown semantics changed")
        self.exit_audit["finished"] = dict(interval=interval.copy(), route=_route_state(route))
        raise macro._SpecialistRefresh

    def run_predictions(self, predictions):
        audit = self.exit_audit
        if audit is not None and "next_query" not in audit:
            exact = audit["holds"][-1]["source"]
            fresh = self.tape[-1]
            if (fresh["tick"], fresh["actuators_before"]) != (
                exact["after_tick"],
                exact["after_actuator_sha256"],
            ):
                raise RuntimeError(
                    "Expected immediate native reobservation at the exact hold endpoint"
                )
            if (
                self.steps != exact["after_tick"]
                or len(self.tape) != exact["boundary"]["query_index"] + 2
            ):
                raise RuntimeError("A queued action or old query survived the eighth hold")
            audit["next_query"] = fresh
        result = super().run_predictions(predictions)
        if result is not None:
            result["early_recovery_exit"] = audit if audit is not None else self.exit_audit
        return result


def _wave(args, original, factory, markers, control=None):
    class Watch(HoldProbe):
        pass

    Watch.markers, Watch.control = markers, control
    choices = _observe_native(args, original, factory, rollout_class=Watch)["episodes"]
    cases = {row["seed"]: row for row in choices}
    if len(choices) != len(cases) or set(cases) != set(original):
        raise RuntimeError("Early-exit comparison is missing a fixed source episode")
    if any(
        not row["early_recovery_exit"] or "next_query" not in row["early_recovery_exit"]
        for row in cases.values()
    ):
        raise RuntimeError(
            "A selected trigger was not observed and followed by an actual native query"
        )
    return cases


def _trace_equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _stock(args, original, factory, markers, passive):
    rows = _wave(args, original, factory, markers)
    for seed, row in rows.items():
        _check_stock(row, original[seed])
        if (
            not all(
                _trace_equal(row["rejection_audit"][field], passive[seed][field])
                for field in ("rejections", "progress", "counts", "timing")
            )
            or row["assembly_recovery_intervals"] != passive[seed]["assembly_recovery_intervals"]
        ):
            raise RuntimeError(
                f"Stock audits differ from the sealed passive native episode at {seed}"
            )
    return rows


def _report(row, stop):
    return _outcome(row, stop) | dict(
        reset_integration_sha256=row["reset_integration_sha256"],
        actuator_sha256=row["repair_pilot"]["actuator_sha256"],
        recovery_intervals=row["assembly_recovery_intervals"],
        early_recovery_exit=row["early_recovery_exit"],
        later_physical_progress=[
            event for event in row["rejection_audit"]["progress"] if event[0] > stop
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "paired_report", "passive_audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", choices=tuple(SEEDS), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight", action="store_true")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    args = parser.parse_args()
    passive, markers = _passive(args.passive_audit, args.domain)
    metadata = dict(
        split="train",
        official_score_eligible=False,
        diagnostic_only=True,
        domain=args.domain,
        intervention="finish_native_assembly_recovery_after_eight_exact_unchanged_failed_servo_holds",
        scope="one native invocation, original learned routing thereafter",
        source_sha256=sha256_file(Path(__file__)),
        passive_sha256=PASSIVE_SHA[args.domain],
        cases={
            seed: dict(start=rows[0]["start"], finish=rows[-1]["stop"])
            for seed, rows in markers.items()
        },
    )
    if args.preflight:
        print(json.dumps(metadata, indent=2))
        return
    if (
        not all(
            (
                args.carried_yaw_checkpoint,
                args.staged_slots_checkpoint,
                args.slot_feasibility_checkpoint,
            )
        )
        or args.output.exists()
    ):
        parser.error("Supply exact frozen actor files and an unused output directory")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=48,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        audit_staged_grasps=False,
        protect_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    original = _archive(args, SEEDS)
    if any(
        original[seed]["q"]["actuator_sha256"] != row["actuator_sha256"]
        for seed, row in passive.items()
    ):
        raise ValueError("Passive and sealed actuator receipts disagree")
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )
    stock = _stock(args, original, factory, markers, passive)
    control = args.output / "control.json"
    write_json(
        control,
        metadata
        | dict(
            control={seed: _report(row, markers[seed][-1]["stop"]) for seed, row in stock.items()}
        ),
    )
    prefixes = {
        seed: {k: v for k, v in row["early_recovery_exit"].items() if k != "next_query"}
        for seed, row in stock.items()
    }
    result = _wave(args, original, factory, markers, control=prefixes)
    outcomes, counts = {}, Counter()
    for seed, branch in result.items():
        event, base = branch["early_recovery_exit"], stock[seed]
        end = markers[seed][-1]["stop"]
        prefix = event["holds"][-1]["source"]["boundary"]["query_index"] + 1
        q0, q1 = (row["repair_pilot"]["queries"] for row in (base, branch))
        if (
            "finished" not in event
            or q0[:prefix] != q1[:prefix]
            or event["next_query"] != q1[prefix]
            or branch["reset_integration_sha256"] != base["reset_integration_sha256"]
        ):
            raise RuntimeError(f"The complete causal prefix or fresh receipt differs at {seed}")
        counts["stock_strict"] += base["success"]
        counts["early_exit_strict"] += branch["success"]
        counts["strict_gains"] += branch["success"] and not base["success"]
        counts["strict_losses"] += base["success"] and not branch["success"]
        outcomes[seed] = dict(stock=_report(base, end), early_exit=_report(branch, end))
    write_json(
        args.output / "paired.json",
        metadata
        | dict(
            control_sha256=sha256_file(control),
            counts=dict(counts),
            paired=outcomes,
        ),
    )


if __name__ == "__main__":
    main()
