"""Try one later native ACT macro after eight unchanged recovery rejection holds."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest, _PilotRollout, _run_b1
from native_held_release import write_json
from pilot_native_stage3_first_macro import PRIOR_SHA, _families, _raw_equal, _sha

from so101_diamond import macro_rollout as macro
from so101_diamond.learning import seeds
from so101_diamond.recovery import _integration

ROLE = "assembly_recovery"
HOLDS = 8
INDEX = 1
OFFSETS = {"grid": 965500, "continuous": 975500}
PROOF_SHA = "baa66842d487151e682d6e3c06bb87277f5afd9ffe6fcc7aec49974f2bb6999b"
NATIVE_ACTORS_SHA = "f3728211da68629ba2b653e63d99e66a095eb7eba014c6e46f7ba2045cd66f2a"
TEST_OFFSETS = {"grid": (940500, 940530), "continuous": (950500, 950530)}
TEST_COHORT_SHA = "4034c9959f7e1c672de8433f340c148649a48c51bb4c278b00a5a62381d6f35a"
WITNESS_SHA = {
    "grid": "d0b27956fd03c9b4a594430c64d43eb04eb310d5d0d8856666df013b240cc4c1",
    "continuous": "bab092261061fadb6feae2a568f928cb3a058fb8b97d798ea88d0cbb86f9d248",
}
RESET_FIELDS = ("seed", "domain", "group", "arm_profile", "reset_integration_sha256")


def sealed(path, expected):
    if _sha(path) != expected:
        raise ValueError(f"Expected the exact archived source receipt {path}")
    return json.loads(path.read_bytes())


def roster(prior, proof_path):
    excluded = _families(prior, PRIOR_SHA, 2702)
    proof = sealed(proof_path, PROOF_SHA)
    if proof["split"] != "train" or proof["official_score_eligible"]:
        raise ValueError("Expected an exact train-only causal report")
    training = set()
    results = Counter()
    for domain, report in proof["domains"].items():
        if report["domain"] != domain or report["action_index_zero_based"] != INDEX:
            raise ValueError("The causal report used a different unmodified native row")
        for seed, pair in report["paired"].items():
            training.add(int(seed) % 1_000_000)
            a, b = pair["stock"], pair["second_row"]
            result = pair["selector"]
            results.update(
                accepted=int(result["status"] == "accepted"),
                off_strict=int(a["success"]),
                second_row_strict=int(b["success"]),
                off_rejects=a["controller_failures"],
                second_row_rejects=b["controller_failures"],
                off_lifts=a["cubes_lifted"],
                second_row_lifts=b["cubes_lifted"],
            )
    chosen = {domain: list(seeds("validation", offset, 16)) for domain, offset in OFFSETS.items()}
    physical_families = {seed % 1_000_000 for group in chosen.values() for seed in group}
    if (
        len(training) != 6
        or len(physical_families) != 32
        or physical_families & (excluded | training)
    ):
        raise ValueError("The fixed fresh validation families overlap a previously used family")
    return dict(
        split="validation",
        diagnostic_only=True,
        official_score_eligible=False,
        domains=chosen,
        overlap=[],
        exclusion_sha256=PRIOR_SHA,
        excluded_families=len(excluded),
        proof_sha256=PROOF_SHA,
        train_proof_families=sorted(training),
        train_proof_results=dict(results),
    )


def _invocation(route):
    return (route.started_at, route.started_for) if route is not None else (None, None)


def fixed_test(args):
    offsets, offset = TEST_OFFSETS[args.domain], args.fixed_test_offset
    if (
        offset not in offsets
        or args.pilot_mode == "off"
        or args.witness is None
        or args.fresh32_verified is None
    ):
        raise ValueError("The sealed test requires a valid domain/shard, witness and fresh32 gate")
    qualification = {}
    gains = 0
    for path in args.fresh32_verified:
        proof = json.loads(path.read_bytes())
        counts = proof["counts"]
        if (
            proof["split"] != "validation"
            or proof["official_score_eligible"]
            or counts["episodes"] != 16
            or counts["off_shadow_raw_parity"] != 16
            or counts["strict_losses"]
            or set(proof["report_sha256"]) != {"off", "shadow", "active"}
        ):
            raise ValueError("Fresh validation parity and preservation are required")
        gains += counts["strict_gains"]
        qualification[proof["domain"]] = _sha(path)
    if set(qualification) != set(TEST_OFFSETS) or gains < 1:
        raise ValueError("The complete fresh32 must confirm a strict gain and zero losses")
    witness = sealed(args.witness, WITNESS_SHA[args.domain])
    rows = witness["episodes"]
    if (
        witness["split"] != "test"
        or witness["domain"] != args.domain
        or not witness["feasibility_only"]
        or witness["witness_succeeded"] != 60
        or [row["seed"] for row in rows] != list(seeds("test", offsets[0], 60))
        or not all(row["success"] for row in rows)
    ):
        raise ValueError("The independent witness did not verify every fixed physical start")
    start = offset - offsets[0]
    evidence = dict(
        cohort_sha256=TEST_COHORT_SHA,
        witness_sha256=WITNESS_SHA[args.domain],
        fixed_test_offset=offset,
        fresh32_verified_sha256=qualification,
    )
    return rows[start : start + 30], evidence


class RecoverySecondRow(_PilotRollout):
    pilot_mode = "off"
    trigger = None
    receipt = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.holds = []
        self.reset_integration = _digest(_integration(self.sim))

    def run_motion(self, prediction):
        if self.receipt is not None or self.pilot_mode == "off" or self.trigger is not None:
            try:
                return super().run_motion(prediction)
            except macro._SpecialistRefresh:
                if self.receipt is not None and self.pilot_mode == "active":
                    self.native_interrupted = True
                raise
        route = self.assembly_recovery_routing
        invocation = _invocation(route)
        query_index = len(self.tape) - 1
        query = self.tape[query_index]
        if invocation[0] is None or query["selected"] != ROLE:
            self.holds.clear()
            return super().run_motion(prediction)
        start, failures = self.steps, self.controller_failures
        target = self.last_command.copy()
        prefix = self.controls.hexdigest()
        result = super().run_motion(prediction)
        if not (
            result is None
            and self.steps == start + 1
            and self.controller_failures == failures + 1
            and np.array_equal(self.last_command, target)
            and invocation == _invocation(route)
        ):
            self.holds.clear()
            return result
        if self.holds and (
            self.holds[-1]["end_tick"] != start or self.holds[-1]["invocation"] != invocation
        ):
            self.holds.clear()
        self.holds.append(
            dict(
                tick=start,
                end_tick=self.steps,
                query_index=query_index,
                invocation=invocation,
                original_row_sha256=_digest(prediction),
                target_sha256=_digest(target),
                actuators_before=prefix,
                actuators_after=self.controls.hexdigest(),
            )
        )
        if len(self.holds) == HOLDS:
            self.trigger = dict(
                holds=self.holds, integration_sha256=_digest(_integration(self.sim))
            )
        return result

    def _select(self, predictions):
        query_index = len(self.tape) - 1
        query, last = self.tape[query_index], self.trigger["holds"][-1]
        command = np.asarray(predictions)
        if (
            query_index != last["query_index"] + 1
            or query["tick"] != self.steps
            or self.steps != last["end_tick"]
            or query["actuators_before"] != last["actuators_after"]
            or query["actuators_before"] != self.controls.hexdigest()
            or query["chunk"] != _digest(command[None])
            or self.trigger["integration_sha256"] != _digest(_integration(self.sim))
        ):
            raise RuntimeError("Expected one genuine native query after the eight unchanged holds")
        before = dict(
            q_sha256=_digest(self.sim.state),
            pad_support=self.lift_score.pad_support(self.sim).tolist(),
            distinct_lifts=int(self.lift_score.lifted.sum()),
            peak_staged=self.peak_staging_cubes,
        )
        self.receipt = dict(
            trigger=self.trigger,
            query=query,
            query_index=query_index,
            physical_before=before,
            eligible=False,
        )
        if (
            query["selected"] != ROLE
            or _invocation(self.assembly_recovery_routing) != last["invocation"]
        ):
            self.receipt.update(reason="native_invocation_ended")
            return None
        if command.ndim != 2 or len(command) <= INDEX or not np.isfinite(command[INDEX]).all():
            self.receipt.update(reason="no_finite_second_native_row")
            return None
        self.receipt.update(
            eligible=True,
            selected_index=INDEX,
            first_row_sha256=_digest(command[0]),
            second_row_sha256=_digest(command[INDEX]),
            identical_rows=np.array_equal(command[0], command[INDEX]),
        )
        return predictions[INDEX : INDEX + 1]

    def run_predictions(self, predictions):
        event = self.receipt
        if event is not None and "execution" in event and "fresh_native_query" not in event:
            at = event["execution"]
            query = self.tape[-1]
            if (
                len(self.tape) != event["query_index"] + 2
                or query["tick"] != at["end_tick"]
                or query["actuators_before"] != at["actuator_sha256"]
            ):
                raise RuntimeError(
                    "A stale queued action survived the one-row recovery intervention"
                )
            event["fresh_native_query"] = query
        if event is None and self.trigger is not None:
            command = self._select(predictions)
            if command is not None and self.pilot_mode == "active":
                start, failures = self.steps, self.controller_failures
                q = self.sim.state.copy()
                self.native_interrupted = False
                result = super().run_predictions(command)
                rejected = self.controller_failures - failures
                if rejected not in (0, 1):
                    raise RuntimeError("More than one learned macro was attempted")
                self.receipt["execution"] = dict(
                    attempted_rows=1,
                    rejected=bool(rejected),
                    native_interrupted=self.native_interrupted,
                    end_tick=self.steps,
                    servo_ticks=self.steps - start,
                    actuator_sha256=self.controls.hexdigest(),
                    max_measured_joint_change_rad=float(np.abs(self.sim.state - q).max()),
                    pad_support=self.lift_score.pad_support(self.sim).tolist(),
                    distinct_lifts=int(self.lift_score.lifted.sum()),
                    peak_staged=self.peak_staging_cubes,
                    terminal=result is not None,
                )
                return self._complete(result)
        return self._complete(super().run_predictions(predictions))

    def _complete(self, result):
        if result is not None:
            result.update(
                recovery_second_row=self.receipt,
                reset_integration_sha256=self.reset_integration,
                final_integration_sha256=_digest(_integration(self.sim)),
            )
        return result


def evaluate(args):
    if args.report.exists():
        raise ValueError("Choose a new report path")
    cohort = roster(args.prior_seeds, args.proof)
    test = fixed_test(args) if args.fixed_test_offset is not None else None
    archive = sealed(args.native_actors, NATIVE_ACTORS_SHA)
    observer_paths = {
        "carried_yaw": args.carried_yaw_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
    }
    for role in ("q", "compression", "recovery", "final-correction", *observer_paths):
        expected = archive["actors"][role]["files"]
        for name, checksum in expected.items():
            path = observer_paths[role] if role in observer_paths else args.bundle / role / name
            if _sha(path) != checksum:
                raise ValueError(f"Frozen native actor or observer differs at {path}")
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )

    class Watch(RecoverySecondRow):
        pilot_mode = args.pilot_mode

    args.split, args.seed_offset, args.episodes = (
        ("test", args.fixed_test_offset, 30) if test else ("validation", OFFSETS[args.domain], 16)
    )
    args.mode, args.task, args.stock_compression = "off", "repair", "off"
    args.audit_staged_grasps = args.protect_staged_grasps = args.compress_after_stage_three = False
    args.recover_after_staged_grasp = True
    report = _run_b1(args, factory, None, None, rollout_class=Watch)
    expected = [row["seed"] for row in test[0]] if test else cohort["domains"][args.domain]
    if [row["seed"] for row in report["episodes"]] != expected:
        raise RuntimeError("The native run changed the sealed families")
    if test:
        for row, witness in zip(report["episodes"], test[0], strict=True):
            if any(row[field] != witness[field] for field in RESET_FIELDS):
                raise RuntimeError(
                    f"The native test reset differs from its expert witness at {row['seed']}"
                )
        report.update(test[1], split="test", official_score_eligible=False)
        cohort = dict(split="test", domains={args.domain: expected}, **test[1])
    report.update(
        roster=cohort,
        pilot_mode=args.pilot_mode,
        actor_archive_sha256=NATIVE_ACTORS_SHA,
        source_sha256=_sha(Path(__file__)),
        hold_limit=HOLDS,
        selected_index=INDEX,
        recover_after_staged_grasp=True,
    )
    write_json(args.report, report)


def _unchanged(a, b):
    return _raw_equal(
        {k: v for k, v in a.items() if k != "recovery_second_row"},
        {k: v for k, v in b.items() if k != "recovery_second_row"},
    )


def verify(args):
    if args.report.exists():
        raise ValueError("Choose a new report path")
    test = args.task == "verify-test"
    paths = (args.shadow, args.active) if test else (args.off, args.shadow, args.active)
    modes = ("shadow", "active") if test else ("off", "shadow", "active")
    reports = [json.loads(path.read_bytes()) for path in paths]
    configs = []
    for mode, raw in zip(modes, reports, strict=True):
        if raw["pilot_mode"] != mode:
            raise ValueError("Unexpected pilot mode")
        configs.append(
            {
                k: v
                for k, v in raw.items()
                if k
                not in (
                    "pilot_mode",
                    "episodes",
                    "overall",
                    "groups",
                    "arm_profiles",
                    "staged_grasps",
                )
            }
        )
    if any(configs[0] != config for config in configs[1:]):
        raise ValueError("The paired runs used different sealed settings")
    if test:
        cfg = configs[0]
        offset, domain = cfg["fixed_test_offset"], cfg["domain"]
        if (
            cfg["split"] != "test"
            or offset not in TEST_OFFSETS[domain]
            or cfg["max_steps"] != 3600
            or cfg["witness_sha256"] != WITNESS_SHA[domain]
            or cfg["cohort_sha256"] != TEST_COHORT_SHA
            or [r["seed"] for r in reports[0]["episodes"]] != list(seeds("test", offset, 30))
        ):
            raise ValueError("Expected the complete test shard and its sealed feasibility witness")
    summary, coverage, roles = Counter(), {}, Counter()
    arms = [r["episodes"] for r in reports]
    if test:
        arms.insert(0, arms[0])
    for a, b, c in zip(*arms, strict=True):
        seed = a["seed"]
        if not test and (not _unchanged(a, b) or a["recovery_second_row"] is not None):
            raise RuntimeError(f"Off-shadow raw parity differs at {seed}")
        if any(
            a[k] != c[k]
            for k in ("seed", "domain", "group", "arm_profile", "reset_integration_sha256")
        ):
            raise RuntimeError(f"Active reset diverged at {seed}")
        shadow, active = b["recovery_second_row"], c["recovery_second_row"]
        if shadow != (
            {k: v for k, v in active.items() if k not in ("execution", "fresh_native_query")}
            if active is not None
            else None
        ):
            raise RuntimeError(f"The first active and shadow nominations differ at {seed}")
        outcome = coverage.setdefault(a["group"], Counter())
        outcome.update(
            episodes=1,
            triggered=int(shadow is not None),
            eligible=int(bool(shadow and shadow["eligible"])),
        )
        if active is not None and active["eligible"]:
            index = active["query_index"]
            a_tape, c_tape = (row["repair_pilot"]["queries"] for row in (a, c))
            execution = active["execution"]
            if (
                a_tape[: index + 1] != c_tape[: index + 1]
                or c_tape[index] != active["query"]
                or execution["attempted_rows"] != 1
                or len(active["trigger"]["holds"]) != HOLDS
            ):
                raise RuntimeError(f"Active action changed the sealed observable prefix at {seed}")
            if not execution["terminal"]:
                fresh = active["fresh_native_query"]
                if (
                    fresh != c_tape[index + 1]
                    or fresh["tick"] != execution["end_tick"]
                    or fresh["actuators_before"] != execution["actuator_sha256"]
                ):
                    raise RuntimeError(f"The first new native observation differs at {seed}")
                roles[fresh["selected"]] += 1
            summary.update(
                attempted=1,
                rejected=int(execution["rejected"]),
                interrupted=int(execution["native_interrupted"]),
                accepted=int(
                    not execution["rejected"]
                    and not execution["native_interrupted"]
                    and execution["servo_ticks"] > 0
                ),
            )
        elif not _unchanged(a, c):
            raise RuntimeError(f"Ineligible case changed native behavior at {seed}")
        summary.update(
            episodes=1,
            triggered=int(shadow is not None),
            strict_off=int(a["success"]),
            strict_active=int(c["success"]),
            strict_gains=int(c["success"] and not a["success"]),
            strict_losses=int(a["success"] and not c["success"]),
        )
        summary["shadow_stock_pairs" if test else "off_shadow_raw_parity"] += 1
        for name, row in (("off", a), ("active", c)):
            summary[f"{name}_distinct_lifts"] += row["cubes_lifted"]
            summary[f"{name}_peak_staged"] += row["peak_cubes_in_staging_tolerance"]
            summary[f"{name}_four_lifts"] += row["cubes_lifted"] == 4
            summary[f"{name}_four_staged"] += row["peak_cubes_in_staging_tolerance"] == 4
            summary[f"{name}_rejects"] += row["controller_failures"]
    write_json(
        args.report,
        dict(
            split="test" if test else "validation",
            diagnostic_only=not test,
            official_score_eligible=test,
            **({"fixed_test_offset": configs[0]["fixed_test_offset"]} if test else {}),
            domain=reports[0]["domain"],
            counts=dict(summary),
            resumed_roles=dict(roles),
            coverage_by_group={key: dict(value) for key, value in coverage.items()},
            report_sha256={mode: _sha(path) for mode, path in zip(modes, paths, strict=True)},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
    pre, run, check = (subs.add_parser(name) for name in ("preflight", "evaluate", "verify"))
    check_test = subs.add_parser("verify-test")
    for sub in (pre, run):
        sub.add_argument("--prior-seeds", type=Path, required=True)
        sub.add_argument("--proof", type=Path, required=True)
    run.add_argument("bundle", type=Path)
    run.add_argument("report", type=Path)
    run.add_argument("--native-actors", type=Path, required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--domain", required=True, choices=tuple(OFFSETS))
    run.add_argument("--pilot-mode", required=True, choices=("off", "shadow", "active"))
    run.add_argument("--fixed-test-offset", type=int)
    run.add_argument("--witness", type=Path)
    run.add_argument("--fresh32-verified", type=Path, nargs=2)
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        run.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    for name in ("off", "shadow", "active", "report"):
        check.add_argument(name, type=Path)
        if name != "off":
            check_test.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.task == "preflight":
        print(json.dumps(roster(args.prior_seeds, args.proof), indent=2))
    elif args.task == "evaluate":
        evaluate(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
