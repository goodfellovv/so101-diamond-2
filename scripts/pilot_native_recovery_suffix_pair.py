"""Pair one-row and suffix recovery on the same fresh B1 starts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pilot_native_recovery_second_row as native
from native_held_release import write_json

OFFSETS = {"grid": 966200, "continuous": 976200}
SUFFIX_PROOF_SHA = "563bee768a57cf83d54b67b441fd1022bf5ea0d9391351095ea865cb9d045382"
ARMS = ("one-row", "suffix")
RESET_FIELDS = ("seed", "domain", "group", "arm_profile", "reset_integration_sha256")


def roster(args):
    result = native.roster(args.prior_seeds, args.proof, OFFSETS)
    proof = native.sealed(args.suffix_proof, SUFFIX_PROOF_SHA)
    metrics = Counter()
    for report in proof["domains"].values():
        metrics.update(report["counts"])
    if (
        proof["split"] != "train"
        or proof["official_score_eligible"]
        or metrics["strict_gains_with_additional_row"] < 1
        or metrics["losses_vs_one_row"]
    ):
        raise ValueError("Expected the qualified six-case causal experiment")
    return result | dict(
        suffix_proof_sha256=SUFFIX_PROOF_SHA,
        comparison_source_sha256=native._sha(Path(__file__)),
    )


class Trial(native.RecoverySecondRow):
    arm = "one-row"

    def _select(self, predictions):
        one = super()._select(predictions)
        if one is None:
            return None
        if predictions.shape != (3, 20):
            raise RuntimeError("The frozen recovery chunk layout changed")
        self.receipt["native_suffix"] = [native._digest(row) for row in predictions[native.INDEX :]]
        self.receipt["row_attempts"] = []
        return predictions[native.INDEX :] if self.arm == "suffix" else one

    def run_motion(self, prediction):
        event = self.receipt
        if event is None or "row_attempts" not in event or "execution" in event:
            return super().run_motion(prediction)
        attempts = event["row_attempts"]
        index = len(attempts)
        digest = native._digest(prediction)
        if index >= (2 if self.arm == "suffix" else 1) or digest != event["native_suffix"][index]:
            raise RuntimeError("An unoffered native row reached the controller")
        start, failed, target = self.steps, self.controller_failures, self.last_command.copy()
        try:
            return super().run_motion(prediction)
        finally:
            attempts.append(
                dict(
                    index=native.INDEX + index,
                    row_sha256=digest,
                    tick=self.steps,
                    servo_ticks=self.steps - start,
                    rejected=self.controller_failures != failed,
                    target_changed=not np.array_equal(target, self.last_command),
                    actuator_sha256=self.controls.hexdigest(),
                    integration_sha256=native._digest(native._integration(self.sim)),
                    q_sha256=native._digest(self.sim.state),
                )
            )

    def run_predictions(self, predictions):
        dispatched = self.receipt is None and self.trigger is not None
        refreshes = self.boundary_refreshes
        result = super().run_predictions(predictions)
        if dispatched and "execution" in self.receipt:
            execution = self.receipt["execution"]
            attempts = self.receipt["row_attempts"]
            if len(attempts) not in (1, 2):
                raise RuntimeError("Expected an original row attempt and at most one extra")
            execution.update(
                attempted_rows=len(attempts),
                learned_boundary_refreshes=self.boundary_refreshes - refreshes,
            )
        return result


def evaluate(args):
    class SelectedTrial(Trial):
        arm = args.arm

    args.pilot_mode = "active"
    native.evaluate(
        args,
        selector=lambda values: roster(values) | {"comparison_arm": values.arm},
        rollout_class=SelectedTrial,
    )


def _proposal(event):
    diagnostics = {"execution", "fresh_native_query", "row_attempts"}
    return {key: value for key, value in event.items() if key not in diagnostics}


def _fresh(row, match):
    end = match["execution"]
    if not end["terminal"]:
        query = match["fresh_native_query"]
        tape = row["repair_pilot"]["queries"]
        if (
            query != tape[match["query_index"] + 1]
            or query["tick"] != end["end_tick"]
            or query["actuators_before"] != end["actuator_sha256"]
        ):
            raise RuntimeError("Native recovery did not reobserve at the completed action boundary")


def pair(a, b):
    if any(a[key] != b[key] for key in RESET_FIELDS):
        raise RuntimeError(f"Initial state differs at {a['seed']}")
    first, suffix = (row["recovery_second_row"] for row in (a, b))
    if first is None or not first["eligible"]:
        if first != suffix or not native._unchanged(a, b):
            raise RuntimeError(f"A non-admitted case diverged at {a['seed']}")
        return Counter(untouched_exact=1)
    if (
        suffix is None
        or _proposal(first) != _proposal(suffix)
        or first["execution"]["attempted_rows"] != 1
        or suffix["execution"]["attempted_rows"] != len(suffix["row_attempts"])
        or first["row_attempts"][0] != suffix["row_attempts"][0]
    ):
        raise RuntimeError(f"First macro or invocation context differs at {a['seed']}")
    index = first["query_index"]
    a_tape, b_tape = (row["repair_pilot"]["queries"] for row in (a, b))
    if a_tape[: index + 1] != b_tape[: index + 1] or a_tape[index] != first["query"]:
        raise RuntimeError(f"Native prefix differs at {a['seed']}")
    _fresh(a, first)
    _fresh(b, suffix)
    out = Counter(
        eligible=1,
        first_endpoint_exact=1,
        one_row_active_ticks=first["execution"]["servo_ticks"],
        suffix_active_ticks=suffix["execution"]["servo_ticks"],
    )
    if len(suffix["row_attempts"]) == 1:
        # Only a pending row can increment the native query-boundary counter.
        delta = suffix["execution"]["learned_boundary_refreshes"]
        adjusted = dict(b)
        if delta == 1 and "boundary_refreshes" in b:
            adjusted["boundary_refreshes"] -= 1
        elif delta:
            raise RuntimeError(f"Unexpected native query-boundary accounting at {a['seed']}")
        if first.get("fresh_native_query") != suffix.get(
            "fresh_native_query"
        ) or not native._unchanged(a, adjusted):
            raise RuntimeError(f"A one-attempt suffix changed the full native trace at {a['seed']}")
        out.update(native_stopped=1, single_attempt_exact=1, extra_boundary_marks=delta)
    else:
        extra = suffix["row_attempts"][1]
        moved = extra["servo_ticks"] > 0 and extra["target_changed"]
        out.update(
            extra_attempts=1,
            extra_ticks=extra["servo_ticks"],
            physically_affected=int(moved),
            extra_rejected=int(extra["rejected"]),
            gains_with_extra_motion=int(moved and b["success"] and not a["success"]),
        )
    return out


def verify(args):
    if args.report.exists():
        raise ValueError("Choose a new verification path")
    paths = args.one_row, args.suffix
    arms = [json.loads(path.read_bytes()) for path in paths]
    configs = []
    for name, doc in zip(ARMS, arms, strict=True):
        manifest = dict(doc["roster"])
        if manifest.pop("comparison_arm") != name or doc["pilot_mode"] != "active":
            raise ValueError("Expected both original learned recovery contenders")
        measurements = {"roster", "episodes", "overall", "groups", "arm_profiles", "staged_grasps"}
        configs.append(
            {key: value for key, value in doc.items() if key not in measurements}
            | {
                "roster": manifest,
            }
        )
    if configs[0] != configs[1]:
        raise ValueError("Paired runtime configurations differ")
    domain = arms[0]["domain"]
    expected = list(native.seeds("validation", OFFSETS[domain], 16))
    if any([row["seed"] for row in doc["episodes"]] != expected for doc in arms):
        raise ValueError("The paired report did not retain the fixed sixteen starts")
    counts, groups = Counter(), {}
    for a, b in zip(*(doc["episodes"] for doc in arms), strict=True):
        case = pair(a, b)
        case.update(
            episodes=1,
            gains=int(b["success"] and not a["success"]),
            losses=int(a["success"] and not b["success"]),
        )
        for label, row in (("one_row", a), ("suffix", b)):
            case[f"{label}_strict"] += row["success"]
            case[f"{label}_lifts"] += row["cubes_lifted"]
            case[f"{label}_peak_staged"] += row["peak_cubes_in_staging_tolerance"]
            case[f"{label}_rejects"] += row["controller_failures"]
            case[f"{label}_four_staged"] += row["peak_cubes_in_staging_tolerance"] == 4
            case[f"{label}_four_lifts"] += row["cubes_lifted"] == 4
        counts.update(case)
        groups.setdefault(a["group"], Counter()).update(case)
    write_json(
        args.report,
        dict(
            split="validation",
            official_score_eligible=False,
            domain=domain,
            counts=counts,
            groups=groups,
            source_reports_sha256={
                name: native._sha(path) for name, path in zip(ARMS, paths, strict=True)
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    pre, run, check = (modes.add_parser(key) for key in ("preflight", "evaluate", "verify"))
    for command in (pre, run):
        for name in ("prior-seeds", "proof", "suffix-proof"):
            command.add_argument(f"--{name}", type=Path, required=True)
    for name in ("bundle", "report"):
        run.add_argument(name, type=Path)
    for name in (
        "native-actors",
        "carried-yaw-checkpoint",
        "staged-slots-checkpoint",
        "slot-feasibility-checkpoint",
    ):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--device", default="cuda")
    for name in ("one_row", "suffix", "report"):
        check.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(roster(args), indent=2))
    elif args.command == "evaluate":
        evaluate(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
