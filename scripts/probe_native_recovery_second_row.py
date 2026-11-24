"""Try the second original recovery macro once after the eighth exact failed hold."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_native_recovery_early_exit import (
    OFFSETS,
    PASSIVE_SHA,
    ROLE,
    SEEDS,
    HoldProbe,
    _passive,
    _report,
    _route_state,
    _trace_equal,
)
from probe_native_rotation_only_line import _boundary, _observe_native
from probe_native_teacher_pickup import _archive

from so101_diamond import macro_rollout as macro
from so101_diamond.recovery import _integration
from so101_diamond.signed_grasp import sha256_file

CONTROL_SHA = {
    "grid": "85026fb20d9b8d80ebdfba2e65dc5a5269c8e8195dccc77a9c2bda05abec75e8",
    "continuous": "5fe32654b32c782b78ab2dcd96eee8db2aef3c3691febf7b0ad47f6412a881a8",
}
EXIT_SOURCE_SHA = "1a65b7e52dcef2fba8ee9e8f459688b240473cab4c628a3f3c97f73577fae4d8"
ONE_ROW_SHA = {
    "grid": "c404a4a8cb223ffe0db5d47cfd0e2dd662956149184eb6ce808cd4cd523937c4",
    "continuous": "8e70f55fd1a4df022c4ce7da93a36fa65b3765e9e8894da562089e3780bb3fc0",
}
INDEX = 1


def controls(path, domain, passive, markers):
    if sha256_file(path) != CONTROL_SHA[domain]:
        raise ValueError("Expected the exact original early-exit stock control")
    data = json.loads(path.read_bytes())
    if (
        data["split"] != "train"
        or data["domain"] != domain
        or data["official_score_eligible"]
        or not data["diagnostic_only"]
        or data["passive_sha256"] != PASSIVE_SHA[domain]
        or data["source_sha256"] != EXIT_SOURCE_SHA
    ):
        raise ValueError("Stock early-exit provenance differs")
    stock = {int(seed): row for seed, row in data["control"].items()}
    if set(stock) != set(SEEDS[domain]):
        raise ValueError("Expected exactly the sealed six training cases")
    for seed, row in stock.items():
        audit = row["early_recovery_exit"]
        last = audit["holds"][-1]["source"]
        if (
            row["actuator_sha256"] != passive[seed]["actuator_sha256"]
            or [step["rejection"] for step in audit["holds"]] != markers[seed]
            or (audit["next_query"]["tick"], audit["next_query"]["actuators_before"])
            != (last["after_tick"], last["after_actuator_sha256"])
        ):
            raise ValueError(
                f"The archived ninth query is inconsistent with the stock tape at {seed}"
            )
    return stock


def one_row_reference(path, domain, stock):
    if sha256_file(path) != ONE_ROW_SHA[domain]:
        raise ValueError("Expected the exact archived one-row paired diagnostic")
    data = json.loads(path.read_bytes())
    previous = {int(seed): pair for seed, pair in data["paired"].items()}
    if set(previous) != set(stock) or any(
        pair["stock"] != stock[seed]
        or pair["selector"]["status"] != "accepted"
        or pair["selector"]["selected_index"] != INDEX
        or pair["selector"]["original_chunk_shape"] != [3, 20]
        for seed, pair in previous.items()
    ):
        raise ValueError("The archived one-row and stock controls do not match")
    return previous


class SecondRow(HoldProbe):
    stock = None
    second_row = None
    one_row = None

    def _select_second(self, predictions):
        archived = self.stock[self.seed]["early_recovery_exit"]
        current = self.tape[-1]
        last = archived["holds"][-1]["source"]
        before = {key: val for key, val in archived.items() if key != "next_query"}
        values = np.asarray(predictions)
        if (
            not _trace_equal(self.exit_audit, before)
            or not _trace_equal(current, archived["next_query"])
            or self.steps != last["after_tick"]
            or self.controls.hexdigest() != last["after_actuator_sha256"]
            or _digest(_integration(self.sim)) != last["after_integration_sha256"]
            or _digest(self.sim.state) != last["after_q_sha256"]
            or len(self.tape) != last["boundary"]["query_index"] + 2
            or _digest(values[None]) != current["chunk"]
        ):
            raise RuntimeError(
                f"The complete archived ninth observation/action context differs at {self.seed}"
            )
        route = self.assembly_recovery_routing
        self.second_row = dict(
            original_query=current,
            original_chunk_shape=list(values.shape),
            live_raw_query_prefix_sha256=sha256(
                json.dumps(self.tape, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        if current["selected"] != ROLE or route is None or route.started_at is None:
            self.second_row.update(status="ineligible_native_role")
            return predictions
        if _route_state(route) != archived["final_route"]:
            raise RuntimeError("The native recovery invocation changed before the alternate row")
        if values.ndim != 2 or len(values) <= INDEX:
            self.second_row.update(status="ineligible_no_second_row")
            return predictions
        self.second_row.update(
            status="applying",
            selected_index=INDEX,
            first_row_sha256=_digest(values[0]),
            selected_row_sha256=_digest(values[INDEX]),
            identical_row=bool(np.array_equal(values[0], values[INDEX])),
            boundary=_boundary(self, values[0]),
            route_before=_route_state(route),
        )
        if self.one_row is not None:
            prior = self.one_row[self.seed]["selector"]
            evidence = {key: value for key, value in self.second_row.items() if key != "status"}
            if len(values) != 3 or not _trace_equal(
                evidence, {key: prior[key] for key in evidence}
            ):
                raise RuntimeError("The learned suffix has a different archived first-row boundary")
            self.second_row.update(
                attempts=[], offered_row_sha256=[_digest(row) for row in values[INDEX:]]
            )
            return predictions[INDEX:]
        return predictions[INDEX : INDEX + 1]

    def run_motion(self, prediction):
        event = self.second_row
        observing = event is not None and event["status"] == "applying" and self.one_row is not None
        if observing:
            start, rejected, target = self.steps, self.controller_failures, self.last_command.copy()
        try:
            return super().run_motion(prediction)
        except macro._SpecialistRefresh as interruption:
            event = self.second_row
            if event is not None and event["status"] == "applying":
                event["native_interruption"] = type(interruption).__name__
            raise
        finally:
            if observing:
                self._record_suffix_row(prediction, start, rejected, target)

    def _record_suffix_row(self, prediction, start, rejected, target):
        event = self.second_row
        index = len(event["attempts"])
        digest = _digest(prediction)
        if index >= 2 or digest != event["offered_row_sha256"][index]:
            raise RuntimeError("A different native recovery row was attempted")
        row = dict(
            index=INDEX + index,
            row_sha256=digest,
            after_tick=self.steps,
            servo_ticks=self.steps - start,
            after_actuator_sha256=self.controls.hexdigest(),
            after_integration_sha256=_digest(_integration(self.sim)),
            after_q_sha256=_digest(self.sim.state),
            rejected=self.controller_failures > rejected,
            issued_target_changed=not np.array_equal(target, self.last_command),
        )
        if index == 0:
            prior = self.one_row[self.seed]["selector"]
            if row["rejected"] or any(
                row[key] != prior[key]
                for key in (
                    "after_tick",
                    "servo_ticks",
                    "after_actuator_sha256",
                    "after_integration_sha256",
                    "after_q_sha256",
                )
            ):
                raise RuntimeError(
                    "The first suffix macro differs from the archived one-row action"
                )
        event["attempts"].append(row)

    def run_predictions(self, predictions):
        if self.second_row is None and self.exit_audit is not None:
            commands = self._select_second(predictions)
            start, failed = self.steps, self.controller_failures
            refreshes = self.boundary_refreshes
            q = self.sim.state.copy()
            result = super().run_predictions(commands)
            event = self.second_row
            if event["status"] == "applying":
                misses = self.controller_failures - failed
                if misses not in (0, 1):
                    raise RuntimeError("Native recovery continued after a rejected macro")
                status = "accepted" if self.steps > start else "zero_tick"
                if "native_interruption" in event:
                    status = "native_interrupted"
                if misses:
                    status = "rejected"
                event.update(
                    status=status,
                    after_tick=self.steps,
                    servo_ticks=self.steps - start,
                    after_actuator_sha256=self.controls.hexdigest(),
                    after_integration_sha256=_digest(_integration(self.sim)),
                    after_q_sha256=_digest(self.sim.state),
                    max_measured_joint_change_rad=float(np.max(np.abs(self.sim.state - q))),
                    terminal=result is not None,
                )
                if self.one_row is not None:
                    if len(event["attempts"]) not in (1, 2):
                        raise RuntimeError("Expected one or two original native recovery attempts")
                    event["native_stopped_after_one"] = len(event["attempts"]) == 1
                    event["learned_boundary_refreshes"] = self.boundary_refreshes - refreshes
        else:
            event = self.second_row
            if event is not None and "after_tick" in event and "fresh_query" not in event:
                fresh = self.tape[-1]
                index = event["boundary"]["query_index"]
                if (
                    fresh["tick"] != event["after_tick"]
                    or fresh["actuators_before"] != event["after_actuator_sha256"]
                    or len(self.tape) != index + 2
                ):
                    raise RuntimeError(
                        "Selected native chunk did not force genuine native reobservation"
                    )
                event["fresh_query"] = fresh
            result = super().run_predictions(predictions)
        if result is not None:
            result["second_recovery_row"] = self.second_row
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "paired_report", "passive_audit", "stock_control", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", choices=tuple(SEEDS), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--one-row-reference",
        type=Path,
        help="Try original rows 1 and 2 against this exact receipt",
    )
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    args = parser.parse_args()
    passive, markers = _passive(args.passive_audit, args.domain)
    stock = controls(args.stock_control, args.domain, passive, markers)
    previous = (
        one_row_reference(args.one_row_reference, args.domain, stock)
        if args.one_row_reference
        else None
    )
    metadata = dict(
        split="train",
        official_score_eligible=False,
        diagnostic_only=True,
        domain=args.domain,
        original_pose_action_source="unchanged native learned recovery ACT chunk",
        action_index_zero_based=INDEX,
        control_sha256=CONTROL_SHA[args.domain],
        passive_sha256=PASSIVE_SHA[args.domain],
        source_sha256=sha256_file(Path(__file__)),
        start_cases={
            seed: dict(
                tick=row["early_recovery_exit"]["next_query"]["tick"],
                selected_role=row["early_recovery_exit"]["next_query"]["selected"],
            )
            for seed, row in stock.items()
        },
    )
    if previous is not None:
        metadata.update(
            offered_native_indices=[1, 2], one_row_report_sha256=ONE_ROW_SHA[args.domain]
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
        parser.error("Supply the frozen approved actors and an unused report path")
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
    for seed, row in stock.items():
        expected = original[seed]["q"]
        if (
            row["reset_integration_sha256"] != expected["reset_integration_sha256"]
            or row["actuator_sha256"] != expected["actuator_sha256"]
            or row["success"] != expected["success"]
        ):
            raise ValueError("Exact stock control differs from the frozen native roster")
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )

    class Watch(SecondRow):
        pass

    Watch.stock, Watch.markers, Watch.one_row = stock, markers, previous
    rows = _observe_native(args, original, factory, rollout_class=Watch)["episodes"]
    if {row["seed"] for row in rows} != stock.keys() or len(rows) != len(stock):
        raise RuntimeError("A fixed diagnostic family is missing")
    counts = Counter()
    paired = {}
    for row in rows:
        seed = row["seed"]
        event = row["second_recovery_row"]
        before = stock[seed]
        if (
            event is None
            or row["reset_integration_sha256"] != before["reset_integration_sha256"]
            or row["repair_pilot"]["queries"][0]["observation"]
            != original[seed]["q"]["reset_observation_sha256"]
            or row["early_recovery_exit"]["next_query"]
            != before["early_recovery_exit"]["next_query"]
        ):
            raise RuntimeError(f"Native comparison lost archive parity at {seed}")
        if "after_tick" not in event:
            if row["repair_pilot"]["actuator_sha256"] != before["actuator_sha256"]:
                raise RuntimeError(f"Ineligible native case changed its commands at {seed}")
        elif not event["terminal"] and "fresh_query" not in event:
            raise RuntimeError(f"Native query did not resume after the selected macro at {seed}")
        counts[event["status"]] += 1
        counts["stock_strict"] += before["success"]
        arm = "suffix" if previous is not None else "second_row"
        counts[f"{arm}_strict"] += row["success"]
        counts["strict_gains"] += row["success"] and not before["success"]
        counts["strict_losses"] += before["success"] and not row["success"]
        paired[seed] = dict(
            stock=before,
            selector=event,
        )
        paired[seed][arm] = _report(row, event["original_query"]["tick"])
        if previous is not None:
            prior = previous[seed]
            prior_action = prior["second_row"]
            attempts = event["attempts"]
            if len(attempts) == 1 and (
                not _trace_equal(paired[seed][arm], prior_action)
                or not _trace_equal(event.get("fresh_query"), prior["selector"].get("fresh_query"))
            ):
                raise RuntimeError(f"Native short-circuit differs from the one-row run at {seed}")
            counts["one_row_strict"] += prior_action["success"]
            counts["gains_vs_one_row"] += row["success"] and not prior_action["success"]
            counts["losses_vs_one_row"] += prior_action["success"] and not row["success"]
            counts["native_stops_after_one"] += len(attempts) == 1
            counts["additional_row_attempts"] += len(attempts) - 1
            moved = len(attempts) == 2 and (
                attempts[1]["servo_ticks"] > 0 and attempts[1]["issued_target_changed"]
            )
            counts["additional_rows_physically_executed"] += moved
            counts["strict_gains_with_additional_row"] += (
                moved and row["success"] and not prior_action["success"]
            )
            paired[seed]["one_row"] = prior_action
    write_json(args.output, metadata | dict(counts=dict(counts), paired=paired))


if __name__ == "__main__":
    main()
