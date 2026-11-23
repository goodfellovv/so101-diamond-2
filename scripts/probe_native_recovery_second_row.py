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


class SecondRow(HoldProbe):
    stock = None
    second_row = None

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
        return predictions[INDEX : INDEX + 1]

    def run_motion(self, prediction):
        try:
            return super().run_motion(prediction)
        except macro._SpecialistRefresh as interruption:
            event = self.second_row
            if event is not None and event["status"] == "applying":
                event["native_interruption"] = type(interruption).__name__
            raise

    def run_predictions(self, predictions):
        if self.second_row is None and self.exit_audit is not None:
            commands = self._select_second(predictions)
            start, failed = self.steps, self.controller_failures
            q = self.sim.state.copy()
            result = super().run_predictions(commands)
            event = self.second_row
            if event["status"] == "applying":
                misses = self.controller_failures - failed
                if misses not in (0, 1):
                    raise RuntimeError("More than one unchanged native ACT macro was evaluated")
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
                        "Second-row-only execution did not force genuine native reobservation"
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
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    args = parser.parse_args()
    passive, markers = _passive(args.passive_audit, args.domain)
    stock = controls(args.stock_control, args.domain, passive, markers)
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

    Watch.stock, Watch.markers = stock, markers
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
        counts["second_row_strict"] += row["success"]
        counts["strict_gains"] += row["success"] and not before["success"]
        counts["strict_losses"] += before["success"] and not row["success"]
        paired[seed] = dict(
            stock=before,
            second_row=_report(row, event["original_query"]["tick"]),
            selector=event,
        )
    write_json(args.output, metadata | dict(counts=dict(counts), paired=paired))


if __name__ == "__main__":
    main()
