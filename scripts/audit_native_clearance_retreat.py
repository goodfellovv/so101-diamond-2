"""Pair the archived post-seat macro with one certified open-jaw vertical retreat."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_native_release_yaw import (
    LOSS_TICKS,
    NATIVE_METRICS,
    REPORT_SHA,
    _identity,
    _native_factory,
    _native_wave,
    _understaged,
    _verify_native,
)
from audit_paired_native_success import EPISODES, OFFSETS, _digest_file, _read_gate_reports
from evaluate_seating_repair_pilot import _digest, _PilotRollout
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.motion import CartesianLine, MotionController, MotionFailure, line_steps
from so101_diamond.recovery import _integration, _restore
from so101_diamond.sim import FPS, HOME, DiamondSim

PASSIVE_SHA = {
    "grid": "b9e83bf01269953caf53f7879395f558892b37eccad9f129e988a060a6e5e76e",
    "continuous": "14fa9e11bf140f4c4c3cd24029c295a992d1b76657bac30d2be5ab4f5bf812fd",
}
FIXED = {
    "grid": {886000: 509},
    "continuous": {887015: 2874, 887020: 878, 887024: 460, 887033: 749, 887039: 576},
}
HEIGHT_M = 0.078
MIN_FINAL_HEIGHT_M = 0.071
MAX_XY_ERROR_M = 0.005
MIN_OPEN_RAD = 0.28
SPEED_M_S = 0.14
SETTLE_TICKS = 3
MAX_TICKS = 18
MONITOR_TICKS = 120


def _inputs(args):
    paths = {domain: args.cohort / domain for domain in OFFSETS}
    if any(_digest_file(path / "report.json") != REPORT_SHA[d] for d, path in paths.items()):
        raise ValueError("Expected sealed original train-only paired96 manifests")
    native = _read_gate_reports(list(paths.values()))[args.domain]
    path = args.passive / f"{args.domain}.json"
    if _digest_file(path) != PASSIVE_SHA[args.domain]:
        raise ValueError("Expected the exact verified passive contact report")
    passive = json.loads(path.read_bytes())
    if (
        passive["split"] != "train"
        or passive["official_score_eligible"]
        or not passive["sealed_parity"]
    ):
        raise ValueError("Expected sealed train-only contact evidence")
    selected = {}
    for case in passive["cases"]:
        robot = [e for e in case["events"] if e["first_contact_kinds"] == ["robot"]]
        if not robot:
            continue
        event = min(robot, key=lambda e: e["prior_contact_tick"])
        contact = next(f for f in event["frames"] if f["tick"] == event["prior_contact_tick"])
        issuing = contact["issuing_macro"]
        if (
            issuing["role"] not in ("q", "late_assembly")
            or not event["settling"]["tick"] <= issuing["query_tick"] <= issuing["macro_start_tick"]
            or not issuing["macro_start_tick"] < event["prior_contact_tick"]
            or event["loss_assignment_contact_kinds"] != ["robot"]
        ):
            raise ValueError("Passive trigger lacks exact post-seat robot contact")
        selected[case["seed"]] = dict(event=event, issue=issuing, source=case)
    if {seed: x["event"]["issued_open_tick"] for seed, x in selected.items()} != FIXED[args.domain]:
        raise ValueError("Earliest robot events differ from the frozen six-case plan")
    rows = [r for r in native["rows"] if r["seed"] in selected]
    if len(rows) != len(selected):
        raise ValueError("A sealed Q episode is absent")
    for row in rows:
        source = selected[row["seed"]]["source"]
        keys = ("actuator_sha256", "reset_integration_sha256", "reset_observation_sha256")
        if (
            not _understaged(row)
            or _identity(row) != _identity(source)
            or any(row["q"][key] != source[key] for key in keys)
        ):
            raise ValueError(
                "Passive report differs from the sealed Q identity or actuator receipts"
            )
    return native, rows, selected


def _present(sim):
    supported, _ = _cube_contacts(sim)
    geometry = macro._MacroRollout._physical_staging(SimpleNamespace(sim=sim), sim.cube_positions)
    return {
        (int(slot), int(cube))
        for cube, slot in zip(*np.nonzero(geometry), strict=True)
        if sim.cubes[cube] in supported
    }


def _certify(sim, command, required):
    ghost = DiamondSim(model=sim.model)
    start = SimpleNamespace(integration=_integration(sim), goal_hold=sim._hold)
    _restore(ghost, start)
    site = sim.model.site("pinch").id
    position = ghost.data.site_xpos[site].copy()
    orientation = ghost.data.site_xmat[site].reshape(3, 3).copy()
    target = np.r_[position[:2], HEIGHT_M]
    motion = CartesianLine(target, orientation, SPEED_M_S, SETTLE_TICKS)
    if (
        position[2] >= MIN_FINAL_HEIGHT_M
        or line_steps(position, target, FPS, SPEED_M_S) + SETTLE_TICKS > MAX_TICKS
    ):
        raise MotionFailure("vertical_refuge_outside_fixed_bound")
    controls = []

    def send(value):
        clipped = np.clip(value, *ghost.limits.T)
        ghost.step(clipped)
        controls.append(value.copy())
        actual = ghost.data.site_xpos[site]
        if (
            ghost._arm_in_contact()
            or not required <= _present(ghost)
            or ghost.state[-1] < MIN_OPEN_RAD
            or np.linalg.norm(actual[:2] - target[:2]) > MAX_XY_ERROR_M
        ):
            raise MotionFailure("retreat_contact_or_stage_loss")

    controller = MotionController(
        ghost.model,
        initial=command,
        nominal=HOME,
        frequency=FPS,
        read_pinch=lambda: ghost.data.site_xpos[site],
        send=send,
    )
    controller.execute(motion)
    end = ghost.data.site_xpos[site].copy()
    end_frame = ghost.data.site_xmat[site].reshape(3, 3)
    if (
        end[2] < MIN_FINAL_HEIGHT_M
        or np.linalg.norm(end[:2] - target[:2]) > MAX_XY_ERROR_M
        or np.trace(orientation.T @ end_frame) < 1 + 2 * np.cos(np.deg2rad(12))
    ):
        raise MotionFailure("unverified_vertical_clearance")
    return motion, controls, _integration(ghost), ghost._hold, end.tolist()


class RetreatProbe(_PilotRollout):
    targets = None
    stock = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_sha = _digest(_integration(self.sim))
        self.target = self.targets[self.seed]
        event = self.target["event"]
        self.prior = {(int(slot), cube) for slot, cube in event["protected"].items()}
        self.new = (event["issued_slot"], event["cube"])
        self.seated = event["settling"]["actual_slot"] == self.new[0]
        self.required = self.prior | ({self.new} if self.seated else set())
        self.boundary = self.monitor = self.intervention = self.native_contact = None
        self.source_parity = False
        self.missing = Counter()

    def _receipt(self, prediction):
        query = self.tape[-1]
        return dict(
            query_tick=query["tick"],
            query_index=len(self.tape) - 1,
            role=query["selected"],
            query_observation_sha256=query["observation"],
            raw_chunk_sha256=query["chunk"],
            actuator_prefix_at_query_sha256=query["actuators_before"],
            macro_start_tick=self.steps,
            macro_index=self.macros,
            prediction_sha256=_digest(np.asarray(prediction)),
        )

    def _boundary(self, issue):
        supported, _ = _cube_contacts(self.sim)
        pads = self.lift_score.pad_support(self.sim)
        z = float(self._read_pinch()[2])
        present = _present(self.sim)
        jaw = float(self.sim.state[-1])
        command_jaw = float(self.last_command[-1])
        admissible = (
            self.required <= present
            and not pads.any()
            and self.sim.cubes[self.new[1]] in supported
            and min(jaw, command_jaw) >= MIN_OPEN_RAD
            and z < MIN_FINAL_HEIGHT_M
            and not self.sim._arm_in_contact()
        )
        return dict(
            issue=issue,
            actuator_sha256=self.controls.hexdigest(),
            integration_sha256=_digest(_integration(self.sim)),
            goal_hold=int(self.sim._hold),
            joints_sha256=_digest(self.history.samples()),
            motions_sha256=_digest(self.motion_history.observe()),
            last_command_rad=self.last_command.tolist(),
            measured_q_rad=self.sim.state.tolist(),
            pinch_z_m=z,
            table_supported_new_cube=self.sim.cubes[self.new[1]] in supported,
            pad_support=pads.tolist(),
            present=[list(x) for x in sorted(present)],
            admissible=bool(admissible),
        )

    def _execute(self, prediction):
        if self.monitor is not None and "stopped_tick" not in self.monitor:
            if self.tape[-1]["selected"] == "staged" and self.staged_cadence_step is not None:
                present = _present(self.sim)
                if (
                    len(present) == 4
                    and len({c for _, c in present}) == 4
                    and len({s for s, _ in present}) == 4
                ):
                    self._monitor_tick(present, stop="physical_compaction_handoff")
        target = self.target["issue"]
        if self.boundary is not None or self.macros != target["macro_index"]:
            return super()._execute(prediction)
        actual = self._receipt(prediction)
        self.boundary = self._boundary(actual)
        self.source_parity = self._matches_source(self.boundary)
        self.monitor = dict(
            boundary_tick=self.steps,
            loss_ticks={},
            new_intended_at_boundary=list(self.new) in self.boundary["present"],
            new_intended_previously_confirmed=self.seated,
        )
        if not self.source_parity or (
            self.stock is not None and self.boundary != self.stock[self.seed]["boundary"]
        ):
            self.intervention = dict(status="prefix_mismatch")
            return super()._execute(prediction)
        if self.stock is None:
            return super()._execute(prediction)
        if not self.boundary["admissible"]:
            self.intervention = dict(status="precontact_release_or_geometry_refused")
            return super()._execute(prediction)
        try:
            motion, plans, terminal, hold, end = self._teacher_plan()
        except MotionFailure as error:
            self.intervention = dict(status="teacher_refused", reason=str(error))
            return super()._execute(prediction)
        return self._retreat(motion, plans, terminal, hold, end)

    def _matches_source(self, boundary):
        return boundary["issue"] == self.target["issue"]

    def _teacher_plan(self):
        return _certify(self.sim, self.last_command, self.required)

    def _retreat(self, motion, plans, terminal, hold, end):
        self.intervention = dict(
            status="executing",
            start_tick=self.steps,
            planned_ticks=len(plans),
            target_xyz_m=motion.position.tolist(),
            wrist_frame=motion.frame.tolist(),
            speed_m_s=motion.speed,
            settle_ticks=motion.settle,
            commanded_actuators_rad=np.asarray(plans).tolist(),
        )
        self.controller.target = self.last_command.astype(float)
        try:
            for command in plans:
                self._send(command)
        except (macro._SpecialistRefresh, macro._EpisodeDone):
            count = self.steps - self.intervention["start_tick"]
            if count > 0:
                pose, frame, _ = self.controller.forward_pose(self.last_command)
                self.motion_history.append(CartesianLine(pose, frame, motion.speed, 0))
            self.intervention.update(status="native_interrupted", executed_ticks=count)
            raise
        if not np.array_equal(_integration(self.sim), terminal) or self.sim._hold != hold:
            raise RuntimeError(f"Live vertical move diverged from clone at seed {self.seed}")
        self.controller.target = self.last_command.astype(float)
        self.motion_history.append(motion)
        self.intervention.update(
            status="awaiting_fresh_query",
            end_tick=self.steps,
            executed_ticks=len(plans),
            end_actuator_sha256=self.controls.hexdigest(),
            end_integration_sha256=_digest(terminal),
            measured_end_xyz_m=end,
        )
        raise macro._SpecialistRefresh

    def _monitor_tick(self, present, *, stop=None):
        if self.monitor.get("sampled_tick") != self.steps:
            for slot, cube in self.required:
                key = f"{slot}:{cube}"
                self.missing[key] = 0 if (slot, cube) in present else self.missing[key] + 1
                if self.missing[key] == LOSS_TICKS:
                    self.monitor["loss_ticks"].setdefault(key, self.steps - LOSS_TICKS + 1)
            self.monitor["sampled_tick"] = self.steps
        if stop is not None:
            self.monitor.update(
                stop=stop,
                stopped_tick=self.steps,
                present=[list(x) for x in sorted(present)],
                prior_retained=(
                    all(f"{s}:{c}" not in self.monitor["loss_ticks"] for s, c in self.prior)
                    and self.prior <= present
                ),
                intended_seat_retained=(
                    self.new in present
                    and f"{self.new[0]}:{self.new[1]}" not in self.monitor["loss_ticks"]
                    if self.seated
                    else None
                ),
                intended_seat_at_stop=self.new in present,
            )

    def _send(self, command):
        tick = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps > tick:
                if self.stock is None and self.steps == self.target["event"]["prior_contact_tick"]:
                    self.native_contact = dict(
                        tick=self.steps, pads=self.lift_score.pad_support(self.sim).tolist()
                    )
                if self.monitor is not None and "stopped_tick" not in self.monitor:
                    stop = (
                        "fixed_window"
                        if self.steps == self.monitor["boundary_tick"] + MONITOR_TICKS
                        else None
                    )
                    self._monitor_tick(_present(self.sim), stop=stop)

    def run_predictions(self, predictions):
        if self.intervention is not None and self.intervention["status"] == "awaiting_fresh_query":
            receipt = self.tape[-1]
            if (
                receipt["tick"] != self.intervention["end_tick"]
                or receipt["actuators_before"] != self.controls.hexdigest()
                or receipt["observation"] == self.boundary["issue"]["query_observation_sha256"]
            ):
                raise RuntimeError(
                    "Resume failed to use a fresh native observation from the retreat endpoint"
                )
            self.intervention.update(status="verified_fresh_resume", fresh_query=receipt)
        result = super().run_predictions(predictions)
        if result is not None:
            if self.monitor is not None and "stopped_tick" not in self.monitor:
                self._monitor_tick(_present(self.sim), stop="episode_done")
            result["retreat_audit"] = dict(
                reset_integration_sha256=self.reset_sha,
                boundary=self.boundary,
                monitor=self.monitor,
                intervention=self.intervention,
                native_contact=self.native_contact,
                source_boundary_parity=self.source_parity,
            )
        return result


def _wave(args, rows, factory, selected, stock=None, *, rollout_class=RetreatProbe):
    class Trace(rollout_class):
        targets = selected

    Trace.stock = stock
    results = {}
    for row, actual in _native_wave(args, rows, factory, Trace):
        seed = row["seed"]
        audit = actual["retreat_audit"]
        status = (audit["intervention"] or {}).get("status")
        diverged = status in (
            "verified_fresh_resume",
            "native_interrupted",
            "awaiting_fresh_query",
            "prefix_mismatch",
        )
        pilot = _verify_native(
            row, actual, audit["reset_integration_sha256"], exact_terminal=not diverged
        )
        results[seed] = (
            _identity(row)
            | {k: actual.get(k) for k in NATIVE_METRICS}
            | audit
            | dict(
                actuator_sha256=pilot["actuator_sha256"],
                reset_observation_sha256=pilot["queries"][0]["observation"],
            )
        )
        if stock is None:
            boundary = audit["boundary"]
            contact = audit["native_contact"]
            lost = {cube for _, cube in selected[seed]["event"]["prior_loss"]["assignments"]}
            if (
                boundary is None
                or not audit["source_boundary_parity"]
                or contact is None
                or not any(contact["pads"][c] for c in lost)
            ):
                raise ValueError(
                    f"Original target contact or issuing macro did not reproduce at {seed}"
                )
        elif audit["boundary"] is None:
            results[seed]["intervention"] = dict(status="prefix_boundary_not_seen")
    if set(results) != set(selected):
        raise ValueError("Missing fixed-domain assay families")
    return results


def _compare(stock, branch):
    admitted = [
        seed
        for seed, row in branch.items()
        if row["intervention"]["status"] == "verified_fresh_resume"
    ]
    outcomes = {}
    for label in (
        "prior_retained",
        "intended_seat_retained",
        "intended_seat_at_stop",
        "strict_success",
    ):
        if label == "strict_success":
            pairs = [(stock[s]["success"], branch[s]["success"]) for s in admitted]
        else:
            pairs = [(stock[s]["monitor"][label], branch[s]["monitor"][label]) for s in admitted]
        scored = [
            (before, after) for before, after in pairs if before is not None and after is not None
        ]
        outcomes[label] = dict(
            paired=len(scored),
            stock=sum(before for before, _ in scored),
            retreat=sum(after for _, after in scored),
            gains=sum(not before and after for before, after in scored),
            losses=sum(before and not after for before, after in scored),
        )
    return dict(admitted_seeds=admitted, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("passive", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--device", default="cuda")
    for role in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{role}-checkpoint", type=Path)
    args = parser.parse_args()
    native, rows, selected = _inputs(args)
    meta = dict(
        split="train",
        official_score_eligible=False,
        teacher_causal_diagnostic=True,
        domain=args.domain,
        passive_sha256=PASSIVE_SHA[args.domain],
        paired_cohort_sha256=REPORT_SHA[args.domain],
        source_sha256=_digest_file(Path(__file__)),
        monitor_ticks=MONITOR_TICKS,
        source_contact_openings=FIXED[args.domain],
    )
    if args.preflight:
        print(json.dumps(meta, indent=2))
        return
    if (
        not all(
            (
                args.output,
                args.bundle,
                args.carried_yaw_checkpoint,
                args.slot_feasibility_checkpoint,
                args.staged_slots_checkpoint,
            )
        )
        or args.output.exists()
    ):
        parser.error("Supply exact frozen actors and an unused output directory")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=EPISODES,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        protect_staged_grasps=False,
        audit_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    factory = _native_factory(args, native["actors"])
    stock = _wave(args, rows, factory, selected)
    control_path = args.output / "control.json"
    write_json(control_path, meta | dict(arm="control", cases=list(stock.values())))
    branch = _wave(args, rows, factory, selected, stock)
    status = Counter(r["intervention"]["status"] for r in branch.values())
    write_json(
        args.output / "paired.json",
        meta
        | dict(
            control_sha256=_digest_file(control_path),
            statuses=dict(status),
            comparison=_compare(stock, branch),
            cases=list(branch.values()),
        ),
    )


if __name__ == "__main__":
    main()
