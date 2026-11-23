"""Test standard teacher turns at two exact first-held Q observations."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from native_held_release import write_json
from probe_first_held_drop_intent import IntentProbe, b1, held, load_adjustment, pair

from so101_diamond.expert import Expert, ExpertFailure, turn_axes, turn_frames
from so101_diamond.held_turn_demo import _TurnTeacher, _verify_end
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _snapshot, _write_snapshot
from so101_diamond.scene import HALF_CUBE
from so101_diamond.sim import HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, traced_labels

SEEDS = {1251001, 1251023}
MAX_RELEASE_CLEARANCE_M = 0.005


class Capture(IntentProbe):
    expected = None
    captures = None

    def run_predictions(self, predictions):
        if self.at_held_query() and self.tape[-1]["selected"] == "q":
            old = self.expected[self.seed]
            query = old["first_held_actor"]["query"]
            trace = self.tape[-1]
            boundary = old["first_lift_requery"]["boundary"]
            motion_history = self.motion_history.observe()
            if (
                self.seed in self.captures
                or query["query_index"] != len(self.tape) - 1
                or self.steps != query["tick"]
                or self.tape != old["repair_pilot"]["queries"][: len(self.tape)]
                or self.controls.hexdigest() != trace["actuators_before"]
                or b1._digest(self.frame) != query["observation"]
                or b1._digest(predictions[None]) != query["native_chunk"]
                or b1._digest(_integration(self.sim)) != boundary["integration_sha256"]
                or b1._digest(self.history.samples()) != boundary["joint_history_sha256"]
                or b1._digest(motion_history) != boundary["motion_history_sha256"]
            ):
                raise RuntimeError(f"Original ACT query receipt differs for seed {self.seed}")
            cube = self.lift["cube"]
            supported, _ = pair._cube_contacts(self.sim)
            if self.lift_score.pad_support(self.sim)[cube] != 3 or (
                self.sim.cubes[cube] in supported
            ):
                raise ValueError(f"Seed {self.seed} lacks the original unsupported two-pad hold")
            occupied = staged_assignments(Expert(self.sim))
            start = _snapshot(
                self.sim,
                self.history,
                self.steps,
                "held_opening_teacher_probe",
                len(occupied),
                occupied_slots=tuple(sorted(occupied)),
                motion_prehistory=motion_history,
            )
            self.captures[self.seed] = (
                start, cube, occupied, self.sim.model.actuator_forcerange.copy()
            )
        return super().run_predictions(predictions)


class SupportedOpeningTeacher(_TurnTeacher):
    def __init__(self, sim, cube, occupied):
        super().__init__(
            SimpleNamespace(sim=sim, target=sim.data.ctrl[sim.actions]), cube, occupied
        )
        self.lift = b1.macro._LiftScore(sim)
        self.waiting_first_release = True
        self.openings = []

    def _step(self, action):
        super()._step(action)
        if self.waiting_first_release and self.lift.pad_support(self.sim)[self.cube] != 3:
            raise ExpertFailure("lost_two_pad_hold_before_first_release")

    def _gripper(self, value, settle=3):
        if self.target[-1] < b1.JAW_OPEN <= value:
            sim = self.sim
            supported, _ = pair._cube_contacts(sim)
            table_support = sim.cubes[self.cube] in supported
            pads = int(self.lift.pad_support(sim)[self.cube])
            center_z = sim.cube_positions[self.cube, 2]
            rotation = sim.cube_rotations.as_matrix()[self.cube]
            bottom = float(center_z - HALF_CUBE * np.abs(rotation[2]).sum())
            self.openings.append(
                dict(tick=len(self.action_log), table_support=table_support,
                     pad_bits=pads, cube_bottom_clearance_m=bottom)
            )
            if pads != 3 or (not table_support and bottom > MAX_RELEASE_CLEARANCE_M):
                raise ExpertFailure("teacher_opening_lacks_support_or_landing_clearance")
            self.waiting_first_release = False
        super()._gripper(value, settle=settle)


def attempt(sim, start, cube, occupied, forcerange, sign, output):
    _restore(sim, start)
    if not (
        np.array_equal(sim.model.actuator_forcerange, forcerange)
        and np.array_equal(_integration(sim), start.integration)
        and np.array_equal(sim.state, start.joint_history[-1])
        and staged_assignments(Expert(sim)) == occupied
    ):
        raise RuntimeError("Teacher restore changed the physical snapshot or actuator limits")
    radial, tangent = turn_axes(sim.model.body("shoulder").pos[:2])
    frames = turn_frames(radial, tangent, sign)
    blue_z = float(sim.cube_rotations.as_matrix()[cube, 2, 2])
    teacher = SupportedOpeningTeacher(sim, cube, occupied)
    _, cube_in_grip = teacher._held_pose(cube)
    expected_turn_z = float((frames[-1] * cube_in_grip).as_matrix()[2, 2])
    row = dict(sign=sign, initial_blue_dot=blue_z, planned_horizontal_blue_dot=expected_turn_z)
    try:
        teacher._label_phase(
            TaskPhase.TURN, cube, teacher.turn_and_settle, (radial, *frames), blue_z < -0.96
        )
    except ExpertFailure as error:
        return row | dict(feasible=False, reason=str(error), openings=teacher.openings,
                          teacher_ticks=len(teacher.action_log))
    if teacher.hold < HOLD_STEPS or not teacher.openings or not _verify_end(
        sim, cube=cube, occupied=occupied
    ):
        raise RuntimeError("Teacher turn ended without strict same-cube settled proof")

    actions, labels = traced_labels(teacher, include_phases=True)
    terminal = _integration(sim)
    _restore(sim, start)
    for action in actions:
        sim.step(action)
    if not np.array_equal(_integration(sim), terminal) or not _verify_end(
        sim, cube=cube, occupied=occupied
    ):
        raise RuntimeError("Certified teacher controls did not replay exactly")
    np.savez_compressed(output, actions=actions, labels=labels, terminal=terminal)
    return row | dict(feasible=True, reason=None, openings=teacher.openings,
                      teacher_ticks=len(actions), stable_ticks=teacher.hold,
                      exact_terminal_replay=True, tape=output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    for name in (
        "fixtures", "intent-reference", "carried-yaw-checkpoint", "slot-feasibility-checkpoint",
        "staged-slots-checkpoint", "report",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    args.task, args.mode = "repair", "off"
    args.compress_after_stage_three = False
    args.stock_compression = "off"
    args.split, args.seed_offset = "validation", 0
    args.domain, all_cases = pair.read_cohort(
        args.fixtures, args.bundle, args.carried_yaw_checkpoint, args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    reference = json.loads(args.intent_reference.read_text())
    expected = {row["seed"]: row for row in reference["rows"] if row["seed"] in SEEDS}
    cases = {seed: all_cases[seed] for seed in expected}
    if reference["domain"] != args.domain or set(cases) != SEEDS:
        raise ValueError("Expected only the two confirmed early turn-station openings")
    for row in expected.values():
        release = row["executed_intent"]["release"]
        if release["intent"] != "opening_ramp" or release["samples"][-1]["table_support"]:
            raise ValueError("Reference does not describe the early unsupported openings")
    args.episodes = len(cases)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint, reroute_only=True,
    )
    captures = {}
    with (
        patch.object(held, "HeldProbe", Capture),
        patch.object(Capture, "expected", expected),
        patch.object(Capture, "captures", captures),
    ):
        native = {row["seed"]: row for row in held.run(args, factory, cases)}
    if set(native) != SEEDS or set(captures) != SEEDS:
        raise RuntimeError("Some original held Q queries were not captured")
    rows = []
    with DiamondSim() as sim:
        for index, (seed, row) in enumerate(sorted(native.items())):
            old = expected[seed]
            if row | {"cohort": old["cohort"]} != old:
                raise RuntimeError(f"Exact native control and opening audit failed at seed {seed}")
            start, cube, occupied, forcerange = captures[seed]
            sim.layout = SimpleNamespace(
                **{key: row[key] for key in ("domain", "group", "arm_profile")}
            )
            snapshot = _write_snapshot(args.report.parent, index, start)
            choices = [
                attempt(
                    sim, start, cube, occupied, forcerange, sign,
                    args.report.parent / f"teacher-{seed}-{sign:+}.npz",
                )
                for sign in (-1, 1)
            ]
            rows.append(
                dict(seed=seed, group=row["group"], arm_profile=row["arm_profile"], held_cube=cube,
                     protected_staging=occupied, snapshot=snapshot, query_tick=start.step,
                     query=row["first_held_actor"]["query"], native_control_parity=True,
                     exact_boundary=row["first_lift_requery"]["boundary"], attempts=choices)
            )
    report = dict(
        official_score_eligible=False, training_allowed=False, split="validation",
        exact_native_queries=len(rows), guarded_release_clearance_m=MAX_RELEASE_CLEARANCE_M,
        required_stable_ticks=HOLD_STEPS, feasible=sum(any(t["feasible"] for t in r["attempts"])
                                                     for r in rows), cases=rows,
    )
    write_json(args.report, report)
    print(json.dumps([dict(seed=r["seed"], attempts=r["attempts"]) for r in rows]))


if __name__ == "__main__":
    main()
