"""Test one deterministic park-and-regrasp teacher on two held validation snapshots."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from native_held_release import _read_start, write_json
from probe_first_held_opening_teacher import MAX_RELEASE_CLEARANCE_M, SEEDS
from probe_first_held_opening_teacher import SupportedOpeningTeacher, b1, pair

from so101_diamond.expert import CLEARANCE, RELEASE, UP, ExpertFailure, gripper_frame
from so101_diamond.held_turn_demo import _verify_end
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import HALF_CUBE
from so101_diamond.sim import HEIGHT_TOLERANCE, HOLD_STEPS, SOURCE_CLEARANCE
from so101_diamond.sim import STAGING_CLEARANCE, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, traced_labels

PARK_CELLS = np.array(((0.153, 0.077), (0.153, -0.054), (0.216, 0.090)))
PARK_HEIGHT_M = 0.002
POSE_ERROR_M = 0.005
PARK_RADIUS_M = 0.015


class ParkTeacher(SupportedOpeningTeacher):
    def __init__(self, sim, cube, occupied):
        super().__init__(sim, cube, occupied)
        self.park_cell = None
        self.park_ticks = 0
        self.regrasps = 0
        self.release_proofs = []

    def _cube_still(self):
        dof = int(self.sim.cube_joints[self.cube].dofadr[0])
        speed = self.sim.data.qvel[dof : dof + 6]
        return np.linalg.norm(speed[:3]) <= 0.01 and np.linalg.norm(speed[3:]) <= 0.25

    def _parked(self):
        sim = self.sim
        pos, body = sim.cube_positions[self.cube], sim.cubes[self.cube]
        supported, touched = pair._cube_contacts(sim)
        return (
            body in supported and body not in touched and self._cube_still()
            and np.linalg.norm(pos[:2] - self.park_cell) <= PARK_RADIUS_M
            and abs(pos[2] - HALF_CUBE) <= HEIGHT_TOLERANCE
        )

    def _step(self, action):
        super()._step(action)
        if self.park_cell is not None:
            self.park_ticks = self.park_ticks + 1 if self._parked() else 0

    def _gripper(self, value, settle=3):
        if self.target[-1] < b1.JAW_OPEN <= value:
            sim = self.sim
            supported, _ = pair._cube_contacts(sim)
            rotation = sim.cube_rotations.as_matrix()[self.cube]
            bottom = float(sim.cube_positions[self.cube, 2] - HALF_CUBE * abs(rotation[2]).sum())
            fk = self.kinematics
            fk.qpos[sim.joint_addresses] = self.target
            mujoco.mj_kinematics(sim.model, fk)
            pose_error = float(np.linalg.norm(fk.site_xpos[self.site] - sim.data.site_xpos[self.site]))
            proof = dict(
                tick=len(self.action_log), at_park=self.park_cell is not None,
                supported=sim.cubes[self.cube] in supported, bottom_clearance_m=bottom,
                pinch_tracking_error_m=pose_error, cube_still=bool(self._cube_still()),
                two_pad=bool(self.lift.pad_support(sim)[self.cube] == 3),
            )
            self.release_proofs.append(proof)
            if not (
                proof["two_pad"] and proof["cube_still"]
                and (proof["supported"] or (
                    bottom <= MAX_RELEASE_CLEARANCE_M and pose_error <= POSE_ERROR_M
                ))
            ):
                raise ExpertFailure("opening failed measured support, stability or pose proof")
        super()._gripper(value, settle=settle)

    def _turn_held(self, idx, *frames):
        if self.lift.pad_support(self.sim)[idx] != 3:
            raise ExpertFailure("stock turn did not restore the two-pad hold")
        self.regrasps += 1
        self.waiting_first_release = True
        super()._turn_held(idx, *frames)

    def plan_park(self):
        sim = self.sim
        offset, relative = self._held_pose(self.cube)
        others = np.delete(sim.cube_positions[:, :2], self.cube, axis=0)
        shoulder = sim.model.body("shoulder").pos[:2]
        for xy in PARK_CELLS:
            if (
                np.any(np.linalg.norm(others - xy, axis=1) < SOURCE_CLEARANCE)
                or np.any(np.linalg.norm(STAGING_CENTERS - xy, axis=1) < STAGING_CLEARANCE)
            ):
                continue
            radial = np.r_[xy - shoulder, 0.0]
            tangent = np.cross(UP, radial)
            for sign in (-1, 1):
                frame = gripper_frame(sign * tangent)
                vertical = (frame * relative).as_matrix()[2]
                if abs(vertical).max() < 0.995 or abs(vertical[2]) > 0.15:
                    continue
                shift = frame.apply(offset)
                above = np.r_[xy, CLEARANCE] - shift
                center_z = HALF_CUBE * abs(vertical).sum() + PARK_HEIGHT_M
                landing = np.r_[xy, center_z] - shift
                try:
                    target = self._solve(above, frame, self.target[:5])
                    self._solve(landing, frame, target)
                except ExpertFailure:
                    continue
                return xy, frame, above, landing, sign
        raise ExpertFailure("no fixed free table cell with feasible upright held frame")

    def park(self, plan):
        self.park_cell, frame, above, landing, _ = plan
        self._pose(above, frame)
        self._line(landing, frame, settle=5)
        self._gripper(RELEASE, settle=4)
        escape = landing - 0.003 * frame.as_matrix()[:, 0]
        self._line(escape + 0.003 * UP, frame)
        self._line(np.r_[escape[:2], CLEARANCE], frame, settle=4)
        if self.park_ticks < HOLD_STEPS:
            self._move(self.target, settle=HOLD_STEPS - self.park_ticks)
        blue_z = self.sim.cube_rotations.as_matrix()[self.cube, 2, 2]
        if self.park_ticks < HOLD_STEPS or abs(blue_z) > 0.15:
            raise ExpertFailure("park did not leave the same cube stable side-on")


def replay(sim, start, actions, terminal):
    _restore(sim, start)
    for command in actions:
        sim.step(command)
    if not np.array_equal(_integration(sim), terminal):
        raise RuntimeError("Teacher tape did not reproduce exact integration")


def attempt(sim, start, cube, occupied, output):
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError("Opening query restore changed the measured state")
    teacher = ParkTeacher(sim, cube, occupied)
    report = dict(parked=False, turned=False)
    try:
        plan = teacher.plan_park()
        report.update(cell_m=plan[0].tolist(), frame_sign=plan[4])
        teacher._label_phase(TaskPhase.TURN, cube, teacher.park, plan)
    except ExpertFailure as error:
        return report | dict(park_error=str(error), openings=teacher.release_proofs,
                             ticks=len(teacher.action_log))
    park_terminal = _integration(sim)
    park_ticks = len(teacher.action_log)
    report.update(parked=True, park_ticks=park_ticks, park_stable_ticks=teacher.park_ticks)
    teacher.park_cell = None
    terminal = None
    try:
        teacher._label_phase(TaskPhase.TURN, cube, teacher._turn_blue_up, cube)
        if teacher.hold < HOLD_STEPS:
            teacher._label_phase(
                TaskPhase.TURN, cube, teacher._move, teacher.target, HOLD_STEPS - teacher.hold
            )
        if teacher.regrasps < 1 or teacher.hold < HOLD_STEPS or not _verify_end(
            sim, cube=cube, occupied=occupied
        ):
            raise ExpertFailure("same cube did not retain blue-up pose through the strict hold")
        terminal = _integration(sim)
        report.update(turned=True, turn_stable_ticks=teacher.hold)
    except ExpertFailure as error:
        report["turn_error"] = str(error)
    actions, labels = traced_labels(teacher, include_phases=True)
    replay(sim, start, actions[:park_ticks], park_terminal)
    park_trace = dict(park_terminal=park_terminal, actions=actions[:park_ticks],
                      labels=labels[:park_ticks])
    if terminal is not None:
        replay(sim, start, actions, terminal)
        if not _verify_end(sim, cube=cube, occupied=occupied):
            raise RuntimeError("Turn endpoint failed strict verification after replay")
        park_trace.update(actions=actions, labels=labels, terminal=terminal)
    np.savez_compressed(output, **park_trace)
    return report | dict(exact_park_replay=True, exact_turn_replay=terminal is not None,
                         openings=teacher.release_proofs, regrasp_count=teacher.regrasps,
                         ticks=len(actions), tape=output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard_report", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    original, report = args.standard_report.resolve(), args.report.resolve()
    if report.exists() or report.parent == original.parent:
        parser.error("Choose a separate new report path")
    original_bytes = original.read_bytes()
    data = json.loads(original_bytes)
    cases = data["cases"]
    if len(cases) != 2 or {r["seed"] for r in cases} != SEEDS or not (
        data["split"] == "validation" and not data["training_allowed"]
        and all(r["native_control_parity"] for r in cases)
    ):
        raise ValueError("Expected the two archived held validation queries")
    rows = []
    with DiamondSim() as sim:
        limits = (sim.limits.copy(), sim.model.actuator_forcerange.copy())
        for row in cases:
            seed = row["seed"]
            sim.layout = SimpleNamespace(
                domain="continuous", group=row["group"], arm_profile=row["arm_profile"]
            )
            occupied = {int(slot): cube for slot, cube in row["protected_staging"].items()}
            start = _read_start(
                sim, original, dict(snapshot=row["snapshot"], prefix_steps=row["query_tick"],
                                    staged_cubes=len(occupied), occupied_slots=sorted(occupied)),
            )
            boundary = row["exact_boundary"]
            for value, key in (
                (start.integration, "integration_sha256"), (start.joint_history, "joint_history_sha256"),
                (start.motion_prehistory, "motion_history_sha256"),
            ):
                if b1._digest(value) != boundary[key]:
                    raise ValueError(f"Archived held query differs at seed {seed}")
            outcome = attempt(sim, start, row["held_cube"], occupied, report.parent / f"tape-{seed}.npz")
            if outcome["ticks"] > 480 or not all(np.array_equal(a, b) for a, b in zip(
                limits, (sim.limits, sim.model.actuator_forcerange), strict=True
            )):
                raise RuntimeError("Diagnostic exceeded its nominal motion or actuator limits")
            rows.append(dict(seed=seed, exact_snapshot=True, **outcome))
    write_json(
        report,
        dict(
            official_score_eligible=False, training_allowed=False, split="validation",
            standard_report_sha256=hashlib.sha256(original_bytes).hexdigest(),
            required_stable_ticks=HOLD_STEPS, max_ticks_per_case=480,
            parked=sum(row["parked"] for row in rows), turned=sum(row["turned"] for row in rows),
            cases=rows,
        ),
    )
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
