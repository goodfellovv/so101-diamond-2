"""Test one inward turning station with unchanged physics after the archived park."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from native_held_release import _read_start, write_json
from probe_first_held_opening_teacher import SEEDS, b1, pair
from probe_first_held_park_teacher import ParkTeacher, replay

from so101_diamond import expert, held_turn_demo
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT, TURN_XY
from so101_diamond.sim import CONTINUOUS_REACH, HOLD_STEPS, SOURCE_CLEARANCE
from so101_diamond.sim import STAGING_CLEARANCE, TURN_CLEARANCE, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, traced_labels

INWARD_M = 0.045
MAX_CASE_TICKS = 600


class StageTeacher(ParkTeacher):
    def __init__(self, sim, cube, occupied, budget):
        super().__init__(sim, cube, occupied)
        self.budget = budget
        self.waiting_first_release = False

    def _step(self, action):
        if len(self.action_log) >= self.budget:
            raise expert.ExpertFailure("staging exhausted total diagnostic tick cap")
        super()._step(action)


def station_clearance(sim):
    shoulder = sim.data.xpos[sim.model.body("shoulder").id, :2]
    radial = TURN_XY - shoulder
    station = TURN_XY - INWARD_M * radial / np.linalg.norm(radial)
    mount = sim.model.geom("mount")
    outside_mount = np.maximum(abs(station - sim.data.geom_xpos[mount.id, :2]) - mount.size[:2], 0)
    table = sim.model.geom("table")
    margin = table.size[:2] - abs(station - sim.data.geom_xpos[table.id, :2])
    clearances = dict(
        position_m=station.tolist(),
        shoulder_world_xy_m=shoulder.tolist(),
        reach_m=float(np.linalg.norm(station - shoulder)),
        static_mount_m=float(np.linalg.norm(outside_mount)),
        static_table_edge_m=float(min(margin)),
        nearest_loose_m=float(np.linalg.norm(sim.cube_positions[:, :2] - station, axis=1).min()),
        nearest_staged_slot_m=float(np.linalg.norm(STAGING_CENTERS - station, axis=1).min()),
    )
    accepted = (
        CONTINUOUS_REACH[0] <= clearances["reach_m"] <= CONTINUOUS_REACH[1]
        and min(clearances["static_mount_m"], clearances["static_table_edge_m"]) >= SOURCE_CLEARANCE
        and clearances["nearest_loose_m"] >= TURN_CLEARANCE
        and clearances["nearest_staged_slot_m"] >= STAGING_CLEARANCE
    )
    return station, clearances, accepted


def strict_release_at_slot(teacher, cube, slot):
    supported, touched = pair._cube_contacts(teacher.sim)
    body = teacher.sim.cubes[cube]
    return body in supported and body not in touched and teacher._staged(cube, slot)


def run_case(sim, start, original, park, tape, output):
    cube = original["held_cube"]
    occupied = {int(slot): body for slot, body in original["protected_staging"].items()}
    with np.load(tape, allow_pickle=False) as data:
        actions, labels, park_terminal = (data[key] for key in ("actions", "labels", "park_terminal"))
    if len(actions) != park["park_ticks"] or not park["exact_park_replay"]:
        raise ValueError("Expected the exact certified park tape")
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError("Original ACT query state did not restore exactly")
    teacher = ParkTeacher(sim, cube, occupied)
    teacher.park_cell = np.asarray(park["cell_m"])
    consecutive = 0
    for command in actions:
        sim.step(command)
        consecutive = consecutive + 1 if teacher._parked() else 0
    if not np.array_equal(_integration(sim), park_terminal) or consecutive < HOLD_STEPS:
        raise RuntimeError("Certified park was not retained by the original actuator tape")
    station, clearance, accepted = station_clearance(sim)
    result = dict(seed=original["seed"], exact_park_replay=True, park_stable_ticks=consecutive,
                  clearance=clearance, station_clear=bool(accepted), turned=False, staged=False,
                  ticks=len(actions))
    if not accepted:
        return result | dict(reason="existing workspace clearance failed")

    teacher = ParkTeacher(sim, cube, occupied)
    teacher.waiting_first_release = False
    with patch.object(expert, "TURN_XY", station), patch.object(held_turn_demo, "TURN_XY", station):
        try:
            teacher._label_phase(TaskPhase.TURN, cube, teacher._turn_blue_up, cube)
            if teacher.hold < HOLD_STEPS:
                teacher._label_phase(
                    TaskPhase.TURN, cube, teacher._move, teacher.target, HOLD_STEPS - teacher.hold
                )
            if teacher.regrasps < 1 or teacher.hold < HOLD_STEPS or not held_turn_demo._verify_end(
                sim, cube=cube, occupied=occupied
            ):
                raise expert.ExpertFailure("same cube did not settle blue-up at the alternate station")
        except expert.ExpertFailure as error:
            return result | dict(
                reason=str(error), release_proofs=teacher.release_proofs,
                regrasps=teacher.regrasps, ticks=len(actions) + len(teacher.action_log),
            )
        turn_good = _integration(sim)
        turn_actions, turn_labels = traced_labels(teacher, include_phases=True)
        replay(sim, start, np.concatenate((actions, turn_actions)), turn_good)
        if not held_turn_demo._verify_end(sim, cube=cube, occupied=occupied):
            raise RuntimeError("Exact turn replay failed the strict alternate station endpoint")
    result.update(
        turned=True, turn_stable_ticks=teacher.hold, exact_turn_replay=True,
        turn_ticks=len(turn_actions), regrasps=teacher.regrasps,
        release_proofs=teacher.release_proofs.copy(),
    )
    validated = dict(actions=np.concatenate((actions, turn_actions)),
                     labels=np.concatenate((labels, turn_labels)),
                     park_terminal=park_terminal, turn_terminal=turn_good)

    slot = next(index for index in range(CUBE_COUNT) if index not in occupied)
    stage_teacher = StageTeacher(sim, cube, occupied, MAX_CASE_TICKS - len(validated["actions"]))
    try:
        stage_teacher._label_phase(TaskPhase.STAGE, cube, stage_teacher._stage, cube, slot)
        for _ in range(HOLD_STEPS):
            stage_teacher._step(stage_teacher.target)
            if not strict_release_at_slot(stage_teacher, cube, slot):
                raise expert.ExpertFailure("strict staged release did not hold")
        terminal = _integration(sim)
        extra, extra_labels = traced_labels(stage_teacher, include_phases=True)
        if len(validated["actions"]) + len(extra) > MAX_CASE_TICKS:
            raise expert.ExpertFailure("staging exceeded total diagnostic tick cap")
        replay(sim, start, np.concatenate((validated["actions"], extra)), terminal)
        if not strict_release_at_slot(stage_teacher, cube, slot):
            raise RuntimeError("Staging endpoint changed in exact replay")
        validated.update(actions=np.concatenate((validated["actions"], extra)),
                         labels=np.concatenate((validated["labels"], extra_labels)),
                         staged_terminal=terminal)
        result.update(staged=True, slot=slot, stage_stable_ticks=HOLD_STEPS, exact_stage_replay=True)
    except expert.ExpertFailure as error:
        result["stage_error"] = str(error)
    result["ticks"] = len(validated["actions"])
    result["attempted_stage_ticks"] = len(stage_teacher.action_log)
    result["stage_release_proofs"] = stage_teacher.release_proofs
    np.savez_compressed(output, **validated)
    return result | dict(tape=output.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard", type=Path)
    parser.add_argument("park", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    standard, park, report = (p.resolve() for p in (args.standard, args.park, args.report))
    if report.exists() or report.parent in (standard.parent, park.parent):
        parser.error("Choose a fresh separate report")
    old = {row["seed"]: row for row in json.loads(standard.read_bytes())["cases"]}
    parked = {row["seed"]: row for row in json.loads(park.read_bytes())["cases"]}
    if set(old) != SEEDS or set(parked) != SEEDS or any(not row["parked"] for row in parked.values()):
        raise ValueError("Expected the two fixed physically verified park snapshots")
    rows = []
    with DiamondSim() as sim:
        limits = (sim.limits.copy(), sim.model.actuator_forcerange.copy(), expert.SPEED.copy())
        for seed, row in sorted(old.items()):
            sim.layout = SimpleNamespace(
                domain="continuous", group=row["group"], arm_profile=row["arm_profile"]
            )
            occupied = row["protected_staging"]
            start = _read_start(
                sim, standard, dict(snapshot=row["snapshot"], prefix_steps=row["query_tick"],
                                     staged_cubes=len(occupied), occupied_slots=sorted(occupied)),
            )
            copies = (start.integration, start.joint_history, start.motion_prehistory)
            names = ("integration_sha256", "joint_history_sha256", "motion_history_sha256")
            if not row["native_control_parity"] or any(
                b1._digest(value) != row["exact_boundary"][key]
                for value, key in zip(copies, names, strict=True)
            ):
                raise ValueError(f"Archived ACT inputs changed at seed {seed}")
            item = run_case(sim, start, row, parked[seed], park.parent / parked[seed]["tape"],
                            report.parent / f"alternate-tape-{seed}.npz")
            if item["ticks"] > MAX_CASE_TICKS or not all(np.array_equal(a, b) for a, b in zip(
                limits, (sim.limits, sim.model.actuator_forcerange, expert.SPEED), strict=True
            )):
                raise RuntimeError("Turn exceeded the confirmed unchanged actuator limits")
            rows.append(item)
    write_json(
        report,
        dict(
            official_score_eligible=False, training_allowed=False, split="validation",
            standard_sha256=hashlib.sha256(standard.read_bytes()).hexdigest(),
            park_sha256=hashlib.sha256(park.read_bytes()).hexdigest(),
            nominal_station_xy_m=TURN_XY.tolist(), station_inward_m=INWARD_M,
            required_stable_ticks=HOLD_STEPS, max_ticks_per_case=MAX_CASE_TICKS,
            turns=sum(row["turned"] for row in rows), staged=sum(row["staged"] for row in rows),
            cases=rows,
        ),
    )
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
