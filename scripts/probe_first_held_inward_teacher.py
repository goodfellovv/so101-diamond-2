"""Probe one fixed inward turn station on the two archived held ACT snapshots."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from native_held_release import _read_start, write_json
from probe_first_held_opening_teacher import MAX_RELEASE_CLEARANCE_M, SEEDS, attempt, b1

from so101_diamond import expert
from so101_diamond.scene import TURN_XY
from so101_diamond.sim import HOLD_STEPS, DiamondSim

INWARD_M = 0.010


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard_report", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    standard_path, report = args.standard_report.resolve(), args.report.resolve()
    if report.exists() or report.parent == standard_path.parent:
        parser.error("Choose a separate new report path")
    standard_bytes = standard_path.read_bytes()
    standard = json.loads(standard_bytes)
    cases = standard["cases"]
    if (
        standard["split"] != "validation"
        or standard["training_allowed"]
        or standard["official_score_eligible"]
        or {row["seed"] for row in cases} != SEEDS
        or len(cases) != len(SEEDS)
        or not all(row["native_control_parity"] for row in cases)
    ):
        raise ValueError("Expected the two verified original ACT snapshots")

    rows = []
    with DiamondSim() as sim:
        shoulder = sim.model.body("shoulder").pos[:2]
        radial, _ = expert.turn_axes(shoulder)
        inward_station = TURN_XY - INWARD_M * radial[:2]
        force_limits = sim.model.actuator_forcerange.copy()
        joint_limits = sim.limits.copy()
        for row in cases:
            sim.layout = SimpleNamespace(
                domain="continuous", group=row["group"], arm_profile=row["arm_profile"]
            )
            occupied = {int(slot): cube for slot, cube in row["protected_staging"].items()}
            start = _read_start(
                sim,
                standard_path,
                dict(snapshot=row["snapshot"], prefix_steps=row["query_tick"],
                     staged_cubes=len(occupied), occupied_slots=sorted(occupied)),
            )
            boundary = row["exact_boundary"]
            if any(
                b1._digest(value) != boundary[key]
                for value, key in (
                    (start.integration, "integration_sha256"),
                    (start.joint_history, "joint_history_sha256"),
                    (start.motion_prehistory, "motion_history_sha256"),
                )
            ):
                raise ValueError(f"Archived ACT observation snapshot changed for {row['seed']}")

            with patch.object(expert, "TURN_XY", inward_station):
                choices = [
                    attempt(
                        sim, start, row["held_cube"], occupied, force_limits, sign,
                        report.parent / f"inward-teacher-{row['seed']}-{sign:+}.npz",
                    )
                    for sign in (-1, 1)
                ]
            if not (
                np.array_equal(sim.model.actuator_forcerange, force_limits)
                and np.array_equal(sim.limits, joint_limits)
            ):
                raise RuntimeError("Temporary turn station changed the actuator limits")
            rows.append(dict(seed=row["seed"], snapshot=row["snapshot"], exact_snapshot=True,
                             query_tick=start.step, attempts=choices))

    write_json(
        report,
        dict(
            official_score_eligible=False, training_allowed=False, split="validation",
            standard_report_sha256=hashlib.sha256(standard_bytes).hexdigest(),
            standard_station_xy_m=TURN_XY.tolist(), inward_station_xy_m=inward_station.tolist(),
            station_offset_m=INWARD_M, strict_scoring_station_xy_m=TURN_XY.tolist(),
            guarded_release_clearance_m=MAX_RELEASE_CLEARANCE_M,
            required_stable_ticks=HOLD_STEPS, actuator_force_limit_sha256=b1._digest(force_limits),
            feasible=sum(any(move["feasible"] for move in row["attempts"]) for row in rows),
            cases=rows,
        ),
    )
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
