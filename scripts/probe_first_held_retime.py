"""Replay one closed-gripper interpolation more slowly on fixed diagnostic fixtures."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from unittest.mock import patch

import mujoco
import probe_first_held_drop_intent as intent
from carried_yaw_pilot import load_adjustment
from native_held_release import write_json

held, pair, b1 = intent.held, intent.pair, intent.b1
SLIPS = {1241005, 1241008, 1241018}
CONTROLS = {1241014: 2, 1241021: 1, 1251003: 1, 1251004: 2}
PASSIVE_OPENINGS = {1251001, 1251023}


def select_execution(row):
    telemetry = row["executed_intent"]
    seed = row["seed"]
    release = telemetry["release"]
    if seed in SLIPS:
        if release["intent"] != "requested_closed" or release["samples"][-1]["table_support"]:
            raise ValueError(f"Expected confirmed unsupported slip for seed {seed}")
        execution = telemetry["executions"][release["execution_index"]]
    else:
        query = row["first_held_actor"]["query"]["query_index"]
        (execution,) = (
            item
            for item in telemetry["executions"]
            if item["query_index"] == query and item["chunk_motion"] == CONTROLS[seed]
        )
    if (
        execution["kind"] != "PoseMove"
        or execution["requested_jaw_rad"] >= b1.JAW_OPEN
        or not execution.get("interpolation_ticks")
    ):
        raise ValueError(f"Expected a closed solved PoseMove for seed {seed}")
    return execution


class RetimeProbe(intent.IntentProbe):
    retime = False
    expected = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit = None
        self.sampling_motion = False
        self.opening_fk = None

    def _contact(self):
        cube = self.lift["cube"]
        support, _ = pair._cube_contacts(self.sim)
        return {
            "tick": self.steps,
            "pad_bits": int(self.lift_score.pad_support(self.sim)[cube]),
            "table_support": self.sim.cubes[cube] in support,
            "center_z_m": float(self.sim.cube_positions[cube, 2]),
        }

    def _track_interpolation(self, target, settle=2, *, steps=None):
        planned = self.expected.get(self.seed)
        if planned is None or self.audit is not None or self.execution is None:
            return super()._track_interpolation(target, settle, steps=steps)
        if self.steps != planned["start_tick"]:
            return super()._track_interpolation(target, settle, steps=steps)
        if any(
            self.execution[key] != planned[key]
            for key in ("query_index", "chunk_motion", "kind", "requested_jaw_rad")
        ) or (target.tolist(), steps, settle) != (
            planned["joint_target_rad"],
            planned["interpolation_ticks"],
            planned["settle_ticks"],
        ):
            raise RuntimeError(f"Selected interpolation disagrees with exact reference {self.seed}")
        tick = self.steps
        applied = ceil(1.5 * steps) if self.retime else steps
        self.audit = {
            "prefix": {
                "actuators": self.controls.hexdigest(),
                "integration": b1._digest(pair._integration(self.sim)),
                "joint_history": b1._digest(self.history.samples()),
                "macro_history": b1._digest(self.motion_history.observe()),
                "start_q_rad": self.last_command.tolist(),
                "target_q_rad": target.tolist(),
                "start_contact": self._contact(),
                "native_ticks": steps,
                "settle_ticks": settle,
            },
            "applied_ticks": applied,
            "contacts": [],
        }
        self.sampling_motion = True
        try:
            return super()._track_interpolation(target, settle, steps=applied)
        finally:
            self.sampling_motion = False
            self.audit.update(
                executed_ticks=self.steps - tick,
                end_tick=self.steps,
                end_q_rad=self.last_command.tolist(),
            )

    def _track_execution(self, motion, **options):
        if (
            self.seed in PASSIVE_OPENINGS
            and self.held_query is not None
            and self.opening_fk is None
            and isinstance(motion, intent.PoseMove)
            and motion.gripper >= b1.JAW_OPEN
        ):
            sim = self.sim
            kinematics = mujoco.MjData(sim.model)
            kinematics.qpos[sim.joint_addresses] = self.last_command
            mujoco.mj_kinematics(sim.model, kinematics)
            self.opening_fk = {
                "tick": self.steps,
                "issued_q_rad": self.last_command.tolist(),
                "measured_q_rad": sim.state.tolist(),
                "issued_q_fk_xyz_m": kinematics.site_xpos[self.controller.site].tolist(),
                "measured_xyz_m": sim.data.site_xpos[self.controller.site].tolist(),
                "preceding_closed_desired_xyz_m": self.executions[-1]["target_xyz_m"],
                "opening_desired_xyz_m": motion.position.tolist(),
            }
        return super()._track_execution(motion, **options)

    def _step_success(self, assembly_succeeded):
        try:
            return super()._step_success(assembly_succeeded)
        finally:
            if self.sampling_motion:
                self.audit["contacts"].append(self._contact())

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["timing_probe"] = self.audit
            result["premature_open_fk"] = self.opening_fk
        return result


def run(args, factory, cases, expected, *, retime):
    with (
        patch.object(held, "HeldProbe", RetimeProbe),
        patch.object(RetimeProbe, "expected", expected),
        patch.object(RetimeProbe, "retime", retime),
    ):
        return held.run(args, factory, cases)


def outcome(row, cutoff):
    found = row["first_held_actor"]
    seat, lost = found["same_cube_first_seat"], found["same_cube_lost_seat_at"]
    return seat is not None and seat["tick"] <= cutoff and (lost is None or lost > cutoff)


def measure(row):
    probe = row["timing_probe"]
    contacts = probe["contacts"]
    return {
        "held_at_end": contacts[-1]["pad_bits"] == 3,
        "unsupported_without_pad_contact": any(
            c["pad_bits"] == 0 and not c["table_support"] for c in contacts
        ),
        "post_move_ticks": row["steps"] - probe["end_tick"],
        "retained_same_cube": outcome(row, row["steps"]),
    }


def verify_pair(stock, trial, execution):
    seed = stock["seed"]
    expected = ceil(1.5 * execution["interpolation_ticks"])
    a, b = stock["timing_probe"], trial["timing_probe"]
    query = execution["query_index"] + 1
    if (
        trial["seed"] != seed
        or a["prefix"] != b["prefix"]
        or stock["first_lift_requery"]["lift"] != trial["first_lift_requery"]["lift"]
        or stock["first_held_actor"]["query"] != trial["first_held_actor"]["query"]
        or stock["repair_pilot"]["queries"][:query] != trial["repair_pilot"]["queries"][:query]
        or a["end_q_rad"] != b["end_q_rad"]
        or b["applied_ticks"] != expected
        or a["executed_ticks"] != a["applied_ticks"] + execution["settle_ticks"]
        or b["executed_ticks"] != expected + execution["settle_ticks"]
        or stock["steps"] != trial["steps"]
    ):
        raise ValueError(f"Timing pair differs outside the prescribed interpolation at seed {seed}")
    native, slower = measure(stock), measure(trial)
    matched_cutoff = a["end_tick"] + slower["post_move_ticks"]
    native["retained_equal_post_move_ticks"] = outcome(stock, matched_cutoff)
    return {"q": native, "slower": slower}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    for name in (
        "fixtures",
        "intent-reference",
        "carried-yaw-checkpoint",
        "slot-feasibility-checkpoint",
        "staged-slots-checkpoint",
        "report",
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
        args.fixtures,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    reference = json.loads(args.intent_reference.read_text())
    paired = SLIPS | CONTROLS.keys()
    expected = {
        row["seed"]: row for row in reference["rows"] if row["seed"] in paired | PASSIVE_OPENINGS
    }
    cases = {seed: item for seed, item in all_cases.items() if seed in expected}
    if reference["domain"] != args.domain or set(cases) != set(expected):
        raise ValueError("Expected matching exact observation and executed-command references")
    args.episodes = len(cases)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    executions = {seed: select_execution(row) for seed, row in expected.items() if seed in paired}
    stock = {row["seed"]: row for row in run(args, factory, cases, executions, retime=False)}
    for seed, row in stock.items():
        before = {k: v for k, v in row.items() if k not in ("timing_probe", "premature_open_fk")}
        if (before | {"cohort": expected[seed]["cohort"]}) != expected[seed]:
            raise ValueError(f"Native control or actor telemetry changed at seed {seed}")
        if seed in PASSIVE_OPENINGS and row["premature_open_fk"] is None:
            raise ValueError(f"Missing commanded and measured opening pose at seed {seed}")
    test_cases = {seed: item for seed, item in cases.items() if seed in executions}
    args.episodes = len(test_cases)
    trials = run(args, factory, test_cases, executions, retime=True)
    results, counts = [], Counter()
    for trial in trials:
        seed = trial["seed"]
        metrics = verify_pair(stock[seed], trial, executions[seed])
        band = "slip" if seed in SLIPS else "control"
        counts[band] += 1
        results.append({"cohort": band, "seed": seed, "metrics": metrics, "slower": trial})
    if set(stock) != set(cases) or {row["seed"] for row in results} != set(executions):
        raise ValueError("Missing paired results")
    write_json(
        args.report,
        {
            "official_score_eligible": False,
            "domain": args.domain,
            "common_held_query_window_ticks": pair.WINDOW,
            "nominal_interpolation_scale": 1.5,
            "verified_native_rows": len(stock),
            "paired_counts": counts,
            "reference": str(args.intent_reference.resolve()),
            "native": list(stock.values()),
            "pairs": results,
        },
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
