"""Hold the issued closed command for one second before the same solved opening."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
from native_held_release import write_json
from probe_first_held_drop_intent import IntentProbe, b1, held, load_adjustment, pair
from probe_first_held_retime import CONTROLS, PASSIVE_OPENINGS, outcome

DWELL_TICKS = 20


class OpeningProbe(IntentProbe):
    wait = False
    expected = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.opening = None
        self.sample_phase = None

    def _snapshot(self):
        sim = self.sim
        model, data = sim.model, sim.data
        cube = self.lift["cube"]
        supported, _ = pair._cube_contacts(sim)
        table = model.geom("table").id
        root = model.body_rootid[model.body("shoulder").id]
        contacts = set()
        for contact in data.contact:
            left, right = contact.geom1, contact.geom2
            other = right if left == table else left if right == table else None
            if other is not None and model.body_rootid[model.geom_bodyid[other]] == root:
                contacts.add(model.geom(other).name)
        return {
            "tick": self.steps,
            "issued_q_rad": self.last_command.tolist(),
            "measured_q_rad": sim.state.tolist(),
            "pinch_xyz_m": data.site_xpos[self.controller.site].tolist(),
            "cube_xyz_m": sim.cube_positions[cube].tolist(),
            "pad_bits": int(self.lift_score.pad_support(sim)[cube]),
            "cube_table_support": sim.cubes[cube] in supported,
            "arm_table_contacts": sorted(contacts),
            "shoulder_lift_force": float(data.actuator_force[sim.actions[1]]),
        }

    def _send(self, command):
        before = self.steps
        try:
            return super()._send(command)
        finally:
            if self.sample_phase is not None and self.steps != before:
                self.opening[self.sample_phase].append(self._snapshot())

    def _track_interpolation(self, target, settle=2, *, steps=None):
        planned = self.expected[self.seed]
        if self.steps != planned["start_tick"] or self.execution is None:
            return super()._track_interpolation(target, settle, steps=steps)
        if self.opening is not None or any(
            self.execution[key] != planned[key]
            for key in ("query_index", "chunk_motion", "kind", "requested_jaw_rad")
        ) or (target.tolist(), steps, settle) != (
            planned["joint_target_rad"], planned["interpolation_ticks"], planned["settle_ticks"]
        ):
            raise RuntimeError(f"Opening target disagrees with archived execution for {self.seed}")
        command = self.last_command.copy()
        if command[-1] >= b1.JAW_OPEN:
            raise RuntimeError(f"Expected an issued closed jaw at opening entry for {self.seed}")
        initial = self._snapshot()
        kinematics = mujoco.MjData(self.sim.model)
        kinematics.qpos[self.sim.joint_addresses] = command
        mujoco.mj_kinematics(self.sim.model, kinematics)
        self.opening = {
            "prefix": {
                "actuators": self.controls.hexdigest(),
                "integration": b1._digest(pair._integration(self.sim)),
                "joint_history": b1._digest(self.history.samples()),
                "motion_history": b1._digest(self.motion_history.observe()),
                "opening_q_rad": target.tolist(),
                "interpolation_ticks": steps,
                "settle_ticks": settle,
                "closed_q_fk_xyz_m": kinematics.site_xpos[self.controller.site].tolist(),
                "shoulder_lift_force_range": self.sim.model.actuator_forcerange[
                    self.sim.actions[1]
                ].tolist(),
                "initial": initial,
            },
            "dwell": [],
            "open": [],
        }
        if self.wait:
            self.sample_phase = "dwell"
            requested = self.execution["requested_jaw_rad"]
            self.execution["requested_jaw_rad"] = float(command[-1])
            try:
                for _ in range(DWELL_TICKS):
                    self._send(command)
            finally:
                self.execution["requested_jaw_rad"] = requested
                self.sample_phase = None
        self.sample_phase = "open"
        try:
            return super()._track_interpolation(target, settle, steps=steps)
        finally:
            self.sample_phase = None

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["opening_pause"] = self.opening
        return result


def run(args, factory, cases, expected, *, wait):
    with (
        patch.object(held, "HeldProbe", OpeningProbe),
        patch.object(OpeningProbe, "expected", expected),
        patch.object(OpeningProbe, "wait", wait),
    ):
        return {row["seed"]: row for row in held.run(args, factory, cases)}


def verify_pair(stock, trial, expected):
    a, b = stock["opening_pause"], trial["opening_pause"]
    query = expected["query_index"] + 1
    duration = expected["interpolation_ticks"] + expected["settle_ticks"]
    if (
        a["prefix"] != b["prefix"]
        or stock["first_held_actor"]["query"] != trial["first_held_actor"]["query"]
        or stock["repair_pilot"]["queries"][:query] != trial["repair_pilot"]["queries"][:query]
        or stock["steps"] != trial["steps"]
        or a["dwell"]
        or len(b["dwell"]) != DWELL_TICKS
        or any(s["issued_q_rad"] != a["prefix"]["initial"]["issued_q_rad"] for s in b["dwell"])
        or len(a["open"]) != duration
        or [s["issued_q_rad"] for s in a["open"]] != [s["issued_q_rad"] for s in b["open"]]
        or b["open"][0]["tick"] - a["open"][0]["tick"] != DWELL_TICKS
    ):
        raise ValueError(f"Paired opening controls changed outside the pause at seed {stock['seed']}")
    return {
        "stock_post_open_ticks": stock["steps"] - a["open"][-1]["tick"],
        "dwell_post_open_ticks": trial["steps"] - b["open"][-1]["tick"],
        "q_retained": outcome(stock, stock["steps"]),
        "q_retained_equal_post_open": outcome(stock, stock["steps"] - DWELL_TICKS),
        "dwell_retained": outcome(trial, trial["steps"]),
    }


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
    selected = PASSIVE_OPENINGS | CONTROLS.keys()
    expected = {row["seed"]: row for row in reference["rows"] if row["seed"] in selected}
    cases = {seed: row for seed, row in all_cases.items() if seed in expected}
    if reference["domain"] != args.domain or set(cases) != set(expected):
        raise ValueError("Expected aligned exact opening fixtures and issued-target report")
    plans = {}
    for seed, row in expected.items():
        moves, event = (row["executed_intent"][k] for k in ("executions", "release"))
        plan = moves[event["execution_index"]]
        if (
            plan["kind"] != "PoseMove"
            or plan["requested_jaw_rad"] < b1.JAW_OPEN
            or event["samples"][-1]["table_support"] != (seed in CONTROLS)
        ):
            raise ValueError(f"Expected supported control or known premature opening {seed}")
        plans[seed] = plan
    args.episodes = len(cases)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint, reroute_only=True,
    )
    stock = run(args, factory, cases, plans, wait=False)
    for seed, row in stock.items():
        if {k: v for k, v in row.items() if k != "opening_pause"} | {
            "cohort": expected[seed]["cohort"]
        } != expected[seed]:
            raise ValueError(f"Unchanged baseline differs from confirmed opening archive at {seed}")
    trials = run(args, factory, cases, plans, wait=True)
    if set(cases) != set(stock) or set(stock) != set(trials):
        raise ValueError("Missing exact paired opening or control runs")
    results = [
        {
            "seed": seed,
            "cohort": "early" if seed in PASSIVE_OPENINGS else "control",
            "metrics": verify_pair(stock[seed], trials[seed], plan),
            "stock": stock[seed],
            "dwell": trials[seed],
        }
        for seed, plan in plans.items()
    ]
    write_json(args.report, {
        "official_score_eligible": False, "domain": args.domain, "dwell_ticks": DWELL_TICKS,
        "common_held_query_window_ticks": pair.WINDOW, "reference": str(args.intent_reference),
        "pairs": results,
    })
    print(json.dumps([{k: r[k] for k in ("seed", "cohort", "metrics")} for r in results]))


if __name__ == "__main__":
    main()
