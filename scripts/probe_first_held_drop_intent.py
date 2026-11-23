"""Label actual detachment intent on the exact archived first-held Q windows."""

import argparse
import json
from collections import Counter, deque
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import probe_first_held_actors as held
from carried_yaw_pilot import load_adjustment
from native_held_release import write_json

from so101_diamond.motion import CartesianLine, JointMove, PoseMove

b1 = held.b1
pair = held.pair


def release_intent(requested, issued):
    if requested is None:
        return "unknown_target"
    if requested >= b1.JAW_OPEN:
        return "opening_ramp" if issued < b1.JAW_OPEN else "requested_open"
    return "requested_closed" if issued < b1.JAW_OPEN else "closing_ramp"


class IntentProbe(held.HeldProbe):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.executions = []
        self.execution = None
        self.contact_samples = deque(maxlen=5)
        self.release = None
        self.execute_motion = self.controller.execute
        self.move_joints = self.controller._move
        self.controller.execute = self._track_execution
        self.controller._move = self._track_interpolation

    def _track_interpolation(self, target, settle=2, *, steps=None):
        if self.execution is not None:
            self.execution.update(
                joint_target_rad=target.tolist(), interpolation_ticks=steps, settle_ticks=settle
            )
        return self.move_joints(target, settle, steps=steps)

    def _track_execution(self, motion, **options):
        if self.held_query is None or self.release is not None:
            return self.execute_motion(motion, **options)
        jaw = float(self.last_command[-1])
        row = {
            "query_index": len(self.tape) - 1,
            "chunk_motion": self.macro_index,
            "start_tick": self.steps,
            "kind": type(motion).__name__,
            "start_issued_jaw_rad": jaw,
            "start_jaw_rad": float(self.sim.state[-1]),
            "requested_jaw_rad": jaw,
            "settle_ticks": motion.settle,
        }
        if isinstance(motion, JointMove):
            row.update(requested_jaw_rad=float(motion.target[-1]), model_ticks=motion.steps)
        elif isinstance(motion, PoseMove):
            row.update(requested_jaw_rad=motion.gripper, model_ticks=motion.steps)
        elif isinstance(motion, CartesianLine):
            row["speed_m_s"] = motion.speed
        if isinstance(motion, (PoseMove, CartesianLine)):
            row.update(target_xyz_m=motion.position.tolist(), target_frame=motion.frame.tolist())
        row["requested_jaw_rad"] = float(
            np.clip(row["requested_jaw_rad"], *self.sim.limits[-1])
        )
        self.execution = row
        self.executions.append(row)
        try:
            self.execute_motion(motion, **options)
        except Exception as error:
            row["interrupted_by"] = type(error).__name__
            raise
        finally:
            row.update(end_tick=self.steps, end_issued_jaw_rad=float(self.last_command[-1]))
            self.execution = None

    def _sample_contacts(self):
        model, data = self.sim.model, self.sim.data
        cube = self.lift["cube"]
        body = self.sim.cubes[cube]
        cube_velocity, pinch_velocity = np.empty(6), np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, cube_velocity, 0)
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_SITE, self.controller.site, pinch_velocity, 0
        )
        support, _ = pair._cube_contacts(self.sim)
        requested = self.execution["requested_jaw_rad"] if self.execution else None
        self.contact_samples.append(
            {
                "tick": self.steps,
                "execution_index": len(self.executions) - 1 if self.execution else None,
                "requested_jaw_rad": requested,
                "issued_jaw_rad": float(self.last_command[-1]),
                "measured_jaw_rad": float(self.sim.state[-1]),
                "cube_center_m": self.sim.cube_positions[cube].tolist(),
                "pinch_m": data.site_xpos[self.controller.site].tolist(),
                "cube_velocity_m_s": cube_velocity[3:].tolist(),
                "pinch_velocity_m_s": pinch_velocity[3:].tolist(),
                "cube_angular_velocity_rad_s": cube_velocity[:3].tolist(),
                "pad_bits": int(self.lift_score.pad_support(self.sim)[cube]),
                "table_support": body in support,
            }
        )
        if self.first_release is not None:
            if self.first_release["tick"] != self.steps:
                raise ValueError("First release preceded the monitored held query")
            sample = self.contact_samples[-1]
            self.release = {
                "intent": release_intent(requested, sample["issued_jaw_rad"]),
                "execution_index": sample["execution_index"],
                "samples": list(self.contact_samples),
            }

    def _step_success(self, assembly_succeeded):
        try:
            return super()._step_success(assembly_succeeded)
        finally:
            if self.held_query is not None and self.release is None:
                self._sample_contacts()

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["executed_intent"] = {"executions": self.executions, "release": self.release}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    for name in (
        "fixtures",
        "held-reference",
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
    args.domain, cases = pair.read_cohort(
        args.fixtures,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    reference = json.loads(args.held_reference.read_text())
    if reference["domain"] != args.domain:
        raise ValueError("Reference and fixture domains differ")
    expected = {row["seed"]: row for row in reference["rows"]["q"]}
    cases = {seed: case for seed, case in cases.items() if seed in expected}
    if set(expected) != set(cases) or len(cases) != (6 if args.domain == "grid" else 5):
        raise ValueError("Expected the same archived drop and control windows")
    args.episodes = len(cases)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    with patch.object(held, "HeldProbe", IntentProbe):
        rows = held.run(args, factory, cases)
    counts = {"archived_drop": Counter(), "control": Counter()}
    for row in rows:
        seed = row["seed"]
        if {k: v for k, v in row.items() if k != "executed_intent"} != expected.pop(seed):
            raise ValueError(f"Passive replay differs from native Q reference for seed {seed}")
        row["cohort"] = "control" if seed in pair.CONTROLS[args.domain] else "archived_drop"
        event = row["executed_intent"]["release"]
        status = event["intent"] if event else "no_release"
        counts[row["cohort"]][status] += 1
    if expected:
        raise ValueError("Some exact held references were not replayed")
    write_json(
        args.report,
        {
            "official_score_eligible": False,
            "mode": "passive_actual_executed_target",
            "domain": args.domain,
            "reference": str(args.held_reference.resolve()),
            "parity_rows": len(rows),
            "summary": counts,
            "rows": rows,
        },
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
