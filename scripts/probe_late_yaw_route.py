"""Pair identical assembly policies with and without the existing late-yaw ACT route."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from trace_staged_first_contact import install_trace

from so101_diamond.macro_rollout import _predict_assembly_handoff, _validate_staged_policy
from so101_diamond.motion import CartesianLine
from so101_diamond.placement_routing import (
    LateAssemblyRouting,
    _blue_normal,
    _centers,
    _staging_slot_errors,
)
from so101_diamond.scene import GOAL_CENTER


def _gate_observation(eligible, poses, pinch, jaw):
    report = {
        "eligible": eligible,
        "pinch_m": pinch.tolist(),
        "jaw_rad": float(jaw),
    }
    if poses is not None and np.isfinite(poses).all():
        centers = _centers(poses)
        slots, distance, yaw = _staging_slot_errors(poses, centers)
        _, normal_z, norm = _blue_normal(poses)
        report.update(
            centers_m=centers.tolist(),
            slots=slots.tolist(),
            xy_error_m=distance.tolist(),
            yaw_error_deg=np.rad2deg(yaw).tolist(),
            blue_normal_z=(normal_z / np.maximum(norm, 1e-6)).tolist(),
        )
    return report


def install_late_trial(probe, checkpoint, cadence):
    install_trace(probe, stop_at_disturbance=False)
    run_original = probe._run
    predict_original = probe._predict_handoff
    candidate = False
    late_actor = None

    class AuditedLateRoute(LateAssemblyRouting):
        first_gate = None

        def can_enter(self, step, poses, pinch, jaw):
            allowed = super().can_enter(step, poses, pinch, jaw)
            if step == 0:
                self.first_gate = _gate_observation(allowed, poses, pinch, jaw)
            return allowed

    class TrialRollout(probe._StagedRollout):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if candidate:
                self.late_assembly_routing = AuditedLateRoute()
            self.first_gate = None
            self.first_low_open_staging_line = None

        def run_predictions(self, predictions):
            outcome = super().run_predictions(predictions)
            if outcome is not None:
                route = self.late_assembly_routing
                outcome["first_low_open_staging_line"] = self.first_low_open_staging_line
                outcome["initial_late_gate"] = (
                    self.first_gate if route is None else route.first_gate
                )
                if route is not None:
                    outcome.update(
                        late_assembly_checkpoint=checkpoint,
                        late_assembly_motions_per_query=cadence,
                        **route.report(self.steps),
                    )
            return outcome

        def _step_success(self, assembly_succeeded):
            motion = self._executing
            if (
                self.first_low_open_staging_line is None
                and isinstance(motion, CartesianLine)
                and self.last_command[-1] >= 0.28
                and motion.position[2] <= 0.030
                and np.linalg.norm(motion.position[:2] - GOAL_CENTER) <= 0.065
            ):
                route = self.late_assembly_routing
                actor = "primary"
                if self.staged_cadence_step is not None:
                    actor = "compression"
                elif route is not None and route.started_at is not None:
                    actor = "late_assembly"
                self.first_low_open_staging_line = {
                    "tick": self.steps,
                    "query_tick": self._query_tick,
                    "actor": actor,
                    **self._motion(motion),
                }
            return super()._step_success(assembly_succeeded)

    def run(primary, staged, fixture, seed, group, args, *, protect):
        nonlocal candidate, late_actor
        if Path(args.baseline).resolve() != Path(args.candidate).resolve() or staged is None:
            raise ValueError("Use the same primary checkpoint twice and provide compression ACT")
        if late_actor is None:
            late_actor = probe._load_act(checkpoint, args.device)[:2]
            _validate_staged_policy(primary[0], late_actor[0], label="late assembly")
            if cadence > late_actor[0].config.chunk_size:
                raise ValueError("Late cadence exceeds the specialist chunk size")
        candidate = protect
        if candidate:
            late_actor[0].reset()
        return run_original(primary, staged, fixture, seed, group, args, protect=False)

    def predict(rollout, observations, primary, staged, count, staged_count):
        if rollout.late_assembly_routing is not None:
            return _predict_assembly_handoff(
                rollout,
                observations,
                primary,
                None,
                count,
                staged_count,
                late_assembly=late_actor,
                late_assembly_motions_per_query=cadence,
                staged=staged,
                staged_motions_per_query=staged_count,
            )
        commands = predict_original(rollout, observations, primary, staged, count, staged_count)
        if rollout.steps == 0 and (poses := rollout.staged_grasp_poses) is not None:
            state = observations[0]["observation.state"]
            pinch, jaw = rollout._pinch(state), state[-1]
            eligible = LateAssemblyRouting().can_enter(0, poses, pinch, jaw)
            rollout.first_gate = _gate_observation(eligible, poses, pinch, jaw)
        return commands

    probe._StagedRollout = TrialRollout
    probe._run = run
    probe._predict_handoff = predict


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe-script", type=Path, default=Path("probe_staged_grasps.py"))
    parser.add_argument("--late-assembly-checkpoint", required=True)
    parser.add_argument("--late-assembly-motions-per-query", type=int, default=3)
    args, probe_args = parser.parse_known_args()
    if args.late_assembly_motions_per_query < 1:
        parser.error("Late assembly cadence must be positive")
    spec = importlib.util.spec_from_file_location("staged_grasp_probe", args.probe_script)
    if spec is None or spec.loader is None or not args.probe_script.is_file():
        parser.error(f"Cannot load probe script {args.probe_script}")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    install_late_trial(probe, args.late_assembly_checkpoint, args.late_assembly_motions_per_query)
    sys.argv[1:] = probe_args
    probe.main()


if __name__ == "__main__":
    main()
