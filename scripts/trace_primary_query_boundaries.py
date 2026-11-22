"""Audit primary ACT refresh logits and physical progression on an unchanged rollout."""

import argparse
import json
from pathlib import Path

import numpy as np

from so101_diamond import macro_rollout
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.learning import seeds
from so101_diamond.motion_context import QUERY_BOUNDARY_INDEX
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

THRESHOLDS = (0.0, -0.7)


def _scores(rows):
    eligible = [row for row in rows if row["eligible"]]
    scores = {"eligible_macros": len(eligible)}
    for name, field in (("lifts", "new_supported_lifts"), ("stages", "new_stable_slots")):
        scores[f"eligible_{name}"] = sum(bool(row[field]) for row in eligible)
    for threshold in THRESHOLDS:
        selected = [row for row in eligible if row["logit"] > threshold]
        scores[str(threshold)] = {
            "cuts": len(selected),
            "lift_hits": sum(bool(row["new_supported_lifts"]) for row in selected),
            "stage_hits": sum(bool(row["new_stable_slots"]) for row in selected),
            "cuts_without_recorded_progress": sum(
                not (row["new_supported_lifts"] or row["new_stable_slots"]) for row in selected
            ),
        }
    return scores


class TracedRollout(macro_rollout._MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.boundary_trace = []
        self._stable_slots = None

    def _quiet_staging_slots(self):
        sim = self.sim
        seated = self._physical_staging(sim.cube_positions)
        if not seated.any():
            return np.zeros(seated.shape[1], dtype=bool)
        supported, touched = _cube_contacts(sim)
        for cube, body in enumerate(sim.cubes):
            dof = int(sim.cube_joints[cube].dofadr[0])
            vel = sim.data.qvel[dof : dof + 6]
            if (
                body not in supported
                or body in touched
                or np.linalg.norm(vel[:3]) > 0.01
                or np.linalg.norm(vel[3:]) > 0.25
            ):
                seated[cube] = False
        return seated.any(axis=0)

    def run_predictions(self, predictions):
        self._trace_primary = self.staged_cadence_step is None
        self._chunk_index = 0
        self._chunk_size = len(predictions)
        result = super().run_predictions(predictions)
        if result is not None:
            result["primary_boundary_trace"] = self.boundary_trace
            result["boundary_scores"] = _scores(self.boundary_trace)
        return result

    def _recovery_counts(self):
        return self.gripper_recoveries, self.line_recovery_attempts, self.joint_target_recoveries

    def run_motion(self, prediction):
        if not self._trace_primary:
            return super().run_motion(prediction)
        index = self._chunk_index
        self._chunk_index += 1
        start = self.steps
        faults, recoveries = self.controller_failures, self._recovery_counts()
        lifted, held = self.lift_score.lifted.copy(), self.lift_score.held.copy()
        if self._stable_slots is None:
            self._stable_slots = self._quiet_staging_slots()
        logit = float(prediction[QUERY_BOUNDARY_INDEX])
        reason = "continue"
        try:
            result = super().run_motion(prediction)
            if result is not None:
                reason = "episode_end"
            elif self.controller_failures != faults:
                reason = "controller_reject"
            elif self._recovery_counts() != recoveries:
                reason = "controller_recovery"
            elif index + 1 == self._chunk_size:
                reason = "chunk_end"
            elif self.learned_query_boundaries and logit > 0:
                reason = "learned_boundary"
            return result
        except macro_rollout._SpecialistRefresh:
            reason = "specialist_refresh"
            raise
        finally:
            stages = self._quiet_staging_slots()
            hold_steps = macro_rollout.LIFT_HOLD_STEPS
            new_lifts = (self.lift_score.lifted & ~lifted) | (
                (self.lift_score.held >= hold_steps) & (held < hold_steps)
            )
            finite = bool(np.isfinite(logit))
            self.boundary_trace.append(
                {
                    "query": self.queries,
                    "chunk_index": index,
                    "chunk_size": self._chunk_size,
                    "start_step": start,
                    "end_step": self.steps,
                    "logit": logit if finite else None,
                    "cut_reason": reason,
                    "eligible": (
                        finite
                        and self.learned_query_boundaries
                        and reason in ("continue", "learned_boundary")
                    ),
                    "new_supported_lifts": np.flatnonzero(new_lifts).tolist(),
                    "new_stable_slots": np.flatnonzero(stages & ~self._stable_slots).tolist(),
                    "lost_stable_slots": np.flatnonzero(self._stable_slots & ~stages).tolist(),
                }
            )
            self._stable_slots = stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--staged-checkpoint", required=True)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--group", choices=(*FACE_NAMES, "mixed"), required=True)
    parser.add_argument("--seed-offset", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    original = macro_rollout._MacroRollout
    macro_rollout._MacroRollout = TracedRollout
    try:
        report = macro_rollout.evaluate_macro(
            args.checkpoint,
            args.device,
            args.group,
            seeds("validation", args.seed_offset, args.episodes),
            args.max_steps,
            domain=args.domain,
            motions_per_query=6,
            staged_motions_per_query=3,
            staged_checkpoint=args.staged_checkpoint,
            staged_yaw_tolerance_deg=30,
            staged_release_gate="required",
            recover_gripper=True,
            recover_upward_line=True,
        )
    finally:
        macro_rollout._MacroRollout = original
    report["boundary_thresholds"] = list(THRESHOLDS)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([episode["boundary_scores"] for episode in report["episodes"]]))


if __name__ == "__main__":
    main()
