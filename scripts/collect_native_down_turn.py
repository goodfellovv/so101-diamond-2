"""Collect exact second-quarter corrections from failed native B1 blue-down starts."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from carried_yaw_pilot import load_adjustment
from evaluate_slot_reroute import AssemblyReroute
from native_held_release import write_json

from so101_diamond import macro_rollout
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.held_turn_demo import _released_at_turn, _TurnTeacher, _verify_end
from so101_diamond.learning import _create_dataset, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    RecoveryPlan,
    RecoveryStart,
    _integration,
    _loose_rejection,
    _restore,
    _snapshot,
    _write_recovery,
    _write_recovery_sidecars,
    _write_snapshot,
)
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import HEIGHT_TOLERANCE, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, traced_labels

SEED_OFFSETS = {"grid": 718_000, "continuous": 728_000}
LIFT_TICKS = macro_rollout.LIFT_HOLD_STEPS
JAW_RELEASE_RAD = macro_rollout.STAGED_RELEASE_MIN_JAW_RAD
EVENT = "native_second_quarter_failure"


def _released(sim, cube, supported, touched):
    dof = int(sim.cube_joints[cube].dofadr[0])
    velocity = sim.data.qvel[dof : dof + 6]
    return (
        sim.cubes[cube] in supported
        and sim.cubes[cube] not in touched
        and abs(sim.cube_positions[cube, 2] - HALF_CUBE) <= HEIGHT_TOLERANCE
        and np.linalg.norm(velocity[:3]) <= 0.01
        and np.linalg.norm(velocity[3:]) <= 0.25
    )


@dataclass
class _Witness:
    start: RecoveryStart
    cube: int
    occupied: dict[int, int]
    actions: list = field(default_factory=list)
    terminal: np.ndarray | None = None
    terminal_hold: int | None = None
    outcome: str | None = None
    second_lift: bool = False


class _TurnWatch(macro_rollout._MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = Expert(self.sim)
        self.initial_down = self.sim.cube_rotations.as_matrix()[:, 2, 2] <= -0.96
        self.down_lifted = np.zeros(CUBE_COUNT, dtype=bool)
        self.side_ticks = np.zeros(CUBE_COUNT, dtype=int)
        self.upright_ticks = np.zeros(CUBE_COUNT, dtype=int)
        self.turned = np.zeros(CUBE_COUNT, dtype=bool)
        self.saw_side_release = False
        self.gate_rejections = Counter()
        self.witness = None

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        witness = self.witness
        if witness is not None and witness.outcome is not None and witness.terminal is None:
            return success
        sim = self.sim
        blue_z = sim.cube_rotations.as_matrix()[:, 2, 2]
        self.down_lifted |= (
            self.initial_down & (self.lift_score.held >= LIFT_TICKS) & (blue_z <= -0.96)
        )
        if not self.down_lifted.any():
            return success
        contacts = _cube_contacts(sim)
        cubes = self.down_lifted.nonzero()[0] if witness is None else (witness.cube,)
        for cube in cubes:
            upright = blue_z[cube] >= 0.96 and (
                self.lift_score.held[cube] > 0 or _released(sim, cube, *contacts)
            )
            self.upright_ticks[cube] = self.upright_ticks[cube] + 1 if upright else 0
            self.turned[cube] |= self.upright_ticks[cube] >= LIFT_TICKS
            if witness is None:
                side = abs(blue_z[cube]) <= 0.15 and _released_at_turn(sim, cube, *contacts)
                self.side_ticks[cube] = self.side_ticks[cube] + 1 if side else 0
        self.saw_side_release |= bool(np.any(self.side_ticks >= LIFT_TICKS))
        if witness is not None:
            if witness.outcome is not None:
                if self.turned[witness.cube]:
                    witness.outcome = "upright_after_deadline"
                    witness.terminal = None
                return success
            witness.actions.append(self.last_command.copy())
            witness.second_lift |= bool(self.lift_score.held[witness.cube] >= LIFT_TICKS)
            if self.turned[witness.cube]:
                witness.outcome = "upright_before_deadline"
            elif _staging_disturbed(self.probe, witness.occupied, *contacts):
                witness.outcome = "prior_staging_disturbed"
            elif len(witness.actions) == self.witness_steps:
                witness.outcome = (
                    "second_lift_without_upright" if witness.second_lift else "no_second_lift"
                )
                witness.terminal = _integration(sim)
                witness.terminal_hold = sim._hold
        return success

    def observe(self, renderer=None):
        choices = (self.down_lifted & ~self.turned & (self.side_ticks >= LIFT_TICKS)).nonzero()[0]
        if self.witness is None and len(choices):
            self._capture(choices)
        return super().observe(renderer)

    def _capture(self, choices):
        sim = self.sim
        if sim.state[-1] < JAW_RELEASE_RAD or sim.data.site("pinch").xpos[2] < self.min_pinch_m:
            self.gate_rejections["release_clearance"] += 1
            return
        if reason := _loose_rejection(sim):
            self.gate_rejections[reason] += 1
            return
        if len(choices) != 1:
            self.gate_rejections["ambiguous_side_cube"] += 1
            return
        occupied = staged_assignments(self.probe)
        if len(occupied) > 2:
            self.gate_rejections["three_or_more_staged"] += 1
            return
        assert self.history is not None and self.motion_history is not None
        start = _snapshot(
            sim,
            self.history,
            self.steps,
            EVENT,
            len(occupied),
            occupied_slots=tuple(sorted(occupied)),
            motion_prehistory=self.motion_history.observe(),
        )
        self.witness = _Witness(start, int(choices[0]), occupied)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is None:
            return None
        witness = self.witness
        trace = {
            "initial_down_cubes": self.initial_down.nonzero()[0].tolist(),
            "lifted_down_cubes": self.down_lifted.nonzero()[0].tolist(),
            "saw_side_release": self.saw_side_release,
            "gate_rejections": dict(self.gate_rejections),
            "witness_outcome": (
                "no_gate" if witness is None else witness.outcome or "short_witness"
            ),
        }
        if witness is not None:
            trace.update(
                prefix_steps=witness.start.step,
                turn_cube=witness.cube,
                staged_cubes=witness.start.staged_count,
                witness_steps=len(witness.actions),
            )
            if not result["success"] and witness.terminal is not None:
                self.candidates[self.seed] = witness
        result["down_turn_probe"] = trace
        return result


def _native_prefixes(args, candidates, *, watch=_TurnWatch, group="blue_down"):
    bundle = args.bundle.resolve()
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    pending = {}

    class Watch(watch):
        witness_steps = args.witness_steps
        min_pinch_m = args.min_pinch_height_mm / 1000
        candidates = pending

    with patch.object(macro_rollout, "_MacroRollout", Watch):
        result = macro_rollout.evaluate_macro(
            str(bundle / "q"),
            args.device,
            group,
            candidates,
            3600,
            domain=args.domain,
            batch_size=1,
            motions_per_query=6,
            staged_checkpoint=str(bundle / "compression"),
            staged_motions_per_query=3,
            staged_yaw_tolerance_deg=30,
            staged_release_gate="required",
            recover_gripper=True,
            recover_upward_line=True,
            assembly_recovery_checkpoint=str(bundle / "recovery"),
            assembly_recovery_motions_per_query=3,
            assembly_recovery_before_first_stage=True,
            late_assembly_checkpoint=str(bundle / "final-correction"),
            late_assembly_motions_per_query=3,
            primary_adjustment_factory=lambda: AssemblyReroute(
                factory, refresh_after_redirect=True
            ),
        )
    return pending, result["episodes"]


def _teacher_plan(sim, witness):
    start = witness.start
    _restore(sim, start)
    cube = witness.cube
    rotation = sim.cube_rotations.as_matrix()[cube]
    if (
        abs(rotation[2, 2]) > 0.15
        or not _released_at_turn(sim, cube, *_cube_contacts(sim))
        or _loose_rejection(sim) is not None
        or staged_assignments(Expert(sim)) != witness.occupied
    ):
        raise ExpertFailure("second_turn_start_not_released_on_side")
    teacher = _TurnTeacher(
        SimpleNamespace(sim=sim, target=sim.data.ctrl[sim.actions]),
        cube,
        witness.occupied,
    )
    teacher._label_phase(TaskPhase.TURN, cube, teacher._quarter_turn, cube, rotation)
    if teacher.hold < HOLD_STEPS:
        teacher._label_phase(
            TaskPhase.TURN,
            cube,
            teacher._move,
            teacher.target,
            HOLD_STEPS - teacher.hold,
        )
    if teacher.hold < HOLD_STEPS:
        raise ExpertFailure("second_turn_not_settled_blue_up")
    actions, labels = traced_labels(teacher, include_phases=True)
    return RecoveryPlan(actions, labels, _integration(sim), type(teacher).__name__, teacher.spans)


def _exact_replay(sim, start, actions, terminal):
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError("The native snapshot is not exact")
    for action in actions:
        sim.step(action)
    if not np.array_equal(_integration(sim), terminal):
        raise RuntimeError("Recorded turn controls did not replay exactly")


def _record(args, pending, trials):
    dataset = None
    episodes, plans, histories, contexts = [], [], [], []
    quotas, teacher_attempted, rejected = Counter(), Counter(), Counter()
    candidate_strata = Counter(witness.start.staged_count for witness in pending.values())
    with DiamondSim() as sim:
        try:
            for trial in trials:
                if (witness := pending.pop(trial["seed"], None)) is None:
                    continue
                staged = witness.start.staged_count
                note = trial["down_turn_probe"]
                if len(episodes) >= args.episodes or quotas[staged] >= args.per_staged_cap:
                    note["admission"] = "quota_filled"
                    continue
                native_actions = np.stack(witness.actions)
                _exact_replay(sim, witness.start, native_actions, witness.terminal)
                if sim._hold != witness.terminal_hold:
                    raise RuntimeError("Native witness goal history differs after replay")
                teacher_attempted[staged] += 1
                try:
                    plan = _teacher_plan(sim, witness)
                except ExpertFailure as error:
                    reason = str(error).split(":")[0]
                    rejected[reason] += 1
                    note.update(admission="teacher_rejected", teacher_reason=reason)
                    continue
                index = len(episodes)
                verify = partial(_verify_end, cube=witness.cube, occupied=witness.occupied)
                if args.fixtures_only:
                    _exact_replay(sim, witness.start, plan.actions, plan.terminal)
                    if not verify(sim):
                        raise RuntimeError("Second turn failed strict terminal verification")
                    snapshot = _write_snapshot(args.root, index, witness.start)
                else:
                    if dataset is None:
                        dataset = _create_dataset(
                            args.root, f"local/diamond-native-turn-{args.domain}"
                        )
                    snapshot, context = _write_recovery(
                        sim, dataset, args.root, index, witness.start, plan, verify=verify
                    )
                    plans.append(plan)
                    contexts.append(context)
                    histories.append(witness.start.motion_prehistory)
                evidence = f"witnesses/episode-{index:06d}.npz"
                _save(
                    args.root / evidence,
                    {
                        "native_actions": native_actions,
                        "native_terminal": witness.terminal,
                        "native_goal_hold": np.asarray(witness.terminal_hold),
                        "teacher_actions": plan.actions,
                        "teacher_labels": plan.labels,
                        "teacher_terminal": plan.terminal,
                    },
                )
                episodes.append(
                    {
                        "seed": trial["seed"],
                        "group": "blue_down",
                        "domain": args.domain,
                        "arm_profile": trial["arm_profile"],
                        "event": EVENT,
                        "staged_cubes": staged,
                        "occupied_slots": witness.start.occupied_slots,
                        "occupied": witness.occupied,
                        "turn_cube": witness.cube,
                        "prefix_steps": witness.start.step,
                        "steps": len(plan.actions),
                        "snapshot": snapshot,
                        "witness": evidence,
                        "witness_outcome": witness.outcome,
                    }
                )
                note["admission"] = "exact_teacher_recovery"
                quotas[staged] += 1
        finally:
            if dataset is not None:
                dataset.finalize()
    if plans:
        _write_recovery_sidecars(args.root, episodes, plans, contexts, histories)
    attempts = teacher_attempted.total()
    return episodes, dict(
        native_failed_witnesses=candidate_strata,
        teacher_attempted=teacher_attempted,
        recorded=quotas,
        teacher_exact_rate=len(episodes) / attempts if attempts else None,
        teacher_failures=rejected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    parser.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=32)
    parser.add_argument("--per-staged-cap", type=int, default=4)
    parser.add_argument("--witness-steps", type=int, default=320)
    parser.add_argument("--min-pinch-height-mm", type=float, default=40)
    parser.add_argument("--fixtures-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.root.exists() or not (
        0 < args.episodes <= args.max_attempts
        and args.per_staged_cap > 0
        and 0 < args.witness_steps < 3600
        and 0 <= args.min_pinch_height_mm < float("inf")
    ):
        parser.error("Require a new output root, valid quotas, witness duration and pinch height")
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    candidates = seeds("train", offset, args.max_attempts)
    pending, trials = _native_prefixes(args, candidates)
    episodes, counts = _record(args, pending, trials)
    write_json(
        args.root / "generation.json",
        {
            "outcome": "native_second_quarter_failure",
            "split": "train",
            "domain": args.domain,
            "bundle": str(args.bundle.resolve()),
            "checkpoint": str(args.bundle.resolve() / "q"),
            "carried_yaw_checkpoint": str(args.carried_yaw_checkpoint),
            "slot_feasibility_checkpoint": str(args.slot_feasibility_checkpoint),
            "staged_slots_checkpoint": str(args.staged_slots_checkpoint),
            "refresh_after_redirect": True,
            "requested_episodes": args.episodes,
            "quota_complete": len(episodes) == args.episodes,
            "train_seed_start": candidates.start,
            "train_seed_stop": candidates.stop,
            "fixtures_only": args.fixtures_only,
            "per_staged_cap": args.per_staged_cap,
            "witness_steps": args.witness_steps,
            "min_pinch_height_mm": args.min_pinch_height_mm,
            "stage_settle_ticks": HOLD_STEPS,
            "gate_settle_ticks": LIFT_TICKS,
            "witness_outcomes": dict(
                Counter(trial["down_turn_probe"]["witness_outcome"] for trial in trials)
            ),
            "counts": counts,
            "trials": trials,
            "episodes": episodes,
        },
    )


if __name__ == "__main__":
    main()
