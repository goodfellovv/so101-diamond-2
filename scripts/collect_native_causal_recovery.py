"""Capture settled causal B1 failures, then render verified full recovery suffixes."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from collect_native_down_turn import JAW_RELEASE_RAD, _exact_replay, _native_prefixes
from native_held_release import _read_start, write_json

from so101_diamond import macro_rollout
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import SPLIT_SIZE, SPLIT_START, _create_dataset, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.motion import CartesianLine, JointMove, PoseMove
from so101_diamond.motion_trace import MotionTracing
from so101_diamond.partial_demo import PartialAssemblyExpert, staged_assignments
from so101_diamond.placement_routing import STAGING_CENTERS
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
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import WaypointTracing, traced_labels

SEED_OFFSETS = {"grid": 830_000, "continuous": 840_000}
VALIDATION_OFFSETS = {"grid": 241_000, "continuous": 251_000}
PREFIX_STEPS = 3600
WITNESS_STEPS = 320
STALL_TICKS = 500
FAULT_MAX_AGE = 120
PLACEMENT_RADIUS_M = 0.030
OUTCOME = "spatial_dagger_recovery"
VARIANT = "native_causal_loose_failure"
FAULT_LABEL_VERSION = "executed_jaw_target_v1"


@dataclass
class _Witness:
    start: RecoveryStart
    occupied: dict[int, int]
    fault: dict
    initial_goal_peak: int
    actions: list = field(default_factory=list)
    terminal: np.ndarray | None = None
    terminal_hold: int | None = None
    outcome: str | None = None


class _FailureWatch(macro_rollout._MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = Expert(self.sim)
        self.dofs = np.array([joint.dofadr[0] for joint in self.sim.cube_joints])
        self.attached = np.zeros(CUBE_COUNT, dtype=bool)
        self.settle_ticks = np.zeros((CUBE_COUNT, CUBE_COUNT), dtype=int)
        self.stable = set()
        self.seen = set()
        self.last_progress = 0
        self.fault = None
        self.witness = None
        self.denied = Counter()

    def _measure_staging(self, supported, touched):
        sim = self.sim
        loose = np.array([body in supported and body not in touched for body in sim.cubes])
        speed = sim.data.qvel[self.dofs[:, None] + np.arange(6)]
        loose &= (np.linalg.norm(speed[:, :3], axis=1) <= 0.01) & (
            np.linalg.norm(speed[:, 3:], axis=1) <= 0.25
        )
        matched = loose[:, None] & self._physical_staging(sim.cube_positions)
        self.settle_ticks = np.where(matched, self.settle_ticks + 1, 0)
        self.stable = {
            (int(slot), int(cube))
            for cube, slot in zip(*np.where(self.settle_ticks >= HOLD_STEPS), strict=True)
        }
        if self.stable - self.seen:
            self.last_progress = self.steps
            self.seen.update(self.stable)

    def _measure_fault(self, touched):
        sim = self.sim
        held = self.lift_score.held >= macro_rollout.LIFT_HOLD_STEPS
        contact = np.array([body in touched for body in sim.cubes])
        detached = (self.attached & ~contact).nonzero()[0].tolist()
        self.attached = (held | self.attached) & contact
        if len(detached) != 1:
            return
        cube = detached[0]
        intent = self._detachment_intent()
        if intent == "closed":
            self.fault = dict(kind="drop", step=self.steps, cube=cube)
            return
        if intent == "unknown":
            return
        vacant = [slot for slot in range(CUBE_COUNT) if slot not in dict(self.stable)]
        if vacant:
            distances = np.linalg.norm(
                STAGING_CENTERS[vacant] - sim.cube_positions[cube, :2], axis=1
            )
            nearest = int(distances.argmin())
            if distances[nearest] <= PLACEMENT_RADIUS_M:
                self.fault = dict(
                    kind="failed_placement",
                    step=self.steps,
                    cube=cube,
                    near_slot=vacant[nearest],
                    slot_distance_m=float(distances[nearest]),
                )

    def _detachment_intent(self):
        # Legacy replay audits still use the archived per-tick label definition.
        return "closed" if self.last_command[-1] < JAW_RELEASE_RAD else "open"

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        witness = self.witness
        if witness is not None and witness.outcome is not None and witness.terminal is None:
            return success
        supported, touched = _cube_contacts(self.sim)
        self._measure_staging(supported, touched)
        if witness is None:
            self._measure_fault(touched)
            return success
        cube = witness.fault.get("cube")
        progress = (
            bool(self.stable.difference(witness.occupied.items()))
            if cube is None
            else any(placed == cube for _, placed in self.stable)
        ) or self.peak_goal_cubes > witness.initial_goal_peak
        if witness.outcome is None:
            witness.actions.append(self.last_command.copy())
        if progress:
            witness.outcome = (
                "native_recovered_after_window"
                if witness.terminal is not None
                else ("native_recovered_in_window")
            )
            witness.terminal = None
        elif len(witness.actions) == self.witness_steps and witness.terminal is None:
            witness.outcome = "native_stalled"
            witness.terminal = _integration(self.sim)
            witness.terminal_hold = self.sim._hold
        return success

    def observe(self, renderer=None):
        if self.witness is None:
            self._capture()
        return super().observe(renderer)

    def _capture(self):
        fault = self.fault
        recent = fault is not None and self.steps - fault["step"] <= FAULT_MAX_AGE
        if not recent:
            if self.steps - self.last_progress < STALL_TICKS:
                return
            fault = dict(kind="stall", step=self.last_progress)
        sim = self.sim
        if self.steps + self.witness_steps > self.limit:
            self.denied["no_witness_budget"] += 1
        elif sim.state[-1] < JAW_RELEASE_RAD or sim.data.site("pinch").xpos[2] < self.min_pinch_m:
            self.denied["release_clearance"] += 1
        elif reason := _loose_rejection(sim):
            self.denied[reason] += 1
        else:
            occupied = staged_assignments(self.probe)
            if len(occupied) == CUBE_COUNT or not occupied.items() <= self.stable:
                self.denied["fully_staged_or_unsettled_assignment"] += 1
                return
            if fault.get("cube") in occupied.values():
                self.denied["fault_cube_already_staged"] += 1
                return
            assert self.history is not None and self.motion_history is not None
            start = _snapshot(
                sim,
                self.history,
                self.steps,
                fault["kind"],
                len(occupied),
                occupied_slots=tuple(sorted(occupied)),
                motion_prehistory=self.motion_history.observe(),
            )
            self.witness = _Witness(start, occupied, fault, self.peak_goal_cubes)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is None:
            return None
        witness = self.witness
        report = {"denied_queries": dict(self.denied), "status": "no_gate"}
        if witness is not None:
            report.update(
                physical_fault=witness.fault,
                prefix_steps=witness.start.step,
                staged_cubes=witness.start.staged_count,
                witness_steps=len(witness.actions),
                status=witness.outcome or "short_witness",
            )
            if not result["success"] and witness.terminal is not None:
                self.candidates[self.seed] = witness
        if result["success"]:
            report["status"] = "native_assembly_succeeded"
        result["causal_recovery"] = report
        return result


class _IntentAwareFailureWatch(_FailureWatch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requested_jaw = None
        self.opening_ramp_exclusions = 0
        self.unknown_target_exclusions = 0
        self._execute_motion = self.controller.execute
        self.controller.execute = self._track_executed_target

    def _track_executed_target(self, motion, **options):
        previous = self.requested_jaw
        if isinstance(motion, JointMove):
            self.requested_jaw = motion.target[-1]
        elif isinstance(motion, PoseMove):
            self.requested_jaw = motion.gripper
        elif isinstance(motion, CartesianLine):
            # A Cartesian line holds the jaw at its issued value.
            self.requested_jaw = self.last_command[-1]
        else:
            self.requested_jaw = None
        try:
            return self._execute_motion(motion, **options)
        finally:
            self.requested_jaw = previous

    def _detachment_intent(self):
        if super()._detachment_intent() == "open":
            return "open"
        if self.requested_jaw is None:
            self.unknown_target_exclusions += 1
            return "unknown"
        if self.requested_jaw >= JAW_RELEASE_RAD:
            self.opening_ramp_exclusions += 1
            return "open"
        return "closed"

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["causal_recovery"].update(
                opening_ramp_exclusions=self.opening_ramp_exclusions,
                unknown_target_exclusions=self.unknown_target_exclusions,
            )
        return result


class _PreserveStaging(MotionTracing, WaypointTracing):
    """Use the issued control and guard original placements until compression."""

    def __init__(self, sim, occupied, limit):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.preseated, self.limit = occupied, limit
        self.compressing = False

    def _step(self, action):
        if len(self.action_log) >= self.limit:
            raise ExpertFailure("teacher_exhausted_remaining_b1_ticks")
        super()._step(action)
        if (
            self.preseated
            and not self.compressing
            and _staging_disturbed(self, self.preseated, *_cube_contacts(self.sim))
        ):
            raise ExpertFailure("teacher_disturbed_prior_staging")

    def _compress(self):
        self.compressing = True
        super()._compress()


def _plan(sim, start, occupied):
    _restore(sim, start)
    if reason := _loose_rejection(sim):
        raise ExpertFailure(reason)
    if staged_assignments(Expert(sim)) != occupied:
        raise ExpertFailure("initial_mapping_changed")
    base = PartialAssemblyExpert if occupied else Expert

    class Teacher(_PreserveStaging, base):
        pass

    teacher = Teacher(sim, occupied, PREFIX_STEPS - start.step)
    if not teacher.run() or not sim.succeeded:
        raise ExpertFailure("strict_full_teacher_failed")
    actions, labels = traced_labels(teacher, include_phases=True)
    return RecoveryPlan(actions, labels, _integration(sim), base.__name__, teacher.spans)


def collect(args):
    training = args.split == "train"
    offsets = SEED_OFFSETS if training else VALIDATION_OFFSETS
    offset = offsets[args.domain] if args.seed_offset is None else args.seed_offset
    candidates = seeds(args.split, offset, args.max_attempts)
    started = perf_counter()
    pending, trials = _native_prefixes(
        args, candidates, watch=_IntentAwareFailureWatch, group="mixed"
    )
    native_seconds = perf_counter() - started
    episodes, quotas, available, attempted, rejected = (
        [],
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    with DiamondSim() as sim:
        for trial in trials:
            if (witness := pending.pop(trial["seed"], None)) is None:
                continue
            start = witness.start
            stage_band = ("0", "1-2", "1-2", "3")[start.staged_count]
            stratum = f"{start.event}/{stage_band}"
            available[stratum] += 1
            outcome = trial["causal_recovery"]
            if len(episodes) >= args.episodes or quotas[stratum] >= args.per_stratum_cap:
                outcome["admission"] = "quota_filled"
                continue
            began = perf_counter()
            actions = np.stack(witness.actions)
            _exact_replay(sim, start, actions, witness.terminal)
            if sim._hold != witness.terminal_hold:
                raise RuntimeError(f"Native witness goal hold disagrees for seed {trial['seed']}")
            teacher_evidence, teacher_row = {}, {}
            if training:
                attempted[stratum] += 1
                try:
                    plan = _plan(sim, start, witness.occupied)
                except ExpertFailure as error:
                    reason = str(error).split(":")[0]
                    rejected[reason] += 1
                    outcome.update(
                        admission="teacher_rejected",
                        teacher_reason=reason,
                        teacher_attempt_seconds=perf_counter() - began,
                    )
                    continue
                _exact_replay(sim, start, plan.actions, plan.terminal)
                if not sim.succeeded:
                    raise RuntimeError("Teacher's exact replay missed the strict assembly goal")
                teacher_evidence = {
                    "teacher_actions": plan.actions,
                    "teacher_labels": plan.labels,
                    "teacher_terminal": plan.terminal,
                }
                teacher_row = {
                    "teacher": plan.teacher,
                    "steps": len(plan.actions),
                }
            index = len(episodes)
            snapshot = _write_snapshot(args.root, index, start)
            evidence = f"witnesses/episode-{index:06d}.npz"
            _save(
                args.root / evidence,
                {
                    "native_actions": actions,
                    "native_terminal": witness.terminal,
                    "native_goal_hold": np.asarray(witness.terminal_hold),
                    **teacher_evidence,
                },
            )
            if training:
                teacher_row["correction_seconds"] = perf_counter() - began
            episodes.append(
                {
                    "seed": trial["seed"],
                    "group": trial["group"],
                    "domain": args.domain,
                    "arm_profile": trial["arm_profile"],
                    "event": start.event,
                    "prefix_steps": start.step,
                    "staged_cubes": start.staged_count,
                    "occupied_slots": start.occupied_slots,
                    "occupied": witness.occupied,
                    "physical_fault": witness.fault,
                    "snapshot": snapshot,
                    "witness": evidence,
                    **teacher_row,
                    **({} if training else {"witness_steps": len(actions)}),
                }
            )
            if training:
                outcome.update(
                    admission="exact_teacher_recovery",
                    teacher_attempt_seconds=teacher_row["correction_seconds"],
                )
            else:
                outcome["admission"] = "exact_native_witness"
            quotas[stratum] += 1
    bundle = args.bundle.resolve()
    write_json(
        args.root / "generation.json",
        {
            "outcome": OUTCOME,
            "variant": VARIANT,
            "fault_label_version": FAULT_LABEL_VERSION,
            "drop_exclusions_before_witness": {
                key: sum(trial["causal_recovery"][key] for trial in trials)
                for key in ("opening_ramp_exclusions", "unknown_target_exclusions")
            },
            "split": args.split,
            "domain": args.domain,
            "fixtures_only": True,
            "checkpoint": str(bundle / "q"),
            "bundle": str(bundle),
            "motion_rollout": {
                "reroute": True,
                "refresh_after_redirect": True,
                "max_steps": PREFIX_STEPS,
                "carried_checkpoint": str(args.carried_yaw_checkpoint),
                "slot_feasibility_checkpoint": str(args.slot_feasibility_checkpoint),
                "staged_slots_checkpoint": str(args.staged_slots_checkpoint),
            },
            **(
                {"train_seed_start": candidates.start, "train_seed_stop": candidates.stop}
                if training
                else {
                    "heldout_seed_start": candidates.start,
                    "heldout_seed_stop": candidates.stop,
                    "training_seed_stop_exclusive": SPLIT_START["train"] + SPLIT_SIZE,
                    "teacher_selection": False,
                }
            ),
            "requested_episodes": args.episodes,
            "quota_complete": len(episodes) == args.episodes,
            "per_stratum_cap": args.per_stratum_cap,
            "gate": dict(
                stall_ticks=STALL_TICKS,
                fault_max_age_ticks=FAULT_MAX_AGE,
                stage_settle_ticks=HOLD_STEPS,
                witness_ticks=args.witness_steps,
                min_pinch_height_mm=args.min_pinch_height_mm,
                placement_radius_m=PLACEMENT_RADIUS_M,
            ),
            "native_seconds": native_seconds,
            "total_seconds": perf_counter() - started,
            "native_failed_witnesses": available,
            "teacher_attempted": attempted,
            "teacher_failures": rejected,
            "recorded": quotas,
            "teacher_exact_rate": len(episodes) / attempted.total() if attempted else None,
            "trials": trials,
            "episodes": episodes,
        },
    )


def render(args):
    manifest = args.source.resolve() / "generation.json"
    report = json.loads(manifest.read_text())
    if report["split"] != "train":
        raise ValueError("Only training corrections may be rendered as a dataset")
    rows = report["episodes"]
    seeds_seen = [row["seed"] for row in rows]
    low, high = report["train_seed_start"], report["train_seed_stop"]
    if (
        report["variant"] != VARIANT
        or report["split"] != "train"
        or not report["fixtures_only"]
        or not rows
        or not 0 <= low < high <= SPLIT_SIZE
        or len(set(seeds_seen)) != len(rows)
        or any(not low <= seed < high for seed in seeds_seen)
    ):
        raise ValueError("Expected nonempty disjoint training witnesses")
    begun = perf_counter()
    rendered, plans, contexts, histories = [], [], [], []
    dataset = _create_dataset(
        args.root, f"local/diamond-causal-{report['domain']}", use_videos=True
    )
    with DiamondSim() as sim:
        try:
            for index, row in enumerate(rows):
                start = replace(_read_start(sim, manifest, row), event=row["event"])
                evidence = (manifest.parent / row["witness"]).resolve()
                if not evidence.is_relative_to(manifest.parent):
                    raise ValueError("Witness escapes source directory")
                occupied = {int(slot): cube for slot, cube in row["occupied"].items()}
                plan = _plan(sim, start, occupied)
                with np.load(evidence, allow_pickle=False) as data:
                    _exact_replay(sim, start, data["native_actions"], data["native_terminal"])
                    if (
                        sim._hold != data["native_goal_hold"].item()
                        or not np.array_equal(plan.actions, data["teacher_actions"])
                        or not np.array_equal(plan.labels, data["teacher_labels"])
                        or not np.array_equal(plan.terminal, data["teacher_terminal"])
                    ):
                        raise RuntimeError(f"Archived exact replay differs for seed {row['seed']}")
                snapshot, context = _write_recovery(
                    sim, dataset, args.root, index, start, plan, use_videos=True
                )
                rendered.append({**row, "snapshot": snapshot, "witness": str(evidence)})
                plans.append(plan)
                histories.append(start.motion_prehistory)
                contexts.append(context)
        finally:
            dataset.finalize()
    _write_recovery_sidecars(args.root, rendered, plans, contexts, histories)
    write_json(
        args.root / "generation.json",
        {
            **report,
            "fixtures_only": False,
            "episodes": rendered,
            "source_fixtures": str(manifest.parent),
            "render_seconds": perf_counter() - begun,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("collect", help="save fixture snapshots and commands without video")
    capture.add_argument("bundle", type=Path)
    capture.add_argument("root", type=Path)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        capture.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    capture.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    capture.add_argument("--split", choices=("train", "validation"), default="train")
    capture.add_argument("--seed-offset", type=int)
    capture.add_argument("--max-attempts", type=int, default=16)
    capture.add_argument("--episodes", type=int, default=8)
    capture.add_argument("--per-stratum-cap", type=int, default=3)
    capture.add_argument("--device", default="cuda")
    capture.set_defaults(witness_steps=WITNESS_STEPS, min_pinch_height_mm=40)
    replay = sub.add_parser("render", help="render verified source fixtures as H.264 LeRobot data")
    replay.add_argument("source", type=Path)
    replay.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.root.exists():
        parser.error("Choose a new output directory")
    if args.command == "collect":
        if not 0 < args.episodes <= args.max_attempts or args.per_stratum_cap < 1:
            parser.error("Require valid fixture caps and attempt count")
    target = args.root.absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as scratch:
        args.root = Path(scratch) / "result"
        (collect if args.command == "collect" else render)(args)
        if target.exists():
            raise FileExistsError(target)
        args.root.rename(target)


if __name__ == "__main__":
    main()
