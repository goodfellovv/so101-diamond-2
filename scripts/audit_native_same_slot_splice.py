"""Test one causally matched held release, then resume the frozen native assembly driver."""

import argparse
import gzip
import json
from collections import Counter
from copy import copy
from dataclasses import dataclass, field
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import mujoco
import numpy as np
from carried_yaw_pilot import intended_slot, load_adjustment
from evaluate_seating_repair_pilot import JAW_OPEN, _digest, _PilotRollout, _run_b1
from native_held_release import _held_geometry, write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_placement_demo import _plan_held_release
from so101_diamond.held_placement_eval import (
    MAX_STEPS,
    _cube_contacts,
    _PlacementScore,
    _staging_disturbed,
)
from so101_diamond.learning import SPLIT_SIZE, seeds
from so101_diamond.motion import JointMove, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import RecoveryStart, _integration, _restore, _snapshot
from so101_diamond.scene import CUBE_COUNT, TURN_XY
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, DiamondSim

OFFSETS = {"grid": 896_000, "continuous": 897_000}
HORIZON = 3600
INCUMBENT = "3d4f6f1"
OPEN_TICKS = 40
SETTLE_TICKS = 100
TRAIN_GATE = 12


def _json_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Boundary:
    start: RecoveryStart
    target: np.ndarray
    prediction: np.ndarray
    receipt: dict
    native_controls: list[np.ndarray] = field(default_factory=list)


@dataclass
class Release:
    boundary: Boundary
    first_open: int
    crossing: int | None = None
    stability: int = 0
    settled_slot: int | None = None


class SpliceRollout(_PilotRollout):
    branches = None
    captured = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = Expert(self.sim)
        self.fk = copy(self.controller)
        self.fk.kinematics = mujoco.MjData(self.sim.model)
        self.current = self.release = self.splice = self.end = None
        self.release_counts = Counter()
        self.branch = None if self.branches is None else self.branches[self.seed]

    def _boundary(self, prediction):
        query = self.tape[-1]
        if (
            query["selected"] != "q"
            or not self.adjust_primary
            or self.staged_cadence_step is not None
            or any(
                route is not None and route.started_at is not None
                for route in (self.assembly_recovery_routing, self.late_assembly_routing)
            )
            or self.last_command[-1] >= JAW_OPEN
            or self.limit - self.steps <= MAX_STEPS
        ):
            return None
        try:
            motion = macro.decode_motion(
                prediction[:MOTION_OUTPUT_SIZE],
                self.sim.limits,
                self.limit - self.steps,
                spatial=self.spatial,
            )
        except ValueError:
            return None
        if not isinstance(motion, PoseMove) or motion.gripper < JAW_OPEN:
            return None
        slot = intended_slot(motion.position)
        if slot is None or np.linalg.norm(motion.position[:2] - TURN_XY) <= 0.020:
            return None
        held = np.flatnonzero(self.lift_score.pad_support(self.sim) == 3)
        if len(held) != 1 or not self.lift_score.lifted[held[0]]:
            return None
        cube = int(held[0])
        occupied = _held_geometry(self.sim, self.probe, cube)
        if occupied is None or len(occupied) not in (2, 3) or slot in occupied:
            return None
        start = _snapshot(
            self.sim,
            self.history,
            self.steps,
            "before_native_opening_macro",
            len(occupied),
            occupied_slots=tuple(sorted(occupied)),
            motion_prehistory=self.motion_history.observe(),
        )
        receipt = dict(
            tick=self.steps,
            macro=self.macros,
            query_index=len(self.tape) - 1,
            query=query,
            query_prefix_sha256=_json_hash(self.tape),
            actuators_before=self.controls.hexdigest(),
            integration_sha256=_digest(start.integration),
            goal_hold=start.goal_hold,
            joints_sha256=_digest(start.joint_history),
            motion_sha256=_digest(start.motion_prehistory),
            target_sha256=_digest(self.last_command),
            prediction_sha256=_digest(prediction),
            requested_pinching_m=motion.position.tolist(),
            slot=slot,
            cube=cube,
            occupied=occupied,
        )
        return Boundary(start, self.last_command.copy(), prediction.copy(), receipt)

    def _before_actuator(self, command):
        previous = self.last_command[-1]
        jaw = float(np.clip(command[-1], *self.sim.limits[-1]))
        if self.current is not None and self.release is None and previous < jaw:
            self.release = Release(self.current, self.steps + 1)
            self.release_counts["started_opening"] += 1
        if self.release is None:
            return
        release = self.release
        if release.crossing is None and (
            jaw < previous or self.steps - release.first_open >= OPEN_TICKS
        ):
            self._discard_release("opening_did_not_cross")
        elif previous < JAW_OPEN <= jaw and release.crossing is None:
            endpoint, _, _ = self.fk.forward_pose(np.clip(command, *self.sim.limits.T))
            if (
                self.macros != release.boundary.receipt["macro"]
                or intended_slot(endpoint) != release.boundary.receipt["slot"]
                or np.linalg.norm(endpoint[:2] - TURN_XY) <= 0.020
            ):
                self._discard_release("effective_intent_changed")
            else:
                release.crossing = self.steps + 1
                release.boundary.receipt["issued_pinching_m"] = endpoint.tolist()
        elif jaw < JAW_OPEN <= previous:
            self._discard_release("reclosed_before_stable")

    def _discard_release(self, reason):
        self.release_counts[reason] += 1
        self.release = self.current = None

    def _after_actuator(self):
        release = self.release
        if release is None or release.crossing is None:
            return
        if self.steps - release.crossing >= SETTLE_TICKS:
            self._discard_release("release_stability_timeout")
            return
        receipt = release.boundary.receipt
        supported, touched = _cube_contacts(self.sim)
        if _staging_disturbed(self.probe, receipt["occupied"], supported, touched):
            self._discard_release("native_prior_stage_disturbed")
            return
        cube, intended = receipt["cube"], receipt["slot"]
        body = self.sim.cubes[cube]
        observed_slot = next(
            (slot for slot in range(CUBE_COUNT) if self.probe._staged(cube, slot)), None
        )
        dof = int(self.sim.cube_joints[cube].dofadr[0])
        settled = (
            self.sim.state[-1] >= JAW_OPEN
            and body in supported
            and body not in touched
            and np.linalg.norm(self.sim.data.qvel[dof : dof + 3]) <= 0.04
            and np.linalg.norm(self.sim.data.qvel[dof + 3 : dof + 6]) <= 0.5
        )
        if observed_slot != release.settled_slot:
            release.stability = 0
        release.stability = release.stability + 1 if settled else 0
        release.settled_slot = observed_slot
        if release.stability < HOLD_STEPS:
            return
        if observed_slot == intended:
            self._discard_release("native_same_slot_stable")
            return
        boundary = release.boundary
        if len(boundary.native_controls) != self.steps - boundary.start.step:
            raise RuntimeError(f"Incomplete native opening control tape at seed {self.seed}")
        self.captured[self.seed] = release.boundary
        self.end = dict(
            first_opening_command_tick=release.first_open,
            jaw_crossing_tick=release.crossing,
            stable_first_tick=self.steps - HOLD_STEPS + 1,
            stable_last_tick=self.steps,
            stable_ticks=HOLD_STEPS,
            settled_slot=observed_slot,
            cube_center_m=self.sim.cube_positions[cube].tolist(),
            controls_sha256=_digest(boundary.native_controls),
            integration_sha256=_digest(_integration(self.sim)),
        )
        self._discard_release("native_same_slot_miss")

    def _send(self, command):
        observing = self.branches is None and self.end is None
        if not observing:
            return super()._send(command)
        before = self.steps
        self._before_actuator(command)
        boundary = self.current if self.release is None else self.release.boundary
        try:
            return super()._send(command)
        finally:
            if self.steps != before:
                if boundary is not None:
                    boundary.native_controls.append(self.last_command.copy())
                self._after_actuator()

    def _execute(self, prediction):
        if self.branch is not None and self.macros == self.branch.receipt["macro"]:
            actual = self._boundary(prediction)
            expected = {k: v for k, v in self.branch.receipt.items() if k != "issued_pinching_m"}
            if actual is None or actual.receipt != expected:
                raise RuntimeError(f"Native boundary diverged at seed {self.seed}")
            return self._execute_splice(actual)
        if self.branches is not None or self.end is not None or self.release is not None:
            return super()._execute(prediction)
        self.current = self._boundary(prediction)
        try:
            return super()._execute(prediction)
        finally:
            self.current = None

    def _execute_splice(self, boundary):
        try:
            plan = _certify(self.sim, boundary)
        except ExpertFailure as error:
            self.splice = {"status": "teacher_rejected", "reason": str(error).split(":", 1)[0]}
            return super()._execute(boundary.prediction)
        self.splice = {"status": "teacher_interrupted", "teacher_ticks": len(plan.actions)}
        for span in plan.spans:
            for command in plan.actions[span.start : span.stop]:
                self._send(command)
            motion = span.motion
            if isinstance(motion, JointMove):
                pose = self.fk.forward_pose(self.last_command)
                motion = PoseMove(*pose, span.steps, motion.settle)
            self.motion_history.append(motion)
        if not np.array_equal(_integration(self.sim), plan.terminal):
            raise RuntimeError(f"Live actuator replay differs from certificate at seed {self.seed}")
        self.controller.target = self.last_command.astype(float)
        self.splice.update(
            status="awaiting_native_query",
            end_tick=self.steps,
            end_integration_sha256=_digest(plan.terminal),
            end_actuator_sha256=self.controls.hexdigest(),
            end_motion_sha256=_digest(self.motion_history.observe()),
            end_joints_sha256=_digest(self.history.samples()),
            strict_staged_cube=boundary.receipt["cube"],
            strict_staged_slot=boundary.receipt["slot"],
            strict_staged_min_ticks=HOLD_STEPS,
        )
        self.captured[self.seed] = plan
        raise macro._SpecialistRefresh

    def run_predictions(self, predictions):
        if self.splice is not None and self.splice["status"] == "awaiting_native_query":
            query = self.tape[-1]
            called = {call["actor"] for call in query["calls"]}
            if (
                query["tick"] != self.splice["end_tick"]
                or query["actuators_before"] != self.splice["end_actuator_sha256"]
                or not {"q", query["selected"]} <= called
            ):
                raise RuntimeError(f"Frozen continuation did not resume at seed {self.seed}")
            self.splice.update(status="native_resumed", first_native_query=query)
        result = super().run_predictions(predictions)
        if result is not None:
            result["same_slot_pilot"] = dict(
                native_miss=self.end,
                release_counts=dict(self.release_counts),
                splice=self.splice,
            )
        return result


def _certify(live, boundary):
    row = boundary.receipt
    occupied, cube, slot = row["occupied"], row["cube"], row["slot"]
    with DiamondSim(model=live.model) as sandbox:
        sandbox.layout = live.layout
        _restore(sandbox, boundary.start)
        plan = _plan_held_release(sandbox, boundary.target, cube, slot, occupied)
        if not 0 < len(plan.actions) <= MAX_STEPS:
            raise ExpertFailure("teacher_tick_limit")
        _restore(sandbox, boundary.start)
        probe = Expert(sandbox)
        score = _PlacementScore(probe, cube, occupied)
        stop = 0
        for span in plan.spans:
            if span.start != stop or span.stop - span.start != span.steps + span.motion.settle:
                raise ExpertFailure("partial_teacher_motion")
            stop = span.stop
        if stop != len(plan.actions):
            raise ExpertFailure("incomplete_teacher_motion_tape")
        for action in plan.actions:
            if sandbox.step(np.clip(action, *sandbox.limits.T)):
                raise ExpertFailure("teacher_reached_full_assembly_without_native_continuation")
            score.observe()
        if (
            score.disturbed
            or score.hold < HOLD_STEPS
            or score.slot != slot
            or staged_assignments(probe) != occupied | {slot: cube}
            or not np.array_equal(_integration(sandbox), plan.terminal)
        ):
            raise ExpertFailure("teacher_replay_did_not_certify_same_slot")
    return plan


def _seed_families(value, seed_context=False):
    if isinstance(value, dict):
        for key, item in value.items():
            context = key in {"seed", "seeds", "source_seed", "source_seeds"} or "seed_famil" in key
            if context and isinstance(item, dict):
                yield from _seed_families(list(item), True)
            yield from _seed_families(item, context)
    elif isinstance(value, list):
        for item in value:
            yield from _seed_families(item, seed_context)
    elif seed_context and not isinstance(value, bool):
        if isinstance(value, int) or isinstance(value, str) and value.isdecimal():
            yield int(value) % SPLIT_SIZE


def _check_seed_exclusions(paths):
    prospective = {seed for offset in OFFSETS.values() for seed in range(offset, offset + 48)}
    all_families, receipts = set(), []
    for path in paths:
        raw = path.read_bytes()
        value = json.loads(raw)
        found = set(_seed_families(value, isinstance(value, list)))
        if not found:
            raise ValueError(f"No seed families recognized in {path}")
        if overlap := sorted(found & prospective):
            raise ValueError(f"Locked train families overlap {path}: {overlap}")
        all_families.update(found)
        receipts.append(
            dict(path=str(path.resolve()), sha256=sha256(raw).hexdigest(), count=len(found))
        )
    return dict(unique_excluded_families=len(all_families), manifests=receipts)


def _run_wave(args, factory, families, rollout_class):
    cohort = seeds("train", args.seed_offset, args.episodes)
    if list(cohort) == families:
        return _run_b1(args, factory, None, None, rollout_class=rollout_class)["episodes"]
    rows = []
    for slot in range(len(FACE_NAMES)):
        selected = [seed for seed in families if cohort.index(seed) % len(FACE_NAMES) == slot]
        if selected:
            report = _run_b1(
                args, factory, None, None, rollout_class=rollout_class, probe_seeds=selected
            )
            rows.extend(report["episodes"])
    return sorted(rows, key=lambda row: row["seed"])


def _native_result(row):
    return {key: value for key, value in row.items() if key != "same_slot_pilot"}


def _eligible(row):
    return (
        not row["success"]
        and row["steps"] == HORIZON
        and row["cubes_lifted"] == CUBE_COUNT
        and row["peak_cubes_in_staging_tolerance"] in (2, 3)
    )


def _save_pair(root, seed, boundary, plan):
    start = boundary.start
    path = root / f"{seed}.npz"
    teacher = (
        {}
        if plan is None
        else dict(
            teacher_actions=plan.actions,
            teacher_labels=plan.labels,
            teacher_terminal=plan.terminal,
        )
    )
    np.savez_compressed(
        path,
        integration=start.integration,
        goal_hold=start.goal_hold,
        joint_history=start.joint_history,
        motion_prehistory=start.motion_prehistory,
        issued_target=boundary.target,
        frozen_prediction=boundary.prediction,
        native_open_and_settle_actions=np.asarray(boundary.native_controls),
        **teacher,
    )
    spans = []
    for span in () if plan is None else plan.spans:
        motion = span.motion
        geometry = (
            dict(target=motion.target.tolist())
            if isinstance(motion, JointMove)
            else dict(
                position=motion.position.tolist(), frame=motion.frame.tolist(), speed=motion.speed
            )
        )
        spans.append(
            dict(
                start=span.start,
                stop=span.stop,
                steps=span.steps,
                kind=type(motion).__name__,
                settle=motion.settle,
                **geometry,
            )
        )
    return dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(), spans=spans)


def _verify_branch(native, tested, boundary):
    if any(tested[key] != native[key] for key in ("seed", "domain", "group", "arm_profile")):
        raise RuntimeError(f"Initial layout identity differs at seed {native['seed']}")
    splice = tested["same_slot_pilot"]["splice"]
    if splice is None:
        raise RuntimeError(f"No registered intervention at seed {native['seed']}")
    if splice["status"] == "teacher_rejected" and _native_result(tested) != _native_result(native):
        raise RuntimeError(f"Rejected teacher changed the native rollout at seed {native['seed']}")
    index = boundary.receipt["query_index"] + 1
    old, new = (row["repair_pilot"]["queries"][:index] for row in (native, tested))
    if old != new or _json_hash(old) != boundary.receipt["query_prefix_sha256"]:
        raise RuntimeError(f"Frozen query prefix differs at seed {native['seed']}")
    miss = native["same_slot_pilot"]["native_miss"]
    if _digest(boundary.native_controls) != miss["controls_sha256"]:
        raise RuntimeError(f"Original opening control tape differs at seed {native['seed']}")
    return splice["status"] == "native_resumed" and tested["success"] and tested["steps"] <= HORIZON


def _evaluate(args, root, exclusions):
    factory, inputs = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    offset = args.seed_offset
    start, end = (0, 32) if args.wave == "initial" else (32, 48)
    families = list(range(offset + start, offset + end))
    reference = _run_b1(args, factory, None, None, probe_seeds=families[:1])["episodes"][0]
    boundaries, plans = {}, {}

    class Discovery(SpliceRollout):
        captured = boundaries

    class Counterfactual(SpliceRollout):
        captured = plans

    parity = dict(seed=reference["seed"], state="verified")
    native = _run_wave(args, factory, families[:1] if args.parity_only else families, Discovery)
    if _native_result(native[0]) != reference:
        raise RuntimeError(f"Stock off path diverged at seed {reference['seed']}")
    parity.update(
        actuator_sha256=reference["repair_pilot"]["actuator_sha256"],
        query_sha256=_json_hash(reference["repair_pilot"]["queries"]),
    )
    Counterfactual.branches = {
        row["seed"]: boundaries[row["seed"]]
        for row in native
        if _eligible(row) and row["seed"] in boundaries and not args.parity_only
    }
    compared = _run_wave(args, factory, sorted(Counterfactual.branches), Counterfactual)
    counterfactual = {row["seed"]: row for row in compared}
    accepted, cases, statuses = Counter(), [], Counter()
    for row in native:
        seed = row["seed"]
        info = row["same_slot_pilot"]
        case = {key: row[key] for key in ("seed", "group", "arm_profile")}
        case.update(
            native_success=row["success"],
            native_steps=row["steps"],
            native_lifted=row["cubes_lifted"],
            native_peak_staged=row["peak_cubes_in_staging_tolerance"],
            native_discovery=info,
            admitted=False,
        )
        status = "outside_failure_stratum" if not _eligible(row) else "no_confirmed_same_slot_miss"
        if tested := counterfactual.get(seed):
            boundary = boundaries[seed]
            admitted = _verify_branch(row, tested, boundary)
            status = tested["same_slot_pilot"]["splice"]["status"]
            if admitted:
                status = "admitted"
            elif status == "native_resumed":
                status = "native_continuation_failed"
            case.update(
                boundary=boundary.receipt,
                admitted=admitted,
                counterfactual_steps=tested["steps"],
                counterfactual_success=tested["success"],
                counterfactual=tested["same_slot_pilot"]["splice"],
            )
            case["witness"] = _save_pair(root, seed, boundary, plans.get(seed))
            if admitted:
                accepted[str(boundary.start.staged_count)] += 1
        statuses[status] += 1
        cases.append(case | {"status": status})
    with gzip.open(root / "native-and-counterfactual.json.gz", "wt") as stream:
        json.dump({"native": native, "counterfactual": compared}, stream, separators=(",", ":"))
    write_json(
        root / "report.json",
        dict(
            experiment="native_same_slot_causal_admission",
            incumbent_source=INCUMBENT,
            domain=args.domain,
            wave=args.wave,
            split="train",
            horizon=HORIZON,
            teacher_limit=MAX_STEPS,
            gate=TRAIN_GATE,
            eligible_as_act_success=False,
            parity_only=args.parity_only,
            seed_exclusions=exclusions,
            arms_and_faces={
                f"{face}/{arm}": value
                for (face, arm), value in sorted(
                    Counter((row["group"], row["arm_profile"]) for row in native).items()
                )
            },
            observers=inputs,
            bundle=str(args.bundle.resolve()),
            parity=parity,
            native_trials=len(native),
            native_failure_stratum=sum(_eligible(row) for row in native),
            admitted=sum(accepted.values()),
            admitted_by_initial_staged=dict(accepted),
            status_counts=dict(statuses),
            cases=cases,
        ),
    )


def _gate(roots):
    counts, stages, waves = Counter(), Counter(), set()
    incumbent = None
    for root in roots:
        report = json.loads((root / "report.json").read_text())
        identity = (report["incumbent_source"], report["bundle"], report["observers"])
        if incumbent is None:
            incumbent = identity
        domain, wave = report["domain"], report["wave"]
        first, last = (0, 32) if wave == "initial" else (32, 48)
        admitted = sum(case["admitted"] for case in report["cases"])
        if (
            report["experiment"] != "native_same_slot_causal_admission"
            or incumbent != identity
            or report["admitted"] != admitted
            or sum(report["admitted_by_initial_staged"].values()) != admitted
            or report["parity_only"]
            or report["parity"]["state"] != "verified"
            or (domain, wave) in waves
            or [item["seed"] for item in report["cases"]]
            != list(range(OFFSETS[domain] + first, OFFSETS[domain] + last))
        ):
            raise ValueError(f"Incomplete or duplicate locked cohort in {root}")
        waves.add((domain, wave))
        counts[domain] += report["admitted"]
        stages.update(report["admitted_by_initial_staged"])
    if any((domain, "initial") not in waves for domain in OFFSETS):
        raise ValueError("Both initial domains are required")
    print(
        json.dumps(
            dict(
                ready=sum(counts.values()) >= TRAIN_GATE
                and all(counts.values())
                and all(stages[str(stage)] for stage in (2, 3)),
                admitted_by_domain=dict(counts),
                admitted_by_initial_staged=dict(stages),
                train_gate=TRAIN_GATE,
                eligible_as_act_success=False,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("bundle", type=Path)
    evaluate.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    evaluate.add_argument("--wave", choices=("initial", "extension"), default="initial")
    evaluate.add_argument("--exclude-seeds-from", type=Path, action="append", required=True)
    evaluate.add_argument("--parity-only", action="store_true")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--output", type=Path, required=True)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        evaluate.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "gate":
        return _gate(args.roots)
    if args.output.exists():
        parser.error("Choose an unused output folder")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=32 if args.wave == "initial" else 48,
        mode="off",
        stock_compression="off",
        task="repair",
        compress_after_stage_three=False,
        protect_staged_grasps=False,
        audit_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    exclusions = _check_seed_exclusions(args.exclude_seeds_from)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Each domain has one lane, including when both waves are queued from different checkouts.
    lane = Path(gettempdir()) / f"so101-native-same-slot-{args.domain}.lock"
    with lane.open("a") as lock, TemporaryDirectory(dir=args.output.parent) as temporary:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error(f"A {args.domain} same-slot worker already holds the domain lane")
        root = Path(temporary) / "result"
        root.mkdir()
        _evaluate(args, root, exclusions)
        root.rename(args.output)


if __name__ == "__main__":
    main()
