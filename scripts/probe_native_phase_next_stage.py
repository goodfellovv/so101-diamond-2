"""Diagnose one same-state 640-tick Phase006k primary window after a stable native staging stage."""

import argparse
import json
from collections import Counter
from copy import copy
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import mujoco
import numpy as np
from audit_paired_native_success import EPISODES, HORIZON, OFFSETS, _digest_file
from carried_yaw_pilot import intended_slot, load_adjustment
from evaluate_seating_repair_pilot import JAW_OPEN, _digest, _Gate, _PilotRollout, _run_b1
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.held_orientation import STATE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.learning import SPLIT_SIZE, _load_act
from so101_diamond.motion import CartesianLine, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.recovery import _integration
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS

WINDOW = 640
CLEAR_HEIGHT_M = 0.055
OPTICAL_STAGED = 0.75
OPTICAL_HELD_MAX = 0.20
STAGING_SEEDS = {
    "grid": {2: (886030, 886008, 886033, 886011), 3: (886009, 886010, 886035, 886013)},
    "continuous": {2: (887021, 887031, 887017, 887024), 3: (887015, 887001, 887008, 887033)},
}
REPORT_SHA = {
    "grid": "f3728211da68629ba2b653e63d99e66a095eb7eba014c6e46f7ba2045cd66f2a",
    "continuous": "f99f37f31b9827bce838b5f2bb0813789c39548ac119c877e9cfc7604af26e73",
}


class _PhaseDeadline(macro._SpecialistRefresh):
    """Discard unfinished Phase006k commands at the absolute limit."""


def _json_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def _cohort(report_path, train_path, domain):
    report = json.loads(report_path.read_text())
    if (
        _digest_file(report_path) != REPORT_SHA[domain]
        or report["split"] != "train"
        or report["domain"] != domain
        or report["source"] != "3d4f6f1"
        or not report["staged_grasp_recovery"]
    ):
        raise ValueError("Expected the sealed training-only paired96 domain report")
    training = json.loads(train_path.read_text())
    if not training or any(
        type(seed) is not int or not 0 <= seed < SPLIT_SIZE for seed in training
    ):
        raise ValueError("Expected the Phase006k physical training-family list")
    rows = {row["seed"]: row for row in report["rows"]}
    chosen = {}
    for stage, families in STAGING_SEEDS[domain].items():
        for seed in families:
            row = rows[seed]
            q = row["q"]
            if (
                seed in training
                or row["admitted"]
                or row["q_preservation"]
                or row["p108"]["success"]
                or q["success"]
                or q["cubes_lifted"] != 4
                or q["peak_cubes_in_staging_tolerance"] != stage
                or q["steps"] != HORIZON
            ):
                raise ValueError(f"Sealed failure family {seed} no longer qualifies")
            chosen[seed] = row
    return chosen, report["actors"]


class Canary(_PilotRollout):
    targets = None
    expected = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.slots = ()
        self.slot_hold = 0
        self.marker = self.window = None
        self.phase_query = False
        self.optical = []
        self.openings = []
        self.current_open = None
        self.last_repeat = 0
        self.fk = copy(self.controller)
        self.fk.kinematics = mujoco.MjData(self.sim.model)

    def _seated(self):
        supported, touched = _cube_contacts(self.sim)
        possible = self._physical_staging(self.sim.cube_positions)
        for cube, joint in enumerate(self.sim.cube_joints):
            dof = int(joint.dofadr[0])
            velocity = self.sim.data.qvel[dof : dof + 6]
            if (
                self.sim.cubes[cube] not in supported
                or self.sim.cubes[cube] in touched
                or np.linalg.norm(velocity[:3]) > 0.01
                or np.linalg.norm(velocity[3:]) > 0.25
            ):
                possible[cube] = False
        return tuple(
            sorted((int(slot), int(cube)) for cube, slot in zip(*np.nonzero(possible), strict=True))
        )

    def _scan(self):
        if self.window is not None and (
            self.steps > self.window["deadline"] or self.window["stop"]
        ):
            return
        slots = self._seated()
        self.slot_hold = self.slot_hold + 1 if slots == self.slots else 1
        self.slots = slots
        if self.window is None:
            return
        window = self.window
        prior = {tuple(pair) for pair in self.marker["slots"]}
        retained = prior <= set(slots)
        window["absent_ticks"] = 0 if retained else window["absent_ticks"] + 1
        if window["absent_ticks"] == HOLD_STEPS and window["first_retention_loss"] is None:
            window["first_retention_loss"] = self.steps - HOLD_STEPS + 1
            window["retention_lost_assignments"] = sorted(prior - set(slots))
        if retained and len(slots) > len(prior) and self.slot_hold == HOLD_STEPS:
            if window["first_commitment"] is None:
                window["first_commitment"] = dict(
                    tick=self.steps, slots=slots, gained=sorted(set(slots) - prior)
                )
        if window["first_blue_up_hold"] is None:
            original = {cube for _, cube in prior}
            for cube in np.flatnonzero(self.lift_score.held >= macro.LIFT_HOLD_STEPS):
                if cube not in original and self.sim.cube_rotations[cube].as_matrix()[2, 2] >= 0.96:
                    window["first_blue_up_hold"] = dict(tick=self.steps, cube=int(cube))
                    break

    def _send(self, command):
        if self.phase_query and self.steps >= self.window["deadline"]:
            raise _PhaseDeadline
        previous = self.last_command
        tick = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps != tick:
                if self.phase_query:
                    self.window["phase_actuator_ticks"] += 1
                self.last_repeat = (
                    self.last_repeat + 1 if np.array_equal(previous, self.last_command) else 0
                )
                if (
                    self.current_open is not None
                    and previous[-1] < JAW_OPEN <= self.last_command[-1]
                ):
                    position, _, _ = self.fk.forward_pose(self.last_command)
                    self.current_open.update(
                        issued_tick=self.steps,
                        issued_slot=intended_slot(position),
                        issued_endpoint_m=position.tolist(),
                    )
                    self.openings.append(self.current_open)
                    self.current_open = None
                self._scan()

    def _execute(self, prediction):
        if self.phase_query and self.steps >= self.window["deadline"]:
            raise _PhaseDeadline
        if self.window is None or self.steps >= self.window["deadline"] or self.window["stop"]:
            return super()._execute(prediction)
        first = self.steps
        self.last_repeat = 0
        motion = None
        if self.tape[-1]["selected"] == "q":
            try:
                motion = macro.decode_motion(
                    prediction[:MOTION_OUTPUT_SIZE],
                    self.sim.limits,
                    self.limit - first,
                    spatial=self.spatial,
                )
            except ValueError:
                pass
            if isinstance(motion, PoseMove) and self.last_command[-1] < JAW_OPEN <= motion.gripper:
                query = self.tape[-1]
                self.current_open = dict(
                    start=first,
                    actor=query.get("proposal_actor", "q"),
                    proposal_slot=intended_slot(motion.position),
                    optical_query_index=len(self.tape) - 1,
                )
        try:
            return super()._execute(prediction)
        except _PhaseDeadline:
            if self.steps > first and motion is not None:
                pos, frame, jaw = self.fk.forward_pose(self.last_command)
                settle = min(self.last_repeat, self.steps - first)
                actual = (
                    CartesianLine(pos, frame, motion.speed, settle)
                    if isinstance(motion, CartesianLine)
                    else PoseMove(pos, frame, jaw, self.steps - first - settle, settle)
                )
                self.motion_history.append(actual)
            raise
        finally:
            self.current_open = None

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            if self.window is not None and self.window["stop"] is None:
                self.window["stop"] = "episode_end"
            result["phase_canary"] = dict(
                marker=self.marker, window=self.window, optical=self.optical, openings=self.openings
            )
        return result


def _start_window(rollout, trace, native, optical):
    boundary = dict(
        tick=rollout.steps,
        slots=rollout.slots,
        hold=rollout.slot_hold,
        query_index=len(rollout.tape),
        actuators_before=trace["actuators_before"],
        observation_sha256=trace["observation"],
        integration_sha256=_digest(_integration(rollout.sim)),
        joint_history_sha256=_digest(rollout.history.samples()),
        motion_history_sha256=_digest(rollout.motion_history.observe()),
        query_prefix_sha256=_json_hash([*rollout.tape, trace | {"chunk": _digest(native)}]),
        optical=optical,
    )
    rollout.marker = boundary
    rollout.window = dict(
        deadline=rollout.steps + WINDOW,
        phase_queries=0,
        phase_actuator_ticks=0,
        stop=None,
        absent_ticks=0,
        first_retention_loss=None,
        first_commitment=None,
        first_blue_up_hold=None,
    )
    if rollout.expected is not None and boundary != rollout.expected[rollout.seed]:
        raise RuntimeError(f"Native prefix diverged before the window at seed {rollout.seed}")


def _hook(observer, phase):
    def query(rollout, observations, native, trace, predict):
        rollout.phase_query = False
        window = rollout.window
        if window is not None:
            previous_stop = window["stop"]
            if rollout.steps >= window["deadline"] and window["stop"] is None:
                window["stop"] = "timer"
            if trace["selected"] == "staged" and window["stop"] is None:
                window["stop"] = (
                    "four_seat_compaction"
                    if window["first_commitment"] is not None and len(rollout.slots) == 4
                    else "premature_compaction"
                )
            if previous_stop is None and window["stop"] is not None:
                window["native_return"] = dict(
                    tick=rollout.steps,
                    role=trace["selected"],
                    observation_sha256=trace["observation"],
                    actuators_before=trace["actuators_before"],
                )
        if trace["selected"] != "q" or (window is not None and window["stop"] is not None):
            return native
        observation = observations[0]
        target = rollout.targets[rollout.seed]["q"]["peak_cubes_in_staging_tolerance"]
        held, height, probabilities, *_ = observer.read(observation)
        staged = probabilities[:, 2]
        optical_mask = np.flatnonzero(staged >= OPTICAL_STAGED).tolist()
        jaw = float(observation[STATE][-1])
        physical_eligible = (
            len(rollout.slots) == target
            and rollout.slot_hold >= HOLD_STEPS
            and jaw >= JAW_OPEN
            and rollout._read_pinch(data=rollout.fk.kinematics)[2] >= CLEAR_HEIGHT_M
            and not np.any(rollout.lift_score.pad_support(rollout.sim) == 3)
            and rollout.steps + WINDOW < rollout.limit
        )
        optical = dict(
            query_index=len(rollout.tape),
            tick=rollout.steps,
            held=float(held),
            height_m=float(height),
            jaw=float(jaw),
            probabilities=staged.tolist(),
            occupied_slots=optical_mask,
            physical_slots=[slot for slot, _ in rollout.slots],
            physical_hold=rollout.slot_hold,
            physical_eligible=bool(physical_eligible),
            eligible=held <= OPTICAL_HELD_MAX
            and height >= CLEAR_HEIGHT_M
            and jaw >= JAW_OPEN
            and len(optical_mask) == target,
        )
        rollout.optical.append(optical)
        if window is None and physical_eligible:
            _start_window(rollout, trace, native, optical)
            window = rollout.window
        if phase is None or window is None:
            return native
        if rollout.seed not in rollout.expected:
            raise RuntimeError("Counterfactual contains an uncovered seed")
        replacement, phase_poses, _ = predict(
            *phase, observations, native.shape[1], with_poses=True
        )
        if replacement.shape != native.shape:
            raise RuntimeError("Phase006k changed native query cadence or output shape")
        trace["proposal_actor"] = "phase006k"
        trace["phase_input_sha256"] = trace["observation"]
        trace["phase_poses_sha256"] = _digest(phase_poses)
        trace["native_q_chunk"] = _digest(native)
        window["phase_queries"] += 1
        rollout.phase_query = True
        return replacement

    return query


def _wave(args, factory, cohort, observer, phase=None, markers=None):
    class Wave(Canary):
        targets, expected = cohort, markers

    rows = []
    for group in FACE_NAMES:
        families = sorted(
            seed
            for seed, row in cohort.items()
            if row["group"] == group and (markers is None or seed in markers)
        )
        if families:
            report = _run_b1(
                args,
                factory,
                None,
                None,
                rollout_class=Wave,
                probe_seeds=families,
                query_hook=_hook(observer, phase),
            )
            rows.extend(report["episodes"])
    return sorted(rows, key=lambda row: row["seed"])


def _row(row):
    pilot = row["repair_pilot"]
    canary = row["phase_canary"]
    return (
        {
            key: row[key]
            for key in (
                "seed",
                "group",
                "arm_profile",
                "success",
                "steps",
                "cubes_lifted",
                "peak_cubes_in_staging_tolerance",
                "cubes_within_pose_tolerance",
            )
        }
        | canary
        | dict(
            actuator_sha256=pilot["actuator_sha256"],
            query_sha256=_json_hash(pilot["queries"]),
            phase_queries=[
                item for item in pilot["queries"] if item.get("proposal_actor") == "phase006k"
            ],
        )
    )


def _retained(result):
    window = result["phase_canary"]["window"]
    if window is None:
        return False
    return (
        window["first_commitment"] is not None
        and window["first_retention_loss"] is None
        and window["stop"] != "premature_compaction"
    )


def _references(args, actor_source, cohort):
    actual = {
        "q": args.bundle / "q" / "model.safetensors",
        **{
            role: args.bundle / role / "model.safetensors"
            for role in (
                "compression",
                "recovery",
                "final-correction",
            )
        },
        "carried_yaw": args.carried_yaw_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
    }
    for role, file in actual.items():
        if _digest_file(file) != actor_source[role]["files"][file.name]:
            raise ValueError(f"Native paired source actor changed: {role}")
    phase = args.phase.resolve(strict=True)
    cfg = json.loads((phase / "config.json").read_text())
    if phase.parent.name != "006000" or not cfg.get("use_phase_motion_heads"):
        raise ValueError("Expected the fixed Phase006k deployment checkpoint")
    return dict(
        report_sha256=REPORT_SHA[args.domain],
        phase_train_sha256=_digest_file(args.phase_training_seeds),
        phase_model_sha256=_digest_file(phase / "model.safetensors"),
        layout_seeds=sorted(cohort),
        native_actors=actor_source,
    )


def _evaluate(args, root, cohort, provenance):
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    observer = _Gate(factory, None, args.device)
    phase = _load_act(str(args.phase), args.device)[:2]
    control = _wave(args, factory, cohort, observer)
    markers = {}
    for row in control:
        seed = row["seed"]
        original = cohort[seed]
        q = original["q"]
        if (
            row["repair_pilot"]["actuator_sha256"] != q["actuator_sha256"]
            or row["repair_pilot"]["queries"][0]["observation"] != q["reset_observation_sha256"]
            or any(row[key] != original[key] for key in ("domain", "group", "arm_profile"))
            or any(
                row[key] != q[key]
                for key in ("success", "steps", "cubes_lifted", "peak_cubes_in_staging_tolerance")
            )
        ):
            raise RuntimeError(f"Pure-Q output differs from paired96 at seed {seed}")
        if marker := row["phase_canary"]["marker"]:
            markers[seed] = marker
    candidate = {row["seed"]: row for row in _wave(args, factory, cohort, observer, phase, markers)}
    counts = Counter()
    pairs = []
    for a in control:
        seed = a["seed"]
        b = candidate.get(seed)
        counts["requested"] += 1
        if b is None:
            if seed in markers:
                raise RuntimeError(f"A covered family was not evaluated: {seed}")
            counts["no_physical_boundary"] += 1
        else:
            window = b["phase_canary"]["window"]
            if window is None or not 0 < window["phase_actuator_ticks"] <= WINDOW:
                raise RuntimeError(f"No authoritative Phase006k commands at seed {seed}")
            admit = _retained(b) and not _retained(a)
            optical = markers[seed]["optical"]
            counts.update(
                dict(
                    paired=1,
                    safe_next_stage_gains=admit,
                    safe_next_stage_losses=_retained(a) and not _retained(b),
                    strict_assembly_gains=b["success"] and not a["success"],
                    optical_boundary_covered=optical["eligible"]
                    and optical["occupied_slots"] == optical["physical_slots"],
                )
            )
        pairs.append(dict(seed=seed, q=_row(a), phase=None if b is None else _row(b)))
    write_json(
        root / "report.json",
        dict(
            split="train",
            diagnostic=True,
            official_score_eligible=False,
            privileged_trigger=True,
            domain=args.domain,
            horizon=HORIZON,
            window_ticks=WINDOW,
            counts=dict(counts),
            provenance=provenance,
            pairs=pairs,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("phase", type=Path)
    parser.add_argument("--domain", choices=tuple(STAGING_SEEDS), required=True)
    parser.add_argument("--paired-report", type=Path, required=True)
    parser.add_argument("--phase-training-seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused result directory")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=EPISODES,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        audit_staged_grasps=False,
        protect_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    cohort, actors = _cohort(args.paired_report, args.phase_training_seeds, args.domain)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lane = Path(gettempdir()) / f"so101-phase-next-stage-{args.domain}.lock"
    with lane.open("a") as lock, TemporaryDirectory(dir=args.output.parent) as temporary:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error(f"The {args.domain} canary lane is busy")
        root = Path(temporary) / "result"
        root.mkdir()
        _evaluate(args, root, cohort, _references(args, actors, cohort))
        root.rename(args.output)


if __name__ == "__main__":
    main()
