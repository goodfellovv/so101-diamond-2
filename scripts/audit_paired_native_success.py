"""Identify strict successes unique to Pooled108k with every other native actor fixed."""

import argparse
import json
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from types import SimpleNamespace

import numpy as np
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _array_hash, _digest, _PilotRollout, _run_b1
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.motion import CartesianLine, JointMove
from so101_diamond.motion_context import MotionHistory
from so101_diamond.recovery import _integration
from so101_diamond.scene import CUBE_COUNT

OFFSETS = {"grid": 886_000, "continuous": 887_000}
EPISODES = 48
HORIZON = 3600
SOURCE = "3d4f6f1"
THRESHOLDS = {"p108_only": 12, "per_domain": 3, "under_staged": 4}


def _digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _inputs(args):
    files = {
        "q": args.bundle / "q",
        "p108": args.p108,
        **{name: args.bundle / name for name in ("compression", "recovery", "final-correction")},
        "carried_yaw": args.carried_yaw_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
    }
    receipts = {}
    for role, path in files.items():
        path = path.resolve(strict=True)
        sources = (
            [path]
            if path.is_file()
            else sorted(
                file
                for file in path.iterdir()
                if file.is_file()
                and file.name != "train_config.json"
                and file.suffix in (".json", ".safetensors")
            )
        )
        if path.is_dir() and not {"model.safetensors", "config.json"} <= {p.name for p in sources}:
            raise ValueError(f"Incomplete native checkpoint for {role}: {path}")
        receipts[role] = dict(path=str(path), files={p.name: _digest_file(p) for p in sources})
    if (
        receipts["q"]["files"]["model.safetensors"]
        == receipts["p108"]["files"]["model.safetensors"]
    ):
        raise ValueError("Q and P108 must have different model weights")
    return receipts


def _seed_union(path):
    seeds = json.loads(path.read_bytes())
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or not 0 <= seed < SPLIT_SIZE for seed in seeds)
    ):
        raise ValueError("Expected a flat list of previously used physical seed families")
    prospective = {seed for offset in OFFSETS.values() for seed in range(offset, offset + EPISODES)}
    if overlap := sorted(set(seeds) & prospective):
        raise ValueError(f"Fresh cohorts overlap excluded families: {overlap}")
    return dict(path=str(path.resolve()), sha256=_digest_file(path), families=len(set(seeds)))


class EffectiveMotionHistory(MotionHistory):
    def __init__(self):
        super().__init__()
        self.executed = None

    def append(self, motion):
        super().append(motion)
        self.executed = motion


def _motion_record(motion):
    record = {"kind": type(motion).__name__, "settle": motion.settle}
    if isinstance(motion, JointMove):
        return record | dict(target=motion.target.tolist(), steps=motion.steps)
    record.update(position=motion.position.tolist(), frame=motion.frame.tolist())
    if isinstance(motion, CartesianLine):
        return record | dict(speed=motion.speed)
    return record | dict(gripper=motion.gripper, steps=motion.steps)


class TapeRollout(_PilotRollout):
    successful = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.history is None or self.motion_history is None or not self.spatial:
            raise ValueError("Both native primaries must use spatial ACT with joint/motion history")
        self.motion_history = EffectiveMotionHistory()
        self.initial = _integration(self.sim)
        self.initial_hold = self.sim._hold
        self.actuators, self.spans, self.progress, self.q_queries = [], [], [], []

    def _send(self, command):
        start = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps != start:
                self.actuators.append(self.last_command.copy())

    def _sample_progress(self):
        before = self.peak_staging_cubes
        super()._sample_progress()
        if self.peak_staging_cubes > before:
            self.progress.append(
                dict(
                    tick=self.steps,
                    selected=self.tape[-1]["selected"],
                    from_staged=before,
                    to_staged=self.peak_staging_cubes,
                )
            )

    def run_motion(self, prediction):
        if self.tape[-1]["selected"] != "q":
            return super().run_motion(prediction)
        start = self.steps
        failures = self.controller_failures
        recoveries = (self.gripper_recoveries, self.line_recovery_attempts)
        self.motion_history.executed = None
        status = "ended_before_full_motion"
        try:
            return super().run_motion(prediction)
        except macro._SpecialistRefresh as event:
            status = type(event).__name__
            raise
        finally:
            motion = self.motion_history.executed
            if self.controller_failures != failures:
                status = "native_rejected"
            elif motion is not None:
                status = "complete" if self.steps > start else "zero_tick_motion"
            raw = np.asarray(prediction)
            self.spans.append(
                dict(
                    query_index=len(self.tape) - 1,
                    macro=self.macros,
                    start=start,
                    stop=self.steps,
                    status=status,
                    recovery_counters_changed=recoveries
                    != (self.gripper_recoveries, self.line_recovery_attempts),
                    prediction=raw.tolist() if np.isfinite(raw).all() else None,
                    prediction_sha256=_digest(prediction),
                    executed=None if motion is None else _motion_record(motion),
                )
            )

    def run_predictions(self, predictions):
        if self.tape[-1]["selected"] == "q":
            joint_history = self.history.samples()
            motion_history = self.motion_history.observe()
            self.q_queries.append(
                dict(
                    query_index=len(self.tape) - 1,
                    tick=self.steps,
                    physics_sha256=_digest(_integration(self.sim)),
                    measured_joints_rad=self.sim.state.tolist(),
                    joint_history_rad=joint_history.tolist(),
                    motion_history=motion_history.tolist(),
                    joint_history_sha256=_digest(joint_history),
                    motion_history_sha256=_digest(motion_history),
                )
            )
        result = super().run_predictions(predictions)
        if result is None:
            return None
        completed = [span for span in self.spans if span["status"] == "complete"]
        q_future_ticks = {span["stop"] for span in completed}
        result["tape_summary"] = dict(
            reset_integration_sha256=_digest(self.initial),
            reset_observation_sha256=self.tape[0]["observation"],
            physical_progress=self.progress,
            q_spans=len(completed),
            q_progress_count=sum(
                event["selected"] == "q" and event["tick"] in q_future_ticks
                for event in self.progress
            ),
        )
        if result["success"]:
            controls = np.asarray(self.actuators)
            digest = sha256()
            for command in controls:
                _array_hash(digest, command)
            if (
                controls.shape != (self.steps, 6)
                or digest.hexdigest() != result["repair_pilot"]["actuator_sha256"]
                or not self.sim.succeeded
            ):
                raise RuntimeError(f"Incomplete strict success at seed {self.seed}")
            self.successful[self.seed] = (
                dict(
                    initial=self.initial,
                    initial_hold=self.initial_hold,
                    terminal=_integration(self.sim),
                    terminal_hold=self.sim._hold,
                    controls=controls,
                ),
                dict(queries=self.tape, q_query_states=self.q_queries, q_command_spans=self.spans),
            )
        return result


def _plain(row):
    return {key: value for key, value in row.items() if key != "tape_summary"}


def _run_actor(args, factory, checkpoint):
    captured = {}

    class ActorTape(TapeRollout):
        successful = captured

    one = SimpleNamespace(**(vars(args) | {"episodes": 1}))
    reference = _run_b1(one, factory, None, None, primary_checkpoint=checkpoint)["episodes"][0]
    watched = _run_b1(
        args, factory, None, None, rollout_class=ActorTape, primary_checkpoint=checkpoint
    )["episodes"]
    if _plain(watched[0]) != reference:
        raise RuntimeError(
            f"Instrumented actor changed the full first episode at {reference['seed']}"
        )
    parity = dict(
        seed=reference["seed"], actuator_sha256=reference["repair_pilot"]["actuator_sha256"]
    )
    return watched, captured, parity


def _summary(row):
    keys = (
        "success",
        "steps",
        "cubes_lifted",
        "peak_cubes_in_staging_tolerance",
        "peak_cubes_in_goal_tolerance",
        "cubes_within_pose_tolerance",
        "staged_cadence_step",
    )
    return (
        {key: row.get(key) for key in keys}
        | row["tape_summary"]
        | dict(actuator_sha256=row["repair_pilot"]["actuator_sha256"])
    )


def _pair(q, p108):
    identity = ("seed", "domain", "group", "arm_profile")
    reset = ("reset_integration_sha256", "reset_observation_sha256")
    if any(q[key] != p108[key] for key in identity) or any(
        q["tape_summary"][key] != p108["tape_summary"][key] for key in reset
    ):
        raise RuntimeError(f"Native actor reset pairs differ at seed {q['seed']}")
    q, p108_summary = _summary(q), _summary(p108)
    under_staged = (
        not q["success"]
        and q["cubes_lifted"] == CUBE_COUNT
        and q["peak_cubes_in_staging_tolerance"] in (2, 3)
    )
    only = p108_summary["success"] and not q["success"]
    admitted = (
        only
        and p108_summary["peak_cubes_in_staging_tolerance"] == CUBE_COUNT
        and p108_summary["q_progress_count"] > 0
    )
    return dict(
        seed=p108["seed"],
        domain=p108["domain"],
        group=p108["group"],
        arm_profile=p108["arm_profile"],
        q=q,
        p108=p108_summary,
        p108_only_strict=only,
        admitted=admitted,
        admitted_under_staged=admitted and under_staged,
        q_preservation=q["success"],
    )


def _write_tape(root, actor, seed, capture):
    folder = root / actor
    folder.mkdir(exist_ok=True)
    arrays, details = capture
    state = folder / f"{seed}.npz"
    trace = folder / f"{seed}.json"
    np.savez_compressed(state, **arrays)
    write_json(trace, details)
    return {f"{actor}/{path.name}": _digest_file(path) for path in (state, trace)}


def _worker(args, root):
    factory, observer_settings = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    q, q_tapes, q_parity = _run_actor(args, factory, None)
    p108, p108_tapes, p108_parity = _run_actor(args, factory, args.p108)
    pairs = [_pair(before, after) for before, after in zip(q, p108, strict=True)]
    counts = Counter()
    for row in pairs:
        seed = row["seed"]
        counts.update(
            dict(
                pairs=1,
                q_strict=row["q"]["success"],
                p108_strict=row["p108"]["success"],
                p108_only_strict=row["p108_only_strict"],
                admitted=row["admitted"],
                under_staged=row["admitted_under_staged"],
                q_only_strict=row["q_preservation"] and not row["p108"]["success"],
            )
        )
        if row["q_preservation"]:
            row["q_tape"] = _write_tape(root, "q", seed, q_tapes[seed])
        if row["admitted"]:
            row["p108_tape"] = _write_tape(root, "p108", seed, p108_tapes[seed])
    write_json(
        root / "report.json",
        dict(
            source=SOURCE,
            split="train",
            objective="strict_assembly",
            official_score_eligible=False,
            horizon=HORIZON,
            domain=args.domain,
            counts=dict(counts),
            rows=pairs,
            actors=args.inputs,
            observer_settings=observer_settings,
            seed_exclusions=args.exclusions,
            parity=dict(q=q_parity, p108=p108_parity),
            staged_grasp_recovery=True,
        ),
    )


def _read_gate_reports(roots):
    reports = {}
    for root in roots:
        report = json.loads((root / "report.json").read_text())
        domain = report["domain"]
        offset = OFFSETS[domain]
        rows = report["rows"]
        if (
            domain in reports
            or report["source"] != SOURCE
            or report["split"] != "train"
            or report["horizon"] != HORIZON
            or not report["staged_grasp_recovery"]
            or [row["seed"] for row in rows] != list(range(offset, offset + EPISODES))
            or any(row["domain"] != domain for row in rows)
        ):
            raise ValueError(f"Unexpected paired cohort: {root}")
        for row in rows:
            for actor, keep in (("q", row["q_preservation"]), ("p108", row["admitted"])):
                if keep:
                    tape = row[f"{actor}_tape"]
                    if len(tape) != 2 or any(
                        _digest_file(root / p) != digest for p, digest in tape.items()
                    ):
                        raise ValueError(f"Mismatched {actor} tape for seed {row['seed']}")
        reports[domain] = report
    if set(reports) != set(OFFSETS):
        raise ValueError("Both training domains are required")
    grid, continuous = (reports[domain] for domain in OFFSETS)
    if any(
        grid[key] != continuous[key] for key in ("actors", "seed_exclusions", "observer_settings")
    ):
        raise ValueError(
            "The domain pair used different actors, observer settings or seed exclusions"
        )
    return reports


def _gate_status(reports):
    per_domain = {
        domain: sum(row["admitted"] for row in report["rows"]) for domain, report in reports.items()
    }
    under = sum(
        row["admitted_under_staged"] for report in reports.values() for row in report["rows"]
    )
    ready = (
        sum(per_domain.values()) >= THRESHOLDS["p108_only"]
        and under >= THRESHOLDS["under_staged"]
        and min(per_domain.values()) >= THRESHOLDS["per_domain"]
    )
    return dict(
        ready=ready,
        cases=sum(per_domain.values()),
        per_domain=per_domain,
        under_staged=under,
        thresholds=THRESHOLDS,
        counts={domain: report["counts"] for domain, report in reports.items()},
        official_score_eligible=False,
    )


def _gate(roots):
    print(json.dumps(_gate_status(_read_gate_reports(roots))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("bundle", type=Path)
    evaluate.add_argument("p108", type=Path)
    evaluate.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    evaluate.add_argument("--exclude-seeds-from", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--output", type=Path, required=True)
    for observer in ("carried-yaw", "slot-feasibility", "staged-slots"):
        evaluate.add_argument(f"--{observer}-checkpoint", type=Path, required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("roots", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "gate":
        return _gate(args.roots)
    if args.output.exists():
        parser.error("Choose an unused report folder")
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
        exclusions=_seed_union(args.exclude_seeds_from),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lane = Path(gettempdir()) / f"so101-paired-native-success-{args.domain}.lock"
    with lane.open("a") as lock, TemporaryDirectory(dir=args.output.parent) as temporary:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error(f"A paired native worker is already active for {args.domain}")
        args.inputs = _inputs(args)
        result = Path(temporary) / "result"
        result.mkdir()
        _worker(args, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
