"""Collect and score exact held PLACE states from native ACT rollouts."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import mujoco
import numpy as np
from collect_native_midpoint import CADENCE, NEAR_SLOT_M, PREFIX_STEPS

from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_placement_demo import _plan_held_release
from so101_diamond.held_placement_eval import MAX_STEPS, _cube_contacts, _rate, _run_case
from so101_diamond.joint_history import HISTORY_AGES, JointHistory
from so101_diamond.learning import (
    SPLIT_SIZE,
    _balanced_requests,
    _create_dataset,
    _group_quotas,
    _load_act,
    seeds,
)
from so101_diamond.macro_rollout import (
    LIFT_HOLD_STEPS,
    STAGED_RELEASE_MIN_JAW_RAD,
    _LiftScore,
    _MacroRollout,
    _predict_assembly_handoff,
    _predict_macro_outputs,
    _validate_staged_policy,
    decode_motion,
)
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import HISTORY_COUNT, HISTORY_WIDTH, MOTION_OUTPUT_SIZE
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import AssemblyRecoveryRouting, LateAssemblyRouting
from so101_diamond.recovery import (
    STATE_SPEC,
    RecoveryPlan,
    RecoveryStart,
    _integration,
    _restore,
    _snapshot,
    _write_recovery,
    _write_recovery_sidecars,
    _write_snapshot,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase

EVENT = "native_held_release"
CANONICAL_SLOT_ORDER = "canonical-slot"
SEED_OFFSETS = {
    "pre-open": {
        "train": {"grid": 950_000, "continuous": 955_000},
        "validation": {"grid": 54_000, "continuous": 56_000},
    },
    "first-held": {
        "train": {"grid": 951_000, "continuous": 956_000},
        "validation": {"grid": 55_000, "continuous": 57_000},
    },
}


@dataclass(frozen=True)
class Release:
    start: RecoveryStart
    cube: int
    slot: int
    occupied: dict[int, int]
    phase: str | None


class _PreRelease(Exception):
    pass


def _held_geometry(sim: DiamondSim, probe: Expert, cube: int) -> dict[int, int] | None:
    if sim.cube_rotations[cube].as_matrix()[2, 2] < 0.96:
        return None
    supported, touched = _cube_contacts(sim)
    other_bodies = set(sim.cubes) - {sim.cubes[cube]}
    if not other_bodies <= supported or other_bodies & touched:
        return None
    return {slot: other for slot, other in staged_assignments(probe).items() if other != cube}


def _vacant_slots(
    probe: Expert, cube: int, occupied: dict[int, int], strategy: str = "nearest"
) -> list[tuple[float, int]]:
    xy = probe.sim.cube_positions[cube, :2]
    candidates = [
        (float(np.linalg.norm(xy - probe._staging_xy(slot))), slot)
        for slot in range(CUBE_COUNT)
        if slot not in occupied
    ]
    return sorted(candidates, key=itemgetter(1) if strategy == CANONICAL_SLOT_ORDER else None)


def _vacant_target(probe: Expert, cube: int, occupied: dict[int, int]) -> tuple[int, float]:
    distance, slot = _vacant_slots(probe, cube, occupied)[0]
    return slot, distance


def _plan_for_slot(
    sim: DiamondSim, release: Release, strategy: str, rejected: Counter
) -> tuple[RecoveryPlan, dict] | None:
    probe = Expert(sim)
    start, cube, occupied = release.start, release.cube, release.occupied
    feasible_slot = strategy in ("feasible-slot", CANONICAL_SLOT_ORDER)
    if feasible_slot:
        _restore(sim, start)
    candidates = _vacant_slots(probe, cube, occupied, strategy)
    if not feasible_slot:
        assert candidates[0][1] == release.slot
        candidates = candidates[:1]
    failures = []
    for rank, (distance, slot) in enumerate(candidates, start=1):
        if feasible_slot and (
            not np.array_equal(_integration(sim), start.integration)
            or not np.array_equal(sim.state, start.joint_history[-1])
            or _held_geometry(sim, probe, cube) != occupied
            or np.flatnonzero(_LiftScore(sim).pad_support(sim) == 3).tolist() != [cube]
        ):
            raise RuntimeError("Restored state changed the pinned hold or occupied slots")
        rotation_error = (sim.goal_rotations[slot].inv() * sim.cube_rotations[cube]).magnitude()
        try:
            plan = _plan_held_release(sim, sim.data.ctrl[sim.actions], cube, slot, occupied)
        except ExpertFailure as error:
            reason = str(error).split(":", 1)[0]
        else:
            if not np.all(plan.labels[:, -2:] == (cube, TaskPhase.PLACE)):
                raise RuntimeError("Teacher PLACE labels differ from the pinned held cube")
            if staged_assignments(probe) == occupied | {slot: cube}:
                return plan, {
                    "target_slot": slot,
                    "slot_strategy": strategy,
                    "slot_rank": rank,
                    "slot_rejections": failures,
                    "target_distance_m": distance,
                    "target_orientation_error_deg": float(np.degrees(rotation_error)),
                }
            reason = "staging_assignment_changed"
        rejected[f"teacher:{reason}"] += 1
        failures.append({"slot": slot, "reason": reason})
        if feasible_slot:
            _restore(sim, start)
    if feasible_slot:
        rejected["all_vacant_slots_failed"] += 1
    return None


class _ReleaseRollout(_MacroRollout):
    def __init__(self, sim, seed, group, primary, args, rejected):
        config = primary[0].config
        super().__init__(
            sim,
            seed,
            group,
            args.max_prefix_steps,
            config.use_joint_history,
            "assembly",
            config.use_motion_history,
            spatial=True,
            recover_gripper=True,
            learned_query_boundaries=config.use_learned_query_boundaries,
            recover_upward_line=True,
            staged_yaw_tolerance_deg=30,
            staged_release_gate="required",
        )
        self.assembly_recovery_routing = AssemblyRecoveryRouting(stall_before_first_stage=True)
        self.late_assembly_routing = LateAssemblyRouting()
        self.primary, self.args, self.rejected = primary, args, rejected
        self.probe = Expert(sim)

    def _opening_motion(self, prediction: np.ndarray) -> bool:
        if (
            self.last_command[-1] >= STAGED_RELEASE_MIN_JAW_RAD
            or prediction[0] < prediction[1]
            or prediction[2] < STAGED_RELEASE_MIN_JAW_RAD
        ):
            return False
        try:
            motion = decode_motion(
                prediction[:MOTION_OUTPUT_SIZE],
                self.sim.limits,
                self.limit - self.steps,
                spatial=True,
            )
        except ValueError:
            return False
        return isinstance(motion, PoseMove) and motion.gripper >= STAGED_RELEASE_MIN_JAW_RAD

    def release(self, prediction: np.ndarray) -> Release | None:
        pre_open = self.args.capture == "pre-open"
        if pre_open:
            if not self._opening_motion(prediction):
                return None
            held = np.flatnonzero(self.lift_score.pad_support(self.sim) == 3)
            if len(held) != 1 or not self.lift_score.lifted[held[0]]:
                return None
        else:
            held = np.flatnonzero(self.lift_score.held >= LIFT_HOLD_STEPS)
            if len(held) != 1:
                return None
        cube = int(held[0])
        occupied = _held_geometry(self.sim, self.probe, cube)
        if occupied is None or len(occupied) not in self.args.staged:
            self.rejected["held_geometry_or_staged_count"] += 1
            return None
        slot, distance = _vacant_target(self.probe, cube, occupied)
        if pre_open and distance > self.args.near_slot_m:
            self.rejected["opening_outside_staging_area"] += 1
            return None
        phase = None
        if self.primary[0].config.active_target_loss_weight:
            _, _, logits = _predict_macro_outputs(
                *self.primary, [self.observe()], 1, with_phase=True
            )
            if np.isfinite(logits[0]).all():
                phase = TaskPhase(int(logits[0].argmax())).name.lower()
        if self.args.phase and phase not in self.args.phase:
            self.rejected["phase_filter"] += 1
            return None
        assert self.history is not None and self.motion_history is not None
        start = _snapshot(
            self.sim,
            self.history,
            self.steps,
            EVENT,
            len(occupied),
            occupied_slots=tuple(sorted(occupied)),
            motion_prehistory=self.motion_history.observe(),
        )
        return Release(start, cube, slot, occupied, phase)

    def run_motion(self, prediction: np.ndarray) -> dict | None:
        if (release := self.release(prediction)) is not None:
            raise _PreRelease(release)
        return super().run_motion(prediction)


def _load_actors(bundle: Path, primary_checkpoint: str, device: str) -> dict:
    paths = {
        "primary": primary_checkpoint,
        "staged": str(bundle / "compression"),
        "early": str(bundle / "recovery"),
        "late": str(bundle / "final-correction"),
    }
    actors = {name: _load_act(path, device)[:2] for name, path in paths.items()}
    primary = actors["primary"][0]
    for name, (policy, _) in actors.items():
        _validate_staged_policy(primary, policy, label=name)
        _check_policy(policy, CADENCE[name])
    return actors


def _check_policy(policy, cadence: int) -> None:
    config = policy.config
    if not (
        config.use_motion_macros
        and config.use_spatial_motions
        and config.use_joint_history
        and config.use_motion_history
        and not config.use_pose_memory
    ):
        raise ValueError("Expected spatial ACT with joint and motion history")
    if not 0 < cadence <= config.chunk_size:
        raise ValueError("Motions per query must fit the checkpoint chunk")


def _capture(sim, seed, group, actors, args, rejected) -> Release | None:
    for policy, _ in actors.values():
        policy.reset()
    rollout = _ReleaseRollout(sim, seed, group, actors["primary"], args, rejected)
    while True:
        commands = _predict_assembly_handoff(
            rollout,
            [rollout.observe()],
            actors["primary"],
            None,
            CADENCE["primary"],
            3,
            staged=actors["staged"],
            staged_motions_per_query=CADENCE["staged"],
            assembly_recovery=actors["early"],
            assembly_recovery_motions_per_query=CADENCE["early"],
            late_assembly=actors["late"],
            late_assembly_motions_per_query=CADENCE["late"],
        )
        try:
            result = rollout.run_predictions(commands[0])
        except _PreRelease as event:
            return event.args[0]
        if result is not None:
            rejected["no_admitted_opening"] += 1
            return None


def collect(args: argparse.Namespace) -> None:
    import torch

    if args.root.exists():
        raise FileExistsError(args.root)
    checkpoint = args.checkpoint or str(args.bundle / "q")
    offset = args.seed_offset
    if offset is None:
        offset = SEED_OFFSETS[args.capture][args.split][args.domain]
    candidates = seeds(args.split, offset, args.max_attempts)
    actors = _load_actors(args.bundle, checkpoint, args.device)
    if args.phase and not actors["primary"][0].config.active_target_loss_weight:
        raise ValueError("The phase filter requires a trained primary phase head")
    if args.split == "validation":
        args.root.mkdir(parents=True, exist_ok=False)
    remaining = _group_quotas(args.group, args.episodes)
    episodes, plans, contexts, histories = [], [], [], []
    rejected, attempted = Counter(), 0
    dataset = None
    with DiamondSim() as sim, torch.inference_mode():
        try:
            for seed, group in _balanced_requests(remaining, candidates):
                attempted += 1
                try:
                    sim.reset(seed, group, domain=args.domain)
                except RuntimeError:
                    rejected["layout_sampling_failed"] += 1
                    continue
                release = _capture(sim, seed, group, actors, args, rejected)
                if release is None:
                    continue
                placement = _plan_for_slot(sim, release, args.slot_strategy, rejected)
                if placement is None:
                    continue
                plan, slot_report = placement
                start, cube, occupied = release.start, release.cube, release.occupied
                slot = slot_report["target_slot"]
                expected = occupied | {slot: cube}
                if args.split == "train":
                    if dataset is None:
                        dataset = _create_dataset(
                            args.root, f"local/native-held-release-{args.domain}"
                        )
                    snapshot, context = _write_recovery(
                        sim,
                        dataset,
                        args.root,
                        len(episodes),
                        start,
                        plan,
                        verify=lambda replay, expected=expected: (
                            staged_assignments(Expert(replay)) == expected
                        ),
                    )
                    plans.append(plan)
                    contexts.append(context)
                    histories.append(start.motion_prehistory)
                else:
                    snapshot = _write_snapshot(args.root, len(episodes), start)
                episodes.append(
                    {
                        "seed": seed,
                        "group": group,
                        "domain": args.domain,
                        "arm_profile": sim.layout.arm_profile,
                        "prefix_steps": start.step,
                        "event": EVENT,
                        "staged_cubes": start.staged_count,
                        "occupied_slots": start.occupied_slots,
                        "occupied": occupied,
                        "held_cube": cube,
                        **slot_report,
                        "capture": args.capture,
                        "predicted_phase": release.phase,
                        "teacher": plan.teacher,
                        "steps": len(plan.actions),
                        "snapshot": snapshot,
                    }
                )
                remaining[group] -= 1
                print(
                    f"{args.domain} {seed} held {cube} to slot {slot} in {len(plan.actions)} ticks",
                    flush=True,
                )
        finally:
            if dataset is not None:
                dataset.finalize()

    if plans:
        _write_recovery_sidecars(args.root, episodes, plans, contexts, histories)
    args.root.mkdir(parents=True, exist_ok=True)
    complete = len(episodes) == args.episodes
    write_json(
        args.root / "generation.json",
        {
            "outcome": "spatial_dagger_recovery",
            "objective": EVENT,
            "domain": args.domain,
            "split": args.split,
            "checkpoint": checkpoint,
            "requested_episodes": args.episodes,
            "quota_complete": complete,
            f"{args.split}_seed_start": candidates.start,
            f"{args.split}_seed_stop": candidates.stop,
            "capture": {
                "moment": args.capture,
                "slot_strategy": args.slot_strategy,
                "staged": list(args.staged),
                "phase": args.phase,
                "near_slot_m": args.near_slot_m if args.capture == "pre-open" else None,
                "max_prefix_steps": args.max_prefix_steps,
            },
            "attempted": attempted,
            "rejections": dict(rejected),
            "state_spec": "mjSTATE_INTEGRATION",
            "episodes": episodes,
        },
    )
    if not complete:
        raise RuntimeError(
            f"Recorded {len(episodes)}/{args.episodes} placements from {attempted} starts"
        )


def _read_start(sim: DiamondSim, manifest: Path, row: dict) -> RecoveryStart:
    path = (manifest.parent / row["snapshot"]).resolve()
    if not path.is_relative_to(manifest.parent.resolve()):
        raise ValueError(f"Snapshot escapes fixture root: {path}")
    with np.load(path, allow_pickle=False) as snapshot:
        state, joints, motions = (
            snapshot[key] for key in ("state", "joint_history", "motion_prehistory")
        )
        hold, spec = snapshot["goal_hold"].item(), snapshot["state_spec"].item()
    if (
        spec != int(STATE_SPEC)
        or not isinstance(hold, int)
        or hold < 0
        or state.shape != (mujoco.mj_stateSize(sim.model, STATE_SPEC),)
        or state.dtype != np.float64
        or joints.ndim != 2
        or not 1 <= len(joints) <= max(HISTORY_AGES) + 1
        or joints.shape[1] != len(sim.joint_addresses)
        or joints.dtype != np.float32
        or motions.shape != (HISTORY_COUNT, HISTORY_WIDTH)
        or motions.dtype != np.float32
        or not all(np.isfinite(array).all() for array in (state, joints, motions))
    ):
        raise ValueError(f"Invalid held-release snapshot: {path}")
    return RecoveryStart(
        state,
        hold,
        joints,
        row["prefix_steps"],
        EVENT,
        row["staged_cubes"],
        tuple(row["occupied_slots"]),
        motions,
    )


def _valid_slot_choice(probe: Expert, cube: int, occupied: dict[int, int], row: dict) -> bool:
    chosen = row["target_slot"]
    strategy = row.get("slot_strategy", "nearest")
    candidates = [slot for _, slot in _vacant_slots(probe, cube, occupied, strategy)]
    if strategy == "nearest":
        return chosen == candidates[0]
    if (
        strategy not in ("feasible-slot", CANONICAL_SLOT_ORDER)
        or row.get("capture") != "first-held"
    ):
        return False
    rank = candidates.index(chosen)
    return rank + 1 == row.get("slot_rank") and candidates[:rank] == [
        item["slot"] for item in row.get("slot_rejections", ())
    ]


def _restore_fixture(sim: DiamondSim, manifest: Path, row: dict) -> tuple[Release, Expert]:
    start = _read_start(sim, manifest, row)
    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    occupied = {int(slot): cube for slot, cube in row["occupied"].items()}
    cube, slot = row["held_cube"], row["target_slot"]
    _restore(sim, start)
    probe = Expert(sim)
    if (
        not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(sim.state, start.joint_history[-1])
        or cube not in range(CUBE_COUNT)
        or slot not in range(CUBE_COUNT)
        or slot in occupied
        or len(occupied) != start.staged_count
        or tuple(sorted(occupied)) != start.occupied_slots
        or _held_geometry(sim, probe, cube) != occupied
        or not _valid_slot_choice(probe, cube, occupied, row)
    ):
        raise ValueError(f"Staging metadata does not match the exact state in {manifest}")
    if np.flatnonzero(_LiftScore(sim).pad_support(sim) == 3).tolist() != [cube]:
        raise ValueError(f"Expected one pinned two-pad hold in {manifest}")

    return Release(start, cube, slot, occupied, row.get("predicted_phase")), probe


def _evaluate_fixture(
    sim, manifest, row, actors, args, *, candidate_adjustment_factory=None
) -> dict:
    fixture, probe = _restore_fixture(sim, manifest, row)
    start, cube, slot, occupied = fixture.start, fixture.cube, fixture.slot, fixture.occupied
    result = {"fixture": row}
    for role, (policy, preprocess) in actors.items():
        _restore(sim, start)
        history = JointHistory()
        for state in start.joint_history:
            history.advance(state)
        prefix = SimpleNamespace(
            sim=sim,
            history=history,
            motion_prehistory=lambda _: start.motion_prehistory,
            _staged=probe._staged,
        )
        adjustment = (
            candidate_adjustment_factory()
            if role == "candidate" and candidate_adjustment_factory is not None
            else None
        )
        audit = None
        settle = getattr(args, "pre_open_settle", False)
        if getattr(args, "audit_release_tracking", False) or settle:
            from release_tracking import ReleaseTracking

            audit = ReleaseTracking(sim, cube, pre_open_settle=settle and role == "candidate")
        continuation = _run_case(
            policy,
            preprocess,
            prefix,
            cube,
            occupied,
            row["seed"],
            row["group"],
            args,
            command_adjustment=adjustment,
            command_audit=audit,
        )
        continuation["any_verified_release"] = continuation["success"]
        continuation["success"] &= continuation["released_slot"] == slot
        if settle and role == "candidate":
            from release_tracking import summarize_pre_open_settle

            continuation["pre_open_settle"] = summarize_pre_open_settle(
                continuation["release_tracking"]
            )
        result[role] = continuation
    return result


def _slot_reroute_report(rows: list[dict]) -> dict:
    scored, locked, applied, verified, motions = 0, 0, 0, 0, 0
    for row in rows:
        candidate = row["candidate"]
        observations = candidate["carried_yaw"]["scored_observations"]
        decision = next(
            (
                observation["slot_feasibility"]
                for observation in observations
                if "slot_feasibility" in observation
            ),
            None,
        )
        rerouted_motions = sum(observation.get("rerouted", False) for observation in observations)
        destination = decision["locked_slot"] if decision is not None else None
        verified_destination = (
            destination is not None
            and candidate["any_verified_release"]
            and candidate["released_slot"] == destination
        )
        candidate["slot_reroute"] = {
            "decision": decision,
            "rerouted_motions": rerouted_motions,
            "verified_locked_release": verified_destination,
        }
        scored += decision is not None
        locked += destination is not None
        applied += rerouted_motions > 0
        motions += rerouted_motions
        verified += verified_destination
    return {
        "scored_fixtures": scored,
        "locked_fixtures": locked,
        "fixtures_with_redirected_motions": applied,
        "redirected_motions": motions,
        "verified_locked_releases": verified,
    }


def evaluate(args: argparse.Namespace) -> None:
    import torch

    adjustment_factory = None
    if args.carried_yaw_checkpoint is not None:
        from carried_yaw_pilot import load_adjustment

        adjustment_factory, carried_metadata = load_adjustment(
            args.carried_yaw_checkpoint,
            args.device,
            compensate=args.compensate_carried_center,
            feasibility_path=args.slot_feasibility_checkpoint,
            staged_path=args.staged_slots_checkpoint,
        )
    actors = {
        role: _load_act(getattr(args, role), args.device)[:2] for role in ("baseline", "candidate")
    }
    for policy, _ in actors.values():
        _check_policy(policy, args.motions_per_query)
    rows, fixtures, seen = [], [], set()
    with DiamondSim() as sim, torch.inference_mode():
        for source in args.fixtures:
            manifest = source / "generation.json" if source.is_dir() else source
            data = json.loads(manifest.read_text())
            requested, accepted = data["requested_episodes"], len(data["episodes"])
            complete = accepted == requested
            if (
                data.get("split") != "validation"
                or data.get("objective") != EVENT
                or type(requested) is not int
                or not 0 < accepted <= requested
                or data.get("quota_complete") is not complete
                or not (complete or args.allow_incomplete_fixtures)
            ):
                raise ValueError(f"Expected held-release validation fixtures in {manifest}")
            fixtures.append(
                {"manifest": str(manifest), "requested": requested, "accepted": accepted}
            )
            for row in data["episodes"]:
                key = row["domain"], row["seed"]
                if row["seed"] not in seeds("validation", 0, SPLIT_SIZE):
                    raise ValueError(f"Expected a validation seed in {manifest}")
                if key in seen:
                    raise ValueError(f"Duplicate held-release fixture {key}")
                seen.add(key)
                rows.append(
                    _evaluate_fixture(
                        sim,
                        manifest,
                        row,
                        actors,
                        args,
                        candidate_adjustment_factory=adjustment_factory,
                    )
                )
    if not rows:
        raise ValueError("No validation fixtures to score")

    def score(cases: list[dict]) -> dict:
        return {
            role: _rate([row[role] for row in cases])
            | {"any_verified_releases": sum(row[role]["any_verified_release"] for row in cases)}
            for role in actors
        }

    overall = score(rows)
    by_capture = {}
    strata = {}
    for row in rows:
        fixture = row["fixture"]
        key = f"{fixture['domain']}/{fixture['staged_cubes']}"
        strata.setdefault(key, []).append(row)
        by_capture.setdefault(fixture.get("capture", "pre-open"), []).append(row)
    gains = sum(row["candidate"]["success"] and not row["baseline"]["success"] for row in rows)
    losses = sum(row["baseline"]["success"] and not row["candidate"]["success"] for row in rows)
    any_slot_gains = sum(
        row["candidate"]["any_verified_release"] and not row["baseline"]["any_verified_release"]
        for row in rows
    )
    any_slot_losses = sum(
        row["baseline"]["any_verified_release"] and not row["candidate"]["any_verified_release"]
        for row in rows
    )
    yaw_report = {}
    if adjustment_factory is not None:
        cases = [row["candidate"]["carried_yaw"] for row in rows]
        decisions = sum((Counter(case["decisions"]) for case in cases), Counter())
        slot_settings = carried_metadata.pop("slot_feasibility", None)
        yaw_report["official_score_eligible"] = False
        yaw_report["carried_yaw"] = {
            **carried_metadata,
            "checkpoint": str(args.carried_yaw_checkpoint),
            "compensate_carried_center": args.compensate_carried_center,
            "decisions": dict(decisions),
            "scored_observations": sum(len(case["scored_observations"]) for case in cases),
            "episodes_with_activation": sum(
                case["decisions"].get("applied", 0) > 0 for case in cases
            ),
        }
        if slot_settings is not None:
            yaw_report["slot_reroute"] = {
                **slot_settings,
                **_slot_reroute_report(rows),
            }
    tracking_report = {}
    settle = getattr(args, "pre_open_settle", False)
    if getattr(args, "audit_release_tracking", False) or settle:
        from release_tracking import summarize_release_tracking

        tracking_report["release_tracking"] = {
            role: summarize_release_tracking([row[role] for row in rows]) for role in actors
        }
    if settle:
        from release_tracking import (
            SETTLE_FRAME_DEG,
            SETTLE_POSITION_MM,
            SETTLE_REFRESHES,
            SETTLE_TICKS,
            summarize_pre_open_settle,
        )

        candidates = [row["candidate"] for row in rows]
        tracking_report["pre_open_settle"] = {
            "position_mm": SETTLE_POSITION_MM,
            "frame_deg": SETTLE_FRAME_DEG,
            "max_extra_ticks_per_attempt": SETTLE_TICKS,
            "max_refreshes_per_grasp": SETTLE_REFRESHES,
            "episodes_with_attempt": sum(
                case["pre_open_settle"]["attempted"] > 0 for case in candidates
            ),
            **summarize_pre_open_settle(
                event for case in candidates for event in case["release_tracking"]
            ),
        }
    write_json(
        args.report,
        {
            "objective": EVENT,
            "split": "validation",
            "checkpoints": {role: getattr(args, role) for role in actors},
            "max_steps": args.max_steps,
            "motions_per_query": args.motions_per_query,
            "overall": overall,
            "strata": {key: score(cases) for key, cases in strata.items()},
            "by_capture": {moment: score(cases) for moment, cases in by_capture.items()},
            "fixtures": fixtures,
            "gains": gains,
            "losses": losses,
            "any_slot_gains": any_slot_gains,
            "any_slot_losses": any_slot_losses,
            **yaw_report,
            **tracking_report,
            "episodes": rows,
        },
    )
    print(json.dumps(overall))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(data, indent=2) + "\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect")
    collection.add_argument("bundle", type=Path)
    collection.add_argument("root", type=Path)
    collection.add_argument("--checkpoint")
    collection.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    collection.add_argument("--split", choices=("train", "validation"), required=True)
    collection.add_argument(
        "--capture",
        choices=SEED_OFFSETS,
        default="pre-open",
        help="capture before opening or at the first sustained blue-up hold at a motion boundary",
    )
    collection.add_argument(
        "--slot-strategy",
        choices=("nearest", "feasible-slot"),
        default="nearest",
        help="try each vacant slot in distance order for first-held captures",
    )
    collection.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    collection.add_argument(
        "--staged",
        type=int,
        choices=range(CUBE_COUNT),
        nargs="+",
        default=range(CUBE_COUNT),
        help="admit only the listed counts of already staged cubes",
    )
    collection.add_argument(
        "--phase", choices=[phase.name.lower() for phase in TaskPhase], nargs="+"
    )
    collection.add_argument("--episodes", type=int, default=12)
    collection.add_argument("--max-attempts", type=int, default=72)
    collection.add_argument("--max-prefix-steps", type=int, default=PREFIX_STEPS)
    collection.add_argument("--near-slot-m", type=float, default=NEAR_SLOT_M)
    collection.add_argument(
        "--seed-offset", type=int, help="override the seed offset within this split"
    )
    collection.add_argument("--device", default="cuda")
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("baseline")
    scoring.add_argument("candidate")
    scoring.add_argument("fixtures", type=Path, nargs="+")
    scoring.add_argument("--max-steps", type=int, default=MAX_STEPS)
    scoring.add_argument("--motions-per-query", type=int, default=CADENCE["primary"])
    scoring.add_argument("--device", default="cuda")
    scoring.add_argument("--report", type=Path, required=True)
    scoring.add_argument(
        "--audit-release-tracking",
        action="store_true",
        help="record measured, issued and ACT-requested poses at both policies' open commands",
    )
    scoring.add_argument(
        "--pre-open-settle",
        action="store_true",
        help="settle the candidate's last actuator command before a decoded opening request",
    )
    scoring.add_argument("--carried-yaw-checkpoint", type=Path, help="apply yaw to candidate only")
    scoring.add_argument("--compensate-carried-center", action="store_true")
    scoring.add_argument(
        "--slot-feasibility-checkpoint",
        type=Path,
        help="choose a different staging slot for eligible candidate carries",
    )
    scoring.add_argument(
        "--staged-slots-checkpoint", type=Path, help="RGB staging occupancy weights"
    )
    scoring.add_argument(
        "--allow-incomplete-fixtures",
        action="store_true",
        help="score the accepted subset of a diagnostic collection",
    )
    scoring.set_defaults(recover_gripper=True, recover_upward_line=True, recover_joint_target=False)
    args = parser.parse_args()
    if args.command == "collect":
        if args.slot_strategy == "feasible-slot" and args.capture != "first-held":
            parser.error("--slot-strategy feasible-slot requires --capture first-held")
        if not 0 < args.episodes <= args.max_attempts or args.max_prefix_steps < 1:
            parser.error("Require positive episodes, attempts and prefix steps")
        if not 0 < args.near_slot_m < float("inf"):
            parser.error("Require a positive finite distance from the target slot")
        collect(args)
    else:
        if not 0 < args.max_steps <= MAX_STEPS or args.motions_per_query < 1:
            parser.error(f"Require 1–{MAX_STEPS} steps and a positive motion count")
        if args.compensate_carried_center and args.carried_yaw_checkpoint is None:
            parser.error("--compensate-carried-center requires --carried-yaw-checkpoint")
        if args.slot_feasibility_checkpoint is not None and args.carried_yaw_checkpoint is None:
            parser.error("--slot-feasibility-checkpoint requires --carried-yaw-checkpoint")
        if args.staged_slots_checkpoint is not None and args.slot_feasibility_checkpoint is None:
            parser.error("--staged-slots-checkpoint requires --slot-feasibility-checkpoint")
        evaluate(args)


if __name__ == "__main__":
    main()
