"""Collect strict teacher corrections from states visited by a frozen waypoint policy."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .compression_demo import CompressionExpert
from .expert import CLEARANCE, CLOSED, UP, Expert, ExpertFailure, gripper_frame
from .joint_history import JointHistory
from .learning import (
    SPLIT_SIZE,
    Observation,
    _add_replay_frames,
    _balanced_requests,
    _create_dataset,
    _group_quotas,
    load_policy,
    seeds,
)
from .macro_labels import _encode as _encode_motions
from .macro_labels import _save as _save_motions
from .motion_trace import MotionSpan, MotionTracing
from .partial_demo import PartialAssemblyExpert, staged_assignments
from .scene import CUBE_COUNT, HALF_CUBE, TURN_XY
from .sim import FACE_NAMES, HEIGHT_TOLERANCE, PLACEMENT_DOMAINS, TURN_CLEARANCE, DiamondSim
from .waypoint_labels import (
    TaskPhase,
    WaypointTracing,
    _recorded_actions,
    _write_labels,
    traced_labels,
)

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
RECOVERY_SEED_OFFSETS = {"grid": 650_000, "continuous": 660_000}
LIFT_HEIGHT = HALF_CUBE + 0.015
HELD_RECOVERY_HEIGHT_M = 0.060
HELD_TURN_EVENT = "held_turn_recovery"
RESET_REFERENCE_EVENT = "reset_reference"
MISS_DELAY = 6
STALL_DELAY = 120
CANDIDATES_PER_ROLLOUT = 2
EVENT_PRIORITY = {"stall": 0, "post_displacement": 1, "post_release": 2, "post_miss": 3}


@dataclass(frozen=True)
class RecoveryStart:
    integration: np.ndarray
    goal_hold: int
    joint_history: np.ndarray
    step: int
    event: str
    staged_count: int
    occupied_slots: tuple[int, ...] = ()
    motion_prehistory: np.ndarray | None = None
    held_cube: int | None = None


@dataclass(frozen=True)
class RecoveryPlan:
    actions: np.ndarray
    labels: np.ndarray
    terminal: np.ndarray
    teacher: str
    spans: list[MotionSpan] | None = None


def _integration(sim: DiamondSim) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC))
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return state


def _snapshot(
    sim: DiamondSim,
    history: JointHistory,
    step: int,
    event: str,
    staged_count: int,
    *,
    occupied_slots: tuple[int, ...] = (),
    motion_prehistory: np.ndarray | None = None,
    held_cube: int | None = None,
) -> RecoveryStart:
    return RecoveryStart(
        _integration(sim),
        sim._hold,
        history.samples(),
        step,
        event,
        staged_count,
        occupied_slots,
        motion_prehistory,
        held_cube,
    )


def _restore(sim: DiamondSim, start: RecoveryStart) -> None:
    mujoco.mj_setState(sim.model, sim.data, start.integration, STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    # Restore the saved solver warm start after rebuilding contacts and rendering data.
    mujoco.mj_setState(sim.model, sim.data, start.integration, STATE_SPEC)
    sim._hold = start.goal_hold


def _loose_rejection(
    sim: DiamondSim,
    *,
    held_cube: int | None = None,
    allow_held_turn: bool = False,
) -> str | None:
    cubes = set(sim.cubes)
    table = sim.model.geom("table").id
    supported = set()
    held_body = None if held_cube is None else sim.cubes[held_cube]
    pads = (
        {sim.model.geom("fixed_pad").id: 1, sim.model.geom("moving_pad").id: 2}
        if held_cube is not None
        else {}
    )
    held_support = 0
    for contact in sim.data.contact:
        geom1, geom2 = contact.geom1, contact.geom2
        left, right = sim.model.geom_bodyid[[geom1, geom2]]
        if left in cubes and right in cubes:
            return "touching_or_stacked"
        if left in cubes or right in cubes:
            if left != 0 and right != 0:
                if held_body not in (left, right):
                    return "held_or_arm_contact"
                held_support |= pads.get(geom2 if left == held_body else geom1, 0)
            if table == geom1 or table == geom2:
                supported.add(right if table == geom1 else left)
        elif held_cube is not None and (left != 0 or right != 0):
            return "arm_contact"
    loose = [index for index in range(CUBE_COUNT) if index != held_cube]
    heights = sim.cube_positions[:, 2]
    if supported != cubes - {held_body} or np.any(
        abs(heights[loose] - HALF_CUBE) > HEIGHT_TOLERANCE
    ):
        return "raised_or_unsupported"
    for index in loose:
        dof = int(sim.cube_joints[index].dofadr[0])
        velocity = sim.data.qvel[dof : dof + 6]
        if np.linalg.norm(velocity[:3]) > 0.01 or np.linalg.norm(velocity[3:]) > 0.25:
            return "moving"
    if held_cube is None:
        return "arm_contact" if sim._arm_in_contact() else None
    if held_support != 3 or heights[held_cube] < HELD_RECOVERY_HEIGHT_M:
        return "held_cube_lacks_two_pad_support"
    if not allow_held_turn and sim.cube_rotations[held_cube].as_matrix()[2, 2] < 0.96:
        return "held_cube_not_blue_up"
    return None


def _failed_prefix(
    sim: DiamondSim,
    act: Callable[[Observation], np.ndarray],
    history: JointHistory,
    observation_period: int,
    limit: int,
    rejected: Counter[str],
) -> tuple[list[RecoveryStart], str]:
    # These simulator measurements select training states. They never enter act().
    before = sim.cube_positions[:, :2].copy()
    initial_arm = sim.state
    probe = Expert(sim)
    starts: dict[int, RecoveryStart] = {}
    close_step = None
    last_lift = None

    for step in range(limit):
        positions = sim.cube_positions
        if positions[:, 2].max() >= LIFT_HEIGHT:
            close_step = None
            last_lift = step

        if step % observation_period == 0:
            observation = sim.observe()
            if close_step is not None and step - close_step >= MISS_DELAY:
                event = "post_miss"
            elif last_lift is not None and step - last_lift >= STALL_DELAY:
                event = "post_release"
            elif np.linalg.norm(positions[:, :2] - before, axis=1).max() > 0.004:
                event = "post_displacement"
            elif step >= STALL_DELAY and np.max(np.abs(sim.state - initial_arm)) > 0.025:
                event = "stall"
            else:
                event = None

            if event is not None:
                if reason := _loose_rejection(sim):
                    rejected[reason] += 1
                else:
                    staged_count = len(staged_assignments(probe))
                    previous = starts.get(staged_count)
                    if previous is None or EVENT_PRIORITY[event] > EVENT_PRIORITY[previous.event]:
                        starts[staged_count] = _snapshot(sim, history, step, event, staged_count)

        action = act(observation)
        pinch = sim.data.site("pinch").xpos
        if close_step is None and pinch[2] < 0.045 and action[-1] < CLOSED + 0.12:
            if np.linalg.norm(positions[:, :2] - pinch[:2], axis=1).min() < 0.045:
                close_step = step
        success = sim.step(action)
        history.advance(sim.state)
        if success:
            return [], "completed"

    ordered = sorted(starts.values(), key=lambda start: start.staged_count, reverse=True)
    return ordered[:CANDIDATES_PER_ROLLOUT], "prefix_limit" if ordered else "no_loose_state"


def _stage_held_recovery(expert, idx: int) -> None:
    staged = staged_assignments(expert)
    slot = next((slot for slot in range(CUBE_COUNT) if slot not in staged), None)
    if slot is None:
        raise ExpertFailure("Held recovery has no vacant staging slot")

    def place_and_settle():
        sim = expert.sim
        # Preserve the closing force commanded at the snapshot, including under pad contact.
        expert.target[-1] = sim.data.ctrl[sim.actions[-1]]
        offset, rotation = expert._held_pose(idx)
        expert._place_held(idx, slot, offset, rotation)
        for _ in range(8):
            if expert._staged(idx, slot):
                break
            expert._step(expert.target)

    expert._label_phase(TaskPhase.PLACE, idx, place_and_settle)
    staged[slot] = idx
    if staged_assignments(expert) != staged or _loose_rejection(expert.sim) is not None:
        raise ExpertFailure("Held placement did not preserve the settled staging slots")


def _turn_landing(vertical: np.ndarray) -> str | None:
    if vertical[2] >= 0.96:
        return "blue_up"
    if abs(vertical[2]) <= 0.18 and np.abs(vertical[:2]).max() >= 0.96:
        return "side"
    return None


def _turn_held_recovery(expert, idx: int) -> None:
    sim = expert.sim
    staged = staged_assignments(expert)
    other_cubes = np.arange(CUBE_COUNT) != idx
    if np.any(
        np.linalg.norm(sim.cube_positions[other_cubes, :2] - TURN_XY, axis=1) < TURN_CLEARANCE
    ):
        raise ExpertFailure("Held turn recovery needs a clear turning area")

    radial_xy = TURN_XY - sim.model.body("shoulder").pos[:2]
    radial = np.r_[radial_xy / np.linalg.norm(radial_xy), 0]
    tangent = np.cross(UP, radial)
    offset, relative = expert._held_pose(idx)
    initial = expert.target[:5]
    options = []
    for sign in (-1, 1):
        upright = gripper_frame(sign * tangent)
        horizontal = gripper_frame(sign * tangent, -radial)
        landing = _turn_landing((horizontal * relative).as_matrix()[2])
        if landing is None:
            continue
        intermediate = Rotation.from_rotvec(-np.pi / 4 * tangent) * upright
        try:
            carry = expert._solve(np.r_[TURN_XY, CLEARANCE], upright, initial)
            middle = expert._solve(np.r_[TURN_XY, 0.079], intermediate, carry)
            tilt = expert._solve(np.r_[TURN_XY, 0.070], horizontal, middle)
            release_point = np.r_[TURN_XY, 0.018] - horizontal.apply(offset)
            expert._solve(release_point, horizontal, tilt)
        except ExpertFailure:
            continue
        cost = np.linalg.norm(carry - initial) + np.linalg.norm(tilt - carry)
        options.append(((landing != "blue_up", cost), upright, horizontal))
    if not options:
        raise ExpertFailure("Held cube has no reachable face-aligned quarter-turn")

    _, upright, horizontal = min(options, key=lambda option: option[0])

    def turn_and_settle():
        # Keep the commanded grip force from the restored, already-supported snapshot.
        expert.target[-1] = sim.data.ctrl[sim.actions[-1]]
        expert._quarter_turn_held(idx, radial, tangent, upright, horizontal)
        for _ in range(8):
            if _loose_rejection(sim) is None:
                break
            expert._step(expert.target)

    expert._label_phase(TaskPhase.TURN, idx, turn_and_settle)
    if (
        _loose_rejection(sim) is not None
        or np.linalg.norm(sim.cube_positions[idx, :2] - TURN_XY) > 0.018
        or _turn_landing(sim.cube_rotations[idx].as_matrix()[2]) is None
        or staged_assignments(expert) != staged
    ):
        raise ExpertFailure("Held turn did not release a settled cube in the turning area")


def _stage_released_turn_cube(expert, idx: int) -> None:
    staged = staged_assignments(expert)

    def orient_and_settle():
        expert._turn_blue_up(idx)
        for _ in range(8):
            if _loose_rejection(expert.sim) is None:
                break
            expert._step(expert.target)

    expert._label_phase(TaskPhase.TURN, idx, orient_and_settle)
    if staged_assignments(expert) != staged or _loose_rejection(expert.sim) is not None:
        raise ExpertFailure("Finishing the held turn disrupted the settled layout")

    for slot in range(CUBE_COUNT):
        if slot in staged:
            continue
        try:
            expert._pick_frame(idx, slot)
        except ExpertFailure:
            continue
        expert._stage(idx, slot)
        staged[slot] = idx
        if staged_assignments(expert) != staged or _loose_rejection(expert.sim) is not None:
            raise ExpertFailure("Turned cube placement disrupted the settled staging slots")
        return
    raise ExpertFailure("Turned cube has no feasible vacant staging slot")


def _plan_recovery(
    sim: DiamondSim,
    start: RecoveryStart,
    *,
    trace_motions: bool = False,
    stage_after_held_turn: bool = False,
) -> RecoveryPlan:
    _restore(sim, start)
    held_turn = start.event == HELD_TURN_EVENT
    stage_turned_cube = held_turn and stage_after_held_turn
    if start.event != RESET_REFERENCE_EVENT and (
        reason := _loose_rejection(sim, held_cube=start.held_cube, allow_held_turn=held_turn)
    ):
        description = "not loose and settled" if start.held_cube is None else "not safely held"
        raise ExpertFailure(f"Snapshot is {description}: {reason}")
    staged_after_placement = start.staged_count + int(
        start.held_cube is not None and (not held_turn or stage_turned_cube)
    )
    if staged_after_placement == CUBE_COUNT:
        base = CompressionExpert
    elif staged_after_placement:
        base = PartialAssemblyExpert
    else:
        base = Expert

    class TracedTeacher(WaypointTracing, base):
        pass

    if trace_motions:

        class TracedMotionTeacher(MotionTracing, TracedTeacher):
            pass

        expert = TracedMotionTeacher(sim)
    else:
        expert = TracedTeacher(sim)
    if start.held_cube is not None:
        if held_turn:
            _turn_held_recovery(expert, start.held_cube)
            if stage_turned_cube:
                _stage_released_turn_cube(expert, start.held_cube)
        else:
            _stage_held_recovery(expert, start.held_cube)
    if not expert.run():
        raise ExpertFailure("Recovery outside final tolerances")
    actions, labels = traced_labels(expert, include_phases=True)
    spans = expert.spans if trace_motions else None
    return RecoveryPlan(actions, labels, _integration(sim), base.__name__, spans)


def _write_recovery(
    sim: DiamondSim, dataset, root: Path, episode: int, start: RecoveryStart, plan: RecoveryPlan
) -> tuple[str, np.ndarray]:
    _restore(sim, start)
    history = JointHistory()
    for state in start.joint_history:
        history.advance(state)
    contexts = _add_replay_frames(sim, dataset, plan.actions, joint_history=history)
    if (
        contexts is None
        or not sim.succeeded
        or not np.array_equal(_integration(sim), plan.terminal)
    ):
        raise RuntimeError("Recovery replay diverged from the accepted simulation")
    path = Path("snapshots") / f"episode-{episode:06d}.npz"
    (root / path.parent).mkdir(exist_ok=True)
    snapshot = dict(
        state=start.integration,
        state_spec=int(STATE_SPEC),
        goal_hold=start.goal_hold,
        joint_history=start.joint_history,
    )
    if start.motion_prehistory is not None:
        snapshot["motion_prehistory"] = start.motion_prehistory
    if start.held_cube is not None:
        snapshot["held_cube"] = start.held_cube
    np.savez_compressed(root / path, **snapshot)
    dataset.save_episode()
    return path.as_posix(), contexts


type PrefixSampler = Callable[[DiamondSim, int, str, Counter[str]], tuple[list[RecoveryStart], str]]


def _collect_corrections(
    root: Path,
    repo_id: str,
    checkpoint: str | None,
    group: str,
    episodes: int,
    candidates: range,
    prefix_steps: int | None,
    sample: PrefixSampler,
    *,
    domain: str,
    motion_options: dict | None = None,
    collection_outcome: str | None = None,
) -> None:
    if (
        not candidates
        or candidates.step != 1
        or not 0 <= candidates.start < candidates.stop <= SPLIT_SIZE
    ):
        raise ValueError("Recovery requires training seed offsets")
    if episodes < 1 or (prefix_steps is not None and prefix_steps < 1):
        raise ValueError("Recovery episodes and prefix steps must be positive")
    if root.exists():
        raise ValueError(f"Recovery output already exists: {root}")

    trace_motions = motion_options is not None
    if collection_outcome is None:
        collection_outcome = "spatial_dagger_recovery" if trace_motions else "dagger_recovery"
    stage_after_held_turn = bool(motion_options and motion_options.get("stage_after_held_turn"))
    remaining = _group_quotas(group, episodes)
    outcomes: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    attempted: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    accepted = []
    actions = []
    labels = []
    contexts = []
    spans = []
    motion_prehistory = []
    dataset = None

    with DiamondSim() as sim:
        try:
            for seed, name in _balanced_requests(remaining, candidates):
                sim.reset(seed, name, domain=domain)
                starts, outcome = sample(sim, seed, name, rejected)
                outcomes[outcome] += 1
                for start in starts:
                    if not remaining[name]:
                        break
                    attempted[start.event] += 1
                    try:
                        plan = _plan_recovery(
                            sim,
                            start,
                            trace_motions=trace_motions,
                            stage_after_held_turn=stage_after_held_turn,
                        )
                    except ExpertFailure as error:
                        failures[str(error).split(":")[0]] += 1
                        continue
                    if trace_motions and (plan.spans is None or start.motion_prehistory is None):
                        raise RuntimeError(
                            "Accepted motion recovery is missing its temporal context"
                        )
                    if dataset is None:
                        dataset = _create_dataset(root, repo_id)
                    snapshot, course = _write_recovery(
                        sim, dataset, root, len(accepted), start, plan
                    )
                    accepted.append(
                        {
                            "seed": seed,
                            "group": name,
                            "domain": sim.layout.domain,
                            "arm_profile": sim.layout.arm_profile,
                            "prefix_steps": start.step,
                            "event": start.event,
                            "staged_cubes": start.staged_count,
                            "teacher": plan.teacher,
                            "steps": len(plan.actions),
                            "snapshot": snapshot,
                        }
                    )
                    if start.held_cube is not None:
                        accepted[-1]["held_cube"] = start.held_cube
                    if trace_motions:
                        accepted[-1]["occupied_slots"] = start.occupied_slots
                        spans.append(plan.spans)
                        motion_prehistory.append(start.motion_prehistory)
                    actions.append(plan.actions)
                    labels.append(plan.labels)
                    contexts.append(course)
                    remaining[name] -= 1
                    print(
                        f"recovered {seed} {domain} {name} {start.event}, "
                        f"{start.staged_count} staged, {len(plan.actions)} steps",
                        flush=True,
                    )
        finally:
            if dataset is not None:
                dataset.finalize()
            root.mkdir(parents=True, exist_ok=True)
            trials = sum(attempted.values())
            report = {
                "outcome": collection_outcome,
                "checkpoint": checkpoint,
                "domain": domain,
                "requested_episodes": episodes,
                "quota_complete": len(accepted) == episodes,
                "train_seed_start": candidates.start,
                "train_seed_stop": candidates.stop,
                "state_spec": "mjSTATE_INTEGRATION",
                "prefix_outcomes": outcomes,
                "skipped_decisions": rejected,
                "attempted_by_event": attempted,
                "recoveries_by_event": Counter(row["event"] for row in accepted),
                "teacher_failures": failures,
                "recoverable_rate": len(accepted) / trials if trials else None,
                "episodes": accepted,
            }
            if motion_options is not None:
                report["motion_rollout"] = motion_options
            (root / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
            if accepted:
                recorded = _recorded_actions(root, accepted)
                if not np.array_equal(recorded, np.concatenate(actions)):
                    raise RuntimeError(
                        "Recovery labels disagree with the recorded actuator commands"
                    )
                traced = np.concatenate(labels)
                _write_labels(root / "waypoints.npy", traced[:, :-2])
                _write_labels(root / "active-phases.npy", traced[:, -2:].astype(np.int8))
                _write_labels(root / "joint-history.npy", np.concatenate(contexts))
                if trace_motions:
                    typed = _encode_motions(accepted, recorded, zip(actions, spans, strict=True))
                    typed["prehistory"] = np.stack(motion_prehistory)
                    _save_motions(root / "macros.npz", typed)

    print(f"{len(accepted)}/{episodes} requested recoveries recorded from {trials} trials")
    if not accepted:
        raise RuntimeError("No strictly verified recovery episodes were found")


def collect_recovery(
    root: Path,
    repo_id: str,
    checkpoint: str,
    device: str,
    group: str,
    episodes: int,
    candidates: range,
    prefix_steps: int,
    *,
    domain: str = "grid",
) -> None:
    history = JointHistory()
    act, reset_policy, observation_period = load_policy(checkpoint, device, joint_history=history)

    def sample(sim, _seed, _group, rejected):
        reset_policy()
        history.reset(sim.state)
        return _failed_prefix(sim, act, history, observation_period, prefix_steps, rejected)

    _collect_corrections(
        root, repo_id, checkpoint, group, episodes, candidates, prefix_steps, sample, domain=domain
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=90)
    parser.add_argument("--prefix-steps", type=int, default=2400)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    offset = RECOVERY_SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    collect_recovery(
        args.root,
        f"local/diamond-dagger-{args.domain}",
        args.checkpoint,
        args.device,
        args.group,
        args.episodes,
        seeds("train", offset, args.max_attempts),
        args.prefix_steps,
        domain=args.domain,
    )


if __name__ == "__main__":
    main()
