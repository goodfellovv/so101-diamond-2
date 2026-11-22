"""Collect strict teacher corrections from states visited by a frozen waypoint policy."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .compression_demo import CompressionExpert
from .expert import CLOSED, Expert, ExpertFailure, valid_slot_order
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
from .scene import CUBE_COUNT, HALF_CUBE
from .sim import FACE_NAMES, HEIGHT_TOLERANCE, PLACEMENT_DOMAINS, DiamondSim
from .waypoint_labels import WaypointTracing, _recorded_actions, _write_labels, traced_labels

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
RECOVERY_SEED_OFFSETS = {"grid": 650_000, "continuous": 660_000}
RESET_REFERENCE_EVENT = "reset_reference"
FULL_REFERENCE_OUTCOME = "full_reference_assembly"
LIFT_HEIGHT = HALF_CUBE + 0.015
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
    )


def _restore(sim: DiamondSim, start: RecoveryStart) -> None:
    mujoco.mj_setState(sim.model, sim.data, start.integration, STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    # Restore the saved solver warm start after rebuilding contacts and rendering data.
    mujoco.mj_setState(sim.model, sim.data, start.integration, STATE_SPEC)
    sim._hold = start.goal_hold


def _loose_rejection(sim: DiamondSim) -> str | None:
    cubes = set(sim.cubes)
    table = sim.model.geom("table").id
    supported = set()
    for contact in sim.data.contact:
        geom1, geom2 = contact.geom1, contact.geom2
        left, right = sim.model.geom_bodyid[[geom1, geom2]]
        if left in cubes and right in cubes:
            return "touching_or_stacked"
        if left in cubes or right in cubes:
            if left != 0 and right != 0:
                return "held_or_arm_contact"
            if table == geom1 or table == geom2:
                supported.add(right if table == geom1 else left)
    if supported != cubes or np.any(abs(sim.cube_positions[:, 2] - HALF_CUBE) > HEIGHT_TOLERANCE):
        return "raised_or_unsupported"
    for joint in sim.cube_joints:
        dof = int(joint.dofadr[0])
        velocity = sim.data.qvel[dof : dof + 6]
        if np.linalg.norm(velocity[:3]) > 0.01 or np.linalg.norm(velocity[3:]) > 0.25:
            return "moving"
    if sim._arm_in_contact():
        return "arm_contact"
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


def _plan_recovery(
    sim: DiamondSim,
    start: RecoveryStart,
    *,
    trace_motions: bool = False,
    slot_order: tuple[int, ...] | None = None,
) -> RecoveryPlan:
    from_reset = start.event == RESET_REFERENCE_EVENT
    if from_reset and (start.step != 0 or start.staged_count or start.occupied_slots):
        raise ValueError("A reset reference must start before any assembly commands")
    if slot_order is not None and not from_reset:
        raise ValueError("A custom slot order requires a full reset reference")
    _restore(sim, start)
    if not from_reset and (reason := _loose_rejection(sim)):
        raise ExpertFailure(f"Snapshot is not loose and settled: {reason}")
    if start.staged_count == CUBE_COUNT:
        base = CompressionExpert
    elif start.staged_count:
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
    options = {} if slot_order is None else {"slot_order": slot_order}
    if not expert.run(**options):
        raise ExpertFailure("Recovery outside final tolerances")
    actions, labels = traced_labels(expert, include_phases=True)
    spans = expert.spans if trace_motions else None
    return RecoveryPlan(actions, labels, _integration(sim), base.__name__, spans)


def _write_recovery(
    sim: DiamondSim,
    dataset,
    root: Path,
    episode: int,
    start: RecoveryStart,
    plan: RecoveryPlan,
    *,
    verify: Callable[[DiamondSim], bool] | None = None,
    use_videos: bool = False,
) -> tuple[str, np.ndarray]:
    _restore(sim, start)
    history = JointHistory()
    for state in start.joint_history:
        history.advance(state)
    contexts = _add_replay_frames(sim, dataset, plan.actions, joint_history=history)
    succeeded = sim.succeeded if verify is None else verify(sim)
    if contexts is None or not succeeded or not np.array_equal(_integration(sim), plan.terminal):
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
    np.savez_compressed(root / path, **snapshot)
    if use_videos:
        # Encode every staged PNG in order, without the streaming frame-drop queue or a fork.
        dataset.save_episode(parallel_encoding=False)
    else:
        dataset.save_episode()
    return path.as_posix(), contexts


def _write_recovery_sidecars(
    root: Path,
    episodes: list[dict],
    plans: list[RecoveryPlan],
    contexts: list[np.ndarray],
    motion_prehistory: list[np.ndarray] | None,
) -> None:
    recorded = _recorded_actions(root, episodes)
    if not np.array_equal(recorded, np.concatenate([plan.actions for plan in plans])):
        raise RuntimeError("Recovery labels disagree with the recorded actuator commands")
    traced = np.concatenate([plan.labels for plan in plans])
    _write_labels(root / "waypoints.npy", traced[:, :-2])
    _write_labels(root / "active-phases.npy", traced[:, -2:].astype(np.int8))
    _write_labels(root / "joint-history.npy", np.concatenate(contexts))
    if motion_prehistory is not None:
        typed = _encode_motions(episodes, recorded, ((plan.actions, plan.spans) for plan in plans))
        typed["prehistory"] = np.stack(motion_prehistory)
        _save_motions(root / "macros.npz", typed)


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
    use_videos: bool = False,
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

    slot_order = None
    if motion_options is not None and "slot_order" in motion_options:
        supplied = motion_options["slot_order"]
        if collection_outcome != FULL_REFERENCE_OUTCOME or not valid_slot_order(supplied):
            raise ValueError("A custom slot order must be a full-reset permutation")
        slot_order = tuple(supplied)
    trace_motions = motion_options is not None
    remaining = _group_quotas(group, episodes)
    outcomes: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    attempted: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    accepted = []
    plans = []
    contexts = []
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
                            sim, start, trace_motions=trace_motions, slot_order=slot_order
                        )
                    except ExpertFailure as error:
                        failures[str(error).split(":")[0]] += 1
                        continue
                    if trace_motions and (plan.spans is None or start.motion_prehistory is None):
                        raise RuntimeError(
                            "Accepted motion recovery is missing its temporal context"
                        )
                    if dataset is None:
                        dataset = _create_dataset(root, repo_id, use_videos=use_videos)
                    snapshot, course = _write_recovery(
                        sim, dataset, root, len(accepted), start, plan, use_videos=use_videos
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
                    if trace_motions:
                        accepted[-1]["occupied_slots"] = start.occupied_slots
                        motion_prehistory.append(start.motion_prehistory)
                    plans.append(plan)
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
                "outcome": collection_outcome or (
                    "spatial_dagger_recovery" if trace_motions else "dagger_recovery"
                ),
                "split": "train",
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
                _write_recovery_sidecars(
                    root, accepted, plans, contexts, motion_prehistory if trace_motions else None
                )

    print(f"{len(accepted)}/{episodes} requested recoveries recorded from {trials} trials")
    if not accepted:
        raise RuntimeError("No strictly verified recovery episodes were found")
    if collection_outcome == FULL_REFERENCE_OUTCOME and len(accepted) != episodes:
        raise RuntimeError("Full-reference collection did not reach the requested episode quota")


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
