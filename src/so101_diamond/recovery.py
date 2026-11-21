"""Collect imitation labels at loose-cube states visited by a frozen ACT policy."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .expert import CLOSED, Expert, ExpertFailure
from .learning import (
    SPLIT_SIZE,
    SPLIT_START,
    Observation,
    _add_replay_frames,
    _balanced_requests,
    _create_dataset,
    _group_quotas,
    load_policy,
)
from .scene import HALF_CUBE
from .sim import HEIGHT_TOLERANCE, DiamondSim

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
RECOVERY_SEED_OFFSET = 500_000
LIFT_HEIGHT = HALF_CUBE + 0.015


@dataclass(frozen=True)
class RecoveryStart:
    integration: np.ndarray
    goal_hold: int
    step: int
    event: str


def _integration(sim: DiamondSim) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC))
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return state


def _snapshot(sim: DiamondSim, step: int, event: str) -> RecoveryStart:
    return RecoveryStart(_integration(sim), sim._hold, step, event)


def _restore(sim: DiamondSim, start: RecoveryStart) -> None:
    mujoco.mj_setState(sim.model, sim.data, start.integration, STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    # Preserve the saved solver warm start after rebuilding contact and rendering data.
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
    observation_period: int,
    limit: int,
    skipped: Counter[str],
) -> tuple[dict[str, RecoveryStart], str]:
    starts = {}
    attempted_pick = False
    before = sim.cube_positions[:, :2].copy()
    for step in range(limit):
        if np.max(sim.cube_positions[:, 2]) >= LIFT_HEIGHT:
            return {}, "lifted"

        pinch = sim.data.site("pinch").xpos
        near = np.min(np.linalg.norm(sim.cube_positions[:, :2] - pinch[:2], axis=1)) < 0.045
        if step % observation_period == 0:
            observation = sim.observe()
            if step and near and pinch[2] < 0.09:
                reason = _loose_rejection(sim)
                if reason:
                    skipped[reason] += 1
                else:
                    displacement = np.max(
                        np.linalg.norm(sim.cube_positions[:, :2] - before, axis=1)
                    )
                    if attempted_pick or displacement > 0.004:
                        event = "post_miss" if attempted_pick else "post_displacement"
                        starts[event] = _snapshot(sim, step, event)
                        return starts, event
                    if sim.state[-1] >= 0.25 and "pre_grasp" not in starts:
                        starts["pre_grasp"] = _snapshot(sim, step, "pre_grasp")
        action = act(observation)
        attempted_pick |= bool(near and pinch[2] < 0.045 and action[-1] < CLOSED + 0.12)
        if sim.step(action):
            return {}, "completed"
    if np.max(sim.cube_positions[:, 2]) >= LIFT_HEIGHT:
        return {}, "lifted"
    return starts, "prefix_limit"


def _plan_recovery(sim: DiamondSim, start: RecoveryStart) -> tuple[np.ndarray, np.ndarray]:
    _restore(sim, start)
    if reason := _loose_rejection(sim):
        raise ExpertFailure(f"Snapshot is not loose and settled: {reason}")
    expert = Expert(sim)
    if not expert.run():
        raise ExpertFailure("Recovery outside final tolerances")
    return np.asarray(expert.action_log, dtype=np.float32), _integration(sim)


def _write_recovery(
    sim: DiamondSim,
    dataset,
    root: Path,
    episode: int,
    start: RecoveryStart,
    actions: np.ndarray,
    terminal: np.ndarray,
) -> str:
    _restore(sim, start)
    _add_replay_frames(sim, dataset, actions)
    if not sim.succeeded or not np.array_equal(_integration(sim), terminal):
        raise RuntimeError("Recovery replay diverged from the accepted simulation")
    path = Path("snapshots") / f"episode-{episode:06d}.npz"
    (root / path.parent).mkdir(exist_ok=True)
    np.savez_compressed(
        root / path, state=start.integration, state_spec=int(STATE_SPEC), goal_hold=start.goal_hold
    )
    dataset.save_episode()
    return path.as_posix()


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
    if (
        not candidates
        or candidates.step != 1
        or not (SPLIT_START["train"] <= candidates.start < candidates.stop <= SPLIT_SIZE)
    ):
        raise ValueError("Recovery requires training seed offsets")
    if episodes < 1 or prefix_steps < 1:
        raise ValueError("Recovery episodes and prefix steps must be positive")
    if root.exists():
        raise ValueError(f"Recovery output already exists: {root}")

    act, reset_policy, observation_period = load_policy(checkpoint, device)
    remaining = _group_quotas(group, episodes)
    outcomes: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    attempted: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    accepted = []
    dataset = None
    with DiamondSim() as sim:
        try:
            for seed, name in _balanced_requests(remaining, candidates):
                sim.reset(seed, name, domain=domain)
                reset_policy()
                starts, outcome = _failed_prefix(
                    sim, act, observation_period, prefix_steps, skipped
                )
                outcomes[outcome] += 1
                for event, start in starts.items():
                    if not remaining[name]:
                        break
                    attempted[event] += 1
                    try:
                        actions, terminal = _plan_recovery(sim, start)
                    except ExpertFailure as error:
                        failures[str(error).split(":")[0]] += 1
                        continue
                    if dataset is None:
                        dataset = _create_dataset(root, repo_id)
                    snapshot = _write_recovery(
                        sim, dataset, root, len(accepted), start, actions, terminal
                    )
                    accepted.append(
                        {
                            "seed": seed,
                            "group": name,
                            "domain": sim.layout.domain,
                            "arm_profile": sim.layout.arm_profile,
                            "prefix_steps": start.step,
                            "event": event,
                            "steps": len(actions),
                            "snapshot": snapshot,
                        }
                    )
                    remaining[name] -= 1
                    print(f"recovered {seed} {domain} {name} {event} {len(actions)}", flush=True)
        finally:
            if dataset is not None:
                dataset.finalize()
            root.mkdir(parents=True, exist_ok=True)
            trials = sum(attempted.values())
            report = {
                "checkpoint": checkpoint,
                "domain": domain,
                "train_seed_start": candidates.start,
                "train_seed_stop": candidates.stop,
                "state_spec": "mjSTATE_INTEGRATION",
                "prefix_outcomes": outcomes,
                "skipped_decisions": skipped,
                "attempted_by_event": attempted,
                "recoveries_by_event": Counter(row["event"] for row in accepted),
                "teacher_failures": failures,
                "recoverable_rate": len(accepted) / trials if trials else None,
                "episodes": accepted,
            }
            (root / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"{len(accepted)}/{trials} recovery snapshots accepted", flush=True)
    if len(accepted) != episodes:
        raise RuntimeError(f"Collected {len(accepted)}/{episodes} requested recovery episodes")
