"""Collect strict turn demonstrations starting with a physical side or down hold."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import Expert, ExpertFailure
from .held_placement_demo import _held_snapshot
from .held_placement_eval import _cube_contacts, _PlacementPrefix, _staging_disturbed
from .learning import _create_dataset, seeds
from .macro_rollout import LIFT_HOLD_STEPS
from .motion_trace import MotionTracing
from .partial_demo import staged_assignments
from .recovery import RecoveryPlan, _integration, _write_recovery, _write_recovery_sidecars
from .scene import CUBE_COUNT, HALF_CUBE, TURN_XY
from .sim import HEIGHT_TOLERANCE, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from .waypoint_labels import TaskPhase, WaypointTracing, traced_labels

TRAIN_OFFSETS = {"grid": 930_000, "continuous": 940_000}
STRATUM_SEED_COUNT = 1_000
MAX_STEPS = 480
TURN_GROUPS = ("blue_side", "blue_down")

type TurnFrames = tuple[np.ndarray, Rotation, Rotation, Rotation]


class _TurnReady(Exception):
    def __init__(self, frames: TurnFrames) -> None:
        self.frames = frames


class _TurnPrefix(_PlacementPrefix):
    capture_turn = False

    def _turn_held(self, idx, radial, upright, intermediate, horizontal) -> None:
        if self.capture_turn:
            raise _TurnReady((radial, upright, intermediate, horizontal))
        super()._turn_held(idx, radial, upright, intermediate, horizontal)


def _eligible(sim: DiamondSim, group: str) -> np.ndarray:
    blue_z = sim.cube_rotations.as_matrix()[:, 2, 2]
    return np.abs(blue_z) <= 0.15 if group == "blue_side" else blue_z <= -0.96


def _prepare(
    sim: DiamondSim, seed: int, group: str, staged_count: int
) -> tuple[_TurnPrefix, int, dict[int, int], TurnFrames]:
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(_eligible(sim, group))
    if not candidates.size:
        raise ExpertFailure("no_requested_orientation")
    cube = int(rng.choice(candidates))
    prefix = _TurnPrefix(sim)
    others = [idx for idx in range(CUBE_COUNT) if idx != cube]
    slots = rng.permutation(CUBE_COUNT)[:staged_count].tolist()
    staged_cubes = rng.permutation(others)[:staged_count].tolist()
    occupied = dict(zip(slots, staged_cubes, strict=True))
    for slot, idx in occupied.items():
        prefix._stage(idx, slot)

    prefix.capture_turn = True
    try:
        prefix._quarter_turn(cube, sim.cube_rotations[cube].as_matrix())
    except _TurnReady as ready:
        frames = ready.frames
    else:
        raise RuntimeError("Turn prefix did not stop after the physical grasp")
    finally:
        prefix.capture_turn = False
    if prefix.lift.held[cube] < LIFT_HOLD_STEPS or not _eligible(sim, group)[cube]:
        raise ExpertFailure("unstable_or_wrong_orientation_hold")
    supported, touched = _cube_contacts(sim)
    other_bodies = {sim.cubes[idx] for idx in others}
    if not other_bodies <= supported or other_bodies & touched:
        raise ExpertFailure("other_cubes_disturbed_during_pick")
    if staged_assignments(prefix) != occupied:
        raise ExpertFailure("initial_staging_changed")
    return prefix, cube, occupied, frames


def _released_at_turn(sim: DiamondSim, cube: int, supported: set[int], touched: set[int]) -> bool:
    position = sim.cube_positions[cube]
    dof = int(sim.cube_joints[cube].dofadr[0])
    velocity = sim.data.qvel[dof : dof + 6]
    return (
        np.linalg.norm(position[:2] - TURN_XY) <= 0.018
        and abs(position[2] - HALF_CUBE) <= HEIGHT_TOLERANCE
        and sim.cubes[cube] in supported
        and sim.cubes[cube] not in touched
        and np.linalg.norm(velocity[:3]) <= 0.01
        and np.linalg.norm(velocity[3:]) <= 0.25
    )


class _TurnTeacher(MotionTracing, WaypointTracing, Expert):
    def __init__(self, prefix: _TurnPrefix, cube: int, occupied: dict[int, int]) -> None:
        super().__init__(prefix.sim)
        self.target = prefix.target.copy()
        self.cube, self.occupied, self.hold = cube, occupied, 0

    def _step(self, action: np.ndarray) -> None:
        if len(self.action_log) == MAX_STEPS:
            raise ExpertFailure("turn_step_limit")
        super()._step(action)
        supported, touched = _cube_contacts(self.sim)
        if _staging_disturbed(self, self.occupied, supported, touched):
            raise ExpertFailure("staged_cube_disturbed")
        blue_up = self.sim.cube_rotations.as_matrix()[self.cube, 2, 2] >= 0.96
        released = blue_up and _released_at_turn(self.sim, self.cube, supported, touched)
        self.hold = self.hold + 1 if released else 0

    def turn_and_settle(self, frames: TurnFrames, down: bool) -> None:
        self._turn_held(self.cube, *frames)
        rotation = self.sim.cube_rotations[self.cube].as_matrix()
        if down and rotation[2, 2] < 0.96 and not self._released():
            self._move(self.target, settle=4)
            rotation = self.sim.cube_rotations[self.cube].as_matrix()
        if rotation[2, 2] < 0.96:
            if not down or abs(rotation[2, 2]) > 0.15:
                raise ExpertFailure("unexpected_first_turn_orientation")
            if not self._released():
                raise ExpertFailure("first_turn_not_settled")
            self._quarter_turn(self.cube, rotation)
        if self.hold < HOLD_STEPS:
            self._move(self.target, settle=HOLD_STEPS - self.hold)
        if self.hold < HOLD_STEPS:
            raise ExpertFailure("turn_not_settled_blue_up")

    def _released(self) -> bool:
        return _released_at_turn(self.sim, self.cube, *_cube_contacts(self.sim))


def _verify_end(sim: DiamondSim, *, cube: int, occupied: dict[int, int]) -> bool:
    return (
        sim.cube_rotations.as_matrix()[cube, 2, 2] >= 0.96
        and _released_at_turn(sim, cube, *_cube_contacts(sim))
        and staged_assignments(Expert(sim)) == occupied
    )


def collect(
    root: Path, domain: str, episodes_per_stratum: int, attempts: int, max_staged: int
) -> None:
    if root.exists():
        raise ValueError(f"Turn dataset already exists: {root}")
    if not 0 < episodes_per_stratum <= attempts <= STRATUM_SEED_COUNT or not 0 <= max_staged <= 2:
        raise ValueError("Require valid episode/attempt quotas and 0–2 prior staged cubes")

    episodes, plans, contexts, histories, strata = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for group_i, group in enumerate(TURN_GROUPS):
                for staged_count in range(max_staged + 1):
                    offset = TRAIN_OFFSETS[domain] + STRATUM_SEED_COUNT * (
                        3 * group_i + staged_count
                    )
                    admission, teacher_failures = Counter(), Counter()
                    attempted = admitted = recorded = 0
                    for seed in seeds("train", offset, attempts):
                        attempted += 1
                        try:
                            sim.reset(seed, group, domain=domain)
                        except RuntimeError:
                            admission["layout_sampling_failed"] += 1
                            continue
                        try:
                            prefix, cube, occupied, frames = _prepare(
                                sim, seed, group, staged_count
                            )
                        except ExpertFailure as error:
                            admission[str(error).partition(" for cube ")[0]] += 1
                            continue
                        admitted += 1
                        start = _held_snapshot(prefix, "held_turn", occupied)
                        teacher = _TurnTeacher(prefix, cube, occupied)
                        try:
                            teacher._label_phase(
                                TaskPhase.TURN,
                                cube,
                                teacher.turn_and_settle,
                                frames,
                                group == "blue_down",
                            )
                        except ExpertFailure as error:
                            teacher_failures[str(error).partition(" for cube ")[0]] += 1
                            continue
                        actions, labels = traced_labels(teacher, include_phases=True)
                        plan = RecoveryPlan(
                            actions,
                            labels,
                            _integration(sim),
                            type(teacher).__name__,
                            teacher.spans,
                        )
                        if dataset is None:
                            dataset = _create_dataset(root, f"local/diamond-held-turn-{domain}")
                        snapshot, context = _write_recovery(
                            sim,
                            dataset,
                            root,
                            len(episodes),
                            start,
                            plan,
                            verify=partial(_verify_end, cube=cube, occupied=occupied),
                        )
                        episodes.append(
                            dict(
                                seed=seed,
                                group=group,
                                arm_profile=sim.layout.arm_profile,
                                domain=domain,
                                prefix_steps=start.step,
                                event=start.event,
                                staged_cubes=staged_count,
                                occupied_slots=start.occupied_slots,
                                held_cube=cube,
                                teacher=plan.teacher,
                                steps=len(actions),
                                snapshot=snapshot,
                            )
                        )
                        plans.append(plan)
                        contexts.append(context)
                        histories.append(start.motion_prehistory)
                        recorded += 1
                        print(domain, group, staged_count, seed, len(actions), flush=True)
                        if recorded == episodes_per_stratum:
                            break
                    strata.append(
                        dict(
                            group=group,
                            staged_cubes=staged_count,
                            seed_offset=offset,
                            requested=episodes_per_stratum,
                            attempted=attempted,
                            admitted=admitted,
                            recorded=recorded,
                            start_rejections=admission,
                            teacher_rejections=teacher_failures,
                        )
                    )
        finally:
            if dataset is not None:
                dataset.finalize()

    requested = len(TURN_GROUPS) * (max_staged + 1) * episodes_per_stratum
    report = dict(
        domain=domain,
        outcome="held_turn",
        state_spec="mjSTATE_INTEGRATION",
        requested_episodes=requested,
        quota_complete=len(episodes) == requested,
        strata=strata,
        episodes=episodes,
    )
    root.mkdir(parents=True, exist_ok=True)
    if episodes:
        _write_recovery_sidecars(root, episodes, plans, contexts, histories)
    (root / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["quota_complete"]:
        raise RuntimeError(f"Recorded {len(episodes)}/{requested} requested turns")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=30)
    parser.add_argument("--attempts-per-stratum", type=int, default=150)
    parser.add_argument("--max-staged", type=int, default=2)
    args = parser.parse_args()
    collect(
        args.root,
        args.domain,
        args.episodes_per_stratum,
        args.attempts_per_stratum,
        args.max_staged,
    )


if __name__ == "__main__":
    main()
