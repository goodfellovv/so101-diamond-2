"""Collect verified assembly continuations from physically staged starts."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import ExpertFailure
from .held_placement_demo import _held_snapshot
from .held_placement_eval import _cube_contacts, _PlacementPrefix, _stage_prefix, _staging_disturbed
from .learning import _balanced_requests, _create_dataset, _group_quotas, seeds
from .motion_trace import MotionTracing
from .partial_demo import PartialAssemblyExpert, staged_assignments
from .recovery import (
    RecoveryPlan,
    _integration,
    _loose_rejection,
    _write_recovery,
    _write_recovery_sidecars,
)
from .scene import CUBE_COUNT
from .sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim
from .waypoint_labels import WaypointTracing, traced_labels

TRAIN_OFFSETS = {"grid": 880_000, "continuous": 890_000}
STRATUM_SEED_COUNT = 3_000
DEFAULT_WRONG_HEADINGS = (-90, 90)


class _PartialTeacher(MotionTracing, WaypointTracing, PartialAssemblyExpert):
    def __init__(self, prefix: _PlacementPrefix, occupied: dict[int, int]) -> None:
        super().__init__(prefix.sim)
        self.target = prefix.target.copy()
        self.occupied = occupied
        self.compressing = False

    def _step(self, action: np.ndarray) -> None:
        super()._step(action)
        if not self.compressing and _staging_disturbed(
            self, self.occupied, *_cube_contacts(self.sim)
        ):
            raise ExpertFailure("preseated_cube_disturbed")

    def _compress(self) -> None:
        self.compressing = True
        super()._compress()


def _stage_wrong_heading(
    prefix: _PlacementPrefix, occupied: dict[int, int], heading: float
) -> None:
    sim = prefix.sim
    slot = next(slot for slot in range(CUBE_COUNT) if slot not in occupied)
    cube = next(cube for cube in range(CUBE_COUNT) if cube not in occupied.values())
    goal = sim.goal_rotations
    quaternions = goal.as_quat()
    quaternions[slot] = (goal[slot] * Rotation.from_euler("z", heading, degrees=True)).as_quat()
    sim.goal_rotations = Rotation.from_quat(quaternions)
    try:
        prefix._stage(cube, slot)
        if staged_assignments(prefix) != occupied | {slot: cube}:
            raise ExpertFailure("wrong_heading_not_released_in_vacant_slot")
    finally:
        sim.goal_rotations = goal


def _prepare(
    sim: DiamondSim, seed: int, staged_count: int, wrong_heading: float | None
) -> tuple[_PlacementPrefix, dict[int, int]]:
    prefix = _PlacementPrefix(sim)
    occupied = _stage_prefix(
        prefix, np.random.default_rng(seed), list(range(CUBE_COUNT)), staged_count
    )
    if wrong_heading is not None:
        _stage_wrong_heading(prefix, occupied, wrong_heading)
    if staged_assignments(prefix) != occupied:
        raise ExpertFailure("initial_staging_changed")
    if reason := _loose_rejection(sim):
        raise ExpertFailure(reason)
    return prefix, occupied


def collect(
    root: Path,
    domain: str,
    episodes_per_stratum: int,
    attempts: int,
    *,
    staged_count: int | None = None,
    seed_offset: int | None = None,
    wrong_heading_fraction: float = 0,
    wrong_headings: tuple[float, ...] = DEFAULT_WRONG_HEADINGS,
) -> None:
    if root.exists():
        raise ValueError(f"Partial assembly dataset already exists: {root}")
    if not 0 < episodes_per_stratum <= attempts <= STRATUM_SEED_COUNT:
        raise ValueError("Require 1 ≤ episodes per stratum ≤ attempts per stratum ≤ 3000")
    if not 0 <= wrong_heading_fraction <= 1:
        raise ValueError("Wrong-heading fraction must be between zero and one")
    if staged_count is not None and not 1 <= staged_count < CUBE_COUNT:
        raise ValueError("Staged count must be one to three")
    if not wrong_headings or any(not math.isfinite(a) or a % 360 == 0 for a in wrong_headings):
        raise ValueError("Wrong headings must be finite nonzero rotations in degrees")

    counts = tuple(range(1, CUBE_COUNT)) if staged_count is None else (staged_count,)
    if seed_offset is None:
        seed_offset = TRAIN_OFFSETS[domain] + STRATUM_SEED_COUNT * (counts[0] - 1)
    seed_ranges = [
        seeds("train", seed_offset + STRATUM_SEED_COUNT * i, attempts) for i in range(len(counts))
    ]

    episodes, plans, contexts, histories, strata = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for staged_count, candidates in zip(counts, seed_ranges, strict=True):
                i = staged_count - 1
                group_order = FACE_NAMES[i:] + FACE_NAMES[:i]
                quotas = _group_quotas("mixed", episodes_per_stratum).values()
                remaining = dict(zip(group_order, quotas, strict=True))
                start_rejections, teacher_rejections = Counter(), Counter()
                heading_counts = dict(attempted=0, admitted=0, recorded=0)
                attempted = admitted = recorded = 0
                for seed, group in _balanced_requests(remaining, candidates):
                    attempted += 1
                    heading = None
                    if staged_count == CUBE_COUNT - 1 and wrong_heading_fraction:
                        rng = np.random.default_rng([seed, 1])
                        if rng.random() < wrong_heading_fraction:
                            heading = rng.choice(wrong_headings).item()
                            heading_counts["attempted"] += 1
                    try:
                        sim.reset(seed, group, domain=domain)
                    except RuntimeError:
                        start_rejections["layout_sampling_failed"] += 1
                        continue
                    try:
                        prefix, occupied = _prepare(sim, seed, staged_count, heading)
                    except ExpertFailure as error:
                        start_rejections[str(error).partition(" for cube ")[0]] += 1
                        continue
                    admitted += 1
                    heading_counts["admitted"] += int(heading is not None)
                    start = _held_snapshot(prefix, "staged_partial", occupied)
                    teacher = _PartialTeacher(prefix, occupied)
                    try:
                        if not teacher.run():
                            raise ExpertFailure("strict_assembly_unsuccessful")
                    except ExpertFailure as error:
                        teacher_rejections[str(error).partition(" for cube ")[0]] += 1
                        continue

                    actions, labels = traced_labels(teacher, include_phases=True)
                    plan = RecoveryPlan(
                        actions, labels, _integration(sim), "PartialAssemblyExpert", teacher.spans
                    )
                    if dataset is None:
                        dataset = _create_dataset(root, f"local/diamond-staged-partial-{domain}")
                    snapshot, context = _write_recovery(
                        sim, dataset, root, len(episodes), start, plan
                    )
                    episodes.append(
                        dict(
                            seed=seed,
                            group=group,
                            domain=domain,
                            arm_profile=sim.layout.arm_profile,
                            prefix_steps=start.step,
                            event=start.event,
                            staged_cubes=staged_count,
                            occupied_slots=start.occupied_slots,
                            slot_to_cube=occupied,
                            wrong_heading_deg=heading,
                            teacher=plan.teacher,
                            steps=len(actions),
                            snapshot=snapshot,
                        )
                    )
                    plans.append(plan)
                    contexts.append(context)
                    histories.append(start.motion_prehistory)
                    remaining[group] -= 1
                    recorded += 1
                    heading_counts["recorded"] += int(heading is not None)
                    print(domain, group, staged_count, seed, len(actions), flush=True)
                strata.append(
                    dict(
                        staged_cubes=staged_count,
                        seed_offset=candidates.start,
                        requested=episodes_per_stratum,
                        attempted=attempted,
                        admitted=admitted,
                        recorded=recorded,
                        remaining_by_group=remaining,
                        start_rejections=start_rejections,
                        teacher_rejections=teacher_rejections,
                        wrong_headings=heading_counts,
                    )
                )
        finally:
            if dataset is not None:
                dataset.finalize()

    requested = len(counts) * episodes_per_stratum
    report = dict(
        domain=domain,
        outcome="staged_partial",
        state_spec="mjSTATE_INTEGRATION",
        requested_episodes=requested,
        wrong_heading_fraction=wrong_heading_fraction,
        wrong_headings_deg=wrong_headings,
        quota_complete=len(episodes) == requested,
        strata=strata,
        episodes=episodes,
    )
    root.mkdir(parents=True, exist_ok=True)
    if episodes:
        _write_recovery_sidecars(root, episodes, plans, contexts, histories)
    (root / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["quota_complete"]:
        raise RuntimeError(f"Recorded {len(episodes)}/{requested} requested continuations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=60)
    parser.add_argument("--attempts-per-stratum", type=int, default=300)
    parser.add_argument("--staged-count", type=int, choices=range(1, CUBE_COUNT))
    parser.add_argument("--seed-offset", type=int, help="first attempted training seed offset")
    parser.add_argument(
        "--wrong-heading-fraction",
        type=float,
        default=0,
        help="fraction of three-staged attempts with the fourth cube misoriented",
    )
    parser.add_argument(
        "--wrong-headings",
        nargs="+",
        type=float,
        default=DEFAULT_WRONG_HEADINGS,
        help="candidate yaw errors in degrees, sampled uniformly",
    )
    args = parser.parse_args()
    collect(
        args.root,
        args.domain,
        args.episodes_per_stratum,
        args.attempts_per_stratum,
        staged_count=args.staged_count,
        seed_offset=args.seed_offset,
        wrong_heading_fraction=args.wrong_heading_fraction,
        wrong_headings=tuple(args.wrong_headings),
    )


if __name__ == "__main__":
    main()
