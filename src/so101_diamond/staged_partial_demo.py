"""Collect verified assembly continuations from physically staged starts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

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


def _prepare(
    sim: DiamondSim, seed: int, staged_count: int
) -> tuple[_PlacementPrefix, dict[int, int]]:
    prefix = _PlacementPrefix(sim)
    occupied = _stage_prefix(
        prefix, np.random.default_rng(seed), list(range(CUBE_COUNT)), staged_count
    )
    if staged_assignments(prefix) != occupied:
        raise ExpertFailure("initial_staging_changed")
    if reason := _loose_rejection(sim):
        raise ExpertFailure(reason)
    return prefix, occupied


def collect(root: Path, domain: str, episodes_per_stratum: int, attempts: int) -> None:
    if root.exists():
        raise ValueError(f"Partial assembly dataset already exists: {root}")
    if not 0 < episodes_per_stratum <= attempts <= STRATUM_SEED_COUNT:
        raise ValueError("Require 1 ≤ episodes per stratum ≤ attempts per stratum ≤ 3000")

    episodes, plans, contexts, histories, strata = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for i in range(CUBE_COUNT - 1):
                staged_count = i + 1
                offset = TRAIN_OFFSETS[domain] + STRATUM_SEED_COUNT * i
                group_order = FACE_NAMES[i:] + FACE_NAMES[:i]
                quotas = _group_quotas("mixed", episodes_per_stratum).values()
                remaining = dict(zip(group_order, quotas, strict=True))
                start_rejections, teacher_rejections = Counter(), Counter()
                attempted = admitted = recorded = 0
                for seed, group in _balanced_requests(remaining, seeds("train", offset, attempts)):
                    attempted += 1
                    try:
                        sim.reset(seed, group, domain=domain)
                    except RuntimeError:
                        start_rejections["layout_sampling_failed"] += 1
                        continue
                    try:
                        prefix, occupied = _prepare(sim, seed, staged_count)
                    except ExpertFailure as error:
                        start_rejections[str(error).partition(" for cube ")[0]] += 1
                        continue
                    admitted += 1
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
                    print(domain, group, staged_count, seed, len(actions), flush=True)
                strata.append(
                    dict(
                        staged_cubes=staged_count,
                        seed_offset=offset,
                        requested=episodes_per_stratum,
                        attempted=attempted,
                        admitted=admitted,
                        recorded=recorded,
                        remaining_by_group=remaining,
                        start_rejections=start_rejections,
                        teacher_rejections=teacher_rejections,
                    )
                )
        finally:
            if dataset is not None:
                dataset.finalize()

    requested = (CUBE_COUNT - 1) * episodes_per_stratum
    report = dict(
        domain=domain,
        outcome="staged_partial",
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
        raise RuntimeError(f"Recorded {len(episodes)}/{requested} requested continuations")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=60)
    parser.add_argument("--attempts-per-stratum", type=int, default=300)
    args = parser.parse_args()
    collect(args.root, args.domain, args.episodes_per_stratum, args.attempts_per_stratum)


if __name__ == "__main__":
    main()
