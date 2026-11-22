"""Collect strict PLACE demonstrations from physically held blue-up starts."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from .expert import Expert, ExpertFailure
from .held_placement_eval import MAX_STEPS, _PlacementPrefix, _PlacementScore
from .learning import _balanced_requests, _create_dataset, _group_quotas, seeds
from .motion import MotionController
from .motion_trace import MotionTracing
from .partial_demo import staged_assignments
from .recovery import (
    RecoveryPlan,
    RecoveryStart,
    _integration,
    _restore,
    _snapshot,
    _write_recovery,
    _write_recovery_sidecars,
)
from .scene import CUBE_COUNT
from .sim import FPS, HOLD_STEPS, HOME, PLACEMENT_DOMAINS, DiamondSim
from .waypoint_labels import TaskPhase, WaypointTracing, traced_labels

TRAIN_OFFSETS = {"grid": 960_000, "continuous": 970_000}
DAGGER_OFFSETS = {"grid": 980_000, "continuous": 990_000}
STRATUM_SEED_COUNT = 2_500

type PlacementCandidate = tuple[RecoveryStart, tuple[int, ...]]
type PlacementSampler = Callable[
    [_PlacementPrefix, int, dict[int, int], int, str], list[PlacementCandidate]
]


class _PlacementTeacher(MotionTracing, WaypointTracing, Expert):
    def __init__(self, prefix: _PlacementPrefix, cube: int, occupied: dict[int, int]) -> None:
        super().__init__(prefix.sim)
        self.target = prefix.target.copy()
        self.score = _PlacementScore(self, cube, occupied)

    def _step(self, action) -> None:
        if len(self.action_log) == MAX_STEPS:
            raise ExpertFailure("placement_step_limit")
        super()._step(action)
        self.score.observe()
        if self.score.disturbed:
            raise ExpertFailure("staged_cube_disturbed")

    def place_and_settle(self, cube: int, slot: int) -> None:
        self._place_held(cube, slot, *self._held_pose(cube))
        if self.score.hold < HOLD_STEPS:
            self._move(self.target, settle=HOLD_STEPS - self.score.hold)
        if self.score.hold < HOLD_STEPS or self.score.slot != slot:
            raise ExpertFailure("placement_not_settled")


def _held_snapshot(prefix: _PlacementPrefix, event: str, occupied: dict[int, int]) -> RecoveryStart:
    sim = prefix.sim
    controller = MotionController(
        sim.model,
        initial=sim.state,
        nominal=HOME,
        frequency=FPS,
        read_pinch=lambda: sim.data.site_xpos[prefix.site],
        send=prefix._step,
    )
    return _snapshot(
        sim,
        prefix.history,
        len(prefix.action_log),
        event,
        len(occupied),
        occupied_slots=tuple(sorted(occupied)),
        motion_prehistory=prefix.motion_prehistory(controller),
    )


def _plan_placement(
    prefix: _PlacementPrefix,
    cube: int,
    slot: int,
    occupied: dict[int, int],
    *,
    start: RecoveryStart | None = None,
) -> tuple[RecoveryStart, RecoveryPlan]:
    recovery = start is not None
    if start is None:
        start = _held_snapshot(prefix, "held_placement", occupied)
    else:
        _restore(prefix.sim, start)
    teacher = _PlacementTeacher(prefix, cube, occupied)
    if recovery:
        teacher.target = prefix.sim.data.ctrl[prefix.sim.actions].copy()
    teacher._label_phase(TaskPhase.PLACE, cube, teacher.place_and_settle, cube, slot)
    actions, labels = traced_labels(teacher, include_phases=True)
    return start, RecoveryPlan(
        actions, labels, _integration(prefix.sim), type(teacher).__name__, teacher.spans
    )


def _recover_placement(prefix, cube, occupied, candidates):
    failure = "no_teacher_continuation"
    for start, slots in candidates:
        for slot in slots:
            try:
                _, plan = _plan_placement(prefix, cube, slot, occupied, start=start)
                if staged_assignments(prefix) != occupied | {slot: cube}:
                    raise ExpertFailure("unexpected_terminal_staging")
                return start, plan, slot
            except ExpertFailure as error:
                failure = str(error)
    raise ExpertFailure(failure)


def collect(
    root: Path,
    domain: str,
    episodes_per_stratum: int,
    attempts_per_stratum: int,
    *,
    sample_failed: PlacementSampler | None = None,
    actor_options: dict | None = None,
) -> None:
    if root.exists():
        raise ValueError(f"Placement dataset already exists: {root}")
    if not 0 < episodes_per_stratum <= attempts_per_stratum <= STRATUM_SEED_COUNT:
        raise ValueError("Require 1 ≤ episodes per stratum ≤ attempts per stratum ≤ 2500")

    offsets = TRAIN_OFFSETS if sample_failed is None else DAGGER_OFFSETS
    outcome = "held_placement" if sample_failed is None else "held_placement_dagger"
    episodes, plans, contexts, histories, strata = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for staged_count in range(CUBE_COUNT):
                offset = offsets[domain] + STRATUM_SEED_COUNT * staged_count
                remaining = _group_quotas("mixed", episodes_per_stratum)
                candidates = seeds("train", offset, attempts_per_stratum)
                start_rejections, teacher_rejections = Counter(), Counter()
                attempted = holds = admitted = recorded = 0
                for seed, group in _balanced_requests(remaining, candidates):
                    attempted += 1
                    try:
                        sim.reset(seed, group, domain=domain)
                    except RuntimeError:
                        start_rejections["layout_sampling_failed"] += 1
                        continue
                    prefix = _PlacementPrefix(sim)
                    try:
                        cube, slot, occupied = prefix.start(seed, staged_count)
                    except ExpertFailure as error:
                        reason = str(error)
                        start_rejections[
                            reason if reason.startswith("initial_") else "expert_failed"
                        ] += 1
                        continue
                    holds += 1
                    recovery_starts = None
                    if sample_failed is not None:
                        try:
                            recovery_starts = sample_failed(prefix, cube, occupied, seed, group)
                        except ExpertFailure as error:
                            start_rejections[str(error)] += 1
                            continue
                    admitted += 1
                    try:
                        if recovery_starts is None:
                            start, plan = _plan_placement(prefix, cube, slot, occupied)
                        else:
                            start, plan, slot = _recover_placement(
                                prefix, cube, occupied, recovery_starts
                            )
                    except ExpertFailure as error:
                        teacher_rejections[str(error).split(":")[0]] += 1
                        continue

                    if dataset is None:
                        name = outcome.replace("_", "-")
                        dataset = _create_dataset(root, f"local/diamond-{name}-{domain}")
                    expected = occupied | {slot: cube}
                    snapshot, context = _write_recovery(
                        sim,
                        dataset,
                        root,
                        len(episodes),
                        start,
                        plan,
                        verify=lambda replay, expected=expected: (
                            staged_assignments(Expert(replay)) == expected
                        ),
                    )
                    episodes.append(
                        {
                            "seed": seed,
                            "group": group,
                            "arm_profile": sim.layout.arm_profile,
                            "domain": domain,
                            "prefix_steps": start.step,
                            "event": start.event,
                            "staged_cubes": staged_count,
                            "occupied_slots": start.occupied_slots,
                            "held_cube": cube,
                            "target_slot": slot,
                            "teacher": plan.teacher,
                            "steps": len(plan.actions),
                            "snapshot": snapshot,
                        }
                    )
                    if recovery_starts is not None:
                        episodes[-1]["policy_prefix_steps"] = start.step - len(prefix.action_log)
                    plans.append(plan)
                    contexts.append(context)
                    histories.append(start.motion_prehistory)
                    remaining[group] -= 1
                    recorded += 1
                    print(
                        f"{domain} {staged_count} staged {seed} {len(plan.actions)} steps",
                        flush=True,
                    )
                strata.append(
                    {
                        "staged_cubes": staged_count,
                        "seed_offset": offset,
                        "requested": episodes_per_stratum,
                        "attempted": attempted,
                        "admitted": admitted,
                        "recorded": recorded,
                        "start_rejections": dict(start_rejections),
                        "teacher_rejections": dict(teacher_rejections),
                    }
                )
                if sample_failed is not None:
                    strata[-1]["physical_holds"] = holds
        finally:
            if dataset is not None:
                dataset.finalize()

    requested = CUBE_COUNT * episodes_per_stratum
    report = {
        "domain": domain,
        "outcome": outcome,
        "state_spec": "mjSTATE_INTEGRATION",
        "requested_episodes": requested,
        "quota_complete": len(episodes) == requested,
        "strata": strata,
        "episodes": episodes,
    }
    if actor_options is not None:
        report["actor"] = actor_options
    root.mkdir(parents=True, exist_ok=True)
    if episodes:
        _write_recovery_sidecars(root, episodes, plans, contexts, histories)
    (root / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["quota_complete"]:
        raise RuntimeError(f"Recorded {len(episodes)}/{requested} requested placements")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=45)
    parser.add_argument("--attempts-per-stratum", type=int, default=225)
    args = parser.parse_args()
    collect(args.root, args.domain, args.episodes_per_stratum, args.attempts_per_stratum)


if __name__ == "__main__":
    main()
