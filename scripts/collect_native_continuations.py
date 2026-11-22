"""Collect full training continuations from exact native first-held snapshots."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from act_slot_relabel import audit as audit_act_slots
from audit_first_held_command import fixture_rows
from native_held_release import EVENT, _attempt_slot, _restore_fixture, write_json

from so101_diamond.expert import OPEN, ExpertFailure
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import SPLIT_SIZE, _create_dataset, seeds
from so101_diamond.motion_trace import MotionTracing
from so101_diamond.partial_demo import PartialAssemblyExpert
from so101_diamond.recovery import (
    RecoveryPlan,
    _integration,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import WaypointTracing, traced_labels

OBJECTIVE = "native_held_assembly_continuation"


class _HeldContinuation(MotionTracing, WaypointTracing, PartialAssemblyExpert):
    def __init__(self, sim: DiamondSim, staged: dict[int, int]):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.protected = staged.copy()

    def _step(self, action: np.ndarray) -> None:
        super()._step(action)
        if self.protected and _staging_disturbed(self, self.protected, *_cube_contacts(self.sim)):
            raise ExpertFailure("staged_cube_disturbed_during_continuation")

    def _compress(self) -> None:
        self.protected.clear()
        super()._compress()

    def run(self) -> bool:
        if len(self.protected) < CUBE_COUNT:
            return super().run()
        self.placed = [self.protected[slot] for slot in range(CUBE_COUNT)]
        self._compress()
        self._gripper(OPEN, settle=HOLD_STEPS)
        return self.sim.succeeded


def _plan(sim, fixture, probe) -> RecoveryPlan:
    prefix, reason = _attempt_slot(sim, probe, fixture.cube, fixture.slot, fixture.occupied)
    if prefix is None:
        raise ExpertFailure(f"initial_held_release: {reason}")
    if not np.array_equal(prefix.terminal, _integration(sim)):
        raise RuntimeError("Held placement plan did not leave its exact terminal state")
    continuation = _HeldContinuation(sim, fixture.occupied | {fixture.slot: fixture.cube})
    if not continuation.run():
        raise ExpertFailure("continuation_outside_final_tolerances")
    actions, labels = traced_labels(continuation, include_phases=True)
    offset = len(prefix.actions)
    spans = [
        *prefix.spans,
        *(
            replace(span, start=span.start + offset, stop=span.stop + offset)
            for span in continuation.spans
        ),
    ]
    return RecoveryPlan(
        np.concatenate((prefix.actions, actions)),
        np.concatenate((prefix.labels, labels)),
        _integration(sim),
        type(continuation).__name__,
        spans,
    )


def _plan_targets(sim, fixture, probe, slots):
    rejected = []
    for slot in slots:
        if rejected:
            _restore(sim, fixture.start)
            if not np.array_equal(_integration(sim), fixture.start.integration):
                raise RuntimeError("Candidate retry did not restore the exact held snapshot")
        try:
            target = fixture if slot == fixture.slot else replace(fixture, slot=slot)
            plan = _plan(sim, target, probe)
        except ExpertFailure as error:
            rejected.append({"slot": slot, "reason": str(error)})
        else:
            return plan, slot, rejected
    return None, None, rejected


def collect(
    root: Path,
    sources: list[Path],
    limit: int | None,
    *,
    act_slot_path: Path | None = None,
    audit_only: bool = False,
) -> None:
    if root.exists():
        raise FileExistsError(root)
    if audit_only and act_slot_path is None:
        raise ValueError("An ACT slot path is required for audit")
    fixtures = list(
        fixture_rows(sources, EVENT, seeds("train", 0, SPLIT_SIZE), True, split="train")
    )[:limit]
    if not fixtures:
        raise ValueError("No admitted training first-held fixtures")
    selected_seeds = [row["seed"] for _, row in fixtures]
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("Training fixture seed IDs must be distinct across domains")
    manifests = list(dict.fromkeys(manifest.resolve() for manifest, _ in fixtures))
    checkpoints = {json.loads(manifest.read_text()).get("checkpoint") for manifest in manifests}
    if len(checkpoints) != 1 or not all(isinstance(path, str) and path for path in checkpoints):
        raise ValueError("Expected first-held fixtures captured from one Q checkpoint")
    checkpoint = next(iter(checkpoints))
    path_report = {}
    decisions = {}
    if act_slot_path is not None:
        path_report = audit_act_slots(fixtures, act_slot_path, checkpoint, audit_only=audit_only)
        if audit_only:
            write_json(root, path_report)
            print(
                f"{path_report['matched_eligible']} eligible matched fixtures, "
                f"{path_report['planned_changes']} proposed target changes",
                flush=True,
            )
            return
        if not path_report["matched_eligible"]:
            raise ValueError("No eligible ACT paths match these fixtures")
        decisions = {row["seed"]: row for row in path_report["decisions"]}

    rows, rejected, plans, contexts, histories = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for manifest, source in fixtures:
                fixture, probe = _restore_fixture(sim, manifest, source)
                provenance = dict(
                    seed=source["seed"],
                    domain=source["domain"],
                    group=source["group"],
                    arm_profile=source["arm_profile"],
                    event=fixture.start.event,
                    prefix_steps=fixture.start.step,
                    staged_cubes=fixture.start.staged_count,
                    occupied_slots=fixture.start.occupied_slots,
                    held_cube=fixture.cube,
                    target_slot=fixture.slot,
                    source_manifest=str(manifest.resolve()),
                    source_snapshot=source["snapshot"],
                )
                decision = decisions.get(source["seed"])
                targets = decision["teacher_candidates"] if decision else [fixture.slot]
                plan, target, trial_rejections = _plan_targets(sim, fixture, probe, targets)
                if decision:
                    provenance.update(
                        canonical_slot=fixture.slot,
                        target_rule=decision["rule"],
                        target_rejections=trial_rejections,
                    )
                if plan is None:
                    reason = trial_rejections[-1]["reason"]
                    rejected.append({**provenance, "reason": reason})
                    print(f"{source['seed']} rejected {reason}", flush=True)
                    continue
                provenance["target_slot"] = target
                if dataset is None:
                    dataset = _create_dataset(
                        root, "local/diamond-native-continuations", use_videos=True
                    )
                snapshot, context = _write_recovery(
                    sim, dataset, root, len(rows), fixture.start, plan, use_videos=True
                )
                rows.append(
                    {
                        **provenance,
                        "steps": len(plan.actions),
                        "teacher": plan.teacher,
                        "snapshot": snapshot,
                    }
                )
                plans.append(plan)
                contexts.append(context)
                histories.append(fixture.start.motion_prehistory)
                print(f"{source['seed']} completed {len(plan.actions)} ticks", flush=True)
        finally:
            if dataset is not None:
                dataset.finalize()
    if rows:
        _write_recovery_sidecars(root, rows, plans, contexts, histories)
    if path_report:
        path_report["verified_changes"] = sum(
            row["target_slot"] != row["canonical_slot"] for row in rows
        )
    write_json(
        root / "generation.json",
        {
            "outcome": "spatial_dagger_recovery",
            "objective": OBJECTIVE,
            "split": "train",
            "checkpoint": checkpoint,
            "state_spec": "mjSTATE_INTEGRATION",
            "train_seed_start": min(selected_seeds),
            "train_seed_stop": max(selected_seeds) + 1,
            "requested_episodes": len(fixtures),
            "quota_complete": len(rows) == len(fixtures),
            "episodes": rows,
            "rejections": rejected,
            **({"act_slot_path": path_report} if path_report else {}),
        },
    )
    if not rows:
        raise RuntimeError("No strict full continuations were verified")
    print(f"{len(rows)}/{len(fixtures)} strict full continuations", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new video dataset directory or audit JSON output")
    parser.add_argument("fixtures", type=Path, nargs="+", help="native training fixture roots")
    parser.add_argument("--limit", type=int, help="cap attempted snapshots for a timing smoke")
    parser.add_argument(
        "--act-slot-path", type=Path, help="training ACT path NPZ with its JSON report"
    )
    parser.add_argument(
        "--audit-only", action="store_true", help="report target overlap without replay"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    if args.audit_only and args.act_slot_path is None:
        parser.error("--audit-only requires --act-slot-path (NPZ or report JSON)")
    collect(
        args.root,
        args.fixtures,
        args.limit,
        act_slot_path=args.act_slot_path,
        audit_only=args.audit_only,
    )


if __name__ == "__main__":
    main()
