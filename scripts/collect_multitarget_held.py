"""Record training PLACE branches for every reachable slot from exact held snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_first_held_command import fixture_rows
from native_held_release import EVENT, _attempt_slot, _restore_fixture, write_json

from so101_diamond.expert import Expert
from so101_diamond.learning import SPLIT_SIZE, _create_dataset, seeds
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    _integration,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import _write_labels

OBJECTIVE = "held_multitarget_placement"
EXPERT_PREFIX = "exact_expert_reference"
DESIRED_SLOT_FILE = "desired-slot.npy"


def _training_sources(sources, limit):
    fixtures = list(
        fixture_rows(sources, EVENT, seeds("train", 0, SPLIT_SIZE), True, split="train")
    )[:limit]
    if not fixtures:
        raise ValueError("No admitted training first-held fixtures")
    provenance = {}
    for manifest, row in fixtures:
        if row["domain"] not in PLACEMENT_DOMAINS:
            raise ValueError(f"Invalid fixture domain in {manifest}")
        if manifest not in provenance:
            report = json.loads(manifest.read_text())
            checkpoint = report.get("checkpoint", "")
            if checkpoint is None and (
                report.get("outcome") == "expert_reference_held_fixtures"
                and report.get("prefix_source") == EXPERT_PREFIX
            ):
                provenance[manifest] = (None, EXPERT_PREFIX)
            elif (
                isinstance(checkpoint, str)
                and checkpoint
                and (report.get("outcome") == "spatial_dagger_recovery")
            ):
                provenance[manifest] = (checkpoint, "native_act")
            else:
                raise ValueError(f"Unrecognized training snapshot provenance in {manifest}")
        if provenance[manifest][0] is None and row.get("prefix_source") != EXPERT_PREFIX:
            raise ValueError(
                f"Expert fixture does not declare its exact replay prefix in {manifest}"
            )
    prefixes = set(provenance.values())
    if len(prefixes) != 1:
        raise ValueError("Use training fixtures with one checkpoint or one expert-prefix cohort")
    return fixtures, prefixes.pop()


def collect(root: Path, sources: list[Path], limit: int | None) -> None:
    if root.exists():
        raise FileExistsError(root)
    fixtures, (checkpoint, prefix_source) = _training_sources(sources, limit)
    source_seeds = [row["seed"] for _, row in fixtures]
    rows, plans, contexts, histories, rejected = [], [], [], [], []
    seen, accepted_sources = set(), set()
    dataset = None
    with DiamondSim() as sim:
        try:
            for manifest, row in fixtures:
                fixture, probe = _restore_fixture(sim, manifest, row)
                start, held, occupied = fixture.start, fixture.cube, fixture.occupied
                ctrl = sim.data.ctrl[sim.actions].copy()
                for slot in range(CUBE_COUNT):
                    if slot in occupied:
                        continue
                    key = (row["domain"], row["seed"], slot)
                    if key in seen:
                        raise ValueError(f"Duplicate placement branch {key}")
                    seen.add(key)
                    _restore(sim, start)
                    if (
                        not np.array_equal(_integration(sim), start.integration)
                        or not np.array_equal(sim.state, start.joint_history[-1])
                        or not np.array_equal(sim.data.ctrl[sim.actions], ctrl)
                    ):
                        raise RuntimeError(
                            f"Placement branch start differs from the snapshot: {key}"
                        )
                    identity = dict(
                        seed=row["seed"],
                        source_seed=row["seed"],
                        domain=row["domain"],
                        desired_slot=slot,
                        source_manifest=str(manifest.resolve()),
                        source_snapshot=row["snapshot"],
                    )
                    plan, reason = _attempt_slot(sim, probe, held, slot, occupied)
                    if plan is None:
                        rejected.append({**identity, "reason": reason})
                        continue
                    if dataset is None:
                        dataset = _create_dataset(
                            root, "local/diamond-held-multitarget", use_videos=True
                        )
                    expected = occupied | {slot: held}
                    snapshot, context = _write_recovery(
                        sim,
                        dataset,
                        root,
                        len(rows),
                        start,
                        plan,
                        verify=lambda replay, expected=expected: (
                            staged_assignments(Expert(replay)) == expected
                        ),
                        use_videos=True,
                    )
                    rows.append(
                        dict(
                            **identity,
                            episode_index=len(rows),
                            group=row["group"],
                            arm_profile=row["arm_profile"],
                            event=start.event,
                            prefix_steps=start.step,
                            staged_cubes=start.staged_count,
                            occupied_slots=start.occupied_slots,
                            occupied=occupied,
                            held_cube=held,
                            teacher=plan.teacher,
                            steps=len(plan.actions),
                            snapshot=snapshot,
                        )
                    )
                    plans.append(plan)
                    contexts.append(context)
                    histories.append(start.motion_prehistory)
                    accepted_sources.add(key[:2])
                print(
                    f"{row['domain']} {row['seed']} placements recorded so far {len(rows)}",
                    flush=True,
                )
        finally:
            if dataset is not None:
                dataset.finalize()
    if rows:
        _write_recovery_sidecars(root, rows, plans, contexts, histories)
        desired = np.asarray([row["desired_slot"] for row in rows], dtype=np.int8)
        _write_labels(root / DESIRED_SLOT_FILE, np.repeat(desired, [row["steps"] for row in rows]))
    write_json(
        root / "generation.json",
        {
            "outcome": "held_placement",
            "objective": OBJECTIVE,
            "split": "train",
            "split_key": "source_seed",
            "checkpoint": checkpoint,
            "prefix_source": prefix_source,
            "state_spec": "mjSTATE_INTEGRATION",
            "desired_slot_file": DESIRED_SLOT_FILE,
            "train_seed_start": min(source_seeds),
            "train_seed_stop": max(source_seeds) + 1,
            "source_fixtures": len(fixtures),
            "source_fixtures_with_verified_release": len(accepted_sources),
            "requested_episodes": len(seen),
            "quota_complete": len(rows) == len(seen),
            "episodes": rows,
            "rejections": rejected,
        },
    )
    if not rows:
        raise RuntimeError("No strict held placement branches were verified")
    print(
        f"{len(rows)}/{len(seen)} verified slot branches from {len(fixtures)} fixtures", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new video dataset root")
    parser.add_argument("fixtures", type=Path, nargs="+", help="train first-held fixture roots")
    parser.add_argument(
        "--limit", type=int, help="cap original fixtures, retaining every vacant branch"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    collect(args.root, args.fixtures, args.limit)


if __name__ == "__main__":
    main()
