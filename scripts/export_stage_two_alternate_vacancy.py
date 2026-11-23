"""Export one fastest verified alternate-vacancy teaching clip per stage-two snapshot."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from collect_native_next_slot import _finish
from collect_native_seating_repairs import _sha
from label_stage_two_slot_readiness import (
    MAX_STEPS,
    _restore_features,
    _select_rows,
    _sources,
    _verified_branch,
)
from native_held_release import write_json

from so101_diamond.learning import _create_dataset
from so101_diamond.recovery import RecoveryPlan, _write_recovery, _write_recovery_sidecars
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, _write_labels, traced_labels

OUTCOME = "alternate_native_next_slot"


def _cohorts(receipts):
    cohorts, remap = [], {}
    for receipt in receipts:
        path = Path(receipt["path"])
        data = json.loads(path.read_text())
        for index, cohort in enumerate(data["sources"]):
            if cohort not in cohorts:
                cohorts.append(cohort)
            remap[path, index] = cohorts.index(cohort)
    return cohorts, remap


def _counterfactual(sim, start, occupied, origin):
    slot = next(
        cell
        for cell in range(CUBE_COUNT)
        if cell not in occupied and cell != origin["desired_slot"]
    )
    bodies = sorted(set(range(CUBE_COUNT)).difference(occupied.values()))
    blue_z = sim.cube_rotations.as_matrix()[:, 2, 2]
    branches = []
    plans = []
    for cube in bodies:
        evidence, replay = _verified_branch(sim, start, occupied, cube, slot)
        face = (
            "blue_up"
            if blue_z[cube] >= 0.96
            else ("blue_down" if blue_z[cube] <= -0.96 else "blue_side")
        )
        evidence.update(
            desired_slot=slot,
            active_face=face,
            admission="feasible" if replay is not None else "teacher_rejected",
        )
        branches.append(evidence)
        if replay is not None:
            plans.append((evidence, replay))
    winner = min(
        plans, key=lambda pair: (pair[0]["servo_ticks"], pair[0]["target_cube"]), default=None
    )
    return slot, branches, winner


def _write_clip(sim, dataset, root, index, start, occupied, path, origin, selected, replay):
    teacher, terminal, hold = replay
    cube, slot = selected["target_cube"], selected["desired_slot"]
    actions, labels = traced_labels(teacher, include_phases=True)
    phases = labels[:, -1].astype(np.int8)
    if (
        not np.all(labels[:, -2] == cube)
        or not {TaskPhase.PICK, TaskPhase.PLACE}.issubset(phases)
        or (selected["active_face"] != "blue_up" and TaskPhase.TURN not in phases)
        or TaskPhase.COMPRESS in phases
    ):
        raise RuntimeError("Alternate branch lost strict active cube or phase labels")
    plan = RecoveryPlan(actions, labels, terminal, "AlternateNextSlot", teacher.spans)
    verify = partial(_finish, teacher=teacher, cube=cube, slot=slot, occupied=occupied, hold=hold)
    snapshot, history = _write_recovery(
        sim,
        dataset,
        root,
        index,
        start,
        plan,
        use_videos=True,
        verify=verify,
    )
    # Start was already restored from this source. Keep its exact serialized provenance.
    original = path.parent / origin["snapshot"]
    digest = _sha(original)
    copyfile(original, root / snapshot)
    return snapshot, digest, plan, history


def collect(root, roots, limit):
    receipts, rows = _sources(roots)
    cohorts, remap = _cohorts(receipts)
    rows = _select_rows(rows, limit)
    if not rows:
        raise ValueError("No stage-two training snapshots to export")
    episodes, trials, plans, histories, prefixes = [], [], [], [], []
    refused, states = Counter(), set()
    dataset = None
    with DiamondSim() as sim:
        try:
            for path, source, receipt in rows:
                start, occupied, _, observation = _restore_features(sim, path, source, receipt)
                state = observation["integration_sha256"]
                if state in states:
                    raise ValueError(f"Duplicate alternate start for {source['seed']}")
                states.add(state)
                source_index = remap[path, source["source_cohort"]]
                goal, branches, winner = _counterfactual(sim, start, occupied, source)
                trial = {
                    key: receipt[key]
                    for key in (
                        "seed",
                        "domain",
                        "arm_profile",
                        "opening_tick",
                        "tick",
                        "released_cube",
                        "intended_slot",
                        "frame_receipt",
                        "staged_cubes",
                        "variant_index",
                        "protected_staged",
                    )
                }
                trial.update(
                    source_cohort=source_index,
                    source_manifest=str(path),
                    source_episode_index=source["episode_index"],
                    source_selected_slot=source["desired_slot"],
                    source_selected_cube=source["target_cube"],
                    exact_observation=observation,
                    alternate_slot=goal,
                    attempts=branches,
                )
                trials.append(trial)
                if winner is None:
                    refused[goal] += 1
                    continue
                selected, replay = winner
                if dataset is None:
                    dataset = _create_dataset(
                        root, "local/diamond-alternate-next-slot", use_videos=True
                    )
                index = len(episodes)
                snapshot, digest, plan, history = _write_clip(
                    sim,
                    dataset,
                    root,
                    index,
                    start,
                    occupied,
                    path,
                    source,
                    selected,
                    replay,
                )
                selected.update(
                    admission="accepted",
                    episode_index=index,
                    variant=source["variant"],
                    actual_variant=source["actual_variant"],
                )
                episodes.append(
                    source
                    | dict(
                        event=OUTCOME,
                        episode_index=index,
                        source_cohort=source_index,
                        desired_slot=goal,
                        target_cube=selected["target_cube"],
                        target_face=selected["active_face"],
                        steps=len(plan.actions),
                        macro_ticks=[span.stop - span.start for span in plan.spans],
                        snapshot=snapshot,
                        source_manifest=str(path),
                        source_episode_index=source["episode_index"],
                        source_snapshot=source["snapshot"],
                        source_snapshot_sha256=digest,
                        source_selected_slot=source["desired_slot"],
                        source_selected_cube=source["target_cube"],
                        exact_observation=observation,
                    )
                )
                plans.append(plan)
                histories.append(history)
                prefixes.append(start.motion_prehistory)
        finally:
            if dataset is not None:
                dataset.finalize()

    if episodes:
        _write_recovery_sidecars(root, episodes, plans, histories, prefixes)
        slots = np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8)
        _write_labels(
            root / "desired-slot.npy", np.repeat(slots, [row["steps"] for row in episodes])
        )
    write_json(
        root / "generation.json",
        dict(
            outcome=OUTCOME,
            split="train",
            official_score_eligible=False,
            use_videos=True,
            desired_slot_sidecar="desired-slot.npy" if episodes else None,
            requested_episodes=len(rows),
            accepted_episodes=len(episodes),
            max_steps=MAX_STEPS,
            stability_ticks=HOLD_STEPS,
            training_seeds=sorted({row["seed"] for row in episodes}),
            sources=cohorts,
            source_raw_receipts=receipts,
            refusals_by_slot=dict(refused),
            selection="strict exact replay and minimum servo ticks among both loose bodies",
            trials=trials,
            episodes=episodes,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+", help="native stage-two training raw roots")
    parser.add_argument("--limit", type=int, help="cap snapshots for a mixed base/variant smoke")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Use a new output directory and a positive optional limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage-two-alternate-", dir=output.parent) as temporary:
        root = Path(temporary) / "raw"
        collect(root, args.sources, args.limit)
        root.rename(output)


if __name__ == "__main__":
    main()
