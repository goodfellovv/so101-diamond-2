"""Render train-only same-cube, same-slot repairs from exact native ACT frames."""

import argparse
import json
from collections import Counter
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from native_held_release import write_json
from probe_native_seating_repair import (
    _cohort,
    _frames,
    _GuardedRepair,
    _repair_context,
    _replay_frame,
)

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import _create_dataset
from so101_diamond.motion_trace import MotionTracing
from so101_diamond.recovery import (
    RecoveryPlan,
    RecoveryStart,
    _integration,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.sim import DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, WaypointTracing, _write_labels, traced_labels

OUTCOME = "native_seating_repair"


class _LabeledRepair(_GuardedRepair, MotionTracing, WaypointTracing, Expert):
    def repair(self):
        return self._label_phase(TaskPhase.PLACE, self.score.cube, super().repair)


def _train_inputs(cohorts):
    previous = set()
    inputs = []
    for root, scored in cohorts:
        manifest = root.resolve() / "generation.json"
        scored = scored.resolve()
        rows = _cohort(manifest, scored, previous, split="train")
        capture = json.loads(manifest.read_text())
        context = capture["seating_shadow"].get("repair_context", {})
        if (
            context.get("features") != ["joint_history", "motion_prehistory"]
            or "primary" not in context.get("kinds", ())
            or context.get("split", "train") != "train"
        ):
            raise ValueError(f"Native training repair context is missing or invalid in {manifest}")
        inputs.append((manifest, scored, rows))
    return inputs, previous


def _prefix(sim, manifest, sample, receipt, staged):
    history, motions = _repair_context(sim, manifest, sample)
    frame = sim.observe()
    rgb = np.stack([frame[key] for key in CAMERA_KEYS])
    if sha256(rgb.tobytes()).hexdigest() != receipt["frame_receipt"]["rgb_sha256"]:
        raise ValueError("The replay renderer differs from the archived native RGB frame")
    return RecoveryStart(
        _integration(sim),
        sim._hold,
        history,
        sample["tick"],
        OUTCOME,
        len(staged),
        tuple(sorted(staged)),
        motions,
    )


def _verify_terminal(teacher, cube, slot, staged, goal_hold, sim):
    supported, touched = _cube_contacts(sim)
    body = sim.cubes[cube]
    return (
        sim._hold == goal_hold
        and body in supported
        and body not in touched
        and teacher._staged(cube, slot)
        and not _staging_disturbed(teacher, staged, supported, touched)
    )


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def collect(root, cohorts):
    inputs, seeds = _train_inputs(cohorts)
    episodes, plans, contexts, prehistories = [], [], [], []
    events, sources, receipts = [], [], set()
    dataset = None
    with DiamondSim() as sim:
        try:
            for source, (manifest, score_file, rows) in enumerate(inputs):
                sources.append(
                    {
                        "capture": str(manifest),
                        "capture_sha256": _sha(manifest),
                        "score": str(score_file),
                        "score_sha256": _sha(score_file),
                    }
                )
                for item, row, sample, physical in _frames(rows):
                    item["source_cohort"] = source
                    events.append(item)
                    if "admission" in item:
                        continue
                    cube, slot = item["released_cube"], item["intended_slot"]
                    staged, receipt = _replay_frame(sim, manifest, row, sample, physical)
                    frame = receipt["frame_receipt"]
                    key = (frame["rgb_sha256"], tuple(frame["q_rad"]))
                    if key in receipts:
                        raise ValueError("Duplicate exact native repair observation")
                    receipts.add(key)
                    item.update(receipt, protected_staged=staged, raw_features=sample["features"])
                    teacher = _LabeledRepair(sim, cube, slot, staged)
                    if cube in staged.values() or _staging_disturbed(
                        teacher, staged, *_cube_contacts(sim)
                    ):
                        item["admission"] = "prior_or_released_cube_not_free"
                        continue
                    start = _prefix(sim, manifest, sample, receipt, staged)
                    result = teacher.repair()
                    item.update(result)
                    if result["outcome"] != "repaired":
                        item["admission"] = "teacher_rejected"
                        continue
                    actions, labels = traced_labels(teacher, include_phases=True)
                    phases = labels[:, -1].astype(np.int8)
                    if (
                        not np.all(labels[:, -2] == cube)
                        or TaskPhase.PICK not in phases
                        or TaskPhase.PLACE not in phases
                    ):
                        raise RuntimeError(
                            "Repair motion phases do not label the same cube throughout"
                        )
                    plan = RecoveryPlan(
                        actions, labels, _integration(sim), type(teacher).__name__, teacher.spans
                    )
                    hold = sim._hold
                    if dataset is None:
                        dataset = _create_dataset(
                            root, "local/diamond-native-seating-repair", use_videos=True
                        )
                    index = len(episodes)
                    snapshot, history = _write_recovery(
                        sim,
                        dataset,
                        root,
                        index,
                        start,
                        plan,
                        verify=partial(_verify_terminal, teacher, cube, slot, staged, hold),
                        use_videos=True,
                    )
                    item.update(admission="accepted", episode_index=index)
                    episodes.append(
                        {
                            "episode_index": index,
                            "seed": row["seed"],
                            "source_seed": row["seed"],
                            "group": row["group"],
                            "domain": row["domain"],
                            "arm_profile": row["arm_profile"],
                            "desired_slot": slot,
                            "released_cube": cube,
                            "event": start.event,
                            "prefix_steps": start.step,
                            "staged_cubes": start.staged_count,
                            "occupied_slots": start.occupied_slots,
                            "steps": len(actions),
                            "source_cohort": source,
                            "native_opening_tick": row["opening_tick"],
                            "snapshot": snapshot,
                        }
                    )
                    plans.append(plan)
                    contexts.append(history)
                    prehistories.append(start.motion_prehistory)
        finally:
            if dataset is not None:
                dataset.finalize()
    if episodes:
        _write_recovery_sidecars(root, episodes, plans, contexts, prehistories)
        slots = np.repeat(
            np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8),
            [row["steps"] for row in episodes],
        )
        _write_labels(root / "desired-slot.npy", slots)
    write_json(
        root / "generation.json",
        {
            "outcome": OUTCOME,
            "split": "train",
            "official_score_eligible": False,
            "use_videos": True,
            "dataset_created": bool(episodes),
            "desired_slot_sidecar": "desired-slot.npy" if episodes else None,
            "requested_seeds": len(seeds),
            "training_seeds": [row["seed"] for row in episodes],
            "sources": sources,
            "admissions": dict(Counter(row["admission"] for row in events)),
            "teacher_outcomes": dict(Counter(row["outcome"] for row in events if "outcome" in row)),
            "trials": events,
            "episodes": episodes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CAPTURE", "SCORED"),
    )
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        parser.error("Choose an unused dataset output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        root = Path(scratch) / "dataset"
        collect(root, args.cohort)
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)


if __name__ == "__main__":
    main()
