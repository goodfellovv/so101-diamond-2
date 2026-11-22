"""Rebuild a native first-held training source with canonical vacant-slot labels."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from native_held_release import (
    CANONICAL_SLOT_ORDER,
    EVENT,
    _plan_for_slot,
    _restore_fixture,
    write_json,
)

from so101_diamond.expert import Expert
from so101_diamond.learning import SPLIT_SIZE, _create_dataset
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _write_recovery, _write_recovery_sidecars
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim


def _admitted_episodes(source: Path, data: dict) -> list[dict]:
    if (
        data.get("split") != "train"
        or data.get("outcome") != "spatial_dagger_recovery"
        or data.get("objective") != EVENT
        or data.get("capture", {}).get("moment") != "first-held"
        or data.get("domain") not in PLACEMENT_DOMAINS
        or not data.get("episodes")
    ):
        raise ValueError(f"Expected admitted first-held training snapshots in {source}")
    start, stop = data["train_seed_start"], data["train_seed_stop"]
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= SPLIT_SIZE:
        raise ValueError(f"Invalid training seed range in {source}")
    episodes = data["episodes"]
    seed_ids, snapshots = set(), set()
    for row in episodes:
        seed, snapshot = row["seed"], row["snapshot"]
        if (
            type(seed) is not int
            or not start <= seed < stop
            or seed in seed_ids
            or snapshot in snapshots
            or row.get("event") != EVENT
            or row.get("capture") != "first-held"
            or row.get("domain") != data["domain"]
            or row.get("group") not in FACE_NAMES
        ):
            raise ValueError(f"Invalid or duplicate first-held episode for seed {seed} in {source}")
        seed_ids.add(seed)
        snapshots.add(snapshot)
    return episodes


def _rebuild(
    sim: DiamondSim, source: Path, data: dict, episodes: list[dict], root: Path
) -> tuple[list[dict], dict[str, int]]:
    dataset = _create_dataset(root, f"local/canonical-first-held-{data['domain']}")
    updated, plans, joint_contexts, motion_histories = [], [], [], []
    rejected = Counter()
    try:
        for index, original in enumerate(episodes):
            fixture, _ = _restore_fixture(sim, source, original)
            placement = _plan_for_slot(sim, fixture, CANONICAL_SLOT_ORDER, rejected)
            if placement is None:
                raise RuntimeError(
                    f"No feasible slot for previously admitted seed {original['seed']}"
                )
            plan, slot_report = placement
            expected = fixture.occupied | {slot_report["target_slot"]: fixture.cube}
            snapshot, context = _write_recovery(
                sim,
                dataset,
                root,
                index,
                fixture.start,
                plan,
                verify=lambda replay, expected=expected: (
                    staged_assignments(Expert(replay)) == expected
                ),
            )
            shutil.copyfile(source.parent / original["snapshot"], root / snapshot)
            updated.append(
                original
                | slot_report
                | {
                    "teacher": plan.teacher,
                    "steps": len(plan.actions),
                    "snapshot": snapshot,
                    "source_snapshot": original["snapshot"],
                    "source_target_slot": original["target_slot"],
                }
            )
            plans.append(plan)
            joint_contexts.append(context)
            motion_histories.append(fixture.start.motion_prehistory)
            print(
                f"seed {original['seed']}: slot {original['target_slot']} → "
                f"{slot_report['target_slot']} in {len(plan.actions)} ticks",
                flush=True,
            )
    finally:
        dataset.finalize()
    _write_recovery_sidecars(root, updated, plans, joint_contexts, motion_histories)
    return updated, dict(rejected)


def relabel(source: Path, output: Path) -> None:
    source = (source / "generation.json" if source.is_dir() else source).resolve()
    if (
        output.is_symlink()
        or output.resolve().is_relative_to(source.parent)
        or (output.exists() and (not output.is_dir() or any(output.iterdir())))
    ):
        raise ValueError("Choose a new or empty output outside the source directory")
    raw_manifest = source.read_bytes()
    data = json.loads(raw_manifest)
    episodes = _admitted_episodes(source, data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".relabel-first-held-", dir=output.parent) as temporary:
        staged = Path(temporary) / "relabelled"
        with DiamondSim() as sim:
            updated, rejected = _rebuild(sim, source, data, episodes, staged)
        (staged / "source-generation.json").write_bytes(raw_manifest)
        write_json(
            staged / "generation.json",
            data
            | {
                "capture": data["capture"] | {"slot_strategy": CANONICAL_SLOT_ORDER},
                "episodes": updated,
                "relabelled_from": {
                    "manifest": str(source),
                    "sha256": hashlib.sha256(raw_manifest).hexdigest(),
                    "teacher_rejections": rejected,
                    "changed_slots": sum(
                        row["source_target_slot"] != row["target_slot"] for row in updated
                    ),
                },
            },
        )
        staged.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use the output as a replacement raw source when merging, with the same seeds.",
    )
    parser.add_argument("source", type=Path, help="raw training root or generation.json")
    parser.add_argument("output", type=Path, help="new replacement raw training directory")
    args = parser.parse_args()
    relabel(args.source, args.output)


if __name__ == "__main__":
    main()
