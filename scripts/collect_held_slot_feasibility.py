"""Branch the existing release teacher over all slots of exact first-held starts."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from audit_first_held_command import fixture_rows
from native_held_release import EVENT, _attempt_slot, _restore_fixture, write_json

from so101_diamond.learning import SPLIT_SIZE, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CAMERAS, CUBE_COUNT
from so101_diamond.sim import DiamondSim


def all_slots(sim, fixture, probe):
    """Return −1 for occupied, 0 for teacher failure, and 1 for verified release."""
    results = np.full(CUBE_COUNT, -1, dtype=np.int8)
    attempts = []
    for slot in range(CUBE_COUNT):
        if slot in fixture.occupied:
            attempts.append({"slot": slot, "outcome": "occupied"})
            continue
        _restore(sim, fixture.start)
        if not np.array_equal(_integration(sim), fixture.start.integration):
            raise RuntimeError("Counterfactual start differs from the recorded state")
        begin = perf_counter()
        plan, reason = _attempt_slot(sim, probe, fixture.cube, slot, fixture.occupied)
        results[slot] = int(plan is not None)
        attempts.append({
            "slot": slot,
            "outcome": "verified_release" if plan is not None else "teacher_failed",
            "reason": reason,
            "steps": len(plan.actions) if plan is not None else None,
            "seconds": perf_counter() - begin,
        })
    _restore(sim, fixture.start)
    return results, attempts


def collect(fixtures, split, output):
    images, joints, labels, rows = [], [], [], []
    started = perf_counter()
    with DiamondSim() as sim:
        for manifest, row in fixtures:
            fixture, probe = _restore_fixture(sim, manifest, row)
            measurement = sim.observe()
            status, attempts = all_slots(sim, fixture, probe)
            if status[fixture.slot] != 1:
                reason = attempts[fixture.slot]["reason"]
                raise RuntimeError(f"Recorded slot replay failed at seed {row['seed']}: {reason}")
            images.append(np.stack([measurement[f"observation.images.{view}"] for view in CAMERAS]))
            joints.append(measurement["observation.state"])
            labels.append(status)
            rows.append({"fixture": row, "manifest": str(manifest), "slots": attempts})
            print(f"{row['domain']} {row['seed']} {status.tolist()}", flush=True)

    _save(output, {
        "rgb": np.stack(images),
        "q": np.stack(joints),
        "seed": np.asarray([row["fixture"]["seed"] for row in rows], dtype=np.int64),
        "slot_status": np.stack(labels),
        "split": np.asarray(split),
    })
    counts = Counter(slot["outcome"] for row in rows for slot in row["slots"])
    write_json(output.with_suffix(".json"), {
        "objective": "held_slot_teacher_counterfactuals",
        "official_score_eligible": False,
        "split": split,
        "labels": {"-1": "occupied", "0": "teacher_failed", "1": "verified_release"},
        "fixtures": len(rows),
        "slots": dict(counts),
        "seconds": perf_counter() - started,
        "episodes": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .npz with a separate JSON outcomes report")
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, help="cap fixtures for a timing smoke test")
    args = parser.parse_args()
    if (
        args.output.suffix != ".npz"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Require new output paths and a positive limit")
    cases = list(fixture_rows(
        args.fixtures, EVENT, seeds(args.split, 0, SPLIT_SIZE), args.allow_incomplete_fixtures,
        split=args.split,
    ))[: args.limit]
    if not cases:
        raise ValueError("No admitted first-held fixtures")
    collect(cases, args.split, args.output)


if __name__ == "__main__":
    main()
