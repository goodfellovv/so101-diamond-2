"""Label all vacant slot and loose body choices on exact stage-two training snapshots."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from collect_native_next_slot import OUTCOME, _finish
from collect_native_seating_repairs import _LabeledRepair, _sha
from native_held_release import _read_start, write_json

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _loose_rejection, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim

MAX_STEPS = 520
SAFE_INPUTS = ("rgb", "q", "joint_history", "motion_history")


def _sources(roots):
    receipts, rows, identities, origins = [], [], set(), {}
    for root in roots:
        path = root.resolve() / "generation.json"
        data = json.loads(path.read_text())
        if (
            data["split"] != "train"
            or data["outcome"] != OUTCOME
            or data["official_score_eligible"] is not False
        ):
            raise ValueError(f"Expected native next-slot train receipts in {path}")
        accepted = [
            trial | attempt
            for trial in data["trials"]
            for attempt in trial["attempts"]
            if attempt.get("admission") == "accepted"
        ]
        episodes = data["episodes"]
        order = list(range(len(episodes)))
        if (
            len(episodes) != data["accepted_episodes"]
            or [episode["episode_index"] for episode in episodes] != order
            or [trial["episode_index"] for trial in accepted] != order
            or {episode["seed"] for episode in episodes} != set(data["training_seeds"])
        ):
            raise ValueError(f"Source episode order disagrees in {path}")
        receipts.append(dict(path=str(path), sha256=_sha(path), episodes=len(episodes)))
        for row, trial in zip(episodes, accepted, strict=True):
            seed = row["source_seed"]
            origin = (seed, row["domain"], row["native_opening_tick"], row["native_frame_tick"])
            frame = trial["frame_receipt"]
            variation = row["variant"]
            original = variation is None
            entropy = None if original else tuple(variation["rng_seed"])
            expected_prefix = origin[3] + (0 if original else row["actual_variant"]["settle_ticks"])
            if (
                row["staged_cubes"] != 2
                or trial["staged_cubes"] != 2
                or row["event"] != OUTCOME
                or not 0 <= seed < SPLIT_SIZE
                or (seed, origin[1], *origin[2:])
                != (trial["seed"], trial["domain"], trial["opening_tick"], trial["tick"])
                or seed != row["seed"]
                or row["prefix_steps"] != expected_prefix
                or row["variant"] != trial["variant"]
                or (not original and entropy[1:] != (seed, *origin[2:], variation["index"]))
                or trial["desired_slot"] != row["desired_slot"]
                or trial["target_cube"] != row["target_cube"]
                or trial["outcome"] != "repaired"
                or trial["prior_staging_retained"] is not True
                or trial["stable_ticks"] < HOLD_STEPS
            ):
                raise ValueError(f"Invalid stage-two train episode in {path}, seed {seed}")
            key = (origin, entropy)
            if key in identities or origins.setdefault(origin, frame) != frame:
                raise ValueError(f"Duplicate variant or inconsistent original frame in {path}")
            identities.add(key)
            rows.append((path, row, trial))
    return receipts, rows


def _restore_features(sim, path, row, trial):
    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    start = _read_start(sim, path, row)
    _restore(sim, start)
    occupied = {int(slot): cube for slot, cube in trial["protected_staged"].items()}
    probe = Expert(sim)
    if (
        len(occupied) != 2
        or len(set(occupied.values())) != 2
        or sorted(occupied) != row["occupied_slots"]
        or staged_assignments(probe) != occupied
        or _loose_rejection(sim) is not None
        or _staging_disturbed(probe, occupied, *_cube_contacts(sim))
        or not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(sim.state, start.joint_history[-1])
    ):
        raise RuntimeError(
            f"Starting state disagrees with stage-two receipt for seed {row['seed']}"
        )
    observed = sim.observe()
    rgb = np.stack([observed[key] for key in CAMERA_KEYS])
    q = sim.state.copy()
    evidence = dict(
        rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
        q_sha256=sha256(q.tobytes()).hexdigest(),
        integration_sha256=sha256(start.integration.tobytes()).hexdigest(),
    )
    original = trial["frame_receipt"]
    if row["variant"] is None and (
        evidence["rgb_sha256"] != original["rgb_sha256"]
        or not np.array_equal(q, np.asarray(original["q_rad"], dtype=np.float32))
    ):
        raise RuntimeError(
            f"Restored RGB/q differs from native source frame for seed {row['seed']}"
        )
    frames = start.joint_history
    history = frames[np.maximum(len(frames) - 1 - np.asarray(HISTORY_AGES), 0)]
    return start, occupied, (rgb, q, history, start.motion_prehistory), evidence


def _verified_branch(sim, start, occupied, target, slot):
    _restore(sim, start)
    teacher = _LabeledRepair(sim, target, slot, occupied)
    teacher.tick_limit = MAX_STEPS
    evidence = teacher.repair()
    strictly_possible = evidence["outcome"] == "repaired"
    if strictly_possible:
        terminal, hold = _integration(sim), sim._hold
        if not _finish(sim, teacher, target, slot, occupied, hold):
            strictly_possible = False
            evidence["outcome"] = "wrong_terminal_mapping"
        else:
            _restore(sim, start)
            for action in teacher.action_log:
                sim.step(action)
            if not _finish(sim, teacher, target, slot, occupied, hold) or not np.array_equal(
                _integration(sim), terminal
            ):
                raise RuntimeError("Exact stage-two counterfactual replay diverged")
    branch = evidence | dict(target_cube=target, feasible=strictly_possible)
    replay = (teacher, terminal, hold) if strictly_possible else None
    return branch, replay


def _branch(sim, start, occupied, target, slot):
    return _verified_branch(sim, start, occupied, target, slot)[0]


def _slot(sim, start, occupied, slot):
    body_ids = sorted(set(range(CUBE_COUNT)).difference(occupied.values()))
    branches = [_branch(sim, start, occupied, body, slot) for body in body_ids]
    best = min((x["servo_ticks"] for x in branches if x["feasible"]), default=None)
    return dict(
        slot=slot, feasible=best is not None, fastest_verified_ticks=best, attempts=branches
    )


def _select_rows(rows, limit):
    if limit is None:
        return rows
    # Include base frames and exact variants in a small replay smoke.
    originals = (entry for entry in rows if entry[1]["variant"] is None)
    variants = (entry for entry in rows if entry[1]["variant"] is not None)
    paired = (entry for pair in zip_longest(originals, variants) for entry in pair if entry)
    return list(islice(paired, limit))


def collect(output, roots, limit):
    receipts, rows = _sources(roots)
    rows = _select_rows(rows, limit)
    if not rows:
        raise ValueError("No exact stage-two snapshots in the supplied train receipts")
    features, labels, states = [], [], set()
    with DiamondSim() as sim:
        for index, (path, row, trial) in enumerate(rows):
            start, occupied, inputs, evidence = _restore_features(sim, path, row, trial)
            state_hash = evidence["integration_sha256"]
            if state_hash in states:
                raise ValueError(f"Duplicate exact integration state for seed {row['seed']}")
            states.add(state_hash)
            slots = [
                _slot(sim, start, occupied, slot)
                for slot in range(CUBE_COUNT)
                if slot not in occupied
            ]
            baseline = next(slot for slot in slots if slot["slot"] == row["desired_slot"])
            source = next(b for b in baseline["attempts"] if b["target_cube"] == row["target_cube"])
            if not source["feasible"] or source["servo_ticks"] != row["steps"]:
                raise RuntimeError(f"Original source teacher branch differs for seed {row['seed']}")
            fastest = min(
                (slot["fastest_verified_ticks"] for slot in slots if slot["feasible"]),
                default=None,
            )
            labels.append(
                dict(
                    **{
                        key: row[key]
                        for key in (
                            "seed",
                            "domain",
                            "group",
                            "arm_profile",
                            "native_opening_tick",
                            "native_frame_tick",
                            "variant",
                        )
                    },
                    feature_index=index,
                    group_key=f"{row['domain']}:{row['seed']}",
                    source_manifest=str(path),
                    source_episode_index=row["episode_index"],
                    source_snapshot=row["snapshot"],
                    source_selected_slot=row["desired_slot"],
                    source_selected_cube=row["target_cube"],
                    original_frame_receipt=trial["frame_receipt"],
                    observation_receipt=evidence,
                    protected_staged=occupied,
                    slots=slots,
                    fastest_verified_slots=[
                        slot["slot"]
                        for slot in slots
                        if slot["feasible"] and slot["fastest_verified_ticks"] == fastest
                    ],
                )
            )
            features.append(inputs)

    output.mkdir()
    np.savez_compressed(
        output / "features.npz",
        **{
            key: np.stack(value)
            for key, value in zip(SAFE_INPUTS, zip(*features, strict=True), strict=True)
        },
    )
    write_json(
        output / "generation.json",
        dict(
            outcome="stage_two_slot_readiness_teacher_labels",
            split="train",
            official_score_eligible=False,
            cameras=CAMERA_KEYS,
            allowed_inputs=SAFE_INPUTS,
            max_servo_ticks=MAX_STEPS,
            strict_stability_ticks=HOLD_STEPS,
            origin_groups=len({row["group_key"] for row in labels}),
            snapshots=len(labels),
            slot_labels=sum(len(row["slots"]) for row in labels),
            branch_attempts=sum(len(cell["attempts"]) for row in labels for cell in row["slots"]),
            feasible_slots_per_snapshot=dict(
                Counter(sum(cell["feasible"] for cell in row["slots"]) for row in labels)
            ),
            feature_file_sha256=_sha(output / "features.npz"),
            sources=receipts,
            rows=labels,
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
    with TemporaryDirectory(prefix=".stage-two-labels-", dir=output.parent) as temporary:
        root = Path(temporary) / "labels"
        collect(root, args.sources, args.limit)
        root.rename(output)


if __name__ == "__main__":
    main()
