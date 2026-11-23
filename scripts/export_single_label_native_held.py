#!/usr/bin/env python3
"""Export one verified PLACE target per exact native held integration."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_held_place import _place, _terminal
from native_held_release import _read_start, write_json
from prepare_data import episode_stops, load_frame_labels, load_macro_labels, staged_output

from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.learning import SPLIT_SIZE, _create_dataset
from so101_diamond.recovery import _restore, _write_recovery, _write_recovery_sidecars
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase


@dataclass(frozen=True)
class Candidate:
    kind: str
    manifest: Path
    row: dict
    protected: dict[int, int]
    slot: int
    slot_reason: str
    preferred_slot: int
    held_receipt: dict | None = None
    q_prefix: dict | None = None


def _sha(array):
    return sha256(array.tobytes()).hexdigest()


def _manifest(path, sources):
    path = path.resolve()
    payload = path.read_bytes()
    sources[str(path)] = sha256(payload).hexdigest()
    data = json.loads(payload)
    if data["split"] != "train":
        raise ValueError(f"Training fixture required: {path}")
    return data


def _current(root, sources):
    manifest = root.resolve() / "generation.json"
    data = _manifest(manifest, sources)
    if (
        data["outcome"] != "native_q_held_place"
        or data["official_score_eligible"] is not False
        or data["q_cadence"] != 6
    ):
        raise ValueError(f"Unexpected native held source: {manifest}")
    episode_rows = data["episodes"]
    inputs = {}
    visited = set()
    for trial in data["trials"]:
        branches = [branch for branch in trial["branches"] if branch["admission"] == "accepted"]
        if not branches:
            continue
        proof = trial["held_receipt"]
        if trial["held_admission"] != "admitted" or proof["integration_sha256"] in visited:
            raise ValueError(f"Repeated or unverified held integration in {manifest}")
        visited.add(proof["integration_sha256"])
        origin_path = Path(trial["source_manifest"]).resolve()
        if origin_path not in inputs:
            origin = _manifest(origin_path, sources)
            if origin["outcome"] != "native_next_slot" or origin["official_score_eligible"]:
                raise ValueError(f"Unexpected native held origin: {origin_path}")
            inputs[origin_path] = origin["episodes"]
        original = inputs[origin_path][trial["source_episode_index"]]
        if original["variant"] is not None or any(
            trial[key] != original[key]
            for key in ("seed", "domain", "staged_cubes", "occupied_slots")
        ):
            raise ValueError(f"Native held source was altered: {trial['seed']}")
        preferred = original["desired_slot"]
        selected = min(
            branches,
            key=lambda branch: (
                branch["desired_slot"] != preferred,
                branch["steps"],
                branch["desired_slot"],
            ),
        )
        row = episode_rows[selected["episode_index"]]
        if any(
            row[key] != selected[key] for key in ("episode_index", "desired_slot", "steps")
        ) or any(row[key] != trial[key] for key in ("seed", "held_cube", "source_snapshot")):
            raise ValueError(f"Held branch does not match its receipt: {trial['seed']}")
        slot_reason = (
            "original_source_slot" if selected["desired_slot"] == preferred else "shortest_verified"
        )
        yield Candidate(
            "native_q_query",
            manifest,
            row,
            {int(slot): cube for slot, cube in trial["protected_staged"].items()},
            selected["desired_slot"],
            slot_reason,
            preferred,
            proof,
            trial["q_prefix"],
        )


def _legacy(root, sources, *, stage_zero=False):
    manifest = root.resolve() / "generation.json"
    data = _manifest(manifest, sources)
    capture = data["capture"]
    if data["objective"] != "native_held_release" or capture["moment"] != "first-held":
        raise ValueError(f"Exact held fixture required: {manifest}")
    for row in data["episodes"]:
        if stage_zero:
            if row["staged_cubes"] != 0 or capture["slot_strategy"] != "canonical-slot":
                raise ValueError(f"Unverified canonical first hold: {row['seed']}")
        else:
            proof = row["release_regression"]
            if (
                row["staged_cubes"] not in (1, 2)
                or proof["outcome"] not in ("release_missed", "prior_staging_lost")
                or not (
                    row["prefix_steps"]
                    <= proof["opening_step"]
                    <= proof["detached_step"]
                    <= proof["verified_step"]
                )
                or proof["replayed_action_frames"] != proof["verified_step"] - row["prefix_steps"]
            ):
                raise ValueError(f"Unverified native release regression: {row['seed']}")
        yield Candidate(
            "canonical_first_hold" if stage_zero else "native_release_regression",
            manifest,
            row,
            {int(slot): cube for slot, cube in row["occupied"].items()},
            row["target_slot"],
            "archived_single_target",
            row["target_slot"],
        )


def _verify_current(candidate, start, rgb):
    receipt, row = candidate.held_receipt, candidate.row
    arrays = {
        "integration_sha256": start.integration,
        "joint_history_sha256": start.joint_history,
        "motion_prehistory_sha256": start.motion_prehistory,
        "rgb_sha256": rgb,
    }
    source = candidate.manifest.parent
    tape_path = (source / row["native_q_prefix"]).resolve()
    if not tape_path.is_relative_to(source):
        raise ValueError(f"Native actuator tape escaped its source: {tape_path}")
    with np.load(tape_path, allow_pickle=False) as tape:
        actions = tape["actions"]
    steps = row["prefix_steps"] - row["native_frame_tick"]
    if (
        any(_sha(array) != receipt[key] for key, array in arrays.items())
        or not np.array_equal(start.joint_history[-1], receipt["q_rad"])
        or actions.shape != (steps, start.joint_history.shape[-1])
        or not np.isfinite(actions).all()
        or steps != receipt["capture_tick"]
        or _sha(actions) != candidate.q_prefix["servo_targets_sha256"]
        or not np.array_equal(actions[-1], receipt["last_actuator_target"])
    ):
        raise ValueError(f"Exact native held receipt differs on replay: {row['seed']}")


def _write_clips(root, candidates):
    rows, plans, histories, prehistories, rejected = [], [], [], [], []
    seen = set()
    dataset = _create_dataset(root, "local/diamond-native-held-single-label", use_videos=True)
    try:
        with DiamondSim() as sim:
            for candidate in candidates:
                row = candidate.row
                seed, cube, slot = row["seed"], row["held_cube"], candidate.slot
                occupied = candidate.protected
                if (
                    not 0 <= seed < SPLIT_SIZE
                    or not 0 <= cube < CUBE_COUNT
                    or not 0 <= slot < CUBE_COUNT
                    or slot in occupied
                    or cube in occupied.values()
                    or sorted(occupied) != row["occupied_slots"]
                ):
                    raise ValueError(
                        f"Held target is inconsistent with its training source: {seed}"
                    )
                sim.layout = SimpleNamespace(
                    **{key: row[key] for key in ("domain", "group", "arm_profile")}
                )
                start = _read_start(sim, candidate.manifest, row)
                _restore(sim, start)
                integration = _sha(start.integration)
                if integration in seen:
                    raise ValueError(f"Duplicated held training integration: {seed}")
                seen.add(integration)
                observation = sim.observe()
                rgb = np.stack([observation[key] for key in CAMERA_KEYS])
                if candidate.held_receipt is not None:
                    _verify_current(candidate, start, rgb)
                plan, refusal, opening = _place(sim, start, occupied, cube, slot, max_steps=220)
                if plan is None:
                    if candidate.kind != "canonical_first_hold":
                        raise ValueError(
                            f"Previously verified native held tape failed for {seed}: {refusal}"
                        )
                    rejected.append(dict(seed=seed, source=candidate.kind, reason=refusal))
                    continue
                ticks = [span.stop - span.start for span in plan.spans]
                tape_changed = len(plan.actions) != row["steps"] or (
                    candidate.held_receipt is not None
                    and (
                        ticks != row["macro_ticks"] or opening != row["first_intentional_open_tick"]
                    )
                )
                if tape_changed and candidate.kind == "canonical_first_hold":
                    rejected.append(
                        dict(seed=seed, source=candidate.kind, reason="teacher_changed")
                    )
                    continue
                if tape_changed:
                    raise ValueError(f"Teacher tape differs from the archived branch: {seed}")
                episode = len(rows)
                snapshot, history = _write_recovery(
                    sim,
                    dataset,
                    root,
                    episode,
                    start,
                    plan,
                    use_videos=True,
                    verify=partial(_terminal, cube=cube, slot=slot, occupied=occupied),
                )
                rows.append(
                    dict(
                        seed=seed,
                        source=candidate.kind,
                        source_manifest=str(candidate.manifest),
                        source_snapshot=row["snapshot"],
                        episode_index=episode,
                        snapshot=snapshot,
                        domain=row["domain"],
                        group=row["group"],
                        arm_profile=row["arm_profile"],
                        staged_cubes=row["staged_cubes"],
                        occupied_slots=row["occupied_slots"],
                        protected_staged=occupied,
                        held_cube=cube,
                        selected_slot=slot,
                        original_source_slot=candidate.preferred_slot,
                        slot_reason=candidate.slot_reason,
                        steps=len(plan.actions),
                        first_intentional_open_tick=opening,
                        macro_ticks=ticks,
                        integration_sha256=integration,
                        rgb_sha256=_sha(rgb),
                        joint_history_sha256=_sha(start.joint_history),
                        motion_prehistory_sha256=_sha(start.motion_prehistory),
                    )
                )
                plans.append(plan)
                histories.append(history)
                prehistories.append(start.motion_prehistory)
                print(
                    f"{candidate.kind} {seed} stage={start.staged_count} goal={slot} "
                    f"ticks={len(plan.actions)}",
                    flush=True,
                )
    finally:
        dataset.finalize()
    _write_recovery_sidecars(root, rows, plans, histories, prehistories)
    return rows, rejected


def _validate(root, rows):
    lengths = [row["steps"] for row in rows]
    stops = episode_stops(root, len(rows), sum(lengths))
    phases, _, _ = load_frame_labels(root, root, stops)
    macros = load_macro_labels(root / "macros.npz", stops)
    expected = [(row["held_cube"], TaskPhase.PLACE) for row in rows]
    features = json.loads((root / "meta/info.json").read_text())["features"]
    if (
        not np.array_equal(stops, np.cumsum(lengths))
        or not np.array_equal(phases, np.repeat(expected, lengths, axis=0))
        or (root / "desired-slot.npy").exists()
        or any(features[key]["dtype"] != "video" for key in CAMERA_KEYS)
    ):
        raise ValueError("Goal-free video and motion labels diverged from the replay")
    for index, row in enumerate(rows):
        selected = macros["episode_index"] == index
        if not np.array_equal(
            macros["stop"][selected] - macros["start"][selected], row["macro_ticks"]
        ):
            raise ValueError(f"Reindexed macro spans changed for seed {row['seed']}")
        with np.load(root / row["snapshot"], allow_pickle=False) as snapshot:
            for field, key in (
                ("state", "integration_sha256"),
                ("joint_history", "joint_history_sha256"),
                ("motion_prehistory", "motion_prehistory_sha256"),
            ):
                if _sha(snapshot[field]) != row[key]:
                    raise ValueError(f"Held snapshot was altered for seed {row['seed']}")
            if not np.array_equal(macros["prehistory"][index], snapshot["motion_prehistory"]):
                raise ValueError(f"Motion history changed for seed {row['seed']}")
    return int(stops[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--regressions", type=Path, nargs="+", required=True)
    parser.add_argument("--canonical-stage-zero", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    sources = {}
    candidates = list(_current(args.current, sources))
    for root in args.regressions:
        candidates.extend(_legacy(root, sources))
    for root in args.canonical_stage_zero:
        candidates.extend(_legacy(root, sources, stage_zero=True))
    if len({candidate.row["seed"] for candidate in candidates}) != len(candidates):
        raise ValueError("Native held curriculum shares a training seed between source cohorts")

    with staged_output(args.output) as (_, result):
        dataset = result / "dataset"
        rows, rejected = _write_clips(dataset, candidates)
        frames = _validate(dataset, rows)
        report = dict(
            objective="native_held_single_label_place",
            split="train",
            official_score_eligible=False,
            no_desired_slot_feature=True,
            stable_ticks=HOLD_STEPS,
            protection="original occupants supported, untouched and staged throughout teacher tape",
            frames=frames,
            accepted=len(rows),
            by_source=dict(Counter(r["source"] for r in rows)),
            by_initial_staged_count=dict(Counter(r["staged_cubes"] for r in rows)),
            slot_reasons=dict(Counter(r["slot_reason"] for r in rows)),
            source_sha256=sources,
            rejections=rejected,
            episodes=rows,
        )
        write_json(result / "generation.json", report)
        keys = ("accepted", "frames", "by_source", "by_initial_staged_count")
        print(json.dumps({key: report[key] for key in keys}), flush=True)


if __name__ == "__main__":
    main()
