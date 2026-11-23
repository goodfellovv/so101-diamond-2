"""Merge exact native and augmented seating repair or next-slot training clips."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from link_reference_videos import link
from prepare_data import (
    Source,
    _recorded_actions,
    episode_stops,
    load_frame_labels,
    load_macro_labels,
    merge,
    staged_output,
)

from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.scene import CAMERAS, CUBE_COUNT, JOINTS
from so101_diamond.waypoint_labels import TaskPhase

NATIVE = "native_seating_repair"
AUGMENTED = "procedural_native_seating_repair"
NEXT_SLOT = "native_next_slot"
ALTERNATE_SLOT = "alternate_native_next_slot"
PREPARED_SLOT = "expert_prepared_next_slot"
NATIVE_NEXT_OUTCOMES = (NEXT_SLOT, ALTERNATE_SLOT)
NEXT_OUTCOMES = (*NATIVE_NEXT_OUTCOMES, PREPARED_SLOT)
PREPARED_SEED_OFFSETS = {"grid": 550_000, "continuous": 560_000}
PREPARED_SEEDS_PER_STRATUM = 512
PREPARED_FACES = ("blue_up", "blue_side", "blue_down")
ADDITIONAL_LABELS = ("waypoints.npy", "desired-slot.npy")


def _active_cube(row):
    return row["target_cube"] if "target_cube" in row else row["released_cube"]


def _episode(row, trial, sources, outcome, max_steps=320):
    seed, slot, released = (row[key] for key in ("source_seed", "desired_slot", "released_cube"))
    cube = _active_cube(row)
    opening, start = row["native_opening_tick"], row["prefix_steps"]
    original = row.get("native_frame_tick", start)
    variant = row.get("variant")
    source = row["source_cohort"]
    occupied = set(row["occupied_slots"])
    original_slot = trial["intended_slot"]
    next_slot = outcome in NATIVE_NEXT_OUTCOMES
    if (
        seed != row["seed"]
        or seed != trial["seed"]
        or not 0 <= seed < SPLIT_SIZE
        or row["event"] != outcome
        or row["domain"] not in ("grid", "continuous")
        or row["domain"] != trial["domain"]
        or row["arm_profile"] != trial["arm_profile"]
        or not 0 <= source < len(sources)
        or source != trial["source_cohort"]
        or not 0 <= released < CUBE_COUNT
        or released != trial["released_cube"]
        or not 0 <= cube < CUBE_COUNT
        or not 0 <= slot < CUBE_COUNT
        or slot in occupied
        or len(occupied) != len(row["occupied_slots"])
        or len(occupied) != row["staged_cubes"]
        or any(not 0 <= cell < CUBE_COUNT for cell in occupied)
        or not 0 <= opening < original <= start
        or (opening, original) != (trial["opening_tick"], trial["tick"])
        or trial["outcome"] != "repaired"
        or trial["terminal_slot"] != slot
        or not 0 < row["steps"] == trial["servo_ticks"] <= max_steps
        or trial["stable_ticks"] < 15
        or trial["prior_staging_retained"] is not True
    ):
        raise ValueError(f"Invalid exact repair receipt for seed {seed}")
    if next_slot:
        protected = {int(cell): body for cell, body in trial["protected_staged"].items()}
        if (
            len(occupied) not in (1, 2, 3)
            or occupied != protected.keys()
            or cube in protected.values()
            or protected.get(original_slot) != released
            or cube != trial["target_cube"]
            or slot != trial["desired_slot"]
            or row["staged_cubes"] != trial["staged_cubes"]
            or row["target_face"] != trial["active_face"]
            or row["target_face"] not in ("blue_up", "blue_side", "blue_down")
            or (variant is None) != (trial["variant_index"] == 0)
        ):
            raise ValueError(f"Native next-slot target or protection disagrees for seed {seed}")
    elif cube != released or slot != original_slot:
        raise ValueError(f"Repair target differs from native released cube or slot for seed {seed}")
    if outcome == NATIVE:
        protected = trial["protected_staged"]
        if occupied != {int(cell) for cell in protected} or cube in protected.values():
            raise ValueError(f"Native repair protection disagrees for seed {seed}")

    source_goal = slot
    source_body = cube
    if outcome == ALTERNATE_SLOT:
        source_goal, source_body = _validate_alternate(row, trial, occupied, protected)
    entropy = None
    if variant is not None:
        actual = row["actual_variant"]
        entropy = tuple(variant["rng_seed"])
        if (
            outcome == NATIVE
            or len(entropy) != 5
            or any(type(value) is not int or value < 0 for value in entropy)
            or entropy[1:] != (seed, opening, original, variant["index"])
            or variant != trial["variant"]
            or actual != trial["actual_variant"]
            or start != original + actual["settle_ticks"]
            or actual["settle_ticks"] < 1
            or (
                next_slot
                and (
                    source_body != variant["target_cube"]
                    or source_goal != variant["desired_slot"]
                    or trial["variant_index"] != variant["index"]
                )
            )
        ):
            raise ValueError(f"Ambiguous augmented clip identity for seed {seed}")
    elif start != original or outcome == AUGMENTED:
        raise ValueError(f"Unexpected augmentation metadata in native clip for seed {seed}")

    receipt = trial["frame_receipt"]
    q = np.asarray(receipt["q_rad"], dtype=np.float32)
    digest = receipt["rgb_sha256"]
    if not _is_sha256(digest) or q.shape != (len(JOINTS),) or not np.isfinite(q).all():
        raise ValueError(f"Invalid native frame evidence for seed {seed}")
    origin = (seed, row["domain"], opening, original)
    frame = (digest, tuple(q), released, original_slot, row["arm_profile"])
    identity = (origin, next_slot, entropy, slot if next_slot else None)
    return identity, frame


def _validate_alternate(row, trial, occupied, protected):
    sources = (row["source_selected_slot"], row["source_selected_cube"])
    target = row["desired_slot"], row["target_cube"]
    branches = trial["attempts"]
    feasible = [branch for branch in branches if branch["feasible"]]
    winner = min(
        feasible, key=lambda branch: (branch["servo_ticks"], branch["target_cube"]), default=None
    )
    if (
        len(occupied) != 2
        or sources != (trial["source_selected_slot"], trial["source_selected_cube"])
        or sources[0] not in set(range(CUBE_COUNT)) - occupied - {target[0]}
        or sources[1] not in set(range(CUBE_COUNT)).difference(protected.values())
        or trial["alternate_slot"] != target[0]
        or len(branches) != 2
        or {branch["target_cube"] for branch in branches}
        != set(range(CUBE_COUNT)).difference(protected.values())
        or any(branch["desired_slot"] != target[0] for branch in branches)
        or winner is None
        or winner["target_cube"] != target[1]
        or winner["servo_ticks"] != row["steps"]
        or row["source_manifest"] != trial["source_manifest"]
        or row["source_episode_index"] != trial["source_episode_index"]
        or not _is_sha256(row["source_snapshot_sha256"])
        or row["exact_observation"] != trial["exact_observation"]
        or any(
            not _is_sha256(row["exact_observation"][key])
            for key in ("rgb_sha256", "q_sha256", "integration_sha256")
        )
    ):
        raise ValueError(f"Invalid alternate target or source provenance for seed {row['seed']}")
    return sources


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _prepared_episode(row, trial, windows, domain, max_steps):
    seed, slot, cube = (row[key] for key in ("seed", "desired_slot", "target_cube"))
    face = row["target_face"]
    occupied = {int(cell): body for cell, body in trial["prior_staged"].items()}
    if (
        seed != row["source_seed"]
        or seed != trial["seed"]
        or seed not in windows[slot, face]
        or row["event"] != PREPARED_SLOT
        or row["domain"] != domain
        or face != row["group"]
        or face != trial["active_face"]
        or face != trial["group"]
        or slot != trial["desired_slot"]
        or not 0 <= slot < CUBE_COUNT
        or cube != trial["target_cube"]
        or not 0 <= cube < CUBE_COUNT
        or row["staged_cubes"] != CUBE_COUNT - 1
        or sorted(occupied) != row["occupied_slots"]
        or set(occupied) != set(range(CUBE_COUNT)) - {slot}
        or set(occupied.values()) != set(range(CUBE_COUNT)) - {cube}
        or not 0 < row["steps"] == trial["servo_ticks"] <= max_steps
        or trial["outcome"] != "repaired"
        or trial["terminal_slot"] != slot
        or trial["stable_ticks"] < 15
        or trial["prior_staging_retained"] is not True
        or row["prefix_steps"] < 15
        or row.get("variant") is not None
        or not _is_sha256(row["preparation_tape_sha256"])
    ):
        raise ValueError(f"Prepared next-slot target or protection disagrees for seed {seed}")
    origin = (seed, domain, PREPARED_SLOT)
    identity = (origin, True, None)
    return identity, row["preparation_tape_sha256"]


def _prepared_windows(data, manifest):
    windows = {}
    domain = data["domain"]
    seed_base = PREPARED_SEED_OFFSETS[domain]
    for stratum in data["strata"]:
        slot, face = stratum["slot"], stratum["face"]
        first, stop = stratum["seed_start"], stratum["seed_stop"]
        if (slot, face) in windows or not 0 <= slot < CUBE_COUNT or face not in PREPARED_FACES:
            raise ValueError(f"Invalid prepared training stratum in {manifest}")
        low = seed_base + (slot * len(PREPARED_FACES) + PREPARED_FACES.index(face)) * (
            PREPARED_SEEDS_PER_STRATUM
        )
        if not low <= first < stop <= low + PREPARED_SEEDS_PER_STRATUM:
            raise ValueError(f"Invalid prepared training seed range in {manifest}")
        windows[slot, face] = range(first, stop)
    return windows


def _source(root, origins, identities, conditioned=None):
    manifest = root / "generation.json"
    payload = manifest.read_bytes()
    data = json.loads(payload)
    outcome, rows = (data[key] for key in ("outcome", "episodes"))
    cohorts = data.get("sources", [])
    prepared = outcome == PREPARED_SLOT
    if (
        outcome not in (NATIVE, AUGMENTED, *NEXT_OUTCOMES)
        or data["split"] != "train"
        or data["official_score_eligible"] is not False
        or data["use_videos"] is not True
        or data["desired_slot_sidecar"] != ("desired-slot.npy" if rows else None)
        or (not prepared and not cohorts)
        or any(
            not _is_sha256(item[key])
            for item in cohorts
            for key in ("capture_sha256", "score_sha256")
        )
    ):
        raise ValueError(f"Expected train-only exact H.264 seating repairs in {manifest}")

    trials = data["trials"]
    max_steps = 320
    if outcome in NEXT_OUTCOMES:
        max_steps = data["max_steps"]
        if not 15 < max_steps <= 800:
            raise ValueError(f"Invalid next-slot time limit in {manifest}")
    if outcome in NATIVE_NEXT_OUTCOMES:
        trials = [row | attempt for row in trials for attempt in row["attempts"]]
    windows = _prepared_windows(data, manifest) if prepared else {}
    accepted = [trial for trial in trials if trial.get("admission") == "accepted"]
    indices = list(range(len(rows)))
    lengths = [row["steps"] for row in rows]
    seed_set = {row["source_seed"] for row in rows}
    if (
        [row["episode_index"] for row in rows] != indices
        or [trial["episode_index"] for trial in accepted] != indices
        or seed_set != set(data["training_seeds"])
        or (outcome == NATIVE and data["dataset_created"] != bool(rows))
        or (outcome != NATIVE and data["accepted_episodes"] != len(rows))
    ):
        raise ValueError(f"Episode order contradicts the repair receipt in {manifest}")

    audit = dict(
        raw_root=str(root),
        outcome=outcome,
        receipt_sha256=hashlib.sha256(payload).hexdigest(),
        parent_shard=data.get("parent_shard"),
        cohorts=cohorts,
        prepared_strata=data.get("strata") if prepared else None,
        alternate_source_receipts=data.get("source_raw_receipts"),
    )
    if not rows:
        if any(
            (root / path).exists()
            for path in (
                "meta",
                "data",
                "videos",
                "snapshots",
                "prefixes",
                "macros.npz",
                "joint-history.npy",
                "active-phases.npy",
                *ADDITIONAL_LABELS,
            )
        ):
            raise ValueError(f"Empty receipt conflicts with recorded data in {root}")
        return None, audit, [], ()

    keys = []
    for row, trial in zip(rows, accepted, strict=True):
        if prepared:
            identity, frame = _prepared_episode(row, trial, windows, data["domain"], max_steps)
        else:
            identity, frame = _episode(row, trial, cohorts, outcome, max_steps)
        if origins.setdefault(identity[0], frame) != frame or identity in identities:
            raise ValueError(f"Conflicting origin observation or duplicate variant in {manifest}")
        identities.add(identity)
        keys.append(identity)
    if audit["parent_shard"] is not None and not seed_set.issubset(
        audit["parent_shard"]["selected_parent_seeds"]
    ):
        raise ValueError(f"Accepted parent outside its declared shard in {manifest}")

    info = json.loads((root / "meta/info.json").read_text())
    cameras = (info["features"][f"observation.images.{camera}"] for camera in CAMERAS)
    if (
        info["fps"] != 20
        or info["splits"] != {"train": f"0:{len(rows)}"}
        or any(
            camera["dtype"] != "video" or camera.get("info", {}).get("video.codec") != "h264"
            for camera in cameras
        )
    ):
        raise ValueError(
            f"Expected an all-train dataset with the two native H.264 cameras in {root}"
        )
    source = Source(root, root, "macros.npz", len(rows), sum(lengths))
    stops = episode_stops(root, source.episodes, source.frames)
    if not np.array_equal(np.diff(stops, prepend=0), lengths):
        raise ValueError(f"Recorded episode lengths disagree with the repair receipt in {root}")
    waypoints, slots, fingerprints = _labels(source, stops, rows, accepted)
    if outcome in NATIVE_NEXT_OUTCOMES and conditioned is not None:
        _verify_conditioned_starts(conditioned, keys, fingerprints, manifest)
    return source, audit, rows, (waypoints, slots)


def _verify_conditioned_starts(conditioned, keys, fingerprints, manifest):
    states, goals = conditioned
    for key, fingerprint in zip(keys, fingerprints, strict=True):
        origin, task, variation, slot = key
        start = (origin, task, variation)
        pair = (fingerprint, slot)
        if states.setdefault(start, fingerprint) != fingerprint or pair in goals:
            raise ValueError(f"Conflicting start or duplicate observation and goal in {manifest}")
        goals.add(pair)


def _labels(source, stops, rows, accepted):
    root, frames = source.dataset, source.frames
    phase, history, states = load_frame_labels(root, root, stops)
    macros = load_macro_labels(root / source.macro_file, stops)
    actions = _recorded_actions(root, stops)
    waypoints, slots = (np.load(root / name, allow_pickle=False) for name in ADDITIONAL_LABELS)
    lengths = np.diff(stops, prepend=0)
    if (
        waypoints.shape != (frames, len(JOINTS) + 1)
        or waypoints.dtype != np.float32
        or not np.isfinite(waypoints).all()
        or slots.shape != (frames,)
        or slots.dtype != np.int8
        or not np.array_equal(slots, np.repeat([row["desired_slot"] for row in rows], lengths))
        or not np.array_equal(phase[:, 0], np.repeat([_active_cube(row) for row in rows], lengths))
    ):
        raise ValueError(f"Invalid waypoint, active cube or desired slot labels in {root}")
    remaining = waypoints[:, -1]
    if np.any((remaining < 0) | (remaining >= frames) | (remaining % 1 != 0)):
        raise ValueError(f"Invalid waypoint countdown in {root}")
    endpoints = np.arange(frames) + remaining.astype(np.int64)
    if np.any(endpoints >= np.repeat(stops, lengths)) or not np.array_equal(
        waypoints[:, :-1], actions[endpoints]
    ):
        raise ValueError(f"Waypoint targets disagree with recorded commands in {root}")

    fingerprints = []
    inputs = zip(rows, accepted, np.r_[0, stops[:-1]], stops, strict=True)
    for index, (row, trial, start, stop) in enumerate(inputs):
        snapshot = f"snapshots/episode-{index:06d}.npz"
        if row["snapshot"] != snapshot or not {TaskPhase.PICK, TaskPhase.PLACE}.issubset(
            phase[start:stop, 1]
        ):
            raise ValueError(f"Missing ordered repair snapshot or phases for {root / snapshot}")
        if row["event"] in NEXT_OUTCOMES:
            selected = macros["episode_index"] == index
            lengths = macros["stop"][selected] - macros["start"][selected]
            if (
                not np.array_equal(lengths, row["macro_ticks"])
                or (row["target_face"] != "blue_up" and TaskPhase.TURN not in phase[start:stop, 1])
                or TaskPhase.COMPRESS in phase[start:stop, 1]
            ):
                raise ValueError(
                    f"Invalid next-slot macro or turn boundaries for {root / snapshot}"
                )
        with np.load(root / snapshot, allow_pickle=False) as file:
            measured = file["joint_history"]
            if (
                measured.ndim != 2
                or not 1 <= len(measured) <= max(HISTORY_AGES) + 1
                or not np.array_equal(measured[-1], states[start])
                or not np.array_equal(file["motion_prehistory"], macros["prehistory"][index])
            ):
                raise ValueError(f"Repair snapshot disagrees with measured history in {root}")
            if row["event"] in NATIVE_NEXT_OUTCOMES:
                fingerprints.append(_snapshot_fingerprint(file))
            if row["event"] == ALTERNATE_SLOT:
                _alternate_snapshot(root / snapshot, row, file, measured[-1])
            if row["event"] == PREPARED_SLOT:
                _prepared_tape(root, index, row, trial, file, measured[-1])
            elif row.get("variant") is None and not np.array_equal(
                states[start], np.asarray(trial["frame_receipt"]["q_rad"], dtype=np.float32)
            ):
                raise ValueError(f"Native snapshot starts at the wrong observation in {root}")
        samples = np.concatenate((measured[:-1], states[start:stop]))
        offsets = len(measured) - 1 + np.arange(stop - start)[:, None] - np.asarray(HISTORY_AGES)
        if not np.array_equal(samples[np.maximum(offsets, 0)], history[start:stop]):
            raise ValueError(f"Exact repair joint histories are misaligned in {root / snapshot}")
    return waypoints, slots, fingerprints


def _snapshot_fingerprint(file):
    digest = hashlib.sha256()
    for key in ("state", "goal_hold", "state_spec", "joint_history", "motion_prehistory"):
        digest.update(file[key].tobytes())
    return digest.hexdigest()


def _alternate_snapshot(path, row, snapshot, q):
    evidence = row["exact_observation"]
    if (
        hashlib.sha256(path.read_bytes()).hexdigest() != row["source_snapshot_sha256"]
        or hashlib.sha256(snapshot["state"].tobytes()).hexdigest() != evidence["integration_sha256"]
        or hashlib.sha256(q.tobytes()).hexdigest() != evidence["q_sha256"]
    ):
        raise ValueError(f"Alternate snapshot differs from the exact source at {path}")


def _prepared_tape(root, index, row, trial, snapshot, measured_q):
    filename = f"prefixes/episode-{index:06d}.npz"
    if row["preparation_tape"] != filename:
        raise ValueError(f"Unexpected ordered preparation tape in {root}")
    path = root / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["preparation_tape_sha256"]:
        raise ValueError(f"Preparation tape hash differs in {path}")
    with np.load(path, allow_pickle=False) as file:
        actions, initial, assignments = (
            file[key] for key in ("actions", "initial_state", "assignments")
        )
        if (
            actions.shape != (row["prefix_steps"], len(JOINTS))
            or actions.dtype != np.float32
            or not np.isfinite(actions).all()
            or initial.shape != snapshot["state"].shape
            or not np.isfinite(initial).all()
            or file["initial_goal_hold"].shape != ()
            or file["initial_goal_hold"].item() < 0
            or assignments.shape != (CUBE_COUNT - 1, 2)
            or {str(slot): body for slot, body in assignments.tolist()} != trial["prior_staged"]
            or not np.array_equal(file["measured_q"], measured_q)
            or not np.array_equal(file["motion_prehistory"], snapshot["motion_prehistory"])
        ):
            raise ValueError(
                f"Preparation tape disagrees with its exact terminal snapshot in {path}"
            )


def prepare(output, roots, *, link_videos):
    sources, audits, episodes, labels = [], [], [], []
    origins, identities = {}, set()
    conditioned = ({}, set())
    frames = 0
    for index, path in enumerate(roots):
        source, audit, rows, sidecars = _source(path.resolve(), origins, identities, conditioned)
        audits.append(audit | {"episodes": len(rows), "first_episode": len(episodes)})
        if source is None:
            continue
        for row in rows:
            episodes.append(
                row
                | {
                    "source_index": index,
                    "source_episode_index": row["episode_index"],
                    "episode_index": len(episodes),
                    "start_frame": frames,
                }
            )
            frames += row["steps"]
        sources.append(source)
        labels.append(sidecars)
    if not sources:
        raise ValueError("No recorded training clips in the supplied receipts")

    with staged_output(output) as (scratch, result):
        merge(
            tuple(sources), result, scratch / "hf-datasets", repo_id="local/diamond-seating-repair"
        )
        for name, pieces in zip(ADDITIONAL_LABELS, zip(*labels, strict=True), strict=True):
            np.save(result / "labels" / name, np.concatenate(pieces), allow_pickle=False)
        shared = (
            link(result / "dataset", [source.dataset for source in sources])
            if link_videos
            else None
        )
        seeds = sorted({row["source_seed"] for row in episodes})
        (result / "training-seeds.json").write_text(json.dumps(seeds) + "\n")
        provenance = dict(
            split="train",
            sources=audits,
            episodes=episodes,
            frames=frames,
            shared_videos=shared,
        )
        (result / "training-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new prepared training directory")
    parser.add_argument("sources", nargs="+", type=Path, help="raw repair roots in episode order")
    parser.add_argument(
        "--link-videos", action="store_true", help="verify and hardlink original MP4s"
    )
    args = parser.parse_args()
    prepare(args.output, args.sources, link_videos=args.link_videos)


if __name__ == "__main__":
    main()
