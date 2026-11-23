"""Merge strict stage-three native Q-held PLACE video corpora in episode order."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from link_reference_videos import link, video_files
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

OUTCOME = "native_q_held_place"
EXTRA_LABELS = ("desired-slot.npy", "waypoints.npy")
SOURCE_KEYS = ("source_manifest", "source_episode_index", "source_snapshot")
SCENE_KEYS = ("seed", "domain", "group", "arm_profile", "staged_cubes", "occupied_slots")
PREPARED_PAIRS = ([0, 1], [2, 3])
PREPARED_OFFSETS = {"grid": 550_000, "continuous": 560_000}
PREPARED_FACES = ("blue_up", "blue_side", "blue_down")
PREPARED_BLOCK = 512


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _prepared_window(domain, slot, face):
    if (
        domain not in PREPARED_OFFSETS
        or type(slot) is not int
        or slot not in range(CUBE_COUNT)
        or face not in PREPARED_FACES
    ):
        raise ValueError("Invalid prepared domain, vacant slot or face")
    first = PREPARED_OFFSETS[domain] + (3 * slot + PREPARED_FACES.index(face)) * PREPARED_BLOCK
    return range(first, first + PREPARED_BLOCK)


def _prepared_source_pairs(trials, sources):
    groups_by_source = {name: set() for name in sources}
    for row in trials:
        name, slot, face = row["source_manifest"], row["source_vacancy"], row["source_target_face"]
        domain = row["domain"]
        if (
            row["source_kind"] != "expert_prepared_train"
            or name not in groups_by_source
            or face != row["group"]
            or row["seed"] not in _prepared_window(domain, slot, face)
        ):
            raise ValueError(f"Prepared training trial outside its declared block: {row['seed']}")
        groups_by_source[name].add((domain, slot, face))
    pairs = {}
    for name, groups in groups_by_source.items():
        domains = {domain for domain, _, _ in groups}
        pair = sorted({slot for _, slot, _ in groups})
        if (
            len(domains) != 1
            or pair not in PREPARED_PAIRS
            or len(groups) != 2 * len(PREPARED_FACES)
        ):
            raise ValueError(f"Expected a complete prepared pair 0/1 or 2/3 for {name}")
        pairs[name] = pair
    return pairs


def _read_receipt(root):
    path = root / "generation.json"
    payload = path.read_bytes()
    data = json.loads(payload)
    kind = data.get("source_kind", "native")
    rows, trials = data["episodes"], data["trials"]
    seeds = [trial["seed"] for trial in trials]
    accepted = [
        (index, trial, branch)
        for index, trial in enumerate(trials)
        for branch in trial["branches"]
        if branch["admission"] == "accepted"
    ]
    indices = list(range(len(rows)))
    sources = {receipt["manifest"]: receipt["sha256"] for receipt in data["sources"]}
    if (
        data["outcome"] != OUTCOME
        or data["split"] != "train"
        or data["objective"] != "strict_place_from_native_q_held_query"
        or data["official_score_eligible"] is not False
        or data["use_videos"] is not True
        or data["desired_slot_sidecar"] != EXTRA_LABELS[0]
        or kind not in ("native", "expert_prepared_train")
        or data["q_cadence"] != 6
        or data["q_search_steps"] != 800
        or not 200 <= data["max_steps"] <= 240
        or data["stable_ticks"] != 15
        or data["control_receipt_encoding"] != "row_major_little_endian_float64_actuator_targets"
        or not rows
        or len(rows) != data["accepted_episodes"]
        or len(seeds) != data["requested_scenes"]
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not 0 <= seed < SPLIT_SIZE for seed in seeds)
        or data["training_seeds"] != sorted({row["seed"] for row in rows})
        or len(sources) != len(data["sources"])
        or not sources
        or any(not _is_sha256(value) for value in sources.values())
        or [row["episode_index"] for row in rows] != indices
        or [branch["episode_index"] for _, _, branch in accepted] != indices
        or any(trial["staged_cubes"] != 3 or len(trial["branches"]) > 1 for trial in trials)
    ):
        raise ValueError(f"Expected ordered exact stage-three Q-held TRAIN receipts in {path}")
    audit = dict(
        raw_root=str(root),
        generation_sha256=sha256(payload).hexdigest(),
        source_kind=kind,
        q_checkpoint=data["q_checkpoint"],
        origin_manifests=data["sources"],
        requested_scenes=len(seeds),
        accepted_episodes=len(rows),
    )
    if kind == "expert_prepared_train":
        audit["prepared_source_pairs"] = _prepared_source_pairs(trials, sources)
    return data, sources, accepted, audit


def _check_branch(root, row, entry, sources, kind, max_steps):
    scene, trial, branch = entry
    occupied = {int(slot): cube for slot, cube in trial["protected_staged"].items()}
    seed, goal, cube = row["seed"], row["desired_slot"], row["held_cube"]
    origin = row["source_episode_index"]
    q = trial["q_prefix"]
    held = trial["held_receipt"]
    tick = held["capture_tick"]
    if (
        any(row[key] != trial[key] for key in (*SCENE_KEYS, *SOURCE_KEYS))
        or seed != row["source_seed"]
        or row["event"] != OUTCOME
        or row["domain"] not in ("grid", "continuous")
        or row["source_manifest"] not in sources
        or origin < 0
        or row["source_snapshot"] != f"snapshots/episode-{origin:06d}.npz"
        or goal not in range(CUBE_COUNT)
        or cube not in range(CUBE_COUNT)
        or sorted(occupied) != row["occupied_slots"]
        or set(occupied) != set(range(CUBE_COUNT)) - {goal}
        or set(occupied.values()) != set(range(CUBE_COUNT)) - {cube}
        or row["staged_cubes"] != 3
        or cube != trial["held_cube"]
        or goal != branch["desired_slot"]
        or not 0 < row["steps"] == branch["steps"] <= max_steps
        or q["termination"] != "held_captured_before_query"
        or trial["held_admission"] != "admitted"
        or q["prior_staging_disturbed_tick"] is not None
        or q["prior_staging_retained_to_horizon"] is not True
        or q["first_strict_intended_slot_hold_tick"] is not None
        or not 0 < q["first_qualified_held_tick"] <= tick < 800
        or not tick == q["ticks"] == q["servo_target_ticks"]
        or held["query_index"] != q["queries"] + 1
        or any(
            not _is_sha256(held[key])
            for key in (
                "rgb_sha256",
                "integration_sha256",
                "joint_history_sha256",
                "motion_prehistory_sha256",
            )
        )
    ):
        raise ValueError(f"Invalid unique held body, vacant goal or Q receipt for seed {seed}")

    if kind == "native":
        if (
            row.get("source_kind") is not None
            or not 0 < row["native_opening_tick"] < row["native_frame_tick"]
            or row["prefix_steps"] != row["native_frame_tick"] + tick
        ):
            raise ValueError(f"Invalid original native query timing for seed {seed}")
    else:
        fields = (
            "source_kind",
            "source_vacancy",
            "source_target_face",
            "source_preparation_tape",
            "source_preparation_tape_sha256",
        )
        block = _prepared_window(row["domain"], goal, row["source_target_face"])
        if (
            any(row[key] != trial[key] for key in fields)
            or row["source_kind"] != kind
            or row["source_vacancy"] != goal
            or row["source_target_face"] != row["group"]
            or seed not in block
            or row["source_preparation_tape"] != f"prefixes/episode-{origin:06d}.npz"
            or not _is_sha256(row["source_preparation_tape_sha256"])
            or row["prefix_steps"] <= tick
        ):
            raise ValueError(f"Invalid original prepared tape receipt for seed {seed}")

    tape = f"native-prefixes/scene-{scene:06d}.npz"
    if row["native_q_prefix"] != tape:
        raise ValueError(f"Unexpected Q control ordering for seed {seed}")
    with np.load(root / tape, allow_pickle=False) as data:
        actions = data["actions"]
    if (
        actions.shape != (tick, len(JOINTS))
        or actions.dtype != np.dtype("<f8")
        or not np.isfinite(actions).all()
        or _digest(actions) != q["servo_targets_sha256"]
        or actions[-1].tolist() != held["last_actuator_target"]
    ):
        raise ValueError(f"Issued Q control tape differs for seed {seed}")
    return held


def _labels(root, stops, rows, held_receipts):
    phases, histories, states = load_frame_labels(root, root, stops)
    macros = load_macro_labels(root / "macros.npz", stops)
    actions = _recorded_actions(root, stops)
    targets, waypoints = (np.load(root / name, allow_pickle=False) for name in EXTRA_LABELS)
    frames = len(actions)
    lengths = np.diff(stops, prepend=0)
    if (
        targets.dtype != np.int8
        or not np.array_equal(targets, np.repeat([row["desired_slot"] for row in rows], lengths))
        or not np.array_equal(
            phases,
            np.repeat([(row["held_cube"], TaskPhase.PLACE) for row in rows], lengths, axis=0),
        )
        or waypoints.shape != (frames, len(JOINTS) + 1)
        or waypoints.dtype != np.float32
        or not np.isfinite(waypoints).all()
    ):
        raise ValueError(f"Invalid PLACE, desired goal or waypoint labels in {root}")
    remaining = waypoints[:, -1]
    if np.any((remaining < 0) | (remaining >= frames) | (remaining % 1 != 0)):
        raise ValueError(f"Invalid waypoint countdown in {root}")
    ends = np.arange(frames) + remaining.astype(np.int64)
    if np.any(ends >= np.repeat(stops, lengths)) or not np.array_equal(
        waypoints[:, :-1], actions[ends]
    ):
        raise ValueError(f"Recorded waypoints no longer match commands in {root}")

    inputs = zip(rows, held_receipts, np.r_[0, stops[:-1]], stops, strict=True)
    for i, (row, held, start, stop) in enumerate(inputs):
        relative = f"snapshots/episode-{i:06d}.npz"
        selected = macros["episode_index"] == i
        apertures = np.r_[held["last_actuator_target"][-1], actions[start:stop, -1]]
        opening = np.flatnonzero(apertures[1:] > apertures[0] + 1e-6)
        if (
            row["snapshot"] != relative
            or not np.array_equal(
                macros["stop"][selected] - macros["start"][selected], row["macro_ticks"]
            )
            or not len(opening)
            or opening[0] + 1 != row["first_intentional_open_tick"]
            or (np.diff(apertures) < -1e-6).any()
        ):
            raise ValueError(
                f"Ordered macro boundaries or clamp-opening trace differs in {relative}"
            )
        with np.load(root / relative, allow_pickle=False) as snapshot:
            measured = snapshot["joint_history"]
            motion = snapshot["motion_prehistory"]
            if (
                _digest(snapshot["state"]) != held["integration_sha256"]
                or _digest(measured) != held["joint_history_sha256"]
                or _digest(motion) != held["motion_prehistory_sha256"]
                or measured.ndim != 2
                or not 1 <= len(measured) <= max(HISTORY_AGES) + 1
                or not np.array_equal(measured[-1], states[start])
                or measured[-1].tolist() != held["q_rad"]
                or not np.array_equal(motion, macros["prehistory"][i])
            ):
                raise ValueError(f"Held snapshot or measured histories differ in {root / relative}")
        samples = np.concatenate((measured[:-1], states[start:stop]))
        ages = len(measured) - 1 + np.arange(stop - start)[:, None] - np.asarray(HISTORY_AGES)
        if not np.array_equal(samples[np.maximum(ages, 0)], histories[start:stop]):
            raise ValueError(f"Exact joint history alignment differs in {root / relative}")
    return targets, waypoints


def _original_sources(sources, kind, prepared_pairs=None):
    originals = {}
    expected = "native_next_slot" if kind == "native" else "expert_prepared_next_slot"
    for name, digest in sources.items():
        path = Path(name)
        if not path.is_file():
            continue
        payload = path.read_bytes()
        data = json.loads(payload)
        if (
            sha256(payload).hexdigest() != digest
            or data["split"] != "train"
            or data["outcome"] != expected
        ):
            raise ValueError(f"Original source manifest differs from its training receipt: {path}")
        if prepared_pairs is not None:
            strata = data["strata"]
            expected_strata = {
                (slot, face) for slot in prepared_pairs[name] for face in PREPARED_FACES
            }
            if (
                len(strata) != len(expected_strata)
                or {(row["slot"], row["face"]) for row in strata} != expected_strata
            ):
                raise ValueError(f"Original prepared source vacancy pair differs at {path}")
            for row in strata:
                block = _prepared_window(data["domain"], row["slot"], row["face"])
                if not block.start <= row["seed_start"] < row["seed_stop"] <= block.stop:
                    raise ValueError(
                        f"Original prepared source interval crosses its block at {path}"
                    )
        originals[name] = data["episodes"]
    return originals


def _check_original(row, held, originals):
    if row["source_manifest"] not in originals:
        return
    source = originals[row["source_manifest"]][row["source_episode_index"]]
    if (
        any(row[key] != source[key] for key in SCENE_KEYS)
        or row["source_episode_index"] != source["episode_index"]
        or row["source_snapshot"] != source["snapshot"]
        or row["held_cube"] != source["target_cube"]
        or row["desired_slot"] != source["desired_slot"]
        or row["prefix_steps"] != source["prefix_steps"] + held["capture_tick"]
        or (
            row.get("source_kind") == "expert_prepared_train"
            and (
                row["source_preparation_tape"] != source["preparation_tape"]
                or row["source_preparation_tape_sha256"] != source["preparation_tape_sha256"]
            )
        )
    ):
        raise ValueError(f"Original training frame does not match held episode {row['seed']}")


def _source(root, seen_seeds, seen_holds):
    data, sources, accepted, audit = _read_receipt(root)
    rows = data["episodes"]
    originals = _original_sources(sources, audit["source_kind"], audit.get("prepared_source_pairs"))
    audit["original_manifests_checked"] = sorted(originals)
    held = []
    for row, item in zip(rows, accepted, strict=True):
        proof = _check_branch(root, row, item, sources, audit["source_kind"], data["max_steps"])
        _check_original(row, proof, originals)
        identity = proof["integration_sha256"]
        if row["seed"] in seen_seeds or identity in seen_holds:
            raise ValueError(f"Repeated physical held origin for seed {row['seed']} in {root}")
        seen_seeds.add(row["seed"])
        seen_holds.add(identity)
        held.append(proof)

    info = json.loads((root / "meta/info.json").read_text())
    cameras = (info["features"][f"observation.images.{name}"] for name in CAMERAS)
    if (
        info["fps"] != 20
        or info["splits"] != {"train": f"0:{len(rows)}"}
        or any(
            x["dtype"] != "video" or x.get("info", {}).get("video.codec") != "h264" for x in cameras
        )
    ):
        raise ValueError(f"Expected source train H.264 cameras in {root}")
    source = Source(root, root, "macros.npz", len(rows), sum(row["steps"] for row in rows))
    stops = episode_stops(root, source.episodes, source.frames)
    if np.diff(stops, prepend=0).tolist() != [row["steps"] for row in rows]:
        raise ValueError(f"Recorded episode boundaries differ from accepted receipts in {root}")
    extras = _labels(root, stops, rows, held)
    return source, extras, rows, audit


def prepare(output, roots):
    sources, extras, audits, ordered = [], [], [], []
    seen_seeds, seen_holds = set(), set()
    frames = 0
    for i, root in enumerate(roots):
        source, labels, rows, audit = _source(root.resolve(), seen_seeds, seen_holds)
        audits.append(audit | {"first_episode": len(ordered), "first_frame": frames})
        for row in rows:
            ordered.append(
                row
                | dict(
                    source_index=i,
                    raw_episode_index=row["episode_index"],
                    episode_index=len(ordered),
                    start_frame=frames,
                )
            )
            frames += row["steps"]
        sources.append(source)
        extras.append(labels)
    with staged_output(output) as (scratch, result):
        merge(tuple(sources), result, scratch / "hf-datasets", repo_id="local/diamond-held-stage3")
        for name, pieces in zip(EXTRA_LABELS, zip(*extras, strict=True), strict=True):
            np.save(result / "labels" / name, np.concatenate(pieces), allow_pickle=False)
        roots = [source.dataset for source in sources]
        videos = link(result / "dataset", roots)
        if videos["verified_videos"] != sum(len(video_files(path)) for path in roots):
            raise ValueError("Merged MP4 count differs from the intact raw sources")
        (result / "training-seeds.json").write_text(json.dumps(sorted(seen_seeds)) + "\n")
        provenance = dict(
            split="train",
            frames=frames,
            sources=audits,
            episodes=ordered,
            shared_videos=videos,
            clips_by_goal=dict(Counter(row["desired_slot"] for row in ordered)),
        )
        (result / "training-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "sources", nargs="+", type=Path, help="raw stage-three Q-held roots in order"
    )
    args = parser.parse_args()
    prepare(args.output, args.sources)


if __name__ == "__main__":
    main()
