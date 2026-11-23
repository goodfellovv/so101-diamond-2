"""Count signed grasp-label contrasts in the archived train-only goal pairs."""

import argparse
import io
import json
import tarfile
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pyarrow import BufferReader
from pyarrow.parquet import read_table

ARCHIVES = {
    "alternate": (
        "stage2-alternate-goal140-and-smoke8-verified",
        "f0d6dc7cf665d989634e628ef62195169689a7a307afce793b281289991e7a0d",
    ),
    "original_and_prepared": (
        "next-slot-balanced192-and-native-stage2-144-verified",
        "1c6ef6411fb4dfe58c03ff933bf9a5db0d49e71067f5132190bf3790e250e9b6",
    ),
    "native_stage3": (
        "native-stage3-train240-and-balanced-smoke16-verified",
        "3bcc8f6e9da122c3f2a63e0c115ce78fbc084f1a1ee3ce4943cdb2f80c1cbd5f",
    ),
}
ALTERNATE = "stage2-alternate-vacancy-full144-round8/raw"
ORIGINAL = "native-next-slot-stage2-train144-round8/shards"
PICK, TURN, PLACE = 2, 3, 4
DOMAINS = ("grid", "continuous")
ANGLES = (0, 90, 180)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(archive, member):
    with archive.extractfile(member) as stream:
        return stream.read()


class Dataset(NamedTuple):
    manifest: dict
    manifest_sha: str
    motion: dict
    phase: np.ndarray
    action: np.ndarray


def _dataset(tar, root):
    raw = _read(tar, root + "/generation.json")
    manifest = json.loads(raw)
    _require(manifest["split"] == "train", "Expected a train manifest")
    with np.load(io.BytesIO(_read(tar, root + "/macros.npz")), allow_pickle=False) as labels:
        macro = dict(labels)
    phase = np.load(io.BytesIO(_read(tar, root + "/active-phases.npy")), allow_pickle=False)
    goal = np.load(io.BytesIO(_read(tar, root + "/desired-slot.npy")), allow_pickle=False)
    table = read_table(
        BufferReader(_read(tar, root + "/data/chunk-000/file-000.parquet")),
        columns=["index", "episode_index", "action"],
        use_threads=False,
    )
    action = table["action"].combine_chunks().values.to_numpy().reshape(-1, 6)
    stops = np.cumsum([row["steps"] for row in manifest["episodes"]])
    frames = np.arange(len(action))
    _require(
        stops[-1] == len(action) == len(goal) == len(phase)
        and np.array_equal(table["index"].to_numpy(), frames)
        and np.array_equal(table["episode_index"].to_numpy(), np.searchsorted(stops, frames, "right"))
        and macro["start"][0] == 0
        and macro["stop"][-1] == len(action)
        and np.array_equal(macro["start"][1:], macro["stop"][:-1]),
        f"Numeric frame coverage disagrees in {root}",
    )
    for index, row in enumerate(manifest["episodes"]):
        ids = np.flatnonzero(macro["episode_index"] == index)
        start, stop = int(macro["start"][ids[0]]), int(macro["stop"][ids[-1]])
        _require(
            row["episode_index"] == index and stop == stops[index] and stop - start == row["steps"]
            and np.all(goal[start:stop] == row["desired_slot"])
            and np.all(phase[start:stop, 0] == row["target_cube"])
            and np.array_equal(macro["stop"][ids] - macro["start"][ids], row["macro_ticks"]),
            f"Misaligned episode {index} in {root}",
        )
    return Dataset(manifest, sha256(raw).hexdigest(), macro, phase, action)


def _final_pick(data, index, *, include_frame=False):
    start, stop, kind, params, episode = (
        data.motion[key] for key in ("start", "stop", "kind", "params", "episode_index")
    )
    ids = np.flatnonzero(episode == index)
    phase = data.phase[:, 1]
    _require(
        all(np.all(phase[start[i]:stop[i]] == phase[start[i]]) for i in ids),
        "A native macro spans two task phases",
    )
    closes = []
    for j, macro in enumerate(ids[1:], 1):
        descent = ids[j - 1]
        if (
            kind[macro] == 0 and kind[descent] == 1
            and params[macro, 5] <= 0.20 and data.action[start[macro] - 1, 5] >= 0.28
            and phase[start[macro]] == phase[start[descent]] == PICK
        ):
            _require(np.isclose(data.action[stop[macro] - 1, 5], params[macro, 5]), "Jaw mismatch")
            closes.append((j, macro, descent))
    _require(bool(closes), "Expected an open-to-closed annotated staging PICK")
    j, macro, descent = closes[-1]
    block = j
    while block > 0 and phase[start[ids[block - 1]]] == PICK:
        block -= 1
    following = phase[stop[macro]:stop[ids[-1]]]
    _require(PLACE in following and TURN not in following, "Final PICK did not lead to placement")
    jaw_x = params[descent, 3:12].reshape(3, 3)[:, 0]
    _require(abs(jaw_x[2]) <= 1e-6 and np.isclose(np.linalg.norm(jaw_x), 1), "Invalid signed jaw axis")
    frame = int(start[ids[block]])
    result = jaw_x[:2], data.action[start[ids[0]]:frame], len(closes)
    return (*result, frame) if include_frame else result


def _pair_start(alt_tar, original_tar, original_root, source, alternate):
    _require(source["snapshot"] == alternate["source_snapshot"], "Source snapshot path mismatch")
    original = _read(original_tar, original_root + "/" + source["snapshot"])
    copied = _read(alt_tar, ALTERNATE + "/" + alternate["snapshot"])
    _require(
        original == copied and sha256(original).hexdigest() == alternate["source_snapshot_sha256"],
        "Source and alternate snapshots differ",
    )
    with np.load(io.BytesIO(copied), allow_pickle=False) as snap:
        receipt = alternate["exact_observation"]
        _require(
            sha256(snap["state"].tobytes()).hexdigest() == receipt["integration_sha256"]
            and sha256(snap["joint_history"][-1].tobytes()).hexdigest() == receipt["q_sha256"],
            "The saved integration/q does not match the observation receipt",
        )
    keys = (
        "seed", "domain", "group", "arm_profile", "source_seed", "prefix_steps", "staged_cubes",
        "occupied_slots", "native_opening_tick", "native_frame_tick", "variant", "actual_variant",
    )
    _require(
        all(source[key] == alternate[key] for key in keys)
        and source["desired_slot"] == alternate["source_selected_slot"]
        and source["target_cube"] == alternate["source_selected_cube"]
        and set((source["desired_slot"], alternate["desired_slot"]))
        == set(range(4)) - set(alternate["occupied_slots"]),
        "Paired identity or recorded opposite vacancy changed",
    )


def _contrast(rows):
    degrees = Counter(row["angle_bucket_deg"] for row in rows)
    signed = Counter(row["signed_angle_bucket_deg"] for row in rows)
    return dict(
        pairs=len(rows),
        source_families=len({row["seed"] for row in rows}),
        families_with_changed_axis=len({row["seed"] for row in rows if row["angle_bucket_deg"]}),
        angle_counts={str(angle): degrees[angle] for angle in ANGLES},
        signed_angle_counts={str(angle): signed[angle] for angle in (-90, 0, 90, 180)},
    )


def _audit_stage2(alt_tar, original_tar):
    alt = _dataset(alt_tar, ALTERNATE)
    original = {str(i): _dataset(original_tar, f"{ORIGINAL}/{i}") for i in range(3)}
    for source in alt.manifest["source_raw_receipts"]:
        _require(
            original[Path(source["path"]).parent.name].manifest_sha == source["sha256"],
            "The alternate export references a different original generation manifest",
        )
    trials = {
        (row["source_manifest"], row["source_episode_index"]): row for row in alt.manifest["trials"]
    }
    all_pairs, exclusions = Counter(), Counter()
    same_cube, contrasts = [], []
    for branch in alt.manifest["episodes"]:
        origin, original_index = (branch[key] for key in ("source_manifest", "source_episode_index"))
        shard = Path(origin).parent.name
        data = original[shard]
        source = data.manifest["episodes"][original_index]
        _pair_start(alt_tar, original_tar, f"{ORIGINAL}/{shard}", source, branch)
        all_pairs[branch["domain"]] += 1
        if source["target_cube"] != branch["target_cube"]:
            exclusions["different_selected_cube"] += 1
            trial = trials[origin, original_index]
            attempt = next(row for row in trial["attempts"] if row["target_cube"] == source["target_cube"])
            if attempt["admission"] == "feasible":
                exclusions["same_cube_feasible_but_unexported"] += 1
            continue
        same_cube.append(branch)
        _require(branch["target_face"] == source["target_face"], "Starting face changed")
        u, before, closes = _final_pick(data, original_index)
        v, alternate_before, alternate_closes = _final_pick(alt, branch["episode_index"])
        if not np.array_equal(before, alternate_before):
            exclusions["issued_prefix_differs"] += 1
            continue
        face = branch["target_face"]
        clean = face == "blue_up" and not len(before) and closes == alternate_closes == 1
        if clean:
            subset = "blue_up_original_pre_pick"
        elif face in ("blue_side", "blue_down") and len(before):
            subset = "after_exact_common_turn_prefix"
        else:
            exclusions["ambiguous_pick_sequence"] += 1
            continue
        cross = u[0] * v[1] - u[1] * v[0]
        delta = float(np.rad2deg(np.arctan2(cross, u @ v)))
        angle = min(ANGLES, key=lambda x: abs(x - abs(delta)))
        _require(abs(angle - abs(delta)) <= 5, "Divergent grasp axis is not a cardinal alternative")
        contrasts.append(dict(
            subset=subset, domain=branch["domain"], group=branch["group"], seed=branch["source_seed"],
            native_unmodified=branch["variant"] is None, face=face, angle_bucket_deg=angle,
            signed_angle_bucket_deg=-90 if angle == 90 and delta < 0 else angle,
        ))
    subsets = {}
    for subset in ("blue_up_original_pre_pick", "after_exact_common_turn_prefix"):
        rows = [row for row in contrasts if row["subset"] == subset]
        native = [row for row in rows if row["native_unmodified"]]
        subsets[subset] = dict(
            overall=_contrast(rows),
            by_domain={domain: _contrast([r for r in rows if r["domain"] == domain]) for domain in DOMAINS},
            by_face={face: _contrast([r for r in rows if r["face"] == face]) for face in sorted({
                r["face"] for r in rows
            })},
            by_reset_group={
                group: _contrast([r for r in rows if r["group"] == group])
                for group in sorted({r["group"] for r in rows})
            },
            native_unmodified=_contrast(native),
            native_unmodified_by_domain={
                domain: _contrast([r for r in native if r["domain"] == domain]) for domain in DOMAINS
            },
        )
    return dict(
        source_manifest_sha256={shard: data.manifest_sha for shard, data in original.items()},
        alternate_manifest_sha256=alt.manifest_sha,
        byte_matched_original_snapshots_by_domain=dict(all_pairs),
        same_cube_pairs_by_domain=dict(Counter(row["domain"] for row in same_cube)),
        same_cube_families=len({row["source_seed"] for row in same_cube}),
        contrast=_contrast(contrasts), exclusions=dict(exclusions), subsets=subsets,
    )


def _stage3(native_tar, prepared_tar):
    rows, manifests = [], {}
    for archive, roots in (
        (native_tar, [f"native-next-slot-stage3-train240-round8/shards/{i}" for i in range(4)]),
        (prepared_tar, [f"next-slot-balanced-vacancy192-round8/{domain}" for domain in DOMAINS]),
    ):
        for root in roots:
            raw = _read(archive, root + "/generation.json")
            manifest = json.loads(raw)
            _require(manifest["split"] == "train", f"Expected training stage-three manifest at {root}")
            for row in manifest["episodes"]:
                _require(
                    len(row["occupied_slots"]) == 3
                    and set(range(4)) - set(row["occupied_slots"]) == {row["desired_slot"]},
                    "Stage three requires exactly one vacant slot",
                )
                rows.append(row)
            manifests[root] = dict(episodes=len(manifest["episodes"]), sha256=sha256(raw).hexdigest())
    return dict(
        episodes=len(rows), source_families=len({row["source_seed"] for row in rows}),
        by_domain=dict(Counter(row["domain"] for row in rows)), manifests=manifests,
        paired_different_vacancies=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relay", type=Path, help="Directory containing the three named verified archives")
    args = parser.parse_args()
    paths = {}
    for role, (stem, sha) in ARCHIVES.items():
        path = args.relay / stem / (stem + ".tar")
        with path.open("rb") as stream:
            _require(file_digest(stream, "sha256").hexdigest() == sha, f"Archive SHA differs at {path}")
        paths[role] = path
    with (
        tarfile.open(paths["alternate"]) as alt,
        tarfile.open(paths["original_and_prepared"]) as original,
        tarfile.open(paths["native_stage3"]) as native,
    ):
        result = dict(
            split="train", official_score_eligible=False,
            archive_sha256={stem + ".tar": digest for stem, digest in ARCHIVES.values()},
            sign_definition=(
                "World XY of the first column of the PICK descent frame immediately before an issued "
                "open-to-closed jaw macro. Signed alternate minus original angle from atan2(cross,dot), "
                "rounded to a cardinal angle within 5 degrees. Rotation by +90 degrees is CCW "
                "viewed from world +Z. Opposite signs on one axis are reported as 180 degrees."
            ),
            stage2_label_contrast=_audit_stage2(alt, original),
            stage3_single_goal_inventory=_stage3(native, original),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
