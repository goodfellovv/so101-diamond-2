"""Extract signed final-PICK targets and pre-action RGB/q from verified train recordings."""

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import torch
from audit_goal_conditioned_grasp_labels import ALTERNATE, DOMAINS, ORIGINAL, Dataset, _final_pick
from pyarrow.parquet import read_table

from so101_diamond.cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.pinch_kinematics import PinchKinematics
from so101_diamond.scene import CAMERAS, CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import IMAGE_SIZE

CAMERA_KEYS = tuple(f"observation.images.{camera}" for camera in CAMERAS)
LABEL_AUDIT = Path(__file__).resolve().parents[1] / "diagnostics/goal-conditioned-grasp-labels.json"
STATE = "observation.state"
MAX_BYTES = 250_000_000
MIN_PINCH_HEIGHT_M = 0.055
# Previously fixed evaluation/probe windows, including the blue-up 32 that may
# share native source family numbers. Extra pinned exclusions can be supplied as JSON.
EXCLUSION_WINDOWS = (
    (52000, 120),
    (62000, 120),
    (511500, 32),
    (521500, 32),
    (611500, 16),
    (621500, 16),
    (811500, 12),
    (821500, 12),
    (831500, 24),
    (841500, 24),
    (651500, 16),
    (661500, 16),
    (613000, 64),
    (614000, 64),
    (623000, 64),
    (624000, 64),
    (871500, 32),
    (881500, 32),
    (886000, 48),
    (887000, 48),
    (896000, 48),
    (897000, 48),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(array):
    return sha256(array.tobytes()).hexdigest()


def load_npy(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def array_column(table, name, width):
    return table[name].combine_chunks().values.to_numpy().reshape(-1, width)


def read_parts(path, columns):
    paths = sorted(path.glob("*/*.parquet"))
    require(paths, f"No Parquet parts at {path}")
    return read_table([str(p) for p in paths], columns=list(columns), use_threads=False)


@dataclass
class Sample:
    row: dict
    q: np.ndarray
    history: np.ndarray
    target_xyz: np.ndarray
    jaw_x: np.ndarray
    prefix_sha: str
    cubes_sha: str
    rgb_ref: int


def pinned_sources(audit):
    stage2 = audit["stage2_label_contrast"]
    for shard, digest in sorted(stage2["source_manifest_sha256"].items()):
        yield f"{ORIGINAL}/{shard}", 2, 48, digest
    yield ALTERNATE, 2, 140, stage2["alternate_manifest_sha256"]
    for path, row in sorted(audit["stage3_single_goal_inventory"]["manifests"].items()):
        yield path, 3, row["episodes"], row["sha256"]


def load_source(runs, source, stage, count, digest, excluded, samples):
    root = runs / source
    raw = (root / "generation.json").read_bytes()
    manifest = json.loads(raw)
    episodes = manifest["episodes"]
    require(sha256(raw).hexdigest() == digest, f"Generation manifest hash differs at {source}")
    require(manifest["split"] == "train" and len(episodes) == count, f"Wrong source at {source}")
    with np.load(root / "macros.npz", allow_pickle=False) as motion:
        macros = dict(motion)
    phase = load_npy(root / "active-phases.npy")
    goal = load_npy(root / "desired-slot.npy")
    history = load_npy(root / "joint-history.npy")
    table = read_parts(
        root / "data", [STATE, CUBE_POSE, "action", "timestamp", "episode_index", "index"]
    )
    q = array_column(table, STATE, 6)
    action = array_column(table, "action", 6)
    cubes = array_column(table, CUBE_POSE, CUBE_COUNT * POSE_SIZE)
    timestamps = table["timestamp"].to_numpy()
    stops = np.cumsum([r["steps"] for r in episodes])
    indices = np.arange(stops[-1])
    require(
        len(action) == len(phase) == len(goal) == len(q) == len(indices)
        and q.dtype == np.float32
        and history.shape == (len(indices), 3, 6)
        and history.dtype == np.float32
        and np.array_equal(table["index"].to_numpy(), indices)
        and np.array_equal(
            table["episode_index"].to_numpy(), np.searchsorted(stops, indices, "right")
        )
        and macros["start"][0] == 0
        and macros["stop"][-1] == len(indices)
        and np.array_equal(macros["start"][1:], macros["stop"][:-1]),
        f"Invalid frame alignment at {source}",
    )
    dataset = Dataset(manifest, digest, macros, phase, action)
    exclusions = Counter()
    for index, row in enumerate(episodes):
        domain = row["domain"]
        target = int(row["target_cube"])
        slot = row["desired_slot"]
        occupied = set(row["occupied_slots"])
        start, stop = (0 if index == 0 else int(stops[index - 1])), int(stops[index])
        ids = np.flatnonzero(macros["episode_index"] == index)
        require(
            row["episode_index"] == index
            and domain in DOMAINS
            and target in range(CUBE_COUNT)
            and len(occupied) == stage
            and occupied <= set(range(CUBE_COUNT))
            and slot in set(range(CUBE_COUNT)) - occupied
            and len(ids)
            and macros["start"][ids[0]] == start
            and macros["stop"][ids[-1]] == stop
            and np.array_equal(macros["stop"][ids] - macros["start"][ids], row["macro_ticks"])
            and np.all(goal[start:stop] == slot)
            and np.all(phase[start:stop, 0] == target),
            f"Invalid source episode {source}:{index}",
        )
        seed = row["source_seed"] % 1_000_000
        if seed in excluded:
            exclusions["reserved_family"] += 1
            continue
        try:
            jaw_x, prefix, _, frame = _final_pick(dataset, index, include_frame=True)
        except ValueError as exc:
            exclusions[f"pick_annotation: {exc}"] += 1
            continue
        pose = cubes[frame].reshape(CUBE_COUNT, POSE_SIZE)[target]
        xyz = (pose[:3] * POSITION_SCALE_M + POSITION_ORIGIN_M).astype(np.float32)
        blue_axis = np.cross(pose[3:6], pose[6:9])
        if q[frame, 5] < 0.28 or abs(xyz[2] - HALF_CUBE) > 0.004 or blue_axis[2] < 0.96:
            exclusions["pre_pick_not_open_blue_up_table_height"] += 1
            continue
        require(
            np.isfinite(q[frame]).all()
            and np.isfinite(history[frame]).all()
            and np.isfinite(cubes[frame]).all(),
            f"Invalid measured state at {source}:{frame}",
        )
        past = frame - np.array(HISTORY_AGES)
        present = past >= start
        require(
            np.array_equal(history[frame, present], q[past[present]]), "Misaligned joint history"
        )
        fit = (
            int.from_bytes(sha256(f"signed-grasp-family-v1:{seed}".encode()).digest()[:4], "big")
            % 5
            != 0
        )
        # Hash the issued prefix and measured full object state for pair verification.
        row_meta = dict(
            source=source,
            generation_sha256=digest,
            episode_index=index,
            frame_index=frame,
            frame_in_episode=frame - start,
            timestamp=float(timestamps[frame]),
            seed=seed,
            domain=domain,
            stage=stage,
            slot=slot,
            fit=fit,
            target_cube=target,
            target_face=row["target_face"],
            group=row["group"],
            arm_profile=row["arm_profile"],
            pair_id=None,
            source_pair_id=None,
            prefix_sha256=array_sha(prefix),
        )
        samples.append(
            Sample(
                row_meta,
                q[frame].copy(),
                history[frame].copy(),
                xyz,
                jaw_x.copy(),
                row_meta["prefix_sha256"],
                array_sha(cubes[frame]),
                len(samples),
            )
        )
    receipt = dict(
        generation_sha256=digest,
        episodes=count,
        frames=len(indices),
        exclusions=dict(exclusions),
        sidecar_sha256={
            name: file_sha(root / name)
            for name in ("macros.npz", "active-phases.npy", "desired-slot.npy", "joint-history.npy")
        },
    )
    return manifest, receipt


def require_clear_pinch(samples, receipts):
    joints = torch.from_numpy(np.stack([s.q for s in samples]))
    with torch.inference_mode():
        heights = PinchKinematics()(joints)[0][:, 2].numpy()
    accepted = []
    for sample, height in zip(samples, heights, strict=True):
        require(np.isfinite(height), "Nonfinite pre-PICK pinch height")
        if height >= MIN_PINCH_HEIGHT_M:
            sample.row["pinch_z_m"] = float(height)
            sample.rgb_ref = len(accepted)
            accepted.append(sample)
        else:
            excluded = receipts[sample.row["source"]]["exclusions"]
            excluded["pre_pick_pinch_below_clearance"] = (
                excluded.get("pre_pick_pinch_below_clearance", 0) + 1
            )
    return accepted


def verify_pairs(runs, manifests, receipts, samples):
    lookup = {(s.row["source"], s.row["episode_index"]): s for s in samples}
    alternate = manifests[ALTERNATE]
    evidence = Counter()
    for item in alternate["source_raw_receipts"]:
        source_root = f"{ORIGINAL}/{Path(item['path']).parent.name}"
        require(
            receipts[source_root]["generation_sha256"] == item["sha256"],
            "Alternate source SHA mismatch",
        )
    for alt in alternate["episodes"]:
        root = f"{ORIGINAL}/{Path(alt['source_manifest']).parent.name}"
        index = alt["source_episode_index"]
        native = manifests[root]["episodes"][index]
        snapshot = runs / root / native["snapshot"]
        alternate_snapshot = runs / ALTERNATE / alt["snapshot"]
        digest = file_sha(snapshot)
        require(
            native["snapshot"] == alt["source_snapshot"]
            and digest == alt["source_snapshot_sha256"]
            and file_sha(alternate_snapshot) == digest,
            f"Source snapshot has changed: {root}:{index}",
        )
        with np.load(alternate_snapshot, allow_pickle=False) as snap:
            exact = alt["exact_observation"]
            require(
                array_sha(snap["state"]) == exact["integration_sha256"]
                and array_sha(snap["joint_history"][-1]) == exact["q_sha256"],
                f"Snapshot does not match exact integration/q receipt: {root}:{index}",
            )
        keys = (
            "seed",
            "domain",
            "group",
            "arm_profile",
            "source_seed",
            "prefix_steps",
            "staged_cubes",
            "occupied_slots",
            "native_opening_tick",
            "native_frame_tick",
            "variant",
            "actual_variant",
        )
        require(
            all(native[key] == alt[key] for key in keys)
            and native["desired_slot"] == alt["source_selected_slot"]
            and native["target_cube"] == alt["source_selected_cube"]
            and {native["desired_slot"], alt["desired_slot"]}
            == set(range(CUBE_COUNT)) - set(alt["occupied_slots"]),
            f"Source identity or opposite vacancy has changed: {root}:{index}",
        )
        pair_id = f"stage2/{Path(root).name}/{index}"
        one = lookup.get((root, index))
        two = lookup.get((ALTERNATE, alt["episode_index"]))
        for sample in (one, two):
            if sample is not None:
                sample.row.update(source_pair_id=pair_id, source_snapshot_sha256=digest)
        if one is None or two is None:
            evidence["excluded_example"] += 1
        elif native["target_cube"] != alt["target_cube"]:
            evidence["different_target"] += 1
        elif (
            one.prefix_sha != two.prefix_sha
            or one.cubes_sha != two.cubes_sha
            or not np.array_equal(one.q, two.q)
            or not np.array_equal(one.history, two.history)
        ):
            evidence["different_pre_pick_state"] += 1
        else:
            # H.264 lookahead can change decoded pixels for the same source state.
            require(
                one.row["seed"] == two.row["seed"] and one.row["fit"] == two.row["fit"],
                "Pair family split",
            )
            one.row["pair_id"] = two.row["pair_id"] = pair_id
            two.rgb_ref = one.rgb_ref
            evidence["exact_shared_pre_pick"] += 1
            partition = "fit" if one.row["fit"] else "validation"
            evidence[f"exact_shared_pre_pick_{partition}"] += 1
            if one.jaw_x @ two.jaw_x < 0.999:
                evidence["exact_shared_pre_pick_signed_change"] += 1
                evidence[f"exact_signed_change_{partition}"] += 1
    return dict(evidence)


def decode(runs, samples, rgb, *, backend, limit=None):
    from lerobot.datasets.video_utils import decode_video_frames

    selected = defaultdict(list)
    for index, sample in enumerate(samples[:limit]):
        selected[samples[sample.rgb_ref].row["source"]].append((index, sample.rgb_ref))
    paths = {}
    for source, rows in selected.items():
        root = runs / source
        info = json.loads((root / "meta/info.json").read_bytes())
        require(info["codebase_version"] == "v3.0", f"Unsupported video schema: {source}")
        fields = (
            "episode_index",
            "dataset_from_index",
            "dataset_to_index",
            *(
                f"videos/{camera}/{key}"
                for camera in CAMERA_KEYS
                for key in ("chunk_index", "file_index", "from_timestamp")
            ),
        )
        videos = {
            row["episode_index"]: row
            for row in read_parts(root / "meta/episodes", fields).to_pylist()
        }
        for camera_id, camera in enumerate(CAMERA_KEYS):
            queries = defaultdict(list)
            for index, ref in rows:
                anchor = samples[ref].row
                video = videos[anchor["episode_index"]]
                require(
                    video["dataset_from_index"] + anchor["frame_in_episode"]
                    == anchor["frame_index"]
                    and anchor["frame_index"] < video["dataset_to_index"],
                    f"LeRobot video index mismatch {source}:{anchor['frame_index']}",
                )
                prefix = f"videos/{camera}/"
                path = root / info["video_path"].format(
                    video_key=camera,
                    chunk_index=video[prefix + "chunk_index"],
                    file_index=video[prefix + "file_index"],
                )
                timestamp = video[prefix + "from_timestamp"] + anchor["timestamp"]
                queries[path].append((index, timestamp))
            for path, group in queries.items():
                require(path.is_file(), f"Missing local recording {path}")
                paths[str(path.relative_to(runs))] = file_sha(path)
                # Keep one decoder and one small sparse batch active; source videos stay untouched.
                times = sorted(set(t for _, t in group))
                positions = {t: i for i, t in enumerate(times)}
                frames = decode_video_frames(
                    path, times, 1e-4, backend=backend, return_uint8=True
                ).numpy()
                require(
                    frames.shape == (len(times), 3, IMAGE_SIZE, IMAGE_SIZE)
                    and frames.dtype == np.uint8,
                    f"Unexpected decoded dimensions/dtype at {path}",
                )
                for index, timestamp in group:
                    rgb[index, camera_id] = np.moveaxis(frames[positions[timestamp]], 0, -1)
        print(f"decoded {len(rows)} rows from {source}", flush=True)
    return paths


def write_json(path, item):
    path.write_text(json.dumps(item, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video-backend", choices=("torchcodec", "pyav"), default="torchcodec")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate all numeric labels/snapshots without video",
    )
    parser.add_argument(
        "--smoke-frames", type=int, default=0, help="Decode first N rows during numeric preflight"
    )
    parser.add_argument(
        "--exclude-families",
        type=Path,
        help="Additional evaluation families as a JSON integer list",
    )
    args = parser.parse_args()
    require(args.preflight == (args.output is None), "Choose either --preflight or --output")
    require(
        0 <= args.smoke_frames <= 8 and (args.smoke_frames == 0 or args.preflight),
        "Invalid smoke size",
    )
    excluded = {i for start, count in EXCLUSION_WINDOWS for i in range(start, start + count)}
    if args.exclude_families:
        extra = json.loads(args.exclude_families.read_bytes())
        require(
            isinstance(extra, list) and all(type(i) is int and i >= 0 for i in extra),
            "Invalid excluded families",
        )
        excluded.update(i % 1_000_000 for i in extra)
    samples, receipts, manifests = [], {}, {}
    for source, stage, count, digest in pinned_sources(json.loads(LABEL_AUDIT.read_bytes())):
        manifests[source], receipts[source] = load_source(
            args.runs, source, stage, count, digest, excluded, samples
        )
    samples = require_clear_pinch(samples, receipts)
    n = len(samples)
    require(0 < n <= 716, "Unexpected number of valid source episodes")
    pair_evidence = verify_pairs(args.runs, manifests, receipts, samples)
    require(
        pair_evidence.get("exact_shared_pre_pick", 0) > 0,
        "Expected at least one exact paired input",
    )
    rows = [sample.row for sample in samples]
    fit_seeds = {r["seed"] for r in rows if r["fit"]}
    val_seeds = {r["seed"] for r in rows if not r["fit"]}
    require(
        fit_seeds
        and val_seeds
        and not fit_seeds & val_seeds
        and not (fit_seeds | val_seeds) & excluded,
        "Family leakage",
    )
    for sample in samples:
        anchor = samples[sample.rgb_ref].row
        sample.row["rgb_from"] = {
            key: anchor[key]
            for key in ("source", "generation_sha256", "episode_index", "frame_index", "timestamp")
        }
    receipt = dict(
        schema="signed-grasp-features-v1",
        split="train",
        official_score_eligible=False,
        rows=n,
        fit_families=len(fit_seeds),
        internal_validation_families=len(val_seeds),
        sources=receipts,
        camera_keys=CAMERA_KEYS,
        video_backend=args.video_backend,
        pairs=pair_evidence,
        fit_rule='first big-endian uint32 of SHA256("signed-grasp-family-v1:{seed}") mod 5 != 0',
        row_counts=dict(
            Counter(
                f"stage{r['stage']}/{r['domain']}/{'fit' if r['fit'] else 'validation'}"
                for r in rows
            )
        ),
        pre_pick_contract=(
            "observed frame before first action in final PICK block, jaw open, target blue-up "
            "at table height"
        ),
        minimum_pinch_z_m=MIN_PINCH_HEIGHT_M,
        label_contract=(
            "signed world XY descent frame first column. Target XYZ and identity are labels only"
        ),
        joint_history_ages_ticks=HISTORY_AGES,
        excluded_family_windows=EXCLUSION_WINDOWS,
        excluded_families_count=len(excluded),
        extra_exclusions_sha256=file_sha(args.exclude_families) if args.exclude_families else None,
        label_audit_sha256=file_sha(LABEL_AUDIT),
    )
    shape = (len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3)
    if args.preflight:
        if args.smoke_frames:
            require(args.smoke_frames <= n, "Not enough pre-PICK rows for decoder smoke")
            rgb = np.empty((args.smoke_frames, *shape), dtype=np.uint8)
            receipt["smoke_video_sha256"] = decode(
                args.runs, samples, rgb, backend=args.video_backend, limit=args.smoke_frames
            )
            receipt["smoke_rgb_sha256"] = array_sha(rgb)
        print(json.dumps(receipt, sort_keys=True, indent=2), flush=True)
        return
    require(not args.output.exists(), f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    require(n * int(np.prod(shape)) < MAX_BYTES, "RGB preallocation exceeds size limit")
    rgb = np.empty((n, *shape), dtype=np.uint8)
    receipt["video_sha256"] = decode(args.runs, samples, rgb, backend=args.video_backend)
    with ExitStack() as cleanup:
        temp = Path(tempfile.mkdtemp(prefix=f".{args.output.name}-", dir=args.output.parent))
        cleanup.callback(os.rmdir, temp)
        # Promote the directory only after the checksums and bounds hold.
        names = ("features.npz", "rows.json", "receipt.json", "SHA256SUMS")
        for name in names:
            cleanup.callback((temp / name).unlink, missing_ok=True)
        features = temp / "features.npz"
        np.savez(
            features,
            rgb=rgb,
            q=np.stack([s.q for s in samples]),
            joint_history=np.stack([s.history for s in samples]),
            seed=np.array([r["seed"] for r in rows], dtype=np.int64),
            domain=np.array([DOMAINS.index(r["domain"]) for r in rows], dtype=np.int8),
            slot=np.array([r["slot"] for r in rows], dtype=np.int8),
            stage=np.array([r["stage"] for r in rows], dtype=np.uint8),
            fit=np.array([r["fit"] for r in rows], dtype=np.bool_),
            jaw_x_world=np.stack([s.jaw_x for s in samples]).astype(np.float32),
            target_xyz_m=np.stack([s.target_xyz for s in samples]),
        )
        write_json(temp / "rows.json", rows)
        receipt["output_sha256"] = {n: file_sha(temp / n) for n in ("features.npz", "rows.json")}
        write_json(temp / "receipt.json", receipt)
        (temp / "SHA256SUMS").write_text(
            "".join(
                f"{file_sha(temp / name)}  {name}\n"
                for name in ("features.npz", "rows.json", "receipt.json")
            )
        )
        require(
            sum(p.stat().st_size for p in temp.iterdir()) < MAX_BYTES, "Export exceeds size limit"
        )
        temp.rename(args.output)
        cleanup.pop_all()
    print(f"exported {n} signed grasp rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
