"""Index recorded PLACE commands that add a staged cube without disturbing old ones."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from prepare_data import episode_stops
from pyarrow.parquet import ParquetFile

from so101_diamond.cube_labels import CUBE_POSE, POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.placement_routing import (
    STAGED_HEIGHT_TOLERANCE_M,
    STAGED_XY_TOLERANCE_M,
    STAGED_YAW_TOLERANCE_DEG,
    STAGING_CENTERS,
)
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE
from so101_diamond.waypoint_labels import TaskPhase

POOL_MANIFEST_SHA = "f65443b284a65bac3a92a8a5d2dbe5e3c5c58d926ee100e1de3221e1b6beef17"
SOURCE_ORDER_SHA = "85e5112a415819664e5cca1b1d0922fcf122b3fd9b127d61fb13d71a023fc853"
NATIVE_ORIGIN = "runs/native-full-continuation-scale/raw/generation.json"
EPISODES, FRAMES, FAMILIES = 879, 997627, 762
STABLE_TICKS = 15
UNSET, AMBIGUOUS = -1, -2
SELECTOR = "macro-stage.npy"
SCHEMA = "retained-stage-progress-v1"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Published source digest differs for {path}")
    return json.loads(raw)


def verify_inputs(prepared, pool_manifest):
    contents = read_pinned(pool_manifest, POOL_MANIFEST_SHA)
    if (contents["episodes"], contents["frames"]) != (EPISODES, FRAMES):
        raise ValueError("Unexpected Pooled879 dimensions")
    dataset = prepared / "dataset"
    verified = {}
    for item in contents["paths"]:
        name = item["path"]
        if name.startswith(("data/", "meta/")):
            path = dataset / name
        elif name.startswith(("labels/", "training-")):
            path = prepared / name
        else:
            continue
        if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
            raise ValueError(f"Published Pooled879 content differs at {name}")
        verified[name] = item["sha256"]
    expected_parts = {dataset / name for name in verified if name.startswith("data/")}
    parts = sorted(dataset.glob("data/chunk-*/file-*.parquet"))
    if set(parts) != expected_parts:
        raise ValueError("Unexpected files in the Pooled879 data partitions")
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["splits"] != {"train": f"0:{EPISODES}"} or info["fps"] != 20:
        raise ValueError("Expected the train-only annotated dataset at 20 Hz")
    return parts, verified


def episode_origins(root, proof, stops, expected_families, native_manifest=None):
    origins = [None] * len(stops)
    legacy = len(stops) - len(expected_families)
    if proof["excluded_legacy_episode_range_half_open"] != [0, legacy]:
        raise ValueError("Unexpected legacy episode range")
    before = np.r_[0, stops[:-1]]
    cursor = legacy
    seen = set()
    for source in proof["sources"]:
        name = source["path"]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid upstream path in source proof: {name}")
        path = native_manifest if name == NATIVE_ORIGIN and native_manifest else root / relative
        manifest = read_pinned(path, proof["sha256"][name])
        if manifest.get("split", "train") != "train" or source["episode_offset"] != cursor:
            raise ValueError(f"Train split or merged episode order differs at {name}")
        low, high = manifest["train_seed_start"], manifest["train_seed_stop"]
        data = manifest["episodes"]
        if not 0 <= low < high <= 1_000_000 or len(data) != source["episodes"]:
            raise ValueError(f"Invalid source bounds at {name}")
        for row in data:
            seed, domain = row["seed"], row["domain"]
            if (
                cursor >= len(stops)
                or type(seed) is not int
                or seed in seen
                or not low <= seed < high
                or domain not in ("grid", "continuous")
                or row["steps"] != stops[cursor] - before[cursor]
            ):
                raise ValueError(
                    f"Physical family, domain or frame span differs at episode {cursor}"
                )
            origins[cursor] = (seed, domain, name)
            cursor += 1
            seen.add(seed)
    if cursor != len(stops) or seen != expected_families:
        raise ValueError("Upstream episode families do not match the published pooled train split")
    return origins


def staging_assignments(poses):
    """Return the cube ID at each slot using the existing staged-cube tolerances."""
    if poses.ndim != 3 or poses.shape[1:] != (CUBE_COUNT, POSE_SIZE):
        raise ValueError("Expected four encoded cube poses per frame")
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite encoded cube pose")
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[..., :3]
    distances = np.linalg.norm(centers[..., None, :2] - STAGING_CENTERS, axis=-1)
    slots = distances.argmin(axis=-1)
    nearest = np.take_along_axis(distances, slots[..., None], axis=-1)[..., 0]
    resting = np.abs(centers[..., 2] - HALF_CUBE) <= STAGED_HEIGHT_TOLERANCE_M
    nearby = resting & (nearest <= STAGED_XY_TOLERANCE_M)
    normal = np.cross(poses[..., 3:6], poses[..., 6:9])
    magnitude = np.linalg.norm(normal, axis=-1)
    blue_up = (magnitude > 1e-6) & (normal[..., 2] >= 0.90 * magnitude)
    yaw = np.arctan2(poses[..., 4].astype(np.float64), poses[..., 3])
    yaw_error = (yaw - GOAL_YAW[slots] + np.pi) % (2 * np.pi) - np.pi
    staged = nearby & blue_up & (np.abs(yaw_error) <= np.deg2rad(STAGED_YAW_TOLERANCE_DEG))
    result = np.full((len(poses), CUBE_COUNT), UNSET, dtype=np.int8)
    for slot in range(CUBE_COUNT):
        candidates = slots == slot
        occupied = candidates & staged
        result[occupied.any(axis=1), slot] = occupied.argmax(axis=1)[occupied.any(axis=1)]
        result[(candidates & nearby).sum(axis=1) > 1, slot] = AMBIGUOUS
    return result


def scan_assignments(parts, stops, target):
    offset = 0
    episode_starts = np.r_[0, stops[:-1]]
    columns = ["index", "episode_index", "frame_index", CUBE_POSE]
    for path in parts:
        for batch in ParquetFile(path).iter_batches(
            batch_size=4096, columns=columns, use_threads=False
        ):
            if batch.num_rows == 0:
                continue
            index = batch["index"].to_numpy()
            episode = np.searchsorted(stops, index, side="right")
            if (
                not np.array_equal(index, np.arange(offset, offset + len(index)))
                or episode[-1] >= len(stops)
                or not np.array_equal(batch["episode_index"].to_numpy(), episode)
                or not np.array_equal(
                    batch["frame_index"].to_numpy(), index - episode_starts[episode]
                )
            ):
                raise ValueError(f"Noncontiguous raw frame or episode IDs in {path}")
            column = batch[CUBE_POSE].flatten().to_numpy()
            if column.dtype != np.float32 or column.size != len(index) * CUBE_COUNT * POSE_SIZE:
                raise ValueError(f"Pooled879 cube pose schema changed in {path}")
            target[offset : offset + len(index)] = staging_assignments(
                column.reshape(len(index), CUBE_COUNT, POSE_SIZE)
            )
            offset += len(index)
    if offset != len(target):
        raise ValueError("Raw Parquet data did not cover the annotated frames")


def select_commands(start, stop, episode, phases, assignment, origins, stable_ticks=STABLE_TICKS):
    """Label only the commands leading to the first sustained, retained placement."""
    roles = phases[start]
    changes = (
        np.flatnonzero((episode[1:] != episode[:-1]) | (roles[1:] != roles[:-1]).any(axis=1)) + 1
    )
    labels = np.zeros(len(start), dtype=np.uint8)
    events = []
    for first, after in zip(np.r_[0, changes], np.r_[changes, len(start)], strict=True):
        index = int(episode[first])
        cube, phase = roles[first]
        if phase != TaskPhase.PLACE or not 0 <= cube < CUBE_COUNT or origins[index] is None:
            continue
        begin, end = int(start[first]), int(stop[after - 1])
        if not np.all(phases[begin:end] == (cube, phase)):
            continue
        states = assignment[begin:end]
        original = states[0]
        occupied = original >= 0
        stage = int(occupied.sum()) + 1
        if stage >= CUBE_COUNT or cube in original or len(states) <= stable_ticks:
            continue
        retained = np.logical_and.accumulate(
            (states[:, occupied] == original[occupied]).all(axis=1)
        )
        retained &= np.logical_and.accumulate((states != AMBIGUOUS).all(axis=1))
        exactly_one_new = (states[:, ~occupied] >= 0).sum(axis=1) == 1
        vacant = np.flatnonzero(~occupied)
        accepted = (retained & exactly_one_new)[:, None] & (states[:, vacant] == cube)
        stable = np.lib.stride_tricks.sliding_window_view(accepted, stable_ticks, axis=0).all(
            axis=-1
        )
        candidates = np.argwhere(stable)
        if not len(candidates):
            continue
        offset, slot = candidates[0]
        first_staged = begin + int(offset)
        boundary = int(first) + int(np.searchsorted(start[first:after], first_staged))
        if boundary == first:
            continue
        labels[first:boundary] = stage
        seed, domain, source = origins[index]
        events.append(
            {
                "episode": index,
                "family": seed,
                "domain": domain,
                "source": source,
                "stage": stage,
                "cube": int(cube),
                "slot": int(vacant[slot]),
                "macro_start": int(first),
                "macro_stop": boundary,
                "first_staged": first_staged,
            }
        )
    return labels, events


def build(prepared, target, pool_manifest, source_order, native_manifest=None):
    prepared, target = prepared.resolve(), target.absolute()
    if target.exists():
        raise ValueError(f"Choose a new selector directory: {target}")
    dataset = prepared / "dataset"
    parts, verified = verify_inputs(prepared, pool_manifest)
    stops = episode_stops(dataset, EPISODES, FRAMES)
    proof = read_pinned(source_order, SOURCE_ORDER_SHA)
    families = set(json.loads((prepared / "training-seeds.json").read_text()))
    if len(families) != FAMILIES:
        raise ValueError("Unexpected count of pooled train families")
    origins = episode_origins(prepared.parents[2], proof, stops, families, native_manifest)
    phase = np.load(prepared / "labels/active-phases.npy", mmap_mode="r", allow_pickle=False)
    if phase.shape != (FRAMES, 2) or phase.dtype != np.int8:
        raise ValueError("Expected aligned int8 active-phases labels")
    with np.load(prepared / "labels/motions.npz", allow_pickle=False) as labels:
        start, stop, episode = (labels[k] for k in ("start", "stop", "episode_index"))
    if (
        not 0 < len(start) <= FRAMES
        or start.shape != stop.shape
        or start.shape != episode.shape
        or start[0] != 0
        or stop[-1] != FRAMES
        or not np.array_equal(start[1:], stop[:-1])
        or np.any(stop <= start)
        or not np.array_equal(episode, np.searchsorted(stops, start, side="right"))
        or not np.array_equal(episode, np.searchsorted(stops, stop - 1, side="right"))
    ):
        raise ValueError("Motion labels differ from the recorded episode and frame boundaries")

    # Five bytes per possible recorded frame, plus the small JSON event ledger.
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".retained-progress-", dir=target.parent) as temp:
        temp = Path(temp)
        slots = np.memmap(temp / "slots", dtype=np.int8, mode="w+", shape=(FRAMES, CUBE_COUNT))
        scan_assignments(parts, stops, slots)
        cases, events = select_commands(start, stop, episode, phase, slots, origins)
        del slots
        (temp / "slots").unlink()
        stats = defaultdict(lambda: {"events": 0, "macros": 0, "families": set()})
        for event in events:
            key = f"{event['stage']}/{event['domain']}"
            stat = stats[key]
            stat["events"] += 1
            stat["macros"] += event["macro_stop"] - event["macro_start"]
            stat["families"].add(event["family"])
        if set(stats) != {f"{stage}/{d}" for stage in (1, 2, 3) for d in ("grid", "continuous")}:
            raise ValueError(
                f"Missing physically retained train transitions in stages/domains: {sorted(stats)}"
            )
        partitions = {
            key: value | {"families": sorted(value["families"])}
            for key, value in sorted(stats.items())
        }
        np.save(temp / SELECTOR, cases, allow_pickle=False)
        receipt = {
            "schema": SCHEMA,
            "split": "train",
            "official_score_eligible": False,
            "frames": FRAMES,
            "episodes": EPISODES,
            "source_families": FAMILIES,
            "stable_ticks": STABLE_TICKS,
            "macro_rows": len(cases),
            "counts": dict(Counter(map(int, cases))),
            "by_stage_domain": partitions,
            "source_order_sha256": SOURCE_ORDER_SHA,
            "pooled_manifest_sha256": POOL_MANIFEST_SHA,
            "sources": verified,
            "selector_sha256": digest(temp / SELECTOR),
        }
        (temp / "events.json").write_text(json.dumps(events, indent=2) + "\n")
        (temp / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        if sum(path.stat().st_size for path in temp.iterdir()) + 4 * FRAMES > 100_000_000:
            raise ValueError("Selector exceeds the 100 MB scratch bound")
        temp.rename(target)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pooled-manifest", type=Path, required=True)
    parser.add_argument("--source-order-proof", type=Path, required=True)
    parser.add_argument("--native-origin-manifest", type=Path)
    args = parser.parse_args()
    receipt = build(
        args.prepared,
        args.output,
        args.pooled_manifest,
        args.source_order_proof,
        args.native_origin_manifest,
    )
    brief = {
        key: value | {"families": len(value["families"])}
        for key, value in receipt["by_stage_domain"].items()
    }
    print(
        json.dumps({"macro_rows": receipt["macro_rows"], "by_stage_domain": brief}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
