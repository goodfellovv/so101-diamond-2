"""Merge receipt-verified H.264 demonstrations of the post-regrasp quarter turn."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from link_reference_videos import link
from prepare_data import Source, episode_stops, load_macro_labels, merge, staged_output

from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.scene import CAMERAS, CUBE_COUNT

OBJECTIVE = "post_regrasp_turn_shadow"
OUTCOME = "verified_post_regrasp_second_quarter"
EVENT = "reopened_still_side"
LIMIT = 320


def _source(root: Path) -> tuple[Source | None, dict]:
    manifest = root / "generation.json"
    receipt = json.loads(manifest.read_text())
    domain = receipt["domain"]
    low, high = receipt["train_seed_start"], receipt["train_seed_stop"]
    rows, admissions = receipt["episodes"], receipt["admissions"]
    if (
        receipt["objective"] != OBJECTIVE
        or receipt["outcome"] != OUTCOME
        or receipt["split"] != "train"
        or domain not in ("grid", "continuous")
        or type(low) is not int
        or type(high) is not int
        or not 0 <= low < high <= SPLIT_SIZE
        or type(receipt["rendered"]) is not int
        or type(receipt["captured"]) is not int
        or receipt["rendered"] != len(rows)
        or receipt["captured"] != len(admissions)
    ):
        raise ValueError(f"Expected a verified TURN training receipt in {manifest}")
    captured = [note["seed"] for note in admissions]
    accepted = [note["seed"] for note in admissions if note["admitted"] is True]
    if (
        any(type(seed) is not int or not low <= seed < high for seed in captured)
        or len(set(captured)) != len(captured)
        or any(type(note["admitted"]) is not bool for note in admissions)
        or [row["seed"] for row in rows] != accepted
        or any(
            type(row["seed"]) is not int
            or row["domain"] != domain
            or row["event"] != EVENT
            or type(row["turn_cube"]) is not int
            or not 0 <= row["turn_cube"] < CUBE_COUNT
            or row["prior_staging_settled"] is not True
            or type(row["steps"]) is not int
            or not 1 <= row["steps"] <= LIMIT
            for row in rows
        )
    ):
        raise ValueError(f"Invalid or reordered TURN episode admissions in {manifest}")

    recorded_capture = Path(receipt["source"])
    if recorded_capture.name != "generation.json" or not recorded_capture.parent.name:
        raise ValueError(f"Invalid source capture path in {manifest}")
    capture = root.parent / recorded_capture.parent.name / recorded_capture.name
    if capture.resolve() == manifest.resolve():
        raise ValueError(f"Render receipt points to itself in {manifest}")
    capture_hash = None
    if capture.is_file():
        original_bytes = capture.read_bytes()
        original = json.loads(original_bytes)
        if (
            original["objective"] != OBJECTIVE
            or original["split"] != "train"
            or original["domain"] != domain
            or (original["seed_start"], original["seed_stop"]) != (low, high)
            or [row["seed"] for row in original["episodes"]] != captured
        ):
            raise ValueError(f"Capture manifest disagrees with render receipt in {manifest}")
        capture_hash = hashlib.sha256(original_bytes).hexdigest()

    lengths = [row["steps"] for row in rows]
    metadata = {
        "root": str(root),
        "domain": domain,
        "train_seed_start": low,
        "train_seed_stop": high,
        "captured_seeds": captured,
        "episode_seeds": accepted,
        "episode_frames": lengths,
        "render_receipt_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "capture_manifest_sha256": capture_hash,
    }
    info_path = root / "meta/info.json"
    if not rows:
        if any(
            path.exists()
            for path in (
                info_path,
                root / "data",
                root / "videos",
                root / "macros.npz",
                root / "joint-history.npy",
                root / "active-phases.npy",
            )
        ):
            raise ValueError(f"Empty TURN receipt has conflicting dataset files in {root}")
        return None, metadata
    info = json.loads(info_path.read_text())
    cameras = [info["features"][f"observation.images.{name}"] for name in CAMERAS]
    if info["fps"] != 20 or any(
        camera["dtype"] != "video" or camera.get("info", {}).get("video.codec") != "h264"
        for camera in cameras
    ):
        raise ValueError(f"Expected two native H.264 cameras in {root}")
    source = Source(root, root, "macros.npz", len(rows), sum(lengths))
    stops = episode_stops(root, source.episodes, source.frames)
    if np.diff(stops, prepend=0).tolist() != lengths:
        raise ValueError(f"Dataset episode lengths disagree with the TURN receipt in {root}")
    motion = load_macro_labels(root / source.macro_file, stops)
    for index, row in enumerate(rows):
        snapshot = f"snapshots/episode-{index:06d}.npz"
        if row["snapshot"] != snapshot:
            raise ValueError(f"Unexpected TURN snapshot order in {manifest}")
        with np.load(root / snapshot, allow_pickle=False) as data:
            if not np.array_equal(motion["prehistory"][index], data["motion_prehistory"]):
                raise ValueError(f"Original motion prehistory mismatch in {root / snapshot}")
    return source, metadata


def prepare(output: Path, roots: list[Path], *, link_videos: bool) -> None:
    sources, receipts = [], []
    for root in roots:
        source, receipt = _source(root.resolve())
        low, high = receipt["train_seed_start"], receipt["train_seed_stop"]
        if any(
            max(low, row["train_seed_start"]) < min(high, row["train_seed_stop"])
            for row in receipts
        ):
            raise ValueError(f"Training seed ranges overlap in {root}")
        receipts.append(receipt)
        if source is not None:
            sources.append(source)
    if not sources:
        raise ValueError("No rendered TURN episodes in the supplied receipts")
    ordered = [seed for receipt in receipts for seed in receipt["episode_seeds"]]
    with staged_output(output) as (scratch, result):
        merge(tuple(sources), result, scratch / "hf-datasets", repo_id="local/so101-turn-recovery")
        video_links = (
            link(result / "dataset", [source.dataset for source in sources])
            if link_videos
            else None
        )
        (result / "training-seeds.json").write_text(json.dumps(sorted(ordered)) + "\n")
        provenance = dict(
            objective=OBJECTIVE,
            outcome=OUTCOME,
            split="train",
            sources=receipts,
            episode_seeds=ordered,
            episodes=len(ordered),
            frames=sum(s.frames for s in sources),
            shared_videos=video_links,
        )
        (result / "training-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new prepared dataset directory")
    parser.add_argument(
        "sources", type=Path, nargs="+", help="rendered expert roots in episode order"
    )
    parser.add_argument(
        "--link-videos", action="store_true", help="verify and hardlink intact MP4s"
    )
    args = parser.parse_args()
    prepare(args.output, args.sources, link_videos=args.link_videos)


if __name__ == "__main__":
    main()
