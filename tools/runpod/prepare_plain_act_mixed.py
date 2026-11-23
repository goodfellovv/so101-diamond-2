#!/usr/bin/env python3
"""Publish a plain ACT corpus with two views, six joints and unchanged source videos."""

import argparse
import json
import os
import shutil
from copy import deepcopy
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from lerobot.datasets import LeRobotDataset, aggregate, dataset_tools
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.constants import IMAGENET_STATS
from lerobot.utils.feature_utils import dataset_to_policy_features
from torch.utils.data import default_collate

STATE = "observation.state"
ACTION = "action"
POSE = "diamond.cube_pose"
CAMERAS = ("observation.images.overhead", "observation.images.oblique")
EXPERT, SELF = (444, 545_758), (15, 25_288)
FRAMES = EXPERT[1] + SELF[1]
SPLIT_SIZE = 1_000_000
CHUNK = 48
SCRATCH_LIMIT = 500_000_000


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def inode(path):
    info = path.stat()
    return info.st_dev, info.st_ino


def allocated(roots, source_inodes):
    visited = set(source_inodes)
    size = 0
    for stage in roots:
        for root, _, files in os.walk(stage):
            for name in files:
                p = Path(root, name)
                if p.is_symlink():
                    continue
                item = p.stat()
                key = item.st_dev, item.st_ino
                if key not in visited:
                    size += item.st_blocks * 512
                    visited.add(key)
    if size > SCRATCH_LIMIT:
        raise ValueError(f"Mixed corpus scratch exceeds {SCRATCH_LIMIT} physical bytes: {size}")
    return size


def video_linker(stage, originals):
    def link(src, dst):
        src, dst = Path(src), Path(dst)
        if (
            src.suffix != ".mp4"
            or dst.suffix != ".mp4"
            or inode(src) not in originals
            or not dst.resolve().is_relative_to(stage)
            or dst.exists()
        ):
            raise ValueError(f"Unexpected MP4 transfer: {src} -> {dst}")
        os.link(src, dst)
        return str(dst)

    return link


def drop_pose_episode_stats(root):
    for path in (root / "meta/episodes").rglob("*.parquet"):
        parquet = pq.ParquetFile(path)
        columns = [n for n in parquet.schema_arrow.names if not n.startswith(f"stats/{POSE}/")]
        projection = parquet.read(columns=columns, use_threads=False)
        temp = path.with_suffix(".tmp")
        pq.write_table(projection, temp)
        temp.replace(path)


def episode_lengths(root):
    columns = ["episode_index", "dataset_from_index", "dataset_to_index", "length"]
    rows = [
        row
        for path in (root / "meta/episodes").rglob("*.parquet")
        for row in pq.ParquetFile(path).read(columns=columns, use_threads=False).to_pylist()
    ]
    rows.sort(key=lambda row: row["episode_index"])
    lengths = np.array([row["length"] for row in rows], dtype=np.int64)
    stops = lengths.cumsum()
    if (
        np.any(lengths <= 0)
        or [row["episode_index"] for row in rows] != list(range(len(rows)))
        or [row["dataset_from_index"] for row in rows] != np.r_[0, stops[:-1]].tolist()
        or [row["dataset_to_index"] for row in rows] != stops.tolist()
    ):
        raise ValueError(f"Invalid episode bounds in {root}")
    return lengths


def numeric_fingerprints(root, lengths, cuts):
    """Verify continuous indices and hash the exact float32 q/action bytes by origin."""
    stops = lengths.cumsum()
    starts = np.r_[0, stops[:-1]]
    keys = (STATE, ACTION)
    columns = [*keys, "index", "episode_index", "frame_index", "timestamp"]
    expected, hashes = 0, [{key: sha256() for key in keys} for _ in cuts[1:]]
    for path in sorted((root / "data").rglob("*.parquet")):
        for rows in pq.ParquetFile(path).iter_batches(
            batch_size=4096, columns=columns, use_threads=False
        ):
            previous, expected = expected, expected + rows.num_rows
            indices = np.arange(previous, expected)
            ep = np.searchsorted(stops, indices, side="right")
            tick = indices - starts[ep]
            if (
                not np.array_equal(rows.column("index").to_numpy(), indices)
                or not np.array_equal(rows.column("episode_index").to_numpy(), ep)
                or not np.array_equal(rows.column("frame_index").to_numpy(), tick)
                or not np.allclose(
                    rows.column("timestamp").to_numpy(), tick / 20, rtol=0, atol=2e-5
                )
            ):
                raise ValueError(f"Raw data indices or servo times diverged in {path}")
            for key in keys:
                arr = rows.column(key)
                values = np.asarray(arr.flatten().to_numpy(), dtype="<f4")
                if (
                    not np.all(pc.list_value_length(arr).to_numpy() == 6)
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Expected six finite radian values in {path}:{key}")
                values = values.reshape(-1, 6)
                for lo, hi, block_hash in zip(cuts[:-1], cuts[1:], hashes, strict=True):
                    start, end = max(lo, previous), min(hi, expected)
                    if end > start:
                        block_hash[key].update(values[start - previous : end - previous].tobytes())
    if expected != stops[-1] or expected != cuts[-1]:
        raise ValueError(f"Missing raw action frames in {root}")
    return [{key: result.hexdigest() for key, result in block.items()} for block in hashes]


def seed_receipts(expert, native, validation):
    sources = (expert.parent / "training-seeds.json", native.parent / "training-seeds.json")
    expert_ids, native_ids = [json.loads(p.read_text()) for p in sources]
    combined = set(expert_ids) | set(native_ids)
    if (
        len(expert_ids) != EXPERT[0]
        or len(native_ids) != SELF[0]
        or len(combined) != EXPERT[0] + SELF[0]
        or any(type(n) is not int or not 0 <= n < SPLIT_SIZE for n in combined)
    ):
        raise ValueError("Training sources have repeated or non-training seed families")
    held = []
    for path in validation:
        report = json.loads(path.read_text())
        rows = report.get("episodes")
        if rows is None:
            rows = [r for stratum in report["strata"] for r in stratum["attempts"]]
        seeds = [row["seed"] for row in rows]
        if (
            report["split"] != "validation"
            or not seeds
            or any(not SPLIT_SIZE <= seed < 2 * SPLIT_SIZE for seed in seeds)
            or combined.intersection(seed % SPLIT_SIZE for seed in seeds)
        ):
            raise ValueError(f"Training families intersect validation: {path}")
        held.append(dict(path=str(path), sha256=digest(path), seeds=seeds))
    return dict(
        training_seed_paths={str(p): digest(p) for p in sources},
        expert_families=expert_ids,
        self_families=native_ids,
        validation=held,
        training_family_count=len(combined),
    )


def verify_batch(merged, sources, source_lengths):
    timestamps = {ACTION: [i / 20 for i in range(CHUNK)]}
    args = dict(delta_timestamps=timestamps, return_uint8=True, video_backend="torchcodec")
    ds = LeRobotDataset("local/diamond-plain-act-mixed459", root=merged, **args)
    original = [
        LeRobotDataset(f"local/diamond-source-{i}", root=p, **args) for i, p in enumerate(sources)
    ]
    if (ds.num_episodes, ds.num_frames) != (EXPERT[0] + SELF[0], FRAMES):
        raise ValueError("Merged stock loader has different episode/frame counts")
    features = dataset_to_policy_features(ds.meta.features)
    expected = {STATE: (6,), ACTION: (6,)} | dict.fromkeys(CAMERAS, (3, 144, 144))
    if {name: feature.shape for name, feature in features.items()} != expected:
        raise ValueError("Merged stock ACT features include invalid policy inputs or outputs")
    config = ACTConfig(
        device="cpu",
        chunk_size=CHUNK,
        n_action_steps=4,
        input_features={k: features[k] for k in (*CAMERAS, STATE)},
        output_features={ACTION: features[ACTION]},
    )
    chosen = (0, EXPERT[1] - 1, EXPERT[1], FRAMES - 1)
    receipts, items = [], []
    for index in chosen:
        source = int(index >= EXPERT[1])
        local = index - source * EXPERT[1]
        fresh, old = ds[index], original[source][local]
        if (
            int(fresh["index"]) != index
            or int(fresh["episode_index"]) != int(old["episode_index"]) + source * EXPERT[0]
            or any(
                not torch.equal(fresh[key], old[key])
                for key in (*CAMERAS, STATE, ACTION, "action_is_pad")
            )
            or fresh[ACTION].shape != (CHUNK, 6)
            or int(fresh["action_is_pad"].sum())
            != (CHUNK - 1 if local == source_lengths[source].sum() - 1 else 0)
            or any(fresh[key].dtype != torch.uint8 for key in CAMERAS)
        ):
            raise ValueError(f"Stock ACT boundary observation or action differs at {index}")
        items.append(fresh)
        receipts.append(
            dict(
                index=index,
                episode_index=int(fresh["episode_index"]),
                padded_actions=int(fresh["action_is_pad"].sum()),
                q_rad=fresh[STATE].tolist(),
                first_action_rad=fresh[ACTION][0].tolist(),
                rgb_sha256={k: sha256(fresh[k].numpy().tobytes()).hexdigest() for k in CAMERAS},
            )
        )
    stats = deepcopy(ds.meta.stats)
    raw_stats = aggregate_stats([dataset.meta.stats for dataset in original])
    for key in (STATE, ACTION):
        stats_key = stats[key]
        if int(stats_key["count"].item()) != FRAMES or not (stats_key["std"] > 0).all():
            raise ValueError(f"Invalid normalization counts or scale for {key}")
        for name in ("mean", "std", "min", "max"):
            np.testing.assert_allclose(stats_key[name], raw_stats[key][name], rtol=1e-7, atol=1e-8)
    for key in CAMERAS:
        stats[key].update(IMAGENET_STATS)
    prep, post = make_act_pre_post_processors(config, stats)
    batch = default_collate(items)
    result = _preprocess_dataset_batch(batch.copy(), list(CAMERAS), {}, prep)
    for key in expected:
        raw = batch[key].float() / 255.0 if key in CAMERAS else batch[key].float()
        wanted = (raw - torch.as_tensor(stats[key]["mean"])) / (
            torch.as_tensor(stats[key]["std"]) + 1e-8
        )
        torch.testing.assert_close(result[key], wanted.float(), atol=2e-6, rtol=1e-5)
    restored = post(result[ACTION].reshape(-1, 6))
    torch.testing.assert_close(restored, batch[ACTION].reshape(-1, 6), atol=2e-6, rtol=1e-5)
    return dict(
        action_chunk=CHUNK,
        execution_steps=4,
        input_shapes=expected,
        rgb_uint8_and_boundaries_verified=True,
        normalization_roundtrip=True,
        probes=receipts,
        state_action_counts=FRAMES,
    )


def prepare(expert, native, output, validation, expert_provenance):
    if output.exists():
        raise FileExistsError(output)
    if version("lerobot") != "0.7.0":
        raise ValueError("The video hardlink adapters require the verified LeRobot 0.7.0 layout")
    sources = [expert, native]
    originals = {inode(file): file for root in sources for file in (root / "videos").rglob("*.mp4")}
    if len(originals) != 55 or any(key[0] != inode(output.parent)[0] for key in originals):
        raise ValueError("Expected 55 distinct MP4 inodes on the same filesystem as the output")
    lengths = [episode_lengths(path) for path in sources]
    if [(len(x), int(x.sum())) for x in lengths] != [EXPERT, SELF]:
        raise ValueError("Unexpected source episode/frame counts")
    source_info = [json.loads((p / "meta/info.json").read_text()) for p in sources]
    listed_features = [x["features"].copy() for x in source_info]
    del listed_features[0][POSE]
    if listed_features[0] != listed_features[1] or any(x["fps"] != 20 for x in source_info):
        raise ValueError("Shared input/action and video specifications differ")
    seed_proof = seed_receipts(expert, native, validation)
    file_hashes = {
        str(f): digest(f) for p in sources for f in (p / "meta").rglob("*") if f.is_file()
    }
    file_hashes[str(native / "generation.json")] = digest(native / "generation.json")
    file_hashes[str(expert_provenance)] = digest(expert_provenance)
    source_families = []
    for path in expert_provenance.read_text().splitlines():
        manifest = Path(path) / "generation.json"
        receipt = json.loads(manifest.read_text())
        if receipt["split"] != "train" or receipt["motion_rollout"] != {
            "prefix_source": "reset",
            "prefix_steps": 0,
        }:
            raise ValueError(f"Expert source is not a canonical reset corpus: {manifest}")
        source_families.extend(row["seed"] for row in receipt["episodes"])
        file_hashes[str(manifest)] = digest(manifest)
    if sorted(source_families) != sorted(seed_proof["expert_families"]):
        raise ValueError("Expert source manifests differ from the pinned expert training seeds")
    numerics = [
        numeric_fingerprints(p, x, (0, int(x.sum())))[0]
        for p, x in zip(sources, lengths, strict=True)
    ]
    with TemporaryDirectory(prefix=".mixed-act-scratch-", dir=output.parent) as directory:
        scratch = Path(directory)
        allocated_roots = (scratch, Path(os.environ["HF_DATASETS_CACHE"]))
        result, projected = scratch / "result", scratch / "expert-projected"
        result.mkdir()
        dst = result / "dataset"
        link = video_linker(scratch, originals)
        expert_ds = LeRobotDataset("local/diamond-canonical-reference", root=expert)
        with patch.object(
            dataset_tools, "shutil", SimpleNamespace(copy=link, copytree=shutil.copytree)
        ):
            dataset_tools.remove_feature(
                expert_ds, POSE, output_dir=projected, repo_id="local/diamond-canonical-projected"
            )
        drop_pose_episode_stats(projected)
        usage = {"projection": allocated(allocated_roots, originals)}
        with patch.object(aggregate, "shutil", SimpleNamespace(copy=link)):
            aggregate.aggregate_datasets(
                ["local/diamond-canonical-projected", "local/diamond-native-self-imitation"],
                "local/diamond-plain-act-mixed459",
                [projected, native],
                dst,
                concatenate_videos=False,
                concatenate_data=False,
            )
        usage["aggregate"] = allocated(allocated_roots, originals)
        if not np.array_equal(episode_lengths(dst), np.concatenate(lengths)):
            raise ValueError("Merged episode lengths disagree with ordered source captures")
        if numeric_fingerprints(dst, np.concatenate(lengths), (0, EXPERT[1], FRAMES)) != numerics:
            raise ValueError("Raw q/action frames changed during merge")
        videos = sorted((dst / "videos").rglob("*.mp4"))
        if len(videos) != 55 or {inode(f) for f in videos} != originals.keys():
            raise ValueError("Merged videos are not a one-to-one link of all 55 originals")
        video_map = [
            {
                "target": str(f.relative_to(dst)),
                "source": str(originals[inode(f)]),
                "device": inode(f)[0],
                "inode": inode(f)[1],
                "size": f.stat().st_size,
            }
            for f in videos
        ]
        batch = verify_batch(dst, sources, lengths)
        usage["verification"] = allocated(allocated_roots, originals)
        if any(digest(Path(name)) != expected for name, expected in file_hashes.items()):
            raise ValueError("Input dataset metadata changed during preparation")
        receipts = result / "receipts"
        receipts.mkdir()
        write_json(receipts / "video-map.json", video_map)
        write_json(receipts / "train-validation-seeds.json", seed_proof)
        write_json(
            receipts / "verification.json",
            dict(
                objective="sidecar_free_mixed_plain_act",
                split="train",
                episodes=EXPERT[0] + SELF[0],
                frames=FRAMES,
                fps=20,
                raw_order=[
                    {
                        "root": str(p),
                        "episodes": len(x),
                        "frames": int(x.sum()),
                        "q_action_sha256": proof,
                    }
                    for p, x, proof in zip(sources, lengths, numerics, strict=True)
                ],
                old_metadata_sha256=file_hashes,
                dataset_info_sha256=digest(dst / "meta/info.json"),
                dataset_stats_sha256=digest(dst / "meta/stats.json"),
                videos=len(videos),
                hardlink_inodes_verified=True,
                seed_families_disjoint=True,
                source_numeric_parity=True,
                scratch_allocated_bytes=usage,
                scratch_limit=SCRATCH_LIMIT,
                versions={k: version(k) for k in ("lerobot", "torch", "torchcodec")},
                batch=batch,
            ),
        )
        shutil.copy(Path(__file__), receipts / "prepare_plain_act_mixed.py")
        result.rename(output)
    print(
        f"Verified {EXPERT[0] + SELF[0]} episodes and {FRAMES} direct ACT frames in {output}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expert", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--expert-provenance", type=Path, required=True)
    args = parser.parse_args()
    prepare(
        args.expert.resolve(),
        args.native.resolve(),
        args.output.resolve(),
        args.validation,
        args.expert_provenance.resolve(),
    )


if __name__ == "__main__":
    main()
