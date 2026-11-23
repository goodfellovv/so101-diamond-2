"""Audit Pooled879 side-family selections without changing videos or global label IDs."""

import argparse
import json
import sys
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
from pyarrow.parquet import ParquetFile
from safetensors import safe_open

POOLED = "runs/pooled-complete-and-corrective-video879-round8/prepared"
WARM = "runs/pooled-video-act-108k-round8/policy/checkpoints/108000/pretrained_model"
NATIVE = "runs/native-full-continuation-scale/raw/generation.json"
NATIVE_SHA = "baf95bcb2879007caa0927e9e0fdc22691755ff343c06cf5f1eca9ee8905698c"
CAMERAS = ("observation.images.overhead", "observation.images.oblique")
TOTAL = (879, 997627)
BOUNDS = ("episode_index", "dataset_from_index", "dataset_to_index", "length")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def scan_first_poses(dataset, episodes):
    first = {}
    for path in sorted((dataset / "data").rglob("*.parquet")):
        for batch in ParquetFile(path).iter_batches(
            batch_size=2048,
            columns=["index", "episode_index", "frame_index", "diamond.cube_pose"],
            use_threads=False,
        ):
            for i in np.flatnonzero(batch["frame_index"].to_numpy() == 0):
                ep = batch["episode_index"][int(i)].as_py()
                if ep in first or batch["index"][int(i)].as_py() != episodes[ep]["dataset_from_index"]:
                    raise ValueError(f"First-frame identity mismatch at episode {ep}")
                pose = np.asarray(batch["diamond.cube_pose"][int(i)].as_py()).reshape(4, 9)
                normals = np.cross(pose[:, 3:6], pose[:, 6:9])
                lengths = np.linalg.norm(normals, axis=1)
                if not np.isfinite(normals).all() or np.min(lengths) <= 1e-6:
                    raise ValueError(f"Invalid initial physical normals at episode {ep}")
                first[ep] = (normals[:, 2] / lengths).tolist()
    if set(first) != set(range(len(episodes))):
        raise ValueError("The physical initial frame coverage is incomplete")
    return first


def normalization(root, read, hashes):
    config = read(root / WARM / "config.json")
    norms = {"VISUAL": "MEAN_STD", "STATE": "IDENTITY", "ACTION": "IDENTITY"}
    if config["type"] != "diamond_act" or config["normalization_mapping"] != norms:
        raise ValueError("Unexpected P108 ACT normalization")
    for name, step_name in (("preprocessor", "normalizer_processor"),
                            ("postprocessor", "unnormalizer_processor")):
        pipeline = read(root / WARM / f"policy_{name}.json")
        (step,) = (s for s in pipeline["steps"] if s["registry_name"] == step_name)
        if step["config"]["norm_map"] != norms:
            raise ValueError(f"Unexpected P108 {name} normalization")
        state = root / WARM / step["state_file"]
        hashes[str(state.relative_to(root))] = digest(state)
        with safe_open(state, framework="np") as tensors:
            for key in CAMERAS:
                for metric, values in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
                    if not np.array_equal(tensors.get_tensor(f"{key}.{metric}").ravel(),
                                          np.asarray(values, dtype=np.float32)):
                        raise ValueError(f"P108 {name} visual normalization changed")
    train = read(root / WARM / "train_config.json")
    if train["dataset"]["use_imagenet_stats"] is not True:
        raise ValueError("P108 did not train with ImageNet camera statistics")
    return {"checkpoint": WARM, "mapping": norms, "use_imagenet_stats": True,
            "chunk_size": config["chunk_size"], "reuse_pooled_stats": True}


def audit(root, native_raw):
    root = root.resolve()
    checksums = {}

    def read(path):
        data = path.read_bytes()
        checksums[str(path.relative_to(root))] = sha256(data).hexdigest()
        return json.loads(data)

    def list_paths(name):
        path = root / name
        data = path.read_bytes()
        checksums[name] = sha256(data).hexdigest()
        return [Path(line) / "generation.json" for line in data.decode().splitlines()]

    prepared = root / POOLED
    dataset = prepared / "dataset"
    provenance = read(prepared / "training-provenance.json")
    if (provenance["split"], provenance["episodes"], provenance["frames"]) != ("train", *TOTAL):
        raise ValueError("Unexpected pooled dataset identity")
    for name in ("info.json", "stats.json"):
        read(dataset / "meta" / name)
    files = sorted((dataset / "meta/episodes").rglob("*.parquet"))
    metadata = []
    for path in files:
        metadata.extend(ParquetFile(path).read(columns=list(BOUNDS), use_threads=False).to_pylist())
        checksums[str(path.relative_to(root))] = digest(path)
    metadata.sort(key=lambda r: r["episode_index"])
    stops = np.array([m["dataset_to_index"] for m in metadata])
    starts = np.array([m["dataset_from_index"] for m in metadata])
    if (len(metadata), int(stops[-1])) != TOTAL or not np.array_equal(starts, np.r_[0, stops[:-1]]):
        raise ValueError("Pooled frame bounds changed")
    if [m["episode_index"] for m in metadata] != list(range(TOTAL[0])):
        raise ValueError("Pooled episode IDs changed")
    if sha256(native_raw).hexdigest() != NATIVE_SHA:
        raise ValueError("The relayed native continuation manifest is unverified")
    checksums[NATIVE] = NATIVE_SHA
    pool_families = set(read(prepared / "training-seeds.json"))
    legacy = read(root / "data/dataset/meta/info.json")["total_episodes"]
    if legacy != 117 or len(pool_families) != 762:
        raise ValueError("Legacy offsets or training-family counts changed")
    manifest_paths = list_paths("runs/primary-round1/source-datasets.txt")
    manifest_paths += list_paths("runs/video-mixed-recovery-act-round4/sources.txt")[1:]
    manifest_paths += list_paths("runs/video-reference-scale/sources.txt")

    provenance_order, rows = [], []
    seen = set()
    index = legacy
    for source_path in manifest_paths:
        name = str(source_path.relative_to(root))
        source = json.loads(native_raw) if name == NATIVE else read(source_path)
        if source.get("split", "train") != "train":
            raise ValueError(f"Held-out source {name}")
        complete = source["outcome"] == "full_reference_assembly"
        motion = source.get("motion_rollout", {})
        order = motion.get("slot_order", [0, 1, 2, 3]) if complete else None
        low, high = source["train_seed_start"], source["train_seed_stop"]
        if not 0 <= low < high <= 1000000 or (complete and (
            source["checkpoint"] is not None or motion.get("prefix_source") != "reset"
            or motion.get("prefix_steps") != 0 or not source["quota_complete"]
        )):
            raise ValueError(f"Invalid full reset or train bounds from {name}")
        provenance_order.append({"path": name, "episode_offset": index,
                                 "episodes": len(source["episodes"]), "slot_order": order})
        for local, row in enumerate(source["episodes"]):
            m, seed = metadata[index], row["seed"]
            if seed in seen or not low <= seed < high or row["steps"] != m["length"]:
                raise ValueError(f"Global seed assignment or action count differs at episode {index}")
            if complete and (
                row["event"] != "reset_reference" or row["prefix_steps"] != 0
                or row["staged_cubes"] != 0 or row["occupied_slots"] or row["teacher"] != "Expert"
            ):
                raise ValueError(f"Full teacher provenance differs at episode {index}")
            seen.add(seed)
            if row["group"] == "blue_side":
                rows.append(m | {"seed_family": seed, "domain": row["domain"],
                                 "arm_profile": row["arm_profile"], "source": len(provenance_order)-1,
                                 "source_episode_index": local, "event": row["event"],
                                 "prefix_steps": row["prefix_steps"], "staged_cubes": row["staged_cubes"],
                                 "teacher": row["teacher"], "slot_order": order})
            index += 1
    if index != TOTAL[0] or seen != pool_families:
        raise ValueError("Pooled source order or known training families are incomplete")

    first = scan_first_poses(dataset, metadata)
    for path in sorted((dataset / "data").rglob("*.parquet")):
        checksums[str(path.relative_to(root))] = digest(path)
    groups = {key: [] for key in ("canonical_complete", "alternate_complete", "wrong_release",
                                  "native_held_continuation", "excluded_physical_orientation")}
    for row in rows:
        z = first[row["episode_index"]]
        side = any(abs(x) < .20 for x in z)
        row.update(initial_blue_normal_z=[round(x, 6) for x in z], physical_side=side,
                   physical_down=any(x <= -.80 for x in z))
        complete = row["slot_order"] is not None
        settled_side = side and all(abs(x) < .20 or x >= .80 for x in z)
        if row["physical_down"] or (complete and not settled_side):
            key = "excluded_physical_orientation"
        elif complete:
            key = "canonical_complete" if row["slot_order"] == [0, 1, 2, 3] else "alternate_complete"
        else:
            key = "wrong_release" if row["event"] == "native_wrong_release" else "native_held_continuation"
        groups[key].append(row)
    extras = groups["alternate_complete"]
    per_domain = min(Counter(r["domain"] for r in extras).values())
    limited = [r for domain in ("grid", "continuous")
               for r in [x for x in extras if x["domain"] == domain][:per_domain]]
    groups["balanced_complete"] = sorted(groups["canonical_complete"] + limited,
                                         key=lambda r: r["episode_index"])

    for file in (prepared / "labels").iterdir():
        checksums[str(file.relative_to(root))] = digest(file)
    with np.load(prepared / "labels/motions.npz", allow_pickle=False) as labels:
        start, stop, ids = (labels[k] for k in ("start", "stop", "episode_index"))
        if (not np.array_equal(start, np.r_[0, stop[:-1]])
            or int(stop[-1]) != TOTAL[1] or not np.array_equal(ids, np.searchsorted(stops, start, side="right"))
            or not np.all(stop <= stops[ids])):
            raise ValueError("Motion labels are misaligned with absolute dataset frames")
    shape = {}
    for name in ("active-phases", "joint-history"):
        a = np.load(prepared / f"labels/{name}.npy", mmap_mode="r", allow_pickle=False)
        if a.shape[0] != TOTAL[1]:
            raise ValueError(f"Wrong absolute label length for {name}")
        shape[name] = list(a.shape)
    warm = normalization(root, read, checksums)
    return {"split": "train", "group": "blue_side", "pooled": POOLED,
            "total_pooled_episodes": TOTAL[0], "total_pooled_frames": TOTAL[1],
            "warm_compatibility": warm, "label_shapes": shape, "sources": provenance_order,
            "excluded_legacy_episode_range_half_open": [0, legacy],
            "stats": {k: {"episodes": len(v), "frames": sum(r["length"] for r in v),
                          "domains": dict(Counter(r["domain"] for r in v)),
                          "physical_side": sum(r["physical_side"] for r in v)} for k, v in groups.items()},
            "episode_indices": {k: [r["episode_index"] for r in v] for k, v in groups.items()},
            "selection": {k: v for k, v in groups.items() if k != "balanced_complete"},
            "sha256": checksums}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, sys.stdin.buffer.read()), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
