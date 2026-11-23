"""Create and verify a local LeRobot view with canonical episode statistics."""

import argparse
import json
import random
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path

import draccus
import numpy as np
import torch
from pyarrow.parquet import ParquetFile
from torch.utils.data import default_collate

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.io_utils import write_stats
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from lerobot.utils.feature_utils import dataset_to_policy_features

STATE, ACTION = "observation.state", "action"
CAMERAS = ("observation.images.overhead", "observation.images.oblique")
EPISODES, FRAMES, CHUNK = 148, 100960, 48
SELECTION_SHA = {
    "selection.json": "8cae38f15ed868744201ba95c22d0581aaad64d81f93fd5cc22a6444f078c93c",
    "episode-indices.json": "3228609d4928d7527ede1a659091fa0cf42ba0b89b39f96320a8892c92a0d5e2",
    "training-seeds.json": "39d06f5fcd5c94e08717cfcd7c94b32393a9ab0246f496856e87316573489c48",
    "verification.json": "880bafc29798ae480ec27809f0537345a4b349139051fe8274eb583f7772cf31",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def selection(root):
    received = {name: digest(root / name) for name in SELECTION_SHA}
    if received != SELECTION_SHA:
        raise ValueError("Canonical selection differs from its verified receipt")
    info = json.loads((root / "selection.json").read_text())
    indices = json.loads((root / "episode-indices.json").read_text())
    seeds = json.loads((root / "training-seeds.json").read_text())
    rows = info["episodes"]
    if (
        len(indices) != EPISODES
        or len(set(indices)) != EPISODES
        or len(set(seeds)) != EPISODES
        or indices != [r["episode_index"] for r in rows]
        or set(seeds) != {r["seed_family"] for r in rows}
        or sum(r["length"] for r in rows) != FRAMES
    ):
        raise ValueError("Canonical episode, frame or source seed counts differ")
    return indices, rows


def selected_stats(files, episodes):
    fields = ("episode_index", "dataset_from_index", "dataset_to_index", "length")
    ready = {}
    for path in files:
        parquet = ParquetFile(path)
        columns = [name for name in parquet.schema_arrow.names if name.startswith("stats/")]
        for row in parquet.read(columns=[*fields, *columns], use_threads=False).to_pylist():
            key = row["episode_index"]
            if key not in episodes:
                continue
            if key in ready or any(row[field] != episodes[key][field] for field in fields):
                raise ValueError(f"Source episode bounds differ for index {key}")
            stats = {}
            for field in columns:
                if row[field] is not None:
                    _, feature, metric = field.split("/", 2)
                    stats.setdefault(feature, {})[metric] = np.asarray(row[field])
            ready[key] = stats
    if ready.keys() != episodes.keys():
        raise ValueError("Missing exact selected episode statistics")
    result = aggregate_stats([ready[index] for index in episodes])
    for key in (STATE, ACTION):
        if result[key]["count"].tolist() != [FRAMES] or not np.all(result[key]["std"] > 0):
            raise ValueError(f"Invalid canonical normalization for {key}")
    return result


def verify_view(view, config_path, indices, rows):
    config = draccus.parse(
        TrainPipelineConfig,
        config_path=config_path,
        args=[
            f"--dataset.root={view}",
            f"--dataset.episodes={json.dumps(indices)}",
            "--dataset.video_backend=torchcodec",
            "--policy.device=cpu",
            f"--policy.chunk_size={CHUNK}",
            "--policy.n_action_steps=4",
            "--num_workers=0",
        ],
    )
    if type(config.policy) is not ACTConfig or not config.dataset.use_imagenet_stats:
        raise ValueError("Expected stock ACT with ImageNet RGB normalization")
    dataset = make_dataset(config)
    if dataset.num_episodes != EPISODES or len(dataset) != FRAMES:
        raise ValueError("The LeRobot reader loaded a different episode selection")
    features = dataset_to_policy_features(dataset.meta.features)
    expected = {STATE: (6,), ACTION: (6,)} | dict.fromkeys(CAMERAS, (3, 144, 144))
    if {key: feature.shape for key, feature in features.items()} != expected:
        raise ValueError("Unexpected stock ACT input or output features")
    config.policy.input_features = {key: features[key] for key in (*CAMERAS, STATE)}
    config.policy.output_features = {ACTION: features[ACTION]}
    preprocess, postprocess = make_act_pre_post_processors(config.policy, dataset.meta.stats)

    random.seed(2303)
    np.random.seed(2303)
    torch.manual_seed(2303)
    probes = (
        (0, rows[0], 0, 0),
        (rows[0]["length"] - 1, rows[0], rows[0]["length"] - 1, CHUNK - 1),
        (FRAMES - rows[-1]["length"], rows[-1], 0, 0),
    )
    receipts = []
    for sample, episode, frame, pad_count in probes:
        item = dataset[sample]
        if (
            item["index"].item() != episode["dataset_from_index"] + frame
            or item["episode_index"].item() != episode["episode_index"]
            or item[ACTION].shape != (CHUNK, 6)
            or item["action_is_pad"].sum().item() != pad_count
            or any(item[key].dtype != torch.uint8 for key in CAMERAS)
        ):
            raise ValueError(f"Invalid absolute-frame or action-horizon receipt at row {sample}")
        batch = default_collate([item])
        converted = _preprocess_dataset_batch(batch, list(CAMERAS), {}, preprocess)
        for key in expected:
            stats = dataset.meta.stats[key]
            raw = item[key].float().unsqueeze(0)
            if key in CAMERAS:
                raw = raw / 255.0
            normalized = (raw - torch.as_tensor(stats["mean"])) / (
                torch.as_tensor(stats["std"]) + 1e-8
            )
            torch.testing.assert_close(converted[key], normalized.float(), atol=2e-6, rtol=1e-5)
        roundtrip = postprocess(converted[ACTION].reshape(-1, 6))
        torch.testing.assert_close(roundtrip, item[ACTION], atol=2e-6, rtol=1e-5)
        receipts.append({
            "dataset_row": sample,
            "episode_index": item["episode_index"].item(),
            "global_frame_index": item["index"].item(),
            "padded_actions": pad_count,
            "state_rad": item[STATE].tolist(),
            "first_action_rad": item[ACTION][0].tolist(),
            "normalized_state": converted[STATE][0].tolist(),
            "normalized_first_action": converted[ACTION][0, 0].tolist(),
            "camera_sha256": {key: sha256(item[key].numpy().tobytes()).hexdigest() for key in CAMERAS},
        })
    return {
        "policy_inputs": {key: expected[key] for key in config.policy.input_features},
        "policy_outputs": {ACTION: expected[ACTION]},
        "action_horizon": CHUNK,
        "action_execution_steps": config.policy.n_action_steps,
        "normalization": "canonical_mean_std_and_imagenet_rgb",
        "normalized_q_action_confirmed": True,
        "sample_receipts": receipts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "selection", "config", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source, run = args.source.resolve(), args.run.resolve()
    manifest = run / "verification.json"
    view, stage = run / "dataset", run / ".dataset.partial"
    if any(path.exists() for path in (manifest, view, stage)):
        parser.error("Use a fresh run directory")
    indices, rows = selection(args.selection)
    metadata = sorted(p for p in (source / "meta").rglob("*") if p.is_file())
    episodes = [p for p in metadata if p.suffix == ".parquet" and "episodes" in p.parts]
    if not episodes:
        raise ValueError("Source has no episode Parquet metadata")
    stats = selected_stats(episodes, {row["episode_index"]: row for row in rows})

    (stage / "meta").mkdir(parents=True)
    for key in ("data", "videos"):
        target = source / key
        if not target.is_dir():
            raise ValueError(f"Missing source {key}")
        (stage / key).symlink_to(target, target_is_directory=True)
    for entry in (source / "meta").iterdir():
        if entry.name != "stats.json":
            (stage / "meta" / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    write_stats(dict(sorted(stats.items())), stage)
    receipt = verify_view(stage, args.config, indices, rows)
    stage.rename(view)
    for name in ("episode-indices.json", "training-seeds.json"):
        (run / name).write_bytes((args.selection / name).read_bytes())
    document = {
        "verified": True,
        "episodes": EPISODES,
        "frames": FRAMES,
        "source": str(source),
        "view": str(view),
        "selection_sha256": SELECTION_SHA,
        "episode_indices_sha256": digest(run / "episode-indices.json"),
        "source_metadata_sha256": {str(path.relative_to(source)): digest(path) for path in metadata},
        "stats_sha256": digest(view / "meta/stats.json"),
        "act_config_sha256": digest(args.config),
        "script_sha256": digest(Path(__file__)),
        "versions": {name: version(name) for name in ("lerobot", "torch", "torchcodec", "draccus")},
        **receipt,
    }
    pending = run / ".verification.partial"
    pending.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    pending.replace(manifest)
    print(f"Verified {EPISODES} episodes and {FRAMES} frames in {view}")


if __name__ == "__main__":
    main()
