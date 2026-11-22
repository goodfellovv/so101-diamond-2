"""Verify and repair a LeRobot image-to-video conversion without mutating either input."""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from prepare_data import (
    FRAME_LABELS,
    episode_stops,
    load_frame_labels,
    load_macro_labels,
    staged_output,
)

CORE_EPISODE_FIELDS = (
    "episode_index", "length", "dataset_from_index", "dataset_to_index",
    "data/chunk_index", "data/file_index",
)
VIDEO_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")


def camera_schema(source, converted):
    cameras = [name for name, feature in source["features"].items() if feature["dtype"] == "image"]
    before, after = source["features"], converted["features"]
    if not cameras or set(before) != set(after) or any(
        source[key] != converted[key] for key in ("fps", "robot_type", "codebase_version")
    ):
        raise ValueError("Converted dataset has different feature names or dataset schema")
    for key in before:
        if key not in cameras:
            if before[key] != after[key]:
                raise ValueError(f"Noncamera feature schema changed: {key}")
            continue
        expected = before[key] | {"dtype": "video"}
        actual = {name: value for name, value in after[key].items() if name != "info"}
        height, width, channels = before[key]["shape"]
        video = after[key]["info"]
        if actual != expected or (
            video["video.height"], video["video.width"], video["video.channels"],
            video["video.fps"], video["video.codec"], video["video.pix_fmt"],
        ) != (height, width, channels, source["fps"], "h264", "yuv444p"):
            raise ValueError(f"Unexpected converted H.264 camera schema: {key}")
    return cameras


def exact_column(original, converted):
    left, right = original.type, converted.type
    if left != right:
        list_types = (pa.ListType, pa.LargeListType, pa.FixedSizeListType)
        if not (
            isinstance(left, list_types)
            and isinstance(right, list_types)
            and left.value_type == right.value_type
        ):
            return False
        converted = converted.cast(left, safe=True)
    if not original.equals(converted):
        return False
    while isinstance(original.type, (pa.ListType, pa.LargeListType, pa.FixedSizeListType)):
        original, converted = pc.list_flatten(original), pc.list_flatten(converted)
    if pa.types.is_floating(original.type) and not original.null_count:
        a, b = original.to_numpy(), converted.to_numpy()
        return np.array_equal(a.view(np.uint8), b.view(np.uint8))
    return True


def shard_locator(path):
    return int(path.parent.name.removeprefix("chunk-")), int(path.stem.removeprefix("file-"))


def verify_rows(original, converted, stops, cameras):
    pattern = "data/chunk-*/file-*.parquet"
    data_files = {path.relative_to(converted) for path in converted.glob(pattern)}
    start = 0
    starts = np.r_[0, stops[:-1]]
    locators = {}
    for path in sorted(original.glob(pattern)):
        source = pq.ParquetFile(path)
        count = min(source.metadata.num_rows, int(stops[-1]) - start)
        if count <= 0:
            break
        relative = path.relative_to(original)
        if relative not in data_files:
            raise ValueError(f"Converter did not retain original data shard {relative}")
        target = pq.ParquetFile(converted / relative)
        columns = [name for name in source.schema_arrow.names if name not in cameras]
        if target.schema_arrow.names != columns or target.metadata.num_rows != count:
            raise ValueError(f"Noncamera column order or frame count changed in {relative}")
        before, after = source.read(columns=columns).slice(0, count), target.read()
        for name in columns:
            if not exact_column(before[name], after[name]):
                raise ValueError(f"Noncamera values differ in {relative}, column {name}")
        index = before["index"].to_numpy()
        episodes = np.searchsorted(stops, index, side="right")
        if (
            not np.array_equal(index, np.arange(start, start + count))
            or not np.array_equal(before["episode_index"].to_numpy(), episodes)
            or not np.array_equal(before["frame_index"].to_numpy(), index - starts[episodes])
        ):
            raise ValueError(f"Source row order does not agree with episode boundaries: {relative}")
        locator = shard_locator(path)
        in_shard = starts[(starts >= start) & (starts < start + count)]
        locators.update({int(index): locator for index in in_shard})
        start += count
        data_files.remove(relative)
    if start != stops[-1] or data_files:
        raise ValueError("Converted data shards do not cover the exact selected prefix")
    return locators


def video_columns(cameras):
    return [f"videos/{camera}/{field}" for camera in cameras for field in VIDEO_FIELDS]


def repair_episodes(original, converted, stops, cameras, locators):
    converted_parts = sorted(converted.glob("meta/episodes/chunk-*/file-*.parquet"))
    if not converted_parts:
        raise ValueError("Converter has no episode metadata")
    videos = pa.concat_tables([pq.read_table(path) for path in converted_parts])
    videos = videos.sort_by([("episode_index", "ascending")])
    if not np.array_equal(videos["episode_index"].to_numpy(), np.arange(len(stops))):
        raise ValueError("Converter episode indices do not match the selected prefix")
    if not np.array_equal(videos["length"].to_numpy(), np.diff(stops, prepend=0)):
        raise ValueError("Converter episode lengths disagree with source frame boundaries")
    repaired, seen = [], []
    for path in sorted(original.glob("meta/episodes/chunk-*/file-*.parquet")):
        before = pq.read_table(path)
        before = before.filter(pc.less(before["episode_index"], len(stops)))
        if not len(before):
            continue
        indices = before["episode_index"].to_numpy()
        after = videos.take(indices)
        if any(not exact_column(before[key], after[key]) for key in CORE_EPISODE_FIELDS):
            raise ValueError(f"Converter changed original episode boundaries or locators in {path}")
        chunk, file = shard_locator(path)
        if (
            np.any(before["meta/episodes/chunk_index"].to_numpy() != chunk)
            or np.any(before["meta/episodes/file_index"].to_numpy() != file)
        ):
            raise ValueError(f"Original episode metadata locators disagree with {path}")
        for row in before.select(list(CORE_EPISODE_FIELDS)).to_pylist():
            data_locator = (row["data/chunk_index"], row["data/file_index"])
            if locators[row["dataset_from_index"]] != data_locator:
                raise ValueError(f"Unusable data locator for episode {row['episode_index']}")
        for key in video_columns(cameras):
            before = before.append_column(key, after[key])
        repaired.append((path.relative_to(original), before))
        seen.extend(indices.tolist())
    if sorted(seen) != list(range(len(stops))):
        raise ValueError("Original episode metadata do not cover the exact selected prefix")
    return videos, repaired


def verify_video_refs(converted, info, episodes, cameras):
    import av

    fps = info["fps"]
    paths = set()
    for camera in cameras:
        columns = [f"videos/{camera}/{field}" for field in VIDEO_FIELDS]
        groups = defaultdict(list)
        for row in episodes.select(["length", *columns]).to_pylist():
            chunk, file, first, last = (row[key] for key in columns)
            bounds = np.asarray([first, last], dtype=float) * fps
            ticks = np.rint(bounds)
            if (
                not np.isfinite(bounds).all() or not np.allclose(bounds, ticks, atol=1e-5, rtol=0)
                or ticks[0] < 0 or ticks[1] - ticks[0] != row["length"]
            ):
                raise ValueError(f"Video timestamps and episode length disagree for {camera}")
            groups[chunk, file].append(tuple(ticks.astype(int)))
        for (chunk, file), spans in groups.items():
            tail = 0
            for first, last in sorted(spans):
                if first != tail:
                    raise ValueError(f"Broken video intervals for {camera} {chunk}/{file}")
                tail = last
            relative = Path(info["video_path"].format(
                video_key=camera, chunk_index=chunk, file_index=file,
            ))
            path = converted / relative
            if not path.resolve().is_relative_to(converted) or path.is_symlink() or path in paths:
                raise ValueError(f"Invalid or reused video reference {path}")
            paths.add(path)
            height, width, _ = info["features"][camera]["shape"]
            with av.open(str(path)) as media:
                stream, = media.streams.video
                codec = stream.codec_context
                duration = (
                    0 if stream.duration is None else float(stream.duration * stream.time_base)
                )
                if (
                    (stream.height, stream.width, codec.name, codec.pix_fmt, stream.average_rate)
                    != (height, width, "h264", "yuv444p", fps)
                    or (stream.frames and stream.frames != tail)
                    or not np.isclose(duration * fps, tail, atol=0.01, rtol=0)
                    or stream.start_time not in (0, None)
                ):
                    raise ValueError(f"Video header or extent disagrees with metadata: {path}")
    if paths != set((converted / "videos").rglob("*.mp4")):
        raise ValueError("Converted MP4 paths differ from the verified episode references")
    return len(paths)


def copy_sidecars(original, target, dataset, all_stops, stops):
    labels = original / "labels"
    if len(stops) == len(all_stops):
        shutil.copytree(labels, target)
        shutil.copy2(original / "training-seeds.json", target.parent / "training-seeds.json")
        if (original / "fixtures").is_dir():
            shutil.copytree(original / "fixtures", target.parent / "fixtures")
    else:
        target.mkdir()
        for name in FRAME_LABELS:
            values = np.load(labels / name, allow_pickle=False, mmap_mode="r")
            if len(values) != all_stops[-1]:
                raise ValueError(f"Original sidecar frame count disagrees: {name}")
            np.save(target / name, values[: stops[-1]], allow_pickle=False)
        macros = load_macro_labels(labels / "motions.npz", all_stops)
        chosen = macros["episode_index"] < len(stops)
        np.savez(target / "motions.npz", **{
            key: value[: len(stops)] if key == "prehistory" else value[chosen]
            for key, value in macros.items()
        })
    load_frame_labels(target, dataset, stops)
    load_macro_labels(target / "motions.npz", stops)


def verify(original, converted, output, prefix):
    src = original / "dataset"
    old = json.loads((src / "meta/info.json").read_text())
    new = json.loads((converted / "meta/info.json").read_text())
    cameras = camera_schema(old, new)
    all_stops = episode_stops(src, old["total_episodes"], old["total_frames"])
    stops = all_stops if prefix is None else all_stops[:prefix]
    if (
        not len(stops) or (prefix is not None and len(stops) != prefix)
        or (new["total_episodes"], new["total_frames"]) != (len(stops), int(stops[-1]))
    ):
        raise ValueError("Conversion does not cover the expected original episode prefix")
    if not pq.read_table(src / "meta/tasks.parquet").equals(
        pq.read_table(converted / "meta/tasks.parquet")
    ):
        raise ValueError("Converter changed the task-index mapping")
    locators = verify_rows(src, converted, stops, cameras)
    videos, repaired = repair_episodes(src, converted, stops, cameras, locators)
    count = verify_video_refs(converted, new, videos, cameras)
    with staged_output(output) as (_, result):
        if result.stat().st_dev != converted.stat().st_dev:
            raise ValueError("Output must share a filesystem with converted data for hard links")
        dataset = result / "dataset"
        for name in ("data", "videos"):
            shutil.copytree(converted / name, dataset / name, copy_function=os.link)
        (dataset / "meta").mkdir()
        shutil.copy2(converted / "meta/info.json", dataset / "meta/info.json")
        for name in ("tasks.parquet", "stats.json"):
            shutil.copy2(src / "meta" / name, dataset / "meta" / name)
        for relative, table in repaired:
            path = dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path)
        copy_sidecars(original, result / "labels", dataset, all_stops, stops)
        summary = {
            "episodes": len(stops), "frames": int(stops[-1]), "verified_videos": count,
            "full_sidecars_and_seeds": len(stops) == len(all_stops),
        }
        (result / "conversion-verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Verified and repaired {len(stops)} episodes, {stops[-1]} frames and {count} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="original prepared data root")
    parser.add_argument("converted", type=Path, help="raw converter dataset root")
    parser.add_argument("output", type=Path, help="new verified prepared data root")
    parser.add_argument("--prefix-episodes", type=int)
    args = parser.parse_args()
    original, converted = args.original.resolve(), args.converted.resolve()
    output = args.output.resolve()
    if (
        args.output.is_symlink()
        or (args.prefix_episodes is not None and args.prefix_episodes < 1)
        or any(output.is_relative_to(src) or src.is_relative_to(output)
               for src in (original, converted))
    ):
        parser.error("Require a positive prefix and a separate output directory")
    verify(original, converted, output, args.prefix_episodes)
