"""Share immutable video files between raw references and their verified merge."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def video_files(root: Path) -> list[Path]:
    addresses = sorted((root / "videos").rglob("*.mp4"))
    if not addresses or any(path.is_symlink() or not path.is_file() for path in addresses):
        raise ValueError(f"Expected regular video files under {root}/videos")
    return addresses


def identity(path: Path) -> tuple[int, str]:
    with path.open("rb") as stream:
        return path.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest()


def link(dataset: Path, sources: list[Path]) -> dict:
    dataset = dataset.resolve()
    sources = [path.resolve() for path in sources]
    if any(dataset.is_relative_to(path) or path.is_relative_to(dataset) for path in sources):
        raise ValueError("The merged dataset and raw sources must be separate")
    index = {}
    for source in sources:
        for video in video_files(source):
            index.setdefault(identity(video), video)

    plan = []
    for target in video_files(dataset):
        key = identity(target)
        source = index.get(key)
        if source is None:
            raise ValueError(f"No exact raw video match for {target}")
        if source.stat().st_dev != target.stat().st_dev:
            raise ValueError(f"Video sources and merged data are on different filesystems: {target}")
        plan.append((source, target, key[0]))

    linked = removed_bytes = 0
    with TemporaryDirectory(prefix=".share-video-", dir=dataset) as directory:
        temporary = Path(directory) / "video.mp4"
        for source, target, size in plan:
            if source.samefile(target):
                continue
            os.link(source, temporary)
            temporary.replace(target)
            linked += 1
            removed_bytes += size

    return {
        "verified_videos": len(plan),
        "linked_videos": linked,
        "linked_bytes": removed_bytes,
        "logical_video_bytes": sum(size for _, _, size in plan),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(link(args.dataset, args.sources), indent=2))


if __name__ == "__main__":
    main()
