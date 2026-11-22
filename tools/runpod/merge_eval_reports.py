"""Merge complete reports for one domain's paired motion evaluation."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from so101_diamond.learning import _summary, seeds
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

SUMMARY_KEYS = ("overall", "groups", "arm_profiles")


def summaries(episodes: list[dict]) -> dict:
    def summarize(rows: list[dict]) -> dict:
        return _summary(sum(row["success"] for row in rows), len(rows))

    return {
        "overall": summarize(episodes),
        "groups": {
            name: summarize(rows)
            for name in FACE_NAMES
            if (rows := [row for row in episodes if row["group"] == name])
        },
        "arm_profiles": {
            name: summarize([row for row in episodes if row["arm_profile"] == name])
            for name in sorted({row["arm_profile"] for row in episodes})
        },
    }


def read_report(path: Path, expected: range, settings: dict) -> dict:
    report = json.loads(path.read_text())
    episodes = report["episodes"]
    if not episodes or any(report.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Empty report or unexpected evaluation settings in {path}")
    indices = [row["seed"] for row in episodes]
    first = indices[0]
    if (
        any(type(index) is not int or index not in expected for index in indices)
        or indices != list(range(first, first + len(episodes)))
        or any(row["domain"] != settings["domain"] for row in episodes)
        or any(
            row["group"] != FACE_NAMES[(row["seed"] - expected.start) % len(FACE_NAMES)]
            or type(row["success"]) is not bool
            or not isinstance(row["arm_profile"], str)
            or type(row["peak_cubes_in_staging_tolerance"]) is not int
            for row in episodes
        )
    ):
        raise ValueError(f"Invalid seed coverage or episode conditions in {path}")
    if any(report.get(key) != value for key, value in summaries(episodes).items()):
        raise ValueError(f"Reported summaries disagree with episode outcomes in {path}")
    return report


def merge_role(
    paths: list[Path], directory: Path, expected: range, split: str, settings: dict
) -> dict:
    reports = [(path, read_report(path, expected, settings)) for path in paths]
    reports.sort(key=lambda item: item[1]["episodes"][0]["seed"])
    metadata = [
        {key: value for key, value in report.items() if key not in (*SUMMARY_KEYS, "episodes")}
        for _, report in reports
    ]
    if any(fields != metadata[0] for fields in metadata[1:]):
        raise ValueError(f"Evaluation settings differ between shards: {paths}")
    episodes = [row for _, report in reports for row in report["episodes"]]
    if [row["seed"] for row in episodes] != list(expected):
        raise ValueError(f"Duplicate or missing seeds in shard reports: {paths}")

    split_start = seeds(split, 0, 1).start
    return {
        **metadata[0],
        **summaries(episodes),
        "episodes": episodes,
        "split": split,
        "seed_offset": expected.start - split_start,
        "shards": [
            {
                "seed_offset": report["episodes"][0]["seed"] - split_start,
                "episodes": len(report["episodes"]),
                "report": str(path.relative_to(directory)),
            }
            for path, report in reports
        ],
    }


def write_atomic(path: Path, report: dict) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(report, indent=2) + "\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("domain", choices=PLACEMENT_DOMAINS)
    parser.add_argument("split", choices=("validation", "test"))
    parser.add_argument("offset", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("bundle")
    parser.add_argument("candidate")
    parser.add_argument("actor", choices=("midpoint", "primary"))
    parser.add_argument("prefixes", type=Path, nargs="+")
    args = parser.parse_args()

    expected = seeds(args.split, args.offset, args.count)
    reports, pending = [], {}
    for role in ("baseline", "candidate"):
        is_candidate = role == "candidate"
        settings = {
            "checkpoint": args.candidate
            if is_candidate and args.actor == "primary"
            else f"{args.bundle}/q",
            "midpoint_recovery_checkpoint": args.candidate
            if is_candidate and args.actor == "midpoint"
            else None,
            "domain": args.domain,
            "objective": "assembly",
            "staged_checkpoint": f"{args.bundle}/compression",
            "assembly_recovery_checkpoint": f"{args.bundle}/recovery",
            "late_assembly_checkpoint": f"{args.bundle}/final-correction",
        }
        output = args.directory / f"{args.domain}-{role}.json"
        if output.is_file() and output.stat().st_size:
            report = read_report(output, expected, settings)
            if [row["seed"] for row in report["episodes"]] != list(expected):
                raise ValueError(f"Existing report does not cover every expected seed: {output}")
        else:
            paths = [Path(f"{prefix}-{role}.json") for prefix in args.prefixes]
            report = merge_role(paths, args.directory, expected, args.split, settings)
            pending[output] = report
        reports.append(report["episodes"])

    if any(a["arm_profile"] != b["arm_profile"] for a, b in zip(*reports, strict=True)):
        raise ValueError(f"Paired arm profiles disagree in {args.domain}")
    for path, report in pending.items():
        write_atomic(path, report)


if __name__ == "__main__":
    main()
