"""Compare six resolved ACT commands on the same held-out reference video rows."""

import argparse
import json
from pathlib import Path

import numpy as np

HORIZONS = 6
STATE = "observation.state"
METRICS = (
    "endpoint_mm",
    "frame_deg",
    "gripper_rad",
    "interpolation_ticks",
    "settle_ticks",
    "line_speed_cm_s",
)


def _difference(first, second) -> dict:
    if first is None or second is None:
        return {"valid": False}
    cosine = (np.sum(first.frame * second.frame) - 1) / 2
    result = {
        "valid": True,
        "kind_changed": type(first) is not type(second),
        "endpoint_mm": float(np.linalg.norm(first.position - second.position) * 1000),
        "frame_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))),
        "settle_ticks": abs(first.settle - second.settle),
    }
    for metric, attribute, scale in (
        ("gripper_rad", "gripper", 1),
        ("interpolation_ticks", "steps", 1),
        ("line_speed_cm_s", "speed", 100),
    ):
        left, right = getattr(first, attribute, None), getattr(second, attribute, None)
        if left is not None and right is not None:
            result[metric] = float(abs(left - right) * scale)
    return result


def _statistics(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["valid"]]
    result = {
        "commands": len(rows),
        "decode_failed_pairs": len(rows) - len(valid),
        "kind_changes": sum(row["kind_changed"] for row in valid),
    }
    for key in METRICS:
        values = [row[key] for row in valid if key in row]
        if values:
            p50, p90, p95 = np.percentile(values, (50, 90, 95)).tolist()
            result[key] = {"count": len(values), "p50": p50, "p90": p90, "p95": p95}
    return result


def _summary(pairs: list[tuple[dict, dict]]) -> dict:
    return {
        "overall": _statistics([difference for _, difference in pairs]),
        "by_horizon": {
            str(horizon): _statistics(
                [difference for row, difference in pairs if row["horizon"] == horizon]
            )
            for horizon in range(1, HORIZONS + 1)
        },
        "by_teacher_phase": {
            phase: _statistics(
                [difference for row, difference in pairs if row["teacher_phase"] == phase]
            )
            for phase in sorted(
                {row["teacher_phase"] for row, _ in pairs if row["teacher_phase"] is not None}
            )
        },
    }


def _rgb(row, camera: str) -> np.ndarray:
    pixels = row[camera].permute(1, 2, 0).numpy()
    if pixels.dtype != np.uint8:
        if pixels.dtype.kind != "f" or not np.all((pixels >= 0) & (pixels <= 1)):
            raise ValueError(f"Expected RGB pixels in byte or unit range for {camera}")
        pixels = np.rint(pixels * 255).astype(np.uint8)
    return pixels


def _decode(values, limits, remaining, decode_motion, width):
    try:
        return decode_motion(values[:width], limits, remaining, spatial=True)
    except ValueError:
        return None


def _query_indices(motions, episode: int, cap: int) -> np.ndarray:
    starts = motions.start[motions.episode == episode]
    if not len(starts):
        raise ValueError(f"No motion boundaries for episode {episode}")
    return starts[np.linspace(0, len(starts) - 1, min(cap, len(starts)), dtype=int)]


def _schema(policy) -> tuple:
    config = policy.config
    if (
        not config.use_motion_macros
        or not config.use_spatial_motions
        or config.chunk_size < HORIZONS
    ):
        raise ValueError("Expected a spatial ACT checkpoint with at least six motions per chunk")
    return (
        config.image_features,
        config.robot_state_feature,
        config.use_joint_history,
        config.use_motion_history,
    )


def audit(args) -> dict:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from prepare_data import episode_stops, load_frame_labels, load_macro_labels

    from so101_diamond.joint_history import JOINT_HISTORY
    from so101_diamond.learning import _load_act
    from so101_diamond.macro_rollout import _predict_macro_outputs, decode_motion
    from so101_diamond.macro_targets import MacroTargets
    from so101_diamond.motion_context import MOTION_HISTORY, MOTION_OUTPUT_SIZE
    from so101_diamond.sim import DiamondSim
    from so101_diamond.waypoint_labels import TaskPhase

    info = json.loads((args.dataset / "meta/info.json").read_text())
    stops = episode_stops(args.dataset, info["total_episodes"], info["total_frames"])
    if not 0 <= args.episode_index < len(stops):
        raise ValueError("Episode index is outside the reference dataset")
    labels = args.labels or args.dataset
    macro_path = labels / "motions.npz"
    if not macro_path.is_file():
        macro_path = labels / "macros.npz"
    load_macro_labels(macro_path, stops)
    phases, history, states = load_frame_labels(labels, args.dataset, stops)
    motions = MacroTargets(macro_path, HORIZONS, spatial=True)
    indices = _query_indices(motions, args.episode_index, args.max_queries)
    rows = torch.from_numpy(indices.astype(np.int64))
    teacher, _, _ = motions.supervision(rows)
    motion_history = motions.history(rows).numpy()
    teacher = teacher.numpy()

    paths = [args.baseline, *args.candidate]
    actors = {str(path): _load_act(str(path), args.device)[:2] for path in paths}
    base_key = str(args.baseline)
    schema = _schema(actors[base_key][0])
    cameras, _, use_joints, use_motions = schema
    if any(_schema(actor[0]) != schema for actor in actors.values()):
        raise ValueError("Checkpoints must share RGB, measured joint and history input schemas")
    dataset = LeRobotDataset(
        "local/diamond-command-drift",
        root=args.dataset,
        video_backend=args.video_backend,
        return_uint8=True,
    )
    dataset_rows = dataset.__getitems__(indices.tolist())
    start = 0 if args.episode_index == 0 else int(stops[args.episode_index - 1])
    records = []
    with DiamondSim() as sim, torch.inference_mode():
        for sample, (index, item) in enumerate(zip(indices.tolist(), dataset_rows, strict=True)):
            frame = index - start
            joints = item[STATE].numpy()
            if (
                int(item["index"]) != index
                or int(item["episode_index"]) != args.episode_index
                or int(item["frame_index"]) != frame
                or not np.array_equal(joints, states[index])
            ):
                raise ValueError(f"Reference observations are not aligned at index {index}")
            remaining = args.max_steps - frame
            if remaining < 1:
                raise ValueError("Episode step limit must include all sampled reference queries")
            observation = {STATE: joints, **{key: _rgb(item, key) for key in cameras}}
            if use_joints:
                observation[JOINT_HISTORY] = history[index]
            if use_motions:
                observation[MOTION_HISTORY] = motion_history[sample]

            predictions = {}
            for name, (policy, preprocess) in actors.items():
                commands, _, _ = _predict_macro_outputs(policy, preprocess, [observation], HORIZONS)
                predictions[name] = [
                    _decode(value, sim.limits, remaining, decode_motion, MOTION_OUTPUT_SIZE)
                    for value in commands[0]
                ]
            # These labels score only. The predictor sees RGB and current/past robot feedback.
            macro = np.searchsorted(motions.start, index)
            for horizon, target in enumerate(teacher[sample]):
                q = predictions[base_key][horizon]
                present = bool(target[-1] > 0)
                expected = (
                    _decode(target, sim.limits, remaining, decode_motion, MOTION_OUTPUT_SIZE)
                    if present
                    else None
                )
                phase = (
                    TaskPhase(phases[motions.start[macro + horizon], 1]).name.lower()
                    if present
                    else None
                )
                records.append(
                    {
                        "index": index,
                        "frame_index": frame,
                        "horizon": horizon + 1,
                        "teacher_target_present": present,
                        "teacher_phase": phase,
                        "q_vs_teacher": _difference(q, expected) if present else None,
                        "candidate_vs_q": {
                            name: _difference(prediction[horizon], q)
                            for name, prediction in predictions.items()
                            if name != base_key
                        },
                    }
                )

    manifest = args.dataset / "generation.json"
    episode = None
    if manifest.is_file():
        doc = json.loads(manifest.read_text())
        if len(doc.get("episodes", [])) == len(stops):
            episode = doc["episodes"][args.episode_index]
    return {
        "baseline": base_key,
        "dataset": str(args.dataset),
        "labels": str(labels),
        "episode_index": args.episode_index,
        "episode": episode,
        "video_backend": args.video_backend,
        "device": args.device,
        "max_steps": args.max_steps,
        "queries": len(indices),
        "q_vs_teacher": _summary(
            [(row, row["q_vs_teacher"]) for row in records if row["q_vs_teacher"] is not None]
        ),
        "candidate_vs_q": {
            str(path): _summary([(row, row["candidate_vs_q"][str(path)]) for row in records])
            for path in args.candidate
        },
        "pairs": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="held-out canonical LeRobot reference")
    parser.add_argument("baseline", type=Path, help="Q checkpoint")
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--labels", type=Path, help="defaults to the dataset root")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--max-queries", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--video-backend", default="torchcodec")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.max_queries < 1 or args.max_steps < 1:
        parser.error("Query and step limits must be positive")
    if len({path.resolve() for path in [args.baseline, *args.candidate]}) != 1 + len(
        args.candidate
    ):
        parser.error("Use distinct baseline and candidate checkpoints")
    report = audit(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    pending = args.report.with_suffix(".partial")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(args.report)
    print(
        json.dumps(
            {
                "queries": report["queries"],
                "teacher_commands": report["q_vs_teacher"]["overall"]["commands"],
                "candidates": list(report["candidate_vs_q"]),
            }
        )
    )


if __name__ == "__main__":
    main()
