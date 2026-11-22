"""Compare RGB pose estimates at 144, 192, and 288 pixels on exact held-release fixtures."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from so101_diamond.cube_labels import POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.scene import CUBE_COUNT

RESOLUTIONS = (144, 192, 288)


def fixture_rows(sources, event, validation_seeds):
    keys = set()
    for source in sources:
        manifest = source / "generation.json" if source.is_dir() else source
        data = json.loads(manifest.read_text())
        if (
            data.get("split") != "validation"
            or data.get("objective") != event
            or data.get("quota_complete") is not True
            or len(data["episodes"]) != data["requested_episodes"]
        ):
            raise ValueError(f"Expected a complete held-release validation manifest in {manifest}")
        for row in data["episodes"]:
            key = row["domain"], row["seed"]
            if row["seed"] not in validation_seeds or key in keys:
                raise ValueError(f"Invalid or duplicate validation fixture {key} in {manifest}")
            keys.add(key)
            yield manifest, row


def score(estimated, estimated_frames, positions, frames, held, match_mm):
    centers = estimated[:, :3] * POSITION_SCALE_M + POSITION_ORIGIN_M
    if not np.isfinite(centers).all():
        raise ValueError("Pose decoder returned a non-finite center")
    distances = np.linalg.norm(positions[:, None] - centers[None, :], axis=-1)
    index, choices = linear_sum_assignment(distances**2)
    matched = np.empty(CUBE_COUNT, dtype=int)
    matched[index] = choices
    predicted = matched[held]
    held_error = (centers[predicted] - positions[held]) * 1000
    orientation = estimated_frames[predicted]
    angle = None
    if np.isfinite(orientation).all() and np.linalg.det(orientation) > 0.99:
        relative = Rotation.from_matrix(orientation).inv() * Rotation.from_matrix(frames[held])
        angle = float(np.rad2deg(relative.magnitude()))

    floor = np.flatnonzero(np.arange(CUBE_COUNT) != held)
    true_order = floor[np.argsort(positions[floor, 0] + 0.27 * positions[floor, 1], kind="stable")]
    estimated_order = floor[np.argsort(matched[floor])]
    floor_error = 1000 * distances[floor, matched[floor]]
    order_correct = bool(np.array_equal(true_order, estimated_order))
    floor_covered = bool(np.all(floor_error <= match_mm))
    return {
        "held_xy_mm": float(np.linalg.norm(held_error[:2])),
        "held_z_mm": float(abs(held_error[2])),
        "held_rotation_deg": angle,
        "nearest_held_peak_mm": float(1000 * distances[held].min()),
        "max_floor_center_error_mm": float(floor_error.max()),
        "floor_order_correct": order_correct,
        "floor_all_within_tolerance": floor_covered,
        "floor_order_and_all_within_tolerance": order_correct and floor_covered,
        "true_floor_order": true_order.tolist(),
        "estimated_floor_order": estimated_order.tolist(),
    }


def distribution(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return {"valid": 0, "median": None, "p90": None}
    median, tail = np.quantile(valid, [0.5, 0.9])
    return {"valid": len(valid), "median": float(median), "p90": float(tail)}


def summarize(rows, resolution):
    scores = [row["scores"][str(resolution)] for row in rows]
    reference = [row["scores"][str(RESOLUTIONS[0])] for row in rows]
    held_metrics = ("held_xy_mm", "held_z_mm", "held_rotation_deg", "nearest_held_peak_mm")
    distributions = {
        key: distribution([item[key] for item in scores])
        for key in (*held_metrics, "max_floor_center_error_mm")
    }
    paired = {
        key: distribution([
            new[key] - old[key]
            for new, old in zip(scores, reference, strict=True)
            if new[key] is not None and old[key] is not None
        ])
        for key in held_metrics
    }
    return {
        "fixtures": len(rows),
        **distributions,
        "paired_deltas_vs_144": paired,
        "floor_order_correct": sum(row["floor_order_correct"] for row in scores),
        "floor_all_within_tolerance": sum(row["floor_all_within_tolerance"] for row in scores),
        "floor_order_and_all_within_tolerance": sum(
            row["floor_order_and_all_within_tolerance"] for row in scores
        ),
    }


def run(args):
    import mujoco
    import torch

    from native_held_release import EVENT, _held_geometry, _read_start

    from so101_diamond.expert import Expert
    from so101_diamond.grasp_frame import orthonormal_axes
    from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
    from so101_diamond.macro_rollout import _LiftScore, _macro_inputs
    from so101_diamond.recovery import _integration, _restore
    from so101_diamond.sim import DiamondSim

    fixtures = list(fixture_rows(args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE)))
    fixtures = fixtures[: args.limit]
    if not fixtures:
        raise ValueError("No held-release validation fixtures")
    actors = {}
    reports = {}
    for checkpoint in args.checkpoint:
        policy, preprocess, _ = _load_act(checkpoint, args.device)
        if policy.config.pose_encoder != "dense":
            raise ValueError(f"Expected a dense RGB pose encoder in {checkpoint}")
        policy.eval()
        actors[checkpoint] = policy, preprocess
        reports[checkpoint] = {
            "declared_image_shapes": {
                name: list(feature.shape) for name, feature in policy.config.image_features.items()
            },
            "fixtures": [{
                "manifest": str(manifest),
                "seed": row["seed"],
                "domain": row["domain"],
                "group": row["group"],
                "capture": row.get("capture", "pre-open"),
                "held_cube": row["held_cube"],
                "scores": {},
            } for manifest, row in fixtures],
        }

    with DiamondSim() as sim, torch.inference_mode():
        probe = Expert(sim)
        lift = _LiftScore(sim)
        starts = [_read_start(sim, manifest, row) for manifest, row in fixtures]
        for resolution in RESOLUTIONS:
            with mujoco.Renderer(sim.model, height=resolution, width=resolution) as renderer:
                for i, ((manifest, row), start) in enumerate(zip(fixtures, starts, strict=True)):
                    _restore(sim, start)
                    cube = row["held_cube"]
                    occupied = {int(slot): other for slot, other in row["occupied"].items()}
                    if (
                        not np.array_equal(_integration(sim), start.integration)
                        or not np.array_equal(sim.state, start.joint_history[-1])
                        or np.flatnonzero(lift.pad_support(sim) == 3).tolist() != [cube]
                        or _held_geometry(sim, probe, cube) != occupied
                    ):
                        raise ValueError(f"Held-release metadata disagrees with {manifest}")
                    observation = sim.observe(renderer=renderer)
                    if not np.array_equal(_integration(sim), start.integration):
                        raise RuntimeError("Rendering changed the exact integration state")
                    positions = sim.cube_positions
                    frames = sim.cube_rotations.as_matrix()
                    for checkpoint, (policy, preprocess) in actors.items():
                        batch = _macro_inputs(preprocess, [observation])
                        shape = (1, 3, resolution, resolution)
                        if any(tuple(batch[key].shape) != shape for key in policy.pose_camera_keys):
                            raise ValueError(f"Preprocessing changed the {resolution}px RGB shape")
                        poses = policy._estimate_poses(batch)
                        if tuple(poses.shape) != (1, CUBE_COUNT, POSE_SIZE):
                            raise ValueError(f"Unexpected cube pose shape at {resolution}px")
                        decoded = orthonormal_axes(poses[0, :, 3:]).transpose(-2, -1)
                        metrics = score(
                            poses[0].float().cpu().numpy(),
                            decoded.cpu().numpy(),
                            positions,
                            frames,
                            cube,
                            args.match_mm,
                        )
                        reports[checkpoint]["fixtures"][i]["scores"][str(resolution)] = metrics
            print(f"Scored {len(fixtures)} identical states at {resolution}px", flush=True)
    for report in reports.values():
        report["resolutions"] = {
            str(resolution): summarize(report["fixtures"], resolution) for resolution in RESOLUTIONS
        }
    return {"match_tolerance_mm": args.match_mm, "resolutions": RESOLUTIONS, "models": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", nargs="+", type=Path)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--match-mm", type=float, default=9.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.checkpoint)) != len(args.checkpoint):
        parser.error("Checkpoints must be distinct")
    if (
        not isfinite(args.match_mm)
        or args.match_mm <= 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Match tolerance and fixture limit must be positive")
    report = run(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
