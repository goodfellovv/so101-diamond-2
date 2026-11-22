"""Score a standalone RGB+q carried-pose estimator on exact native held fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_first_held_command import fixture_rows
from scipy.spatial.transform import Rotation


def pose_errors(center, frame, expected_center, expected_frame, goal):
    delta = (center - expected_center) * 1000
    report = {"xyz_error_mm": float(np.linalg.norm(delta)), "xyz_signed_error_mm": delta.tolist()}
    if not np.allclose(frame.T @ frame, np.eye(3), atol=1e-4):
        return report | {"full_frame_error_deg": None, "projected_placement_yaw_error_deg": None}

    relative = Rotation.from_matrix(expected_frame.T @ frame)
    # Expert chooses the directed gripper x axis from goal @ carried_frame.T.
    wanted = (goal @ expected_frame.T)[:2, 0]
    predicted = (goal @ frame.T)[:2, 0]
    yaw = None
    if min(np.linalg.norm(wanted), np.linalg.norm(predicted)) > 1e-6:
        cross = wanted[0] * predicted[1] - wanted[1] * predicted[0]
        yaw = float(np.rad2deg(np.arctan2(cross, wanted @ predicted)))
    return report | {
        "full_frame_error_deg": float(np.rad2deg(relative.magnitude())),
        "relative_frame_rotvec_deg": relative.as_rotvec(degrees=True).tolist(),
        "projected_placement_yaw_error_deg": yaw,
    }


def summarize(rows):
    def quantiles(values):
        limits = np.quantile(values, (0.5, 0.9)).tolist() if values else [None, None]
        return dict(zip(("p50", "p90"), limits, strict=True))

    confidence = [row["held_confidence"] for row in rows]
    full = [row["full_frame_error_deg"] for row in rows if row["full_frame_error_deg"] is not None]
    signed_yaw = [row["projected_placement_yaw_error_deg"] for row in rows]
    yaw = [abs(value) for value in signed_yaw if value is not None]
    return {
        "fixtures": len(rows),
        "held_confidence": quantiles(confidence),
        "held_confidence_counts": {
            str(threshold): sum(value >= threshold for value in confidence)
            for threshold in (0.5, 0.8, 0.95)
        },
        "xyz_error_mm": quantiles([row["xyz_error_mm"] for row in rows]),
        "full_frame_error_deg": quantiles(full),
        "valid_full_frames": len(full),
        "full_frame_within_8_deg": sum(value <= 8 for value in full),
        "absolute_projected_placement_yaw_error_deg": quantiles(yaw),
        "valid_projected_placement_yaws": len(yaw),
        "projected_placement_yaw_within_8_deg": sum(value <= 8 for value in yaw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--rotation-classes", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--render-size", type=int, choices=(144, 256))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    import torch
    from native_held_release import EVENT, _restore_fixture, write_json
    from safetensors import safe_open

    from so101_diamond import carried_pose
    from so101_diamond.grasp_frame import orthonormal_axes
    from so101_diamond.held_orientation import CAMERA_KEYS, STATE
    from so101_diamond.learning import SPLIT_SIZE, seeds
    from so101_diamond.sim import IMAGE_SIZE, DiamondSim

    with safe_open(args.checkpoint, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if metadata.get("input", "rgb+q") != "rgb+q":
            parser.error("Expected RGB+q carried-pose weights")
        classes = args.rotation_classes
        if classes is None:
            classes = metadata.get("orientation") == "cubic24"
        size = args.render_size or int(metadata.get("render_size", IMAGE_SIZE))
        if size not in (144, 256):
            parser.error("Expected a render size of 144 or 256 pixels")
        geometry = json.loads(metadata.get("geometry_scorer", "false"))
        model = carried_pose.CarriedPose(rotation_classes=classes, geometry_scorer=geometry)
        model.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})
    model.to(args.device).eval()

    fixtures = list(fixture_rows(
        args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures,
        captures=("first-held", "pre-open"),
    ))
    if not fixtures:
        raise ValueError("No held-release validation fixtures")
    rows = []
    with DiamondSim(image_size=size) as sim, torch.inference_mode():
        for manifest, row in fixtures:
            fixture, probe = _restore_fixture(sim, manifest, row)
            observation = sim.observe()
            rgb = np.stack([observation[key] for key in CAMERA_KEYS])
            images = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].to(args.device)
            joints = torch.as_tensor(observation[STATE], device=args.device)[None]
            held, carried = model(images, joints)
            if not torch.isfinite(torch.cat((held, carried[0]))).all():
                raise ValueError(f"Nonfinite carried prediction at seed {row['seed']}")
            position = carried[0, :3].cpu().numpy()
            frame = orthonormal_axes(carried[0, 3:]).T.cpu().numpy()
            center, rotation = probe._held_pose(fixture.cube)
            goal = sim.goal_rotations[fixture.slot].as_matrix()
            rows.append({
                "fixture": row,
                "held_confidence": held.sigmoid().item(),
                **pose_errors(position, frame, center, rotation.as_matrix(), goal),
            })
    summary = summarize(rows)
    write_json(args.report, {
        "objective": "carried_pose_native_held_diagnostic",
        "official_score_eligible": False,
        "policy_commands_executed": False,
        "checkpoint": str(args.checkpoint),
        "orientation": "cubic24" if classes else "continuous",
        "geometry_scorer": geometry,
        "render_size": size,
        "overall": summary,
        "episodes": rows,
    })
    print(summary, flush=True)


if __name__ == "__main__":
    main()
