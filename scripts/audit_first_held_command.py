"""Compare the first B1 ACT macro with a canonical teacher approach on exact held fixtures."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

JAW_HALF_TURN = np.diag([-1.0, -1.0, 1.0])


def fixture_rows(sources, event, validation, allow_incomplete):
    seen = set()
    for source in sources:
        manifest = source / "generation.json" if source.is_dir() else source
        data = json.loads(manifest.read_text())
        requested, accepted = data["requested_episodes"], len(data["episodes"])
        complete = requested == accepted
        if (
            data.get("split") != "validation"
            or data.get("objective") != event
            or type(requested) is not int
            or not 0 < accepted <= requested
            or data.get("quota_complete") is not complete
            or not (complete or allow_incomplete)
        ):
            raise ValueError(f"Expected first-held validation fixtures in {manifest}")
        for row in data["episodes"]:
            key = row["domain"], row["seed"]
            if row.get("capture") != "first-held" or row["seed"] not in validation or key in seen:
                raise ValueError(f"Invalid or duplicate first-held fixture {key} in {manifest}")
            seen.add(key)
            yield manifest, row


def motion_endpoint(motion, controller, current_jaw):
    from so101_diamond.motion import CartesianLine, JointMove, PoseMove

    if isinstance(motion, JointMove):
        return controller.forward_pose(motion.target)
    if isinstance(motion, PoseMove):
        return motion.position, motion.frame, float(motion.gripper)
    if isinstance(motion, CartesianLine):
        return motion.position, motion.frame, float(current_jaw)
    raise ValueError(f"Unsupported controller motion {type(motion).__name__}")


def pose_metrics(predicted, reference):
    xyz, frame, jaw = predicted
    ref_xyz, ref_frame, ref_jaw = reference
    delta = (xyz - ref_xyz) * 1000
    relative = ref_frame.T @ frame
    geodesic = np.rad2deg(Rotation.from_matrix(relative).magnitude())
    flipped = np.rad2deg(Rotation.from_matrix(relative @ JAW_HALF_TURN).magnitude())
    axis_error = np.rad2deg(np.arccos(np.clip(abs(relative[0, 0]), 0, 1)))
    return {
        "xy_mm": float(np.linalg.norm(delta[:2])),
        "z_mm": float(abs(delta[2])),
        "z_delta_mm": float(delta[2]),
        "jaw_rad": float(abs(jaw - ref_jaw)),
        "frame_deg": float(geodesic),
        "frame_mod180_deg": float(min(geodesic, flipped)),
        "jaw_axis_mod180_deg": float(axis_error),
    }


def pose_record(pose):
    xyz, frame, jaw = pose
    return {"position_m": xyz.tolist(), "frame": frame.tolist(), "jaw_rad": float(jaw)}


def predict_first(policy, preprocess, rollout):
    from so101_diamond.macro_rollout import _predict_macros, decode_motion
    from so101_diamond.motion import CartesianLine, MotionFailure, PoseMove
    from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

    policy.reset()
    try:
        values = _predict_macros(policy, preprocess, [rollout.observe()], 1)[0, 0]
        motion = decode_motion(
            values[:MOTION_OUTPUT_SIZE], rollout.sim.limits, rollout.limit, spatial=True
        )
        pose = motion_endpoint(motion, rollout.controller, rollout.last_command[-1])
    except ValueError as error:
        return None, {"unsupported_output": str(error)}
    metadata = {
        "controller_kind": type(motion).__name__,
        "pose": pose_record(pose),
        "endpoint_ik_ok": True,
    }
    if len(values) > MOTION_OUTPUT_SIZE:
        metadata["joint_fallback_finite"] = bool(np.isfinite(values[MOTION_OUTPUT_SIZE:]).all())
    if isinstance(motion, (PoseMove, CartesianLine)):
        try:
            rollout.controller._solve_frame(pose[0], pose[1], rollout.controller.target[:5])
        except MotionFailure as error:
            metadata.update(endpoint_ik_ok=False, endpoint_ik_error=str(error))
    return pose, metadata


def restore_rollout(sim, fixture, row, config):
    from so101_diamond.held_placement_eval import MAX_STEPS
    from so101_diamond.joint_history import JointHistory
    from so101_diamond.macro_rollout import _MacroRollout
    from so101_diamond.recovery import _integration, _restore

    start = fixture.start
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError("Initial integration or measured joint history mismatch")
    rollout = _MacroRollout(
        sim, row["seed"], row["group"], MAX_STEPS, True, "held-placement", True,
        spatial=True, learned_query_boundaries=config.use_learned_query_boundaries,
    )
    rollout.history = JointHistory()
    for frame in start.joint_history:
        rollout.history.advance(frame)
    rollout.motion_history.records[:] = start.motion_prehistory
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    return rollout


def compare_fixture(sim, manifest, row, actors):
    from native_held_release import CANONICAL_SLOT_ORDER, _plan_for_slot, _restore_fixture

    fixture, probe = _restore_fixture(sim, manifest, row)
    offset, _ = probe._held_pose(fixture.cube)
    vacant = {
        slot: probe._staging_xy(slot)
        for slot in range(len(sim.cubes))
        if slot not in fixture.occupied
    }
    rejected = Counter()
    placement = _plan_for_slot(sim, fixture, CANONICAL_SLOT_ORDER, rejected)
    if placement is None:
        return {
            "fixture": row,
            "manifest": str(manifest),
            "teacher_unavailable": True,
            "teacher_rejections": dict(rejected),
        }
    plan, slot_info = placement
    if (
        not plan.spans
        or plan.spans[0].start != 0
        or not 0 < plan.spans[0].stop <= len(plan.actions)
    ):
        raise RuntimeError("Teacher first approach is missing its exact motion trace")
    span = plan.spans[0]
    slot = slot_info["target_slot"]
    context = restore_rollout(sim, fixture, row, next(iter(actors.values()))[0].config)
    teacher = motion_endpoint(span.motion, context.controller, context.last_command[-1])
    for action in plan.actions[: span.stop]:
        sim.step(action)
    measured = context.controller.forward_pose(sim.state)
    report = {}
    for name, (policy, preprocess) in actors.items():
        rollout = restore_rollout(sim, fixture, row, policy.config)
        prediction, details = predict_first(policy, preprocess, rollout)
        if prediction is not None:
            projected = prediction[0] + prediction[1] @ offset
            distances = {
                key: float(1000 * np.linalg.norm(projected[:2] - xy)) for key, xy in vacant.items()
            }
            details.update(
                error_to_teacher_command=pose_metrics(prediction, teacher),
                error_to_teacher_achieved=pose_metrics(prediction, measured),
                rigid_cube_xy_to_canonical_mm=distances[slot],
                rigid_cube_nearest_vacant_slot=min(distances, key=distances.__getitem__),
                rigid_cube_xy_distance_by_vacant_slot_mm=distances,
            )
        report[name] = details
    return {
        "fixture": row,
        "manifest": str(manifest),
        "teacher": slot_info | {
            "first_controller_kind": type(span.motion).__name__,
            "first_motion_ticks": span.stop,
            "first_command_pose": pose_record(teacher),
            "first_achieved_pose": pose_record(measured),
        },
        "checkpoints": report,
    }


def summarize(rows, checkpoint):
    admitted = [row for row in rows if "checkpoints" in row]
    predictions = [row["checkpoints"][checkpoint] for row in admitted]
    decoded = [pred for pred in predictions if "unsupported_output" not in pred]
    error = {}
    for comparison in ("error_to_teacher_command", "error_to_teacher_achieved"):
        metrics = ("xy_mm", "z_mm", "jaw_rad", "frame_deg", "frame_mod180_deg")
        error[comparison] = {}
        for key in metrics:
            values = [pred[comparison][key] for pred in decoded]
            quantiles = np.quantile(values, (0.5, 0.9)).tolist() if values else [None, None]
            error[comparison][key] = dict(zip(("median", "p90"), quantiles, strict=True))
    return {
        "fixtures": len(rows),
        "teacher_unavailable": len(rows) - len(admitted),
        "unsupported_outputs": len(predictions) - len(decoded),
        "controller_kinds": dict(Counter(pred["controller_kind"] for pred in decoded)),
        "native_endpoint_ik_failures": sum(not pred["endpoint_ik_ok"] for pred in decoded),
        "nonfinite_joint_fallbacks": sum(
            pred.get("joint_fallback_finite") is False for pred in decoded
        ),
        "projects_nearest_to_canonical_slot": sum(
            pred.get("rigid_cube_nearest_vacant_slot") == row["teacher"]["target_slot"]
            for row, pred in zip(admitted, predictions, strict=True)
        ),
        **error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.checkpoint)) != len(args.checkpoint) or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Require distinct checkpoints and a positive fixture limit")

    import torch

    from native_held_release import EVENT, _check_policy, write_json

    from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
    from so101_diamond.sim import DiamondSim

    fixtures = list(fixture_rows(
        args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
    ))[: args.limit]
    if not fixtures:
        raise ValueError("No independent first-held fixtures")
    actors = {path: _load_act(path, args.device)[:2] for path in args.checkpoint}
    for policy, _ in actors.values():
        _check_policy(policy, 1)
    with DiamondSim() as sim, torch.inference_mode():
        rows = [compare_fixture(sim, manifest, row, actors) for manifest, row in fixtures]
    overall = {path: summarize(rows, path) for path in actors}
    groups = sorted({row["fixture"]["staged_cubes"] for row in rows})
    by_staged = {
        str(group): {
            path: summarize([row for row in rows if row["fixture"]["staged_cubes"] == group], path)
            for path in actors
        } for group in groups
    }
    write_json(args.report, {
        "objective": "first_held_command_diagnostic",
        "official_score_eligible": False,
        "policy_commands_executed": False,
        "overall": overall,
        "by_staged_cubes": by_staged,
        "episodes": rows,
    })
    print(json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
