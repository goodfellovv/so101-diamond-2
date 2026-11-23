"""Compare RGB+joint carried yaw with exact feasible held PLACE teacher commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_first_held_command import fixture_rows, motion_endpoint
from native_held_release import EVENT, _restore_fixture, write_json
from safetensors import safe_open

from so101_diamond.carried_pose import CarriedPose
from so101_diamond.expert import ExpertFailure
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_demo import _plan_held_release
from so101_diamond.learning import SPLIT_SIZE, seeds
from so101_diamond.motion import CartesianLine, JointMove, MotionController
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW
from so101_diamond.sim import FPS, HOME, IMAGE_SIZE, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase

MOTIONS = ("carry", "refine", "descend", "open", "escape", "retract")
MIN_UP_ALIGNMENT = 0.9


def _load(path, device):
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if metadata.get("orientation") != "cubic24" or metadata.get("input") != "rgb+q":
            raise ValueError(f"Expected RGB+q cubic24 weights in {path}")
        geometry = json.loads(metadata.get("geometry_scorer", "false"))
        model = CarriedPose(rotation_classes=True, geometry_scorer=geometry)
        model.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    return model.to(device).eval(), metadata


def _yaw(direction):
    if np.linalg.norm(direction) <= 1e-6:
        return None
    return float(np.rad2deg(np.arctan2(direction[1], direction[0])))


def _posterior(probabilities, axes, allowed):
    weights = probabilities * allowed
    winner = int(weights.argmax())
    mass = float(weights.sum())
    mean = weights @ axes
    resultant = float(np.linalg.norm(mean))
    return {
        "argmax_deg": _yaw(axes[winner]) if mass > 0 else None,
        "mean_deg": _yaw(mean),
        "valid_mass": mass,
        "mean_resultant": resultant,
        "conditional_concentration": resultant / mass if mass > 0 else None,
    }


def _predict(model, images, joints):
    pinch, pinch_frame = model.pinch(joints)
    held, _, logits = model.heads(model.crop(images, pinch), joints)
    if not torch.isfinite(held).all() or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite held-orientation prediction")
    relative = model.orientations
    # First column of relativeᵀ projected into the slot plane, before adding goal yaw.
    axes = relative[:, 0, :2].cpu().numpy()
    planar = np.linalg.norm(axes, axis=-1) > 1e-6
    blue_up = ((pinch_frame[0] @ relative)[:, 2, 2] >= MIN_UP_ALIGNMENT).cpu().numpy()
    probabilities = logits[0].float().softmax(-1).cpu().numpy()
    top = int(probabilities.argmax())
    unconstrained = _posterior(probabilities, axes, planar)
    unconstrained["argmax_deg"] = _yaw(axes[top])
    return {
        "held_confidence": held.sigmoid().item(),
        "top_class": top,
        "top_class_probability": float(probabilities[top]),
        "class_probabilities": probabilities.tolist(),
        "all_classes": unconstrained,
        "blue_up_classes": _posterior(probabilities, axes, planar & blue_up),
    }


def _teacher(sim, fixture, probe, controller, slot):
    _restore(sim, fixture.start)
    if not np.array_equal(_integration(sim), fixture.start.integration):
        raise RuntimeError("Teacher branch has a different integration state")
    cube, occupied = fixture.cube, fixture.occupied
    try:
        plan = _plan_held_release(sim, sim.data.ctrl[sim.actions], cube, slot, occupied)
    except ExpertFailure as error:
        return {"outcome": "teacher_failed", "reason": str(error).split(":", 1)[0]}
    if not np.all(plan.labels[:, -2:] == (cube, TaskPhase.PLACE)):
        raise RuntimeError("Expected the same held cube through the exact PLACE branch")
    if staged_assignments(probe) != occupied | {slot: cube}:
        return {"outcome": "teacher_failed", "reason": "staging_assignment_changed"}
    motions = [span.motion for span in plan.spans[: len(MOTIONS)]]
    expected = [JointMove, JointMove, CartesianLine, JointMove, CartesianLine, CartesianLine]
    if list(map(type, motions)) != expected:
        raise RuntimeError("Unexpected motion sequence in verified PLACE branch")
    jaws = [_yaw(motion_endpoint(motion, controller, 0)[1][:2, 0]) for motion in motions]
    if any(angle is None for angle in jaws):
        raise RuntimeError("Verified PLACE branch has a vertical tool heading")
    return {"outcome": "verified_release", "teacher_yaw_deg": jaws}


def _signed_errors(relative_deg, slot, targets):
    if relative_deg is None:
        return [None] * len(targets)
    world = relative_deg + np.rad2deg(GOAL_YAW[slot])
    return [_error(world, angle) for angle in targets]


def _error(predicted, actual):
    return float((predicted - actual + 180) % 360 - 180) if predicted is not None else None


def _act_reference(path):
    report = json.loads(path.read_text())
    if report.get("objective") != "held_placement_desired_slot_sensitivity" or (
        report.get("split") != "validation" or report.get("servo_commands_executed")
    ):
        raise ValueError("Expected a fixed-observation ACT sensitivity validation report")
    return {
        checkpoint: {(row["domain"], row["seed"]): row for row in source["episodes"]}
        for checkpoint, source in report["checkpoints"].items()
    }


def _summarize(episodes):
    branches = [
        branch
        for row in episodes
        for branch in row["slots"]
        if branch["outcome"] == "verified_release"
    ]
    if not branches:
        raise ValueError("No physically verified PLACE branches")
    totals = {}
    for name in branches[0]["errors"]:
        totals[name] = {}
        for horizon, motion in enumerate(MOTIONS):
            values = [
                abs(value)
                for row in branches
                if horizon < len(row["errors"][name])
                and (value := row["errors"][name][horizon]) is not None
            ]
            p50, p90 = np.quantile(values, (0.5, 0.9)).tolist() if values else (None, None)
            totals[name][motion] = {
                "compared": len(values),
                "median_abs_deg": p50,
                "p90_abs_deg": p90,
                "within_8_deg": sum(value <= 8 for value in values),
                "within_30_deg": sum(value <= 30 for value in values),
            }
    return {"fixtures": len(episodes), "verified_branches": len(branches), "models": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--act-report", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Fixture limit must be positive")

    models = {str(path.resolve()): _load(path, args.device) for path in args.checkpoint}
    sizes = {int(meta.get("render_size", IMAGE_SIZE)) for _, meta in models.values()}
    if len(sizes) != 1 or not sizes <= {144, 256}:
        parser.error("Checkpoints must share a supported render size")
    size = sizes.pop()
    acts = _act_reference(args.act_report) if args.act_report else {}
    cases = list(
        fixture_rows(
            args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
        )
    )[: args.limit]
    rows = []
    with DiamondSim(image_size=size) as sim, torch.inference_mode():
        controller = MotionController(
            sim.model,
            initial=HOME,
            nominal=HOME,
            frequency=FPS,
            read_pinch=lambda: sim.data.site("pinch").xpos,
            send=sim.step,
        )
        for manifest, row in cases:
            fixture, probe = _restore_fixture(sim, manifest, row)
            observation = sim.observe()
            views = np.stack([observation[key] for key in CAMERA_KEYS])
            images = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(args.device)
            joints = torch.as_tensor(observation[STATE], device=args.device)[None]
            carried = {name: _predict(model, images, joints) for name, (model, _) in models.items()}
            key = row["domain"], row["seed"]
            act_rows = {name: reference[key] for name, reference in acts.items()}
            branches = []
            for slot in range(CUBE_COUNT):
                branch = (
                    {"slot": slot, "outcome": "occupied"}
                    if slot in fixture.occupied
                    else {"slot": slot, **_teacher(sim, fixture, probe, controller, slot)}
                )
                if branch["outcome"] == "verified_release":
                    target = branch["teacher_yaw_deg"]
                    errors = {
                        f"{name}:{subset}:{method}": _signed_errors(
                            prediction[subset][method], slot, target
                        )
                        for name, prediction in carried.items()
                        for subset in ("all_classes", "blue_up_classes")
                        for method in ("argmax_deg", "mean_deg")
                    }
                    for name, baseline in act_rows.items():
                        commands = baseline["commands_by_slot"][slot]
                        errors[name] = [
                            _error(command.get("yaw_deg"), angle)
                            for command, angle in zip(commands, target, strict=False)
                        ]
                    branch["errors"] = errors
                branches.append(branch)
            verified = {
                branch["slot"] for branch in branches if branch["outcome"] == "verified_release"
            }
            if fixture.slot not in verified:
                raise RuntimeError(
                    f"Stored feasible slot no longer verifies for seed {row['seed']}"
                )
            if any(
                set(baseline["teacher_verified_slots"]) != verified
                for baseline in act_rows.values()
            ):
                raise ValueError(f"ACT teacher coverage differs for seed {row['seed']}")
            rows.append(
                {"fixture": row, "manifest": str(manifest), "carried": carried, "slots": branches}
            )
            print(
                row["domain"], row["seed"], [branch["outcome"] for branch in branches], flush=True
            )

    write_json(
        args.report,
        {
            "objective": "carried_goal_yaw_exact_held_diagnostic",
            "split": "validation",
            "official_score_eligible": False,
            "policy_commands_executed": False,
            "render_size": size,
            "checkpoints": {name: metadata for name, (_, metadata) in models.items()},
            "act_report": str(args.act_report) if args.act_report else None,
            "overall": _summarize(rows),
            "episodes": rows,
        },
    )


if __name__ == "__main__":
    main()
