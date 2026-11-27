"""Compare the same first grasp using exact versus camera-estimated cube poses."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np  # noqa: E402
from first_grasp import LIFT_HOLD, LIFT_LIMIT, LiftTracker, paired, reset, write_json  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from so101_diamond.expert import Expert, ExpertFailure, cube_order  # noqa: E402
from so101_diamond.scene import CAMERA_VIEWS, CAMERAS, CUBE_COUNT  # noqa: E402
from so101_diamond.sim import PLACEMENT_DOMAINS, DiamondSim, Layout  # noqa: E402

IMAGE_SIZE = 144


def capture(cases, output):
    images, joints = [], []
    with DiamondSim(IMAGE_SIZE, cameras=CAMERAS) as sim:
        for case in cases:
            reset(sim, case)
            observation = sim.observe()
            images.append(
                [observation[f"observation.images.{name}"].transpose(2, 0, 1) for name in CAMERAS]
            )
            joints.append(observation["observation.state"])
    np.savez_compressed(
        output,
        seeds=[case["seed"] for case in cases],
        cameras=CAMERAS,
        calibration=json.dumps([CAMERA_VIEWS[name] for name in CAMERAS]),
        images=images,
        joints=joints,
    )


class ScoredGrasp(Expert):
    """Record lift events without using them to change the grasp trajectory."""

    def __init__(self, sim):
        super().__init__(sim)
        self.tracker = LiftTracker(sim)
        self.lift_ticks = np.zeros(CUBE_COUNT, dtype=int)

    def _step(self, action):
        if len(self.action_log) >= LIFT_LIMIT:
            raise ExpertFailure("First lift deadline reached")
        super()._step(action)
        self.tracker.update()
        newly_lifted = (self.lift_ticks == 0) & (self.tracker.streak >= LIFT_HOLD)
        self.lift_ticks[newly_lifted] = len(self.action_log)


def attempt(sim, planning_scene, positions, rotations):
    # Separate physics state for collision checks, filled only with the supplied poses.
    planning_scene.set_layout(
        Layout(sim.state, positions, rotations, np.zeros(CUBE_COUNT, dtype=int)), settle_steps=0
    )
    target = int(cube_order(planning_scene)[0])
    grasp = ScoredGrasp(sim)
    error = None
    try:
        pos, rot = Expert(planning_scene)._regrasp_frame(target, alternative=0)
        grasp._pick_motion(pos, rot)
        for _ in range(LIFT_HOLD):
            grasp._step(grasp.target)
    except ExpertFailure as exc:
        error = str(exc)
    return dict(
        selected_pose=target,
        success=bool(grasp.lift_ticks.any()),
        lift_ticks=grasp.lift_ticks.tolist(),
        ticks=len(grasp.action_log),
        error=error,
    )


def trial(request):
    case, positions, matrices = request
    rotations = Rotation.from_matrix(matrices)
    with DiamondSim() as sim, DiamondSim(model=sim.model) as planning_scene:
        reset(sim, case)
        actual_positions = sim.cube_positions
        actual_rotations = sim.cube_rotations
        exact = attempt(sim, planning_scene, actual_positions, actual_rotations)
        reset(sim, case)
        rgb = attempt(sim, planning_scene, positions, rotations)

    # Match detections to physical cube IDs solely for reporting.
    deltas = positions[:, None] - actual_positions[None, :]
    distances = np.linalg.norm(deltas, axis=-1)
    predicted, physical = linear_sum_assignment(distances)
    rgb_deltas = deltas[predicted, physical]
    rgb["selected_cube"] = int(physical[rgb["selected_pose"]])
    exact["selected_cube"] = exact["selected_pose"]
    for result in (exact, rgb):
        result["selected_lift"] = bool(result["lift_ticks"][result["selected_cube"]])
        result["exact_first_lift"] = bool(result["lift_ticks"][exact["selected_cube"]])
    return dict(
        **case,
        exact=exact,
        rgb=rgb,
        pose_errors=[
            dict(cube=int(idx), xy_mm=float(xy), xyz_mm=float(xyz), rotation_deg=float(deg))
            for idx, xy, xyz, deg in zip(
                physical,
                1000 * np.linalg.norm(rgb_deltas[:, :2], axis=1),
                1000 * distances[predicted, physical],
                np.rad2deg((actual_rotations[physical].inv() * rotations[predicted]).magnitude()),
                strict=True,
            )
        ],
    )


def summarize(rows):
    def scores(condition):
        return [
            dict(
                seed=row["seed"],
                group=row["group"],
                domain=row["domain"],
                success=row[condition]["success"],
            )
            for row in rows
        ]

    report = paired(scores("exact"), scores("rgb"))
    report["exact"] = report.pop("control")
    report["rgb"] = report.pop("dagger")
    report["same_first_cube"] = sum(
        row["exact"]["selected_cube"] == row["rgb"]["selected_cube"] for row in rows
    )
    for condition in ("exact", "rgb"):
        for metric in ("selected_lift", "exact_first_lift"):
            report[condition][metric] = sum(row[condition][metric] for row in rows)

    def errors(items):
        metrics = {}
        for name in ("xy_mm", "xyz_mm", "rotation_deg"):
            median, p90, maximum = np.percentile([item[name] for item in items], [50, 90, 100])
            metrics[name] = dict(median=median, p90=p90, max=maximum)
        return metrics

    report["pose_errors"] = errors([item for row in rows for item in row["pose_errors"]])
    report["selected_pose_errors"] = errors(
        [row["pose_errors"][row["rgb"]["selected_pose"]] for row in rows]
    )
    return report


def evaluate(cases, predictions, output, workers):
    with np.load(predictions) as data:
        if data["seeds"].tolist() != [case["seed"] for case in cases]:
            raise ValueError("Prediction seeds must match roster order")
        positions, rotations = data["positions"], data["rotations"]
    shape = (len(cases), CUBE_COUNT, 3)
    if positions.shape != shape or rotations.shape != (*shape, 3):
        raise ValueError("Expected four predicted 3D poses per layout")
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("Non-finite pose prediction")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(trial, zip(cases, positions, rotations, strict=True)))
    summary = summarize(rows)
    by_domain = {
        domain: summarize(subset)
        for domain in PLACEMENT_DOMAINS
        if (subset := [row for row in rows if row["domain"] == domain])
    }
    write_json(output, dict(summary=summary, by_domain=by_domain, episodes=rows))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture_parser = subparsers.add_parser("capture")
    eval_parser = subparsers.add_parser("evaluate")
    capture_parser.add_argument("roster", type=Path)
    eval_parser.add_argument("roster", type=Path)
    eval_parser.add_argument("predictions", type=Path)
    eval_parser.add_argument("--workers", type=int, default=2)
    for subparser in (capture_parser, eval_parser):
        subparser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.roster.read_text())["cases"]
    if not cases or len({case["seed"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty roster with unique seeds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "capture":
        capture(cases, args.output)
    else:
        evaluate(cases, args.predictions, args.output, args.workers)


if __name__ == "__main__":
    main()
