"""Compare recorded motions with Cartesian-endpoint substitutions."""

import argparse
import json
from pathlib import Path

import numpy as np

from so101_diamond.macro_rollout import _LiftScore
from so101_diamond.motion import CartesianLine, JointMove, MotionController, MotionFailure, PoseMove
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME
from so101_diamond.sim import FPS, HOME, DiamondSim


def _replay(sim, episode, labels, rows, *, use_poses: bool) -> dict:
    sim.reset(episode["seed"], episode["group"], domain=episode["domain"])
    lift = _LiftScore(sim)
    steps = 0
    first_lift = 0
    max_joint_error = 0.0
    converted = 0

    def send(command):
        nonlocal steps, first_lift
        sim.step(command)
        steps += 1
        supported = lift.observe(sim)
        if supported and first_lift == 0:
            first_lift = steps

    def read_pinch():
        # The robot-only feedback for this reference check retains MuJoCo joint precision.
        angles = sim.data.qpos[sim.joint_addresses]
        return controller.forward_pose(angles)[0]

    controller = MotionController(
        sim.model,
        initial=sim.state,
        nominal=HOME,
        frequency=FPS,
        read_pinch=read_pinch,
        send=send,
    )
    failure = None
    for row in rows:
        params = labels["params"][row]
        settle = int(labels["settle"][row])
        duration = int(labels["steps"][row])
        if labels["kind"][row] == 0:
            if use_poses:
                position, frame, grip = controller.forward_pose(params[:6])
                motion = PoseMove(position, frame, grip, duration, settle)
                converted += 1
            else:
                motion = JointMove(params[:6], duration, settle)
        else:
            motion = CartesianLine(params[:3], params[3:12].reshape(3, 3), params[12], settle)
        length = int(labels["stop"][row] - labels["start"][row])
        try:
            controller.execute(motion, limit=length)
        except MotionFailure as error:
            failure = str(error)
            break
        if isinstance(motion, PoseMove):
            max_joint_error = max(
                max_joint_error, float(np.max(np.abs(controller.target - params[:6])))
            )

    return {
        "supported_lift_step": first_lift,
        "peak_height_mm": lift.peak_height_mm,
        "servo_steps": steps,
        "converted_motions": converted,
        "max_joint_reconstruction_error_rad": max_joint_error,
        "failure": failure,
        "assembly_success": sim.succeeded,
        "final_pose": sim.goal_pose_metrics(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "generation.json").read_text())
    outcome = manifest.get("outcome")
    if outcome not in {"first_lift", FULL_REFERENCE_OUTCOME}:
        parser.error("Expected an unmerged first-lift or full-reference dataset")
    recorded = manifest["episodes"]
    stop = args.offset + args.episodes
    if args.offset < 0 or args.episodes < 1 or stop > len(recorded):
        parser.error("Requested episode range is outside the recording")

    case_results = []
    with np.load(args.labels, allow_pickle=False) as file, DiamondSim() as sim:
        labels = {key: file[key] for key in file.files}
        offsets = np.r_[0, np.cumsum([episode["steps"] for episode in recorded])]
        for index in range(args.offset, stop):
            episode = {**recorded[index]}
            episode.setdefault("domain", manifest.get("domain", "grid"))
            rows = np.flatnonzero(labels["episode_index"] == index)
            if (
                not len(rows)
                or labels["start"][rows[0]] != offsets[index]
                or labels["stop"][rows[-1]] != offsets[index + 1]
            ):
                raise ValueError(f"Motion spans do not match recorded episode {index}")
            reference = _replay(sim, episode, labels, rows, use_poses=False)
            poses = _replay(sim, episode, labels, rows, use_poses=True)
            case_results.append(
                {
                    "seed": episode["seed"],
                    "group": episode["group"],
                    "domain": episode["domain"],
                    "reference": reference,
                    "pose_moves": poses,
                }
            )
            metric = "supported_lift_step" if outcome == "first_lift" else "assembly_success"
            print(f"{episode['seed']} {episode['group']} {metric}: "
                  f"reference {reference[metric]}, pose moves {poses[metric]}", flush=True)

    report = {
        "reference_lifts": sum(
            case["reference"]["supported_lift_step"] > 0 for case in case_results
        ),
        "pose_move_lifts": sum(
            case["pose_moves"]["supported_lift_step"] > 0 for case in case_results
        ),
        "reference_assemblies": sum(case["reference"]["assembly_success"] for case in case_results),
        "pose_move_assemblies": sum(case["pose_moves"]["assembly_success"] for case in case_results),
        "outcome": outcome,
        "learned_policy_evaluated": False,
        "episodes": case_results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
