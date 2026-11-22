"""Compare fixed and held-blue-up query cadences with the same assembly ACT."""

import argparse
import json
from pathlib import Path

from so101_diamond import macro_rollout
from so101_diamond.learning import seeds
from so101_diamond.sim import PLACEMENT_DOMAINS

PRIMARY_CADENCE = 6
HELD_CADENCE = 3
COMPRESSION_CADENCE = 3
MAX_HELD_JAW_RAD = 0.25
MIN_HELD_PINCH_Z_M = 0.045
MIN_BLUE_UP_PROBABILITY = 0.95
DEFAULT_CLASSIFIER = "/root/so101-diamond-held-orientation/outputs/held-orientation.safetensors"


def evaluate(args: argparse.Namespace) -> dict:
    predict_original = macro_rollout._predict_handoff
    adaptations = {}
    if not args.fixed_primary_cadence:
        from so101_diamond.held_orientation import HeldFace, load_held_orientation

        classify = load_held_orientation(args.held_orientation_checkpoint, args.device)

        def predict(rollout, observations, primary, specialist, primary_count, staged_count):
            commands = predict_original(
                rollout, observations, primary, specialist, primary_count, staged_count
            )
            if rollout.staged_cadence_step is not None:
                return commands
            observation = observations[0]
            jaw = float(observation["observation.state"][-1])
            if not jaw <= MAX_HELD_JAW_RAD:
                return commands
            pinch_z = float(rollout._read_pinch(rollout.staged_handoff_kinematics)[2])
            if not pinch_z >= MIN_HELD_PINCH_Z_M:
                return commands
            up_probability = float(classify(observation)[HeldFace.UP])
            if not MIN_BLUE_UP_PROBABILITY <= up_probability <= 1:
                return commands
            stats = adaptations.setdefault(
                rollout.seed, {"queries": 0, "first_step": rollout.steps}
            )
            stats["queries"] += 1
            return commands[:, :HELD_CADENCE]

        macro_rollout._predict_handoff = predict
    try:
        report = macro_rollout.evaluate_macro(
            args.checkpoint,
            args.device,
            "mixed",
            seeds("validation", args.seed_offset, args.episodes),
            args.max_steps,
            batch_size=1,
            domain=args.domain,
            motions_per_query=PRIMARY_CADENCE,
            staged_motions_per_query=COMPRESSION_CADENCE,
            staged_checkpoint=args.staged_checkpoint,
            staged_yaw_tolerance_deg=30,
            staged_release_gate="required",
            recover_gripper=True,
            recover_upward_line=True,
        )
    finally:
        macro_rollout._predict_handoff = predict_original

    for episode in report["episodes"]:
        counts = adaptations.get(episode["seed"], {"queries": 0, "first_step": None})
        episode["held_cadence_queries"] = counts["queries"]
        episode["held_cadence_first_step"] = counts["first_step"]
    report["held_cadence"] = {
        "enabled": not args.fixed_primary_cadence,
        "classifier_checkpoint": args.held_orientation_checkpoint,
        "motions_per_query": HELD_CADENCE,
        "max_jaw_rad": MAX_HELD_JAW_RAD,
        "min_pinch_z_m": MIN_HELD_PINCH_Z_M,
        "min_blue_up_probability": MIN_BLUE_UP_PROBABILITY,
        "queries": sum(episode["held_cadence_queries"] for episode in report["episodes"]),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--staged-checkpoint", required=True)
    parser.add_argument("--held-orientation-checkpoint", default=DEFAULT_CLASSIFIER)
    parser.add_argument("--fixed-primary-cadence", action="store_true")
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--seed-offset", type=int, default=520)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("domain", "overall", "held_cadence")}))


if __name__ == "__main__":
    main()
