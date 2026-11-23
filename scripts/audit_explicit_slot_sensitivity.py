"""Vary only the instructed staging slot on exact held observations."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from audit_first_held_command import fixture_rows
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json

from so101_diamond.held_placement_eval import MAX_STEPS
from so101_diamond.joint_history import JOINT_HISTORY, JointHistory
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_rollout import _predict_macro_outputs, decode_motion
from so101_diamond.motion_context import (
    DESIRED_STAGING_SLOT,
    MOTION_HISTORY,
    MOTION_OUTPUT_SIZE,
    QUERY_BOUNDARY_INDEX,
)
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW
from so101_diamond.sim import DiamondSim

PAIR_METRICS = (
    "xy_shift_mm",
    "goal_direction_shift_mm",
    "goal_response_ratio",
    "goal_direction_cosine",
    "yaw_shift_deg",
    "goal_yaw_error_deg",
)


def _wrap_deg(angle):
    return float((angle + 180) % 360 - 180)


def _decode(values, limits, boundaries):
    output = []
    within_prefix = True
    for command in values:
        boundary = bool(boundaries and command[QUERY_BOUNDARY_INDEX] > 0)
        decoded = {
            "before_predicted_refresh": within_prefix,
            "predicted_refresh_after": boundary,
        }
        try:
            motion = decode_motion(command[:MOTION_OUTPUT_SIZE], limits, MAX_STEPS, spatial=True)
        except ValueError:
            motion = None
        decoded["valid"] = motion is not None
        if motion is not None:
            xy = motion.position[:2]
            jaw = motion.frame[:2, 0]
            decoded.update(
                kind=type(motion).__name__,
                pinch_position_m=motion.position.tolist(),
                pinch_nearest_slot=int(np.linalg.norm(STAGING_CENTERS - xy, axis=1).argmin()),
                yaw_deg=float(np.rad2deg(np.arctan2(jaw[1], jaw[0])))
                if np.linalg.norm(jaw) > 1e-6
                else None,
            )
        output.append(decoded)
        within_prefix &= not boundary
    return output


def _compare(records, eligible, count):
    for first, second in combinations(range(CUBE_COUNT), 2):
        goal = STAGING_CENTERS[second] - STAGING_CENTERS[first]
        slot_spacing = float(np.linalg.norm(goal))
        for horizon in range(count):
            a, b = records[first][horizon], records[second][horizon]
            pair = {
                "slots": [first, second],
                "horizon": horizon + 1,
                "both_teacher_verified": first in eligible and second in eligible,
                "before_predicted_refresh": a["before_predicted_refresh"]
                and b["before_predicted_refresh"],
                "valid": a["valid"] and b["valid"],
            }
            if pair["valid"]:
                delta = np.asarray(b["pinch_position_m"][:2]) - a["pinch_position_m"][:2]
                norm = float(np.linalg.norm(delta))
                projection = float(delta @ goal / slot_spacing)
                pair.update(
                    xy_shift_mm=norm * 1000,
                    goal_direction_shift_mm=projection * 1000,
                    goal_response_ratio=projection / slot_spacing,
                    goal_direction_cosine=projection / norm if norm > 1e-9 else None,
                    kind_changed=a["kind"] != b["kind"],
                )
                if a["yaw_deg"] is not None and b["yaw_deg"] is not None:
                    yaw = _wrap_deg(b["yaw_deg"] - a["yaw_deg"])
                    target = np.rad2deg(GOAL_YAW[second] - GOAL_YAW[first])
                    pair.update(
                        yaw_shift_deg=abs(yaw),
                        goal_yaw_error_deg=abs(_wrap_deg(yaw - target)),
                    )
            yield pair


def _stats(pairs):
    available = [row for row in pairs if row["valid"]]
    result = {
        "pairs": len(pairs),
        "decoded_pairs": len(available),
        "xy_separation_under_1mm": sum(row["xy_shift_mm"] < 1 for row in available),
        "positive_goal_direction": sum(row["goal_direction_shift_mm"] > 0 for row in available),
    }
    for key in PAIR_METRICS:
        values = [row[key] for row in available if row.get(key) is not None]
        if values:
            p50, p90 = np.percentile(values, (50, 90)).tolist()
            result[key] = {"count": len(values), "p50": p50, "p90": p90}
    return result


def _reference(path, fixtures):
    report = json.loads(path.read_text())
    if (
        report.get("split") != "validation"
        or report.get("objective") != "held_placement_with_desired_slot"
    ):
        raise ValueError("Expected the matching exact held placement validation report")
    references = {
        (row["fixture"]["domain"], row["fixture"]["seed"]): row for row in report["episodes"]
    }
    if len(references) != len(report["episodes"]):
        raise ValueError("Duplicate identities in the held placement report")
    for _, fixture in fixtures:
        key = fixture["domain"], fixture["seed"]
        match = references.get(key)
        if match is None or match["fixture"] != fixture:
            raise ValueError(f"Mismatching reference fixture {key}")
        statuses = match["teacher_slots"]
        if sorted(item["slot"] for item in statuses) != list(range(CUBE_COUNT)):
            raise ValueError(f"Expected four labeled teacher outcomes at {key}")
    return references


def audit(checkpoints, fixtures, reference, count, device):
    import torch

    actors = {checkpoint: _load_act(checkpoint, device)[:2] for checkpoint in checkpoints}
    for policy, _ in actors.values():
        _check_policy(policy, count)
        if not policy.config.use_desired_staging_slot:
            raise ValueError("Expected explicit goal-conditioned spatial ACT checkpoints")
    episodes = {checkpoint: [] for checkpoint in checkpoints}
    with DiamondSim() as sim, torch.inference_mode():
        for manifest, row in fixtures:
            fixture, _ = _restore_fixture(sim, manifest, row)
            history = JointHistory()
            for state in fixture.start.joint_history:
                history.advance(state)
            observation = sim.observe() | {
                JOINT_HISTORY: history.observation(),
                MOTION_HISTORY: fixture.start.motion_prehistory.copy(),
            }
            labels = reference[row["domain"], row["seed"]]["teacher_slots"]
            verified = {item["slot"] for item in labels if item["outcome"] == "verified_release"}
            for checkpoint, (policy, preprocess) in actors.items():
                decoded = []
                for slot in range(CUBE_COUNT):
                    policy.reset()
                    instructed = observation | {DESIRED_STAGING_SLOT: np.asarray(slot, np.int64)}
                    commands, _, _ = _predict_macro_outputs(policy, preprocess, [instructed], count)
                    decoded.append(
                        _decode(commands[0], sim.limits, policy.config.use_learned_query_boundaries)
                    )
                episodes[checkpoint].append(
                    {
                        "domain": row["domain"],
                        "seed": row["seed"],
                        "staged_cubes": row["staged_cubes"],
                        "teacher_verified_slots": sorted(verified),
                        "commands_by_slot": decoded,
                        "pairs": list(_compare(decoded, verified, count)),
                    }
                )
    summaries = {}
    for checkpoint, cases in episodes.items():
        by_horizon = {}
        for horizon in range(1, count + 1):
            pairs = [p for case in cases for p in case["pairs"] if p["horizon"] == horizon]
            verified = [p for p in pairs if p["both_teacher_verified"]]
            by_horizon[str(horizon)] = {
                "all_slot_pairs": _stats(pairs),
                "both_teacher_verified": _stats(verified),
                "verified_before_predicted_refresh": _stats(
                    [p for p in verified if p["before_predicted_refresh"]]
                ),
            }
        summaries[checkpoint] = {"by_horizon": by_horizon, "episodes": cases}
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", nargs="+", type=Path)
    parser.add_argument("--reference-report", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, action="append")
    parser.add_argument("--motions", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Require a positive fixture limit")
    if len(set(args.checkpoint)) != len(args.checkpoint):
        parser.error("Use distinct checkpoints")
    fixtures = list(
        fixture_rows(
            args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
        )
    )[: args.limit]
    if not fixtures:
        parser.error("Supply exact held validation fixtures")
    reference = _reference(args.reference_report, fixtures)
    comparisons = audit(args.checkpoint, fixtures, reference, args.motions, args.device)
    write_json(
        args.report,
        {
            "objective": "held_placement_desired_slot_sensitivity",
            "official_score_eligible": False,
            "servo_commands_executed": False,
            "split": "validation",
            "reference_report": str(args.reference_report),
            "fixtures": len(fixtures),
            "initial_query_horizons": args.motions,
            "checkpoints": comparisons,
        },
    )
    print(json.dumps({key: result["by_horizon"] for key, result in comparisons.items()}, indent=2))


if __name__ == "__main__":
    main()
