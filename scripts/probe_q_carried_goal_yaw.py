"""Compare the same Q held policy with and without a frozen RGB+joint yaw correction."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_first_held_command import fixture_rows
from collect_native_midpoint import CADENCE
from held_carried_goal_yaw import (
    HELD_CONFIDENCE,
    MIN_UP_ALIGNMENT,
    ORIENTATION_CONFIDENCE,
    STAGING_RADIUS_M,
    FrozenGoalYaw,
    load_estimator,
)
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json
from probe_explicit_held_slot import _rollout

from so101_diamond.held_orientation import STATE
from so101_diamond.held_placement_eval import MAX_STEPS
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_rollout import decode_motion
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.sim import HOLD_STEPS, DiamondSim

MAX_CLOSED_JAW_RAD = 0.25


def _intended_slot(commands, limits, remaining, measured_jaw, command_jaw):
    if len(commands) < 2:
        return {"status": "missing_commands", "intended_slot": None}
    if not all(
        np.isfinite(jaw) and jaw <= MAX_CLOSED_JAW_RAD for jaw in (measured_jaw, command_jaw)
    ):
        return {"status": "start_not_closed", "intended_slot": None}
    checks = []
    compatible = np.ones(len(STAGING_CENTERS), dtype=bool)
    jaw = command_jaw
    for command in commands[:2]:
        try:
            motion = decode_motion(command[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True)
        except ValueError:
            return {"status": "invalid_command", "intended_slot": None, "commands": checks}
        if isinstance(motion, PoseMove):
            jaw = motion.gripper
        distances = np.linalg.norm(STAGING_CENTERS - motion.position[:2], axis=1)
        near = distances <= STAGING_RADIUS_M
        compatible &= near
        checks.append(
            {
                "kind": type(motion).__name__,
                "xy_m": motion.position[:2].tolist(),
                "near_slots": np.flatnonzero(near).tolist(),
                "upright_alignment": float(motion.frame[2, 2]),
                "jaw_rad": float(jaw),
            }
        )
        if motion.frame[2, 2] < MIN_UP_ALIGNMENT or jaw > MAX_CLOSED_JAW_RAD:
            return {
                "status": "command_not_upright_closed",
                "intended_slot": None,
                "commands": checks,
            }
    choices = np.flatnonzero(compatible)
    slot = int(choices[0]) if len(choices) == 1 else None
    return {
        "status": "planned" if slot is not None else "no_unique_common_slot",
        "intended_slot": slot,
        "commands": checks,
    }


def _fixture_trial(sim, manifest, row, actor, settings, estimate):
    fixture, probe = _restore_fixture(sim, manifest, row)
    plan, optical, heading, initial = None, None, None, None

    def inspect(observation, commands, limits, remaining, command_jaw):
        nonlocal plan, optical, heading, initial
        initial = commands[:2].copy()
        plan = _intended_slot(commands, limits, remaining, observation[STATE][-1], command_jaw)
        if plan["intended_slot"] is not None:
            heading, optical = estimate(observation)
        return None

    before = _rollout(sim, fixture, probe, row, actor, settings, first_query=inspect)
    slot = plan["intended_slot"]
    correction = FrozenGoalYaw(heading, slot) if heading is not None else None

    def adjust(_observation, commands, _limits, _remaining, _command_jaw):
        if not np.array_equal(initial, commands[:2], equal_nan=True):
            raise RuntimeError(f"Initial raw Q commands differ for paired seed {row['seed']}")
        return correction

    after = (
        _rollout(sim, fixture, probe, row, actor, settings, first_query=adjust)
        if correction is not None
        else before
    )
    return {
        "fixture": row,
        "manifest": str(manifest),
        "plan": plan,
        "carried_goal_yaw": optical,
        "modified_commands": correction.modified_commands if correction is not None else 0,
        "baseline": before,
        "candidate": after,
    }


def _compare(rows, success):
    pairs = [(success(row, row["baseline"]), success(row, row["candidate"])) for row in rows]
    return {
        "fixtures": len(pairs),
        "baseline": sum(before for before, _ in pairs),
        "candidate": sum(after for _, after in pairs),
        "gains": sum(after and not before for before, after in pairs),
        "losses": sum(before and not after for before, after in pairs),
    }


def _summary(rows):
    planned = [row for row in rows if row["plan"]["intended_slot"] is not None]
    active = [row for row in planned if row["carried_goal_yaw"]["status"] == "active"]

    def intended(row, outcome):
        return (
            outcome["any_verified_release"]
            and outcome["prior_staging_retained"]
            and outcome["released_slot"] == row["plan"]["intended_slot"]
        )

    return {
        "planned_fixtures": len(planned),
        "active_fixtures": len(active),
        "abstained_fixtures": len(rows) - len(active),
        "plan_status": dict(Counter(row["plan"]["status"] for row in rows)),
        "optical_status": dict(Counter(row["carried_goal_yaw"]["status"] for row in planned)),
        "modified_fixtures": sum(row["modified_commands"] > 0 for row in rows),
        "modified_commands": sum(row["modified_commands"] for row in rows),
        "any_release": _compare(rows, lambda _, outcome: outcome["any_verified_release"]),
        "intended_release": _compare(planned, intended),
        "intended_release_when_active": _compare(active, intended),
        "retained_staging": _compare(rows, lambda _, outcome: outcome["prior_staging_retained"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q", type=Path, help="unconditioned spatial Q checkpoint")
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--carried-goal-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Choose an unused report path and a positive fixture limit")
    fixtures = list(
        fixture_rows(
            args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
        )
    )[: args.limit]
    if not fixtures:
        parser.error("Supply exact independent first-held fixtures")
    settings = SimpleNamespace(
        max_steps=MAX_STEPS,
        motions_per_query=CADENCE["primary"],
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    actor = _load_act(str(args.q), args.device)[:2]
    _check_policy(actor[0], settings.motions_per_query)
    if actor[0].config.use_desired_staging_slot:
        parser.error("Q must predict without a desired slot input")
    estimate = load_estimator(args.carried_goal_yaw_checkpoint, args.device)
    rows = []
    with DiamondSim() as sim, torch.inference_mode():
        for manifest, row in fixtures:
            case = _fixture_trial(sim, manifest, row, actor, settings, estimate)
            rows.append(case)
            print(
                row["domain"],
                row["seed"],
                case["plan"]["status"],
                case["modified_commands"],
                flush=True,
            )
    write_json(
        args.report,
        {
            "objective": "held_q_carried_goal_yaw",
            "official_score_eligible": False,
            "split": "validation",
            "q": str(args.q.resolve()),
            "carried_goal_yaw_checkpoint": str(args.carried_goal_yaw_checkpoint.resolve()),
            "held_confidence": HELD_CONFIDENCE,
            "orientation_confidence": ORIENTATION_CONFIDENCE,
            "upright_alignment": MIN_UP_ALIGNMENT,
            "staging_radius_m": STAGING_RADIUS_M,
            "max_closed_jaw_rad": MAX_CLOSED_JAW_RAD,
            "rollout_settings": vars(settings),
            "release_hold_ticks": HOLD_STEPS,
            "overall": _summary(rows),
            "by_staged_count": {
                str(count): _summary(
                    [row for row in rows if row["fixture"]["staged_cubes"] == count]
                )
                for count in sorted({row["fixture"]["staged_cubes"] for row in rows})
            },
            "episodes": rows,
        },
    )


if __name__ == "__main__":
    main()
