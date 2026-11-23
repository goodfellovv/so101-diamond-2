"""Score instructed ACT placement on every verified goal of exact held validation starts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_first_held_command import fixture_rows
from collect_held_slot_feasibility import all_slots
from collect_native_midpoint import CADENCE
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json

from so101_diamond.held_placement_eval import MAX_STEPS, _rate, _run_case
from so101_diamond.joint_history import JointHistory
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.motion_context import DESIRED_STAGING_SLOT
from so101_diamond.recovery import _integration, _restore
from so101_diamond.sim import HOLD_STEPS, DiamondSim


def _rollout(
    sim, fixture, probe, row, actor, args, *,
    desired_slot=None, motion_adjustment=None, first_query=None,
):
    start = fixture.start
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError(f"Inexact placement restore at seed {row['seed']}")
    history = JointHistory()
    for measurement in start.joint_history:
        history.advance(measurement)
    prefix = SimpleNamespace(
        sim=sim,
        history=history,
        motion_prehistory=lambda _: start.motion_prehistory,
        _staged=probe._staged,
    )
    result = _run_case(
        *actor,
        prefix,
        fixture.cube,
        fixture.occupied,
        row["seed"],
        row["group"],
        args,
        desired_slot=desired_slot,
        motion_adjustment=motion_adjustment,
        first_query=first_query,
    )
    return result | {
        "any_verified_release": result["success"],
        "prior_staging_retained": not result["disturbed_staged_cube"],
    }


def _evaluate_fixture(sim, manifest, row, baseline, conditioned, args, estimate_yaw=None):
    fixture, probe = _restore_fixture(sim, manifest, row)
    relative_heading, yaw_report = None, None
    if estimate_yaw is not None:
        from held_carried_goal_yaw import FrozenGoalYaw

        relative_heading, yaw_report = estimate_yaw(sim.observe())
    slot_status, teacher_outcomes = all_slots(sim, fixture, probe)
    control = _rollout(sim, fixture, probe, row, baseline, args)
    goals = []
    for slot in np.flatnonzero(slot_status == 1).tolist():
        result = _rollout(sim, fixture, probe, row, conditioned, args, desired_slot=slot)
        yaw_trial = {}
        if yaw_report is not None:
            control_matched = result["any_verified_release"] and result["released_slot"] == slot
            yaw_trial["yaw_control"] = result | {"success": control_matched}
            adjustment = None
            if relative_heading is not None:
                adjustment = FrozenGoalYaw(relative_heading, slot)
                result = _rollout(
                    sim, fixture, probe, row, conditioned, args,
                    desired_slot=slot, motion_adjustment=adjustment,
                )
            yaw_trial["yaw_modified_commands"] = adjustment.modified_commands if adjustment else 0
        matched = result["any_verified_release"] and result["released_slot"] == slot
        goals.append(
            {
                "desired_slot": slot,
                "baseline_matched_goal": control["any_verified_release"]
                and control["released_slot"] == slot,
                "conditioned_matched_goal": matched,
                "conditioned": result | {"success": matched},
                **yaw_trial,
            }
        )
    return {
        "fixture": row,
        "manifest": str(manifest),
        "teacher_slots": teacher_outcomes,
        "baseline": control,
        "goals": goals,
        **({"carried_goal_yaw": yaw_report} if yaw_report is not None else {}),
    }


def _goal_totals(goals):
    hits = sum(goal["conditioned_matched_goal"] for goal in goals)
    return {
        "trials": len(goals),
        "conditioned_matches": hits,
        "conditioned_match_rate": hits / len(goals) if goals else None,
        "conditioned_any_releases": sum(
            goal["conditioned"]["any_verified_release"] for goal in goals
        ),
        "conditioned_prior_staging_retained": sum(
            goal["conditioned"]["prior_staging_retained"] for goal in goals
        ),
        "baseline_hindsight_matches": sum(goal["baseline_matched_goal"] for goal in goals),
        "gains": sum(
            goal["conditioned_matched_goal"] and not goal["baseline_matched_goal"] for goal in goals
        ),
        "losses": sum(
            goal["baseline_matched_goal"] and not goal["conditioned_matched_goal"] for goal in goals
        ),
    }


def _summarize(cases):
    goals = [goal for case in cases for goal in case["goals"]]
    multi = [case["goals"] for case in cases if len(case["goals"]) >= 2]
    summary = {
        "fixtures": len(cases),
        "fixtures_with_verified_goals": sum(bool(case["goals"]) for case in cases),
        "baseline_free_release": _rate([case["baseline"] for case in cases])
        | {
            "prior_staging_retained": sum(
                case["baseline"]["prior_staging_retained"] for case in cases
            )
        },
        "goals": _goal_totals(goals),
        "multi_goal": {
            "fixtures_offering_at_least_two": len(multi),
            "fixtures_with_at_least_two_correct_placements": sum(
                sum(goal["conditioned_matched_goal"] for goal in case) >= 2 for case in multi
            ),
            "fixtures_with_all_goals_correct": sum(
                all(goal["conditioned_matched_goal"] for goal in case) for case in multi
            ),
            **_goal_totals([goal for case in multi for goal in case]),
        },
    }
    if cases and "carried_goal_yaw" in cases[0]:
        summary["carried_goal_yaw"] = _yaw_totals(cases, goals)
    return summary


def _yaw_totals(cases, goals):
    statuses = Counter(case["carried_goal_yaw"]["status"] for case in cases)
    return {
        "fixture_statuses": dict(statuses),
        "active_fixtures": statuses["active"],
        "abstained_fixtures": len(cases) - statuses["active"],
        "active_goals": sum(
            len(case["goals"]) for case in cases if case["carried_goal_yaw"]["status"] == "active"
        ),
        "goals_with_modified_commands": sum(goal["yaw_modified_commands"] > 0 for goal in goals),
        "modified_commands": sum(goal["yaw_modified_commands"] for goal in goals),
        "control_matches": sum(goal["yaw_control"]["success"] for goal in goals),
        "candidate_matches": sum(goal["conditioned_matched_goal"] for goal in goals),
        "gains": sum(
            goal["conditioned_matched_goal"] and not goal["yaw_control"]["success"]
            for goal in goals
        ),
        "losses": sum(
            goal["yaw_control"]["success"] and not goal["conditioned_matched_goal"]
            for goal in goals
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="free, unconditioned Q checkpoint")
    parser.add_argument("conditioned", help="desired-slot ACT checkpoint")
    parser.add_argument("fixtures", nargs="+", type=Path)
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, help="cap validation fixtures for a smoke test")
    parser.add_argument("--carried-goal-yaw-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    parser.set_defaults(
        motions_per_query=CADENCE["primary"],
        max_steps=MAX_STEPS,
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Require a positive fixture limit")
    fixtures = list(
        fixture_rows(
            args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
        )
    )[: args.limit]
    if not fixtures:
        parser.error("Supply independent first-held validation fixtures")

    import torch

    baseline = _load_act(args.baseline, args.device)[:2]
    conditioned = _load_act(args.conditioned, args.device)[:2]
    _check_policy(baseline[0], args.motions_per_query)
    _check_policy(conditioned[0], args.motions_per_query)
    if (
        baseline[0].config.use_desired_staging_slot
        or not conditioned[0].config.use_desired_staging_slot
    ):
        parser.error("Expected an unconditioned baseline and a desired-slot candidate")

    estimate_yaw = None
    yaw_settings = {}
    if args.carried_goal_yaw_checkpoint is not None:
        from held_carried_goal_yaw import (
            HELD_CONFIDENCE,
            MIN_UP_ALIGNMENT,
            ORIENTATION_CONFIDENCE,
            STAGING_RADIUS_M,
            load_estimator,
        )

        estimate_yaw = load_estimator(args.carried_goal_yaw_checkpoint, args.device)
        yaw_settings["carried_goal_yaw_settings"] = {
            "checkpoint": str(args.carried_goal_yaw_checkpoint),
            "held_confidence": HELD_CONFIDENCE,
            "orientation_confidence": ORIENTATION_CONFIDENCE,
            "upright_alignment": MIN_UP_ALIGNMENT,
            "staging_radius_m": STAGING_RADIUS_M,
        }

    episodes, strata = [], defaultdict(list)
    with DiamondSim() as sim, torch.inference_mode():
        for manifest, row in fixtures:
            case = _evaluate_fixture(sim, manifest, row, baseline, conditioned, args, estimate_yaw)
            episodes.append(case)
            strata[f"{row['domain']}/{row['staged_cubes']}"].append(case)
            print(
                row["domain"],
                row["seed"],
                len(case["goals"]),
                sum(goal["conditioned_matched_goal"] for goal in case["goals"]),
                flush=True,
            )
    write_json(
        args.report,
        {
            "objective": "held_placement_with_desired_slot",
            "official_score_eligible": False,
            "split": "validation",
            "checkpoints": {"baseline": args.baseline, "conditioned": args.conditioned},
            "desired_slot_observation": DESIRED_STAGING_SLOT,
            "motions_per_query": args.motions_per_query,
            "max_steps": args.max_steps,
            "release_hold_ticks": HOLD_STEPS,
            **yaw_settings,
            "overall": _summarize(episodes),
            "strata": {name: _summarize(cases) for name, cases in strata.items()},
            "episodes": episodes,
        },
    )


if __name__ == "__main__":
    main()
