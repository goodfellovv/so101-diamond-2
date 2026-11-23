"""Check whether the offline expert can turn the known cube from an exact validation fixture."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from audit_native_drop_gate import _report_scalar
from collect_native_down_turn import _exact_replay, _teacher_plan
from native_held_release import _read_start, write_json
from pilot_turn_follow_through import EVENT, WITNESS_STEPS, _manifest, _TurnWindowRollout
from probe_native_causal_recovery import _restore_rollout

from so101_diamond.expert import ExpertFailure
from so101_diamond.held_turn_demo import _verify_end
from so101_diamond.recovery import _loose_rejection
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim


def _check(sim, manifest, episode):
    cube = episode["turn_cube"]
    report = {
        **{key: episode[key] for key in ("seed", "domain", "group", "arm_profile", "prefix_steps")},
        "turn_cube": cube,
        "identity_known": cube is not None,
        "occupied_slots": episode["occupied_slots"],
        "same_cube_stably_blue_up_within_window": None,
        "prior_staging_preserved_through_completion": None,
        "teacher_ticks": None,
    }
    try:
        if cube is not None and (type(cube) is not int or not 0 <= cube < CUBE_COUNT):
            raise ValueError("Invalid recorded turn cube")
        settled = episode["prior_staging_settled"]
        start = replace(_read_start(sim, manifest, episode), event=EVENT)
        occupied = {int(slot): body for slot, body in episode["occupied"].items()}
        if len(occupied) != start.staged_count or set(occupied) != set(start.occupied_slots):
            raise ValueError("Saved original staging mapping disagrees with slot metadata")
        sim.layout = SimpleNamespace(
            **{key: episode[key] for key in ("domain", "group", "arm_profile")}
        )
        rollout = _restore_rollout(
            sim,
            start,
            episode,
            occupied,
            WITNESS_STEPS,
            require_loose=False,
            rollout_type=partial(_TurnWindowRollout, turn_cube=cube),
        )
    except (OSError, KeyError, ValueError) as error:
        return report | {"status": "invalid_fixture", "reason": str(error)}
    report.update(
        exact_initial_restore=True,
        initial_turn_pose=rollout.initial_turn_pose,
        initial_loose_rejection=_loose_rejection(sim),
    )
    if cube is None:
        return report | {"status": "unknown_identity", "reason": "no_same_cube_identity"}
    if settled is not True:
        return report | {"status": "refused", "reason": "unsettled_prior_mapping"}
    witness = SimpleNamespace(start=start, cube=cube, occupied=occupied)
    try:
        plan = _teacher_plan(sim, witness)
    except ExpertFailure as error:
        return report | {
            "status": "refused",
            "reason": str(error),
            "prior_staging_preserved_through_completion": (
                False if str(error) == "staged_cube_disturbed" else None
            ),
        }
    ticks = len(plan.actions)
    report["teacher_ticks"] = ticks
    try:
        _exact_replay(sim, start, plan.actions, plan.terminal)
        if not _verify_end(sim, cube=cube, occupied=occupied):
            raise RuntimeError(
                "Exact teacher endpoint failed strict turn or prior staging verification"
            )
    except RuntimeError as error:
        return report | {"status": "invalid_replay", "reason": str(error)}
    return report | {
        "status": "feasible" if ticks <= WITNESS_STEPS else "over_budget",
        "reason": None if ticks <= WITNESS_STEPS else "teacher_exceeded_320_tick_window",
        "same_cube_stably_blue_up_within_window": ticks <= WITNESS_STEPS,
        "prior_staging_preserved_through_completion": True,
        "exact_teacher_replay": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows, seen = [], set()
    with DiamondSim() as sim:
        for fixture in args.fixtures:
            manifest, report = _manifest(fixture, "validation")
            for episode in report["episodes"]:
                if episode["seed"] in seen:
                    raise ValueError(f"Duplicate validation seed {episode['seed']}")
                seen.add(episode["seed"])
                rows.append(_check(sim, manifest, episode) | {"manifest": str(manifest)})
    write_json(
        args.report,
        {
            "objective": "offline_teacher_second_quarter_reachability",
            "split": "validation",
            "official_score_eligible": False,
            "window_ticks": WITNESS_STEPS,
            "required_stable_ticks": HOLD_STEPS,
            "windows": len(rows),
            "known_identity": sum(row["identity_known"] for row in rows),
            "status_counts": Counter(row["status"] for row in rows),
            "by_domain": {
                domain: Counter(row["status"] for row in rows if row["domain"] == domain)
                for domain in sorted({row["domain"] for row in rows})
            },
            "refusal_reasons": Counter(row["reason"] for row in rows if row["reason"] is not None),
            "episodes": rows,
        },
        default=_report_scalar,
    )


if __name__ == "__main__":
    main()
