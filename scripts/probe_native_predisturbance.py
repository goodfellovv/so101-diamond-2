"""Pair learned next-slot continuations at exact on-policy Q pre-disturbance queries."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_native_next_slot_disturbance import (
    CADENCE,
    MAX_STEPS,
    MIN_JAW_RAD,
    MIN_PINCH_Z_M,
    _Watch,
)
from native_held_release import _check_policy, write_json
from probe_held_query import CONTROL_RECEIPT_ENCODING, ControlDigest
from probe_native_seating_repair import _cohort
from probe_raw_act_seating_repair import _paired_counts, assay, run_trial

from so101_diamond.learning import _load_act
from so101_diamond.macro_rollout import _validate_staged_policy
from so101_diamond.recovery import _integration
from so101_diamond.sim import HOLD_STEPS, DiamondSim

CONTINUATION_STEPS = 520


def _goal(vacancies, openings, initial_tick):
    if len(vacancies) == 1:
        return {"slot": vacancies[0], "source": "only_original_vacancy", "opening_tick": None}
    for opening in openings:
        target = opening["target"]
        if (
            opening["opening_tick"] > initial_tick
            and target["region"] == "staging"
            and target["slot"] in vacancies
        ):
            return {
                "slot": target["slot"],
                "source": "recorded_native_issued_staging_open",
                "opening_tick": opening["opening_tick"],
            }
    return None


def _trial(sim, row, query, bodies, slot, staged, actor, limit, *, explicit, watch=None, tape=None):
    controls = ControlDigest()
    witness_match = None
    first_mismatch = None

    def observe(rollout):
        nonlocal first_mismatch, witness_match
        controls.observe(rollout)
        if tape is None or rollout.steps > len(tape):
            return
        expected = tape[rollout.steps - 1]
        issued = np.asarray(rollout.last_command, dtype="<f8")
        if first_mismatch is None and issued.tobytes() != expected.tobytes():
            first_mismatch = rollout.steps
        if rollout.steps == len(tape):
            witness_match = (
                first_mismatch is None
                and rollout.disturb_tick == rollout.steps
                and _integration(sim).tobytes() == watch.terminal.tobytes()
                and sim._hold == watch.goal_hold
            )

    result = run_trial(
        sim,
        row,
        query.start,
        query.rgb,
        bodies,
        slot,
        staged,
        actor,
        CADENCE,
        explicit=explicit,
        limit=limit,
        target_name="loose_cube",
        step_observer=observe,
    )
    stable = result["first_strict_intended_slot_hold_tick"] is not None
    result |= controls.receipt(result) | {
        "strict_intended_seat": stable,
        "strict_intended_seat_and_prior_retained_to_horizon": (
            stable and result["prior_staging_retained_to_horizon"]
        ),
    }
    if tape is not None:
        result |= {
            "reproduced_discovery_witness": witness_match is True,
            "first_reference_control_mismatch_tick": first_mismatch,
        }
    return result


def _evaluate(sim, row, start, rgb, staged, bodies, vacancies, *, actors, openings, limit):
    goal = _goal(vacancies, openings[row["seed"]], start.step)
    watch = _Watch(start, staged, rgb)
    prefix = run_trial(
        sim,
        row,
        start,
        rgb,
        bodies,
        None,
        staged,
        actors["q"],
        CADENCE,
        explicit=False,
        limit=MAX_STEPS,
        target_name="loose_cube",
        step_observer=watch.observe,
        stop_before_query=watch.before_query,
    )
    event, query = watch.event, watch.latest
    result = {
        "requested_goal": goal,
        "loose_cubes_at_start": bodies,
        "vacant_slots_at_start": vacancies,
        "q_search": prefix | watch.controls.receipt(prefix),
        "first_prior_violation": event,
        "last_clean_regular_query": query.receipt if query is not None else None,
        "rejected_queries": dict(watch.denied),
    }
    if event is None:
        return result | {"predisturbance_admission": "q_no_prior_violation"}
    first_seat = prefix["first_strict_intended_slot_hold_tick"]
    if first_seat is not None and first_seat <= event["tick"]:
        return result | {"predisturbance_admission": "q_advanced_before_violation"}
    if query is None:
        return result | {"predisturbance_admission": "no_later_distinct_clean_query"}
    if goal is None:
        return result | {"predisturbance_admission": "no_recorded_vacant_goal"}
    tape, witness = watch.verify(sim, query)
    result["witness"] = witness | {"start_tick": query.tick, "violation_tick": event["tick"]}
    if len(tape) > limit:
        return result | {"predisturbance_admission": "witness_beyond_continuation_horizon"}
    result["q"] = _trial(
        sim,
        row,
        query,
        bodies,
        goal["slot"],
        staged,
        actors["q"],
        limit,
        explicit=False,
        watch=watch,
        tape=tape,
    )
    if not result["q"]["reproduced_discovery_witness"]:
        return result | {"predisturbance_admission": "q_witness_reproduction_failed"}
    result["explicit"] = _trial(
        sim,
        row,
        query,
        bodies,
        goal["slot"],
        staged,
        actors["explicit"],
        limit,
        explicit=True,
    )
    return result | {"predisturbance_admission": "paired"}


def _summary(rows):
    eligible = [row for row in rows if row["admission"] == "eligible_native_clear"]
    paired = [row for row in eligible if row["predisturbance_admission"] == "paired"]
    return {
        "native_frame_admissions": dict(Counter(row["admission"] for row in rows)),
        "eligible_native_starts": len(eligible),
        "eligible_seed_families": len({row["seed"] for row in eligible}),
        "predisturbance_admissions": dict(
            Counter(row["predisturbance_admission"] for row in eligible)
        ),
        "first_violation_reasons": dict(
            Counter(
                reason
                for row in eligible
                for component in (row["first_prior_violation"] or {}).get("components", ())
                for reason in component["reasons"]
            )
        ),
        "paired_trials": len(paired),
        "paired_seed_families": len({row["seed"] for row in paired}),
        **{
            metric: _paired_counts([(row["q"][metric], row["explicit"][metric]) for row in paired])
            for metric in (
                "strict_intended_seat",
                "prior_staging_retained_to_horizon",
                "strict_intended_seat_and_prior_retained_to_horizon",
            )
        },
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort", type=Path, nargs=2, action="append", required=True, metavar=("CAPTURE", "SCORE")
    )
    parser.add_argument("--q", type=Path, required=True)
    parser.add_argument("--explicit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--staged-counts", type=int, nargs="+", choices=(1, 2, 3), default=(1, 2, 3)
    )
    parser.add_argument("--continuation-steps", type=int, default=CONTINUATION_STEPS)
    args = parser.parse_args()
    if args.report.exists() or not 1 <= args.continuation_steps <= MAX_STEPS:
        parser.error("Use an unused report path and 1–800 continuation steps")
    checkpoints = {"q": args.q, "explicit": args.explicit}
    actors = {role: _load_act(str(path), args.device)[:2] for role, path in checkpoints.items()}
    for role, (policy, _) in actors.items():
        _check_policy(policy, CADENCE)
        if getattr(policy.config, "use_desired_staging_slot", False) != (role == "explicit"):
            parser.error(f"{role} checkpoint has incompatible desired-slot conditioning")
    _validate_staged_policy(actors["q"][0], actors["explicit"][0], label="explicit")

    seeds, sources, rows = set(), [], []
    counts = sorted(set(args.staged_counts))
    with DiamondSim() as sim, torch.inference_mode():
        for capture, score in args.cohort:
            manifest, score = (capture / "generation.json").resolve(), score.resolve()
            cases = _cohort(manifest, score, seeds, split="validation")
            openings = defaultdict(list)
            for case in cases:
                openings[case["seed"]].append(case)
            evaluate = partial(
                _evaluate, sim, actors=actors, openings=openings, limit=args.continuation_steps
            )
            for count in counts:
                rows.extend(
                    item | {"initial_staged_count": count}
                    for item in assay(
                        sim,
                        manifest,
                        cases,
                        actors,
                        {"q": CADENCE, "explicit": CADENCE},
                        staged_count=count,
                        evaluate_advance=evaluate,
                    )
                )
            sources.append(
                {
                    "capture": str(manifest),
                    "capture_sha256": sha256(manifest.read_bytes()).hexdigest(),
                    "score": str(score),
                    "score_sha256": sha256(score.read_bytes()).hexdigest(),
                }
            )
    write_json(
        args.report,
        {
            "objective": "on_policy_q_predisturbance_next_slot_holdout_pair",
            "split": "validation",
            "official_score_eligible": False,
            "checkpoints": {role: str(path.resolve()) for role, path in checkpoints.items()},
            "sources": sources,
            "requested_seed_families": len(seeds),
            "cadence": CADENCE,
            "q_search_servo_cap": MAX_STEPS,
            "query_clearance": {"jaw_rad": MIN_JAW_RAD, "pinch_z_m": MIN_PINCH_Z_M},
            "continuation_servo_cap": args.continuation_steps,
            "required_strict_stable_ticks": HOLD_STEPS,
            "control_receipt_encoding": CONTROL_RECEIPT_ENCODING,
            "goal_selection": "first recorded native issued staging open after initial clear in an "
            "original vacancy, or the only original vacancy",
            "overall": _summary(rows),
            "by_initial_staged_count": {
                str(count): _summary([row for row in rows if row["initial_staged_count"] == count])
                for count in counts
            },
            "by_domain": {
                domain: _summary([row for row in rows if row["domain"] == domain])
                for domain in sorted({row["domain"] for row in rows})
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
