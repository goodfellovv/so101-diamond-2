"""Compare full strict ACT assembly continuations from exact native three-staged holds."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_first_held_command import fixture_rows
from collect_native_midpoint import CADENCE, PREFIX_STEPS
from native_held_release import EVENT, _check_policy, _load_actors, _restore_fixture, write_json
from probe_mid_dagger import _scores

from so101_diamond.held_placement_eval import _PlacementScore
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_rollout import (
    _MacroRollout,
    _predict_assembly_handoff,
    _validate_staged_policy,
)
from so101_diamond.placement_routing import AssemblyRecoveryRouting, LateAssemblyRouting
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, MAX_SEAM, DiamondSim


class _StageThreeRollout(_MacroRollout):
    verified_release_step = None
    disturbance_step = None

    def _step_success(self, assembly_succeeded):
        if (
            self.staged_cadence_step is None
            and self.verified_release_step is None
            and self.disturbance_step is None
        ):
            if self.placement_score.observe():
                self.verified_release_step = self.steps
            elif self.placement_score.disturbed:
                self.disturbance_step = self.steps
        return super()._step_success(assembly_succeeded)


def _run(sim, fixture, probe, row, actors, limit):
    start = fixture.start
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration):
        raise RuntimeError(f"Inexact continuation restore on seed {row['seed']}")
    primary = actors["primary"]
    config = primary[0].config
    rollout = _StageThreeRollout(
        sim,
        row["seed"],
        row["group"],
        limit,
        config.use_joint_history,
        "assembly",
        config.use_motion_history,
        spatial=True,
        recover_gripper=True,
        learned_query_boundaries=config.use_learned_query_boundaries,
        recover_upward_line=True,
        staged_yaw_tolerance_deg=30,
        staged_release_gate="required",
    )
    rollout.placement_score = _PlacementScore(probe, fixture.cube, fixture.occupied)
    rollout.assembly_recovery_routing = early = AssemblyRecoveryRouting(
        stall_before_first_stage=True
    )
    rollout.late_assembly_routing = late = LateAssemblyRouting()
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    assert rollout.history is not None and rollout.motion_history is not None
    rollout.history.reset(start.joint_history[0])
    for sample in start.joint_history[1:]:
        rollout.history.advance(sample)
    rollout.motion_history.records[:] = start.motion_prehistory
    rollout._sample_progress()
    for policy, _ in actors.values():
        policy.reset()
    first_late_state = None
    while True:
        commands = _predict_assembly_handoff(
            rollout,
            [rollout.observe()],
            primary,
            None,
            CADENCE["primary"],
            CADENCE["late"],
            staged=actors["staged"],
            staged_motions_per_query=CADENCE["staged"],
            assembly_recovery=actors["early"],
            assembly_recovery_motions_per_query=CADENCE["early"],
            late_assembly=actors["late"],
            late_assembly_motions_per_query=CADENCE["late"],
        )
        if first_late_state is None and late.started_at is not None:
            first_late_state = sha256(_integration(sim).tobytes()).hexdigest()
        if (result := rollout.run_predictions(commands[0])) is not None:
            return result | {
                **early.report(rollout.steps),
                **late.report(rollout.steps),
                "first_late_state_sha256": first_late_state,
                "staged_cadence_step": rollout.staged_cadence_step,
                "staged_handoff": rollout.staged_handoff,
                "verified_final_release_before_compression_step": rollout.verified_release_step,
                "initial_staging_disturbance_before_release_or_compression_step": (
                    rollout.disturbance_step
                ),
            }


def _summarize(episodes):
    scores = _scores(episodes)
    for role, score in scores.items():
        rows = [episode[role] for episode in episodes]
        score.update(
            episodes_with_late_handoff=sum(row["late_assembly_handoffs"] > 0 for row in rows),
            episodes_with_compression=sum(row["staged_cadence_step"] is not None for row in rows),
            verified_final_releases_before_compression=sum(
                row["verified_final_release_before_compression_step"] is not None for row in rows
            ),
            initial_staging_disturbances=sum(
                row["initial_staging_disturbance_before_release_or_compression_step"] is not None
                for row in rows
            ),
        )
    return scores | dict(
        gains=sum(
            row["candidate"]["success"] and not row["baseline"]["success"] for row in episodes
        ),
        losses=sum(
            row["baseline"]["success"] and not row["candidate"]["success"] for row in episodes
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle", type=Path, help="published B1 bundle containing q and specialists"
    )
    parser.add_argument("fixtures", nargs="+", type=Path)
    replacement = parser.add_mutually_exclusive_group(required=True)
    replacement.add_argument("--candidate-late", help="replace only B1 final-correction")
    replacement.add_argument("--candidate-primary", help="replace only Q on these held starts")
    parser.add_argument("--split", choices=("validation", "train"), default="validation")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--max-steps", type=int, default=PREFIX_STEPS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("Require a positive continuation limit")
    cases = list(
        fixture_rows(
            args.fixtures,
            EVENT,
            seeds(args.split, 0, SPLIT_SIZE),
            args.allow_incomplete_fixtures,
            split=args.split,
        )
    )
    if not cases or any(row["staged_cubes"] != CUBE_COUNT - 1 for _, row in cases):
        parser.error("Supply native first-held fixtures with exactly three staged cubes")

    import torch

    bundle = args.bundle.resolve()
    actors = _load_actors(bundle, str(bundle / "q"), args.device)
    changed = "late" if args.candidate_late is not None else "primary"
    checkpoint = args.candidate_late or args.candidate_primary
    policy, preprocess, _ = _load_act(checkpoint, args.device)
    _check_policy(policy, CADENCE[changed])
    _validate_staged_policy(actors["primary"][0], policy, label=f"candidate {changed}")
    candidate = actors | {changed: (policy, preprocess)}
    rows, domains, cohorts = [], defaultdict(list), defaultdict(list)
    with DiamondSim() as sim, torch.inference_mode():
        for manifest, row in cases:
            fixture, probe = _restore_fixture(sim, manifest, row)
            limit = min(args.max_steps, PREFIX_STEPS - fixture.start.step)
            if limit < 1:
                raise ValueError(f"No full B1 time remaining on seed {row['seed']}")
            episode = dict(
                fixture=row,
                manifest=str(manifest),
                continuation_limit=limit,
                baseline=_run(sim, fixture, probe, row, actors, limit),
                candidate=_run(sim, fixture, probe, row, candidate, limit),
            )
            if changed == "late" and (
                episode["baseline"]["first_late_state_sha256"]
                != episode["candidate"]["first_late_state_sha256"]
            ):
                raise RuntimeError(f"Paired first late handoffs differ on seed {row['seed']}")
            rows.append(episode)
            domains[row["domain"]].append(episode)
            cohorts[row.get("release_regression", {}).get("outcome", "unfiltered")].append(episode)
            print(
                row["domain"],
                row["seed"],
                episode["baseline"]["success"],
                episode["candidate"]["success"],
                flush=True,
            )
    write_json(
        args.report,
        dict(
            objective="assembly_from_native_stage_three_hold",
            official_score_eligible=False,
            split=args.split,
            baseline_bundle=str(bundle),
            candidate_actor=changed,
            candidate_checkpoint=checkpoint,
            cadence=CADENCE,
            max_total_steps=PREFIX_STEPS,
            max_continuation_steps=args.max_steps,
            staged_release_gate="required",
            max_goal_seam_m=MAX_SEAM,
            goal_hold_ticks=HOLD_STEPS,
            query_and_routing_restart_at_snapshot=True,
            overall=_summarize(rows),
            by_domain={key: _summarize(cases) for key, cases in domains.items()},
            by_regression={key: _summarize(cases) for key, cases in cohorts.items()},
            episodes=rows,
        ),
    )


if __name__ == "__main__":
    main()
