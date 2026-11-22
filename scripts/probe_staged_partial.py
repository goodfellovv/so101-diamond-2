"""Pair two ACT checkpoints on identical physically staged assembly starts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from so101_diamond import held_placement_eval as placement
from so101_diamond.expert import STAGING_XY_TOLERANCE, ExpertFailure
from so101_diamond.held_placement_demo import _held_snapshot
from so101_diamond.learning import _load_act, seeds
from so101_diamond.macro_rollout import (
    _MacroRollout,
    _predict_handoff,
    _predict_macros,
    _validate_staged_policy,
)
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.staged_partial_demo import _PartialTeacher, _prepare

OFFSETS = {"grid": 110_000, "continuous": 114_000}
STRATA = ((1, "one"), (2, "two"), (3, "three_free"), (3, "three_wrong_heading"))


def _fixture(sim, seed, staged_count, heading):
    prefix, occupied = _prepare(sim, seed, staged_count, heading)
    if staged_count == CUBE_COUNT - 1 and heading is None:
        slot = next(i for i in range(CUBE_COUNT) if i not in occupied)
        cube = next(i for i in range(CUBE_COUNT) if i not in occupied.values())
        delta = sim.cube_positions[cube, :2] - prefix._staging_xy(slot)
        if np.linalg.norm(delta) <= STAGING_XY_TOLERANCE:
            raise ExpertFailure("vacant_slot_contains_misoriented_cube")
    start = _held_snapshot(prefix, "probe_staged_partial", occupied)
    teacher = _PartialTeacher(prefix, occupied)
    if not teacher.run():
        raise ExpertFailure("strict_teacher_assembly_failed")
    terminal = _integration(sim)
    _restore(sim, start)
    for action in teacher.action_log:
        sim.step(action)
    if not sim.succeeded or not np.array_equal(_integration(sim), terminal):
        raise RuntimeError(f"Exact teacher replay diverged on seed {seed}")
    return prefix, start, occupied, len(teacher.action_log)


class _StagedRollout(_MacroRollout):
    first_original_disturbance = None
    physically_staged_step = None

    def _step_success(self, assembly_succeeded):
        if self.first_original_disturbance is None or self.physically_staged_step is None:
            contacts = placement._cube_contacts(self.sim)
            if self.first_original_disturbance is None and placement._staging_disturbed(
                self.probe, self.occupied, *contacts
            ):
                self.first_original_disturbance = self.steps
            if self.physically_staged_step is None:
                staged = staged_assignments(self.probe)
                if len(staged) == CUBE_COUNT and not placement._staging_disturbed(
                    self.probe, staged, *contacts
                ):
                    self.physically_staged_step = self.steps
        return super()._step_success(assembly_succeeded)


def _run(primary, staged, fixture, seed, group, args):
    prefix, start, occupied, _ = fixture
    policy, preprocess = primary
    sim, config = prefix.sim, policy.config
    _restore(sim, start)
    rollout = _StagedRollout(
        sim,
        seed,
        group,
        args.max_steps,
        config.use_joint_history,
        "assembly",
        config.use_motion_history,
        spatial=True,
        recover_gripper=args.recover_gripper,
        learned_query_boundaries=config.use_learned_query_boundaries,
        recover_upward_line=args.recover_upward_line,
        staged_yaw_tolerance_deg=args.staged_yaw_tolerance_deg,
    )
    rollout.probe, rollout.occupied = prefix, occupied
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history = prefix.history.copy()
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = start.motion_prehistory
    policy.reset()
    if staged is not None:
        staged[0].reset()

    while True:
        observations = [rollout.observe()]
        if staged is not None:
            commands = _predict_handoff(
                rollout,
                observations,
                primary,
                staged,
                args.motions_per_query,
                args.staged_motions_per_query,
            )
        else:
            commands = _predict_macros(policy, preprocess, observations, args.motions_per_query)
        if (result := rollout.run_predictions(commands[0])) is not None:
            first, full = rollout.first_original_disturbance, rollout.physically_staged_step
            return result | dict(
                first_original_disturbance_step=first,
                physically_staged_step=full,
                disturbed_before_full_staging=first is not None and (full is None or first <= full),
                staged_switch_step=rollout.staged_cadence_step,
            )


def _scores(episodes, checkpoints):
    scores = {}
    for name in checkpoints:
        selected = [episode[name] for episode in episodes]
        scores[name] = placement._rate(selected) | {
            "disturbed_before_full_staging": sum(
                episode["disturbed_before_full_staging"] for episode in selected
            ),
            "reached_full_staging": sum(
                episode["physically_staged_step"] is not None for episode in selected
            ),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--domain", choices=("both", *PLACEMENT_DOMAINS), default="both")
    parser.add_argument("--stratum", choices=[name for _, name in STRATA])
    parser.add_argument("--episodes", type=int, default=4, help="valid paired starts per stratum")
    parser.add_argument("--attempts", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--motions-per-query", type=int, default=6)
    parser.add_argument("--staged-checkpoint")
    parser.add_argument("--staged-motions-per-query", type=int, default=3)
    parser.add_argument("--staged-yaw-tolerance-deg", type=float, default=30)
    parser.add_argument("--recover-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recover-upward-line", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.episodes <= args.attempts <= 1000 or args.max_steps < 1:
        parser.error("Require 1 ≤ episodes ≤ attempts ≤ 1000 and positive max steps")
    if not 0 <= args.staged_yaw_tolerance_deg <= 180:
        parser.error("Staged yaw tolerance must be between 0 and 180 degrees")

    import torch

    checkpoints = {"baseline": args.baseline, "candidate": args.candidate}
    policies = {name: _load_act(path, args.device)[:2] for name, path in checkpoints.items()}
    staged = _load_act(args.staged_checkpoint, args.device)[:2] if args.staged_checkpoint else None
    for policy, _ in policies.values():
        config = policy.config
        if not getattr(config, "use_spatial_motions", False):
            parser.error("The probe requires spatial motion checkpoints")
        if not 0 < args.motions_per_query <= config.chunk_size:
            parser.error("Motions per query must fit both checkpoints")
        if staged is not None:
            _validate_staged_policy(policy, staged[0])
    if staged is not None and not 0 < args.staged_motions_per_query <= staged[0].config.chunk_size:
        parser.error("Staged motions per query must fit the compression checkpoint")

    strata = {}
    domains = PLACEMENT_DOMAINS if args.domain == "both" else (args.domain,)
    with DiamondSim() as sim, torch.inference_mode():
        for domain in domains:
            for i, (count, name) in enumerate(STRATA):
                if args.stratum is not None and name != args.stratum:
                    continue
                offset = OFFSETS[domain] + i * 1000
                rejected, episodes = Counter(), []
                for trial, seed in enumerate(seeds("validation", offset, args.attempts)):
                    group = FACE_NAMES[(trial + i) % len(FACE_NAMES)]
                    heading = (-90, 90)[(trial // 2) % 2] if name == "three_wrong_heading" else None
                    try:
                        sim.reset(seed, group, domain=domain)
                    except RuntimeError:
                        rejected["layout_sampling_failed"] += 1
                        continue
                    try:
                        fixture = _fixture(sim, seed, count, heading)
                    except ExpertFailure as error:
                        rejected[str(error).partition(" for cube ")[0]] += 1
                        continue
                    episode = dict(
                        seed=seed,
                        group=group,
                        arm_profile=sim.layout.arm_profile,
                        wrong_heading_deg=heading,
                        slot_to_cube=fixture[2],
                        teacher_steps=fixture[3],
                    )
                    for key, primary in policies.items():
                        episode[key] = _run(primary, staged, fixture, seed, group, args)
                    episodes.append(episode)
                    print(
                        domain,
                        name,
                        seed,
                        episode["baseline"]["success"],
                        episode["candidate"]["success"],
                        flush=True,
                    )
                    if len(episodes) == args.episodes:
                        break
                strata[f"{domain}/{name}"] = dict(
                    seed_offset=offset,
                    requested=args.episodes,
                    attempted=len(episodes) + sum(rejected.values()),
                    admitted=len(episodes),
                    rejected=dict(rejected),
                    scores=_scores(episodes, checkpoints),
                    episodes=episodes,
                )

    options = {key: value for key, value in vars(args).items() if key != "report"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(dict(options=options, strata=strata), indent=2) + "\n")


if __name__ == "__main__":
    main()
