"""Compare two ACT checkpoints from paired physical side/down holds."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from so101_diamond import held_placement_eval as placement
from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.expert import ExpertFailure
from so101_diamond.held_turn_demo import _prepare
from so101_diamond.learning import _load_act, seeds
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, _MacroRollout, _predict_macro_batch
from so101_diamond.recovery import _restore, _snapshot
from so101_diamond.scene import HALF_CUBE, TURN_XY
from so101_diamond.sim import HEIGHT_TOLERANCE, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

MAX_STEPS = 320


def _eligible(sim, group):
    blue_z = sim.cube_rotations.as_matrix()[:, 2, 2]
    return np.abs(blue_z) <= 0.15 if group == "blue_side" else blue_z <= -0.96


def _held_start(sim, seed, group):
    candidates = np.flatnonzero(_eligible(sim, group))
    if not candidates.size:
        raise ExpertFailure("no_requested_orientation")
    cube = int(np.random.default_rng(seed).choice(candidates))
    prefix = placement._PlacementPrefix(sim)
    prefix.capture_pick = True
    try:
        prefix._quarter_turn(cube, sim.cube_rotations[cube].as_matrix())
    except placement._PickedForPlacement:
        pass
    else:
        raise RuntimeError("Turn prefix did not stop at its physical lift")
    if prefix.lift.held[cube] < LIFT_HOLD_STEPS or not _eligible(sim, group)[cube]:
        raise ExpertFailure("unstable_or_wrong_orientation_hold")
    supported, touched = placement._cube_contacts(sim)
    others = set(sim.cubes) - {sim.cubes[cube]}
    if not others <= supported or others & touched:
        raise ExpertFailure("other_cubes_disturbed_during_pick")
    return prefix, cube


class _TurnRollout(_MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.side_hold = 0
        self.side_release_step = None
        self.second_lift_step = None
        self.transition_faults = None
        self.staged_disturbed = False

    def _step_success(self, _assembly_succeeded):
        sim, cube = self.sim, self.cube
        position = sim.cube_positions[cube]
        dof = int(sim.cube_joints[cube].dofadr[0])
        velocity = sim.data.qvel[dof : dof + 6]
        supported, touched = placement._cube_contacts(sim)
        if self.occupied and not self.staged_disturbed:
            self.staged_disturbed = placement._staging_disturbed(
                self.prefix, self.occupied, supported, touched
            )
        resting_at_station = (
            np.linalg.norm(position[:2] - TURN_XY) <= 0.018
            and abs(position[2] - HALF_CUBE) <= HEIGHT_TOLERANCE
            and sim.cubes[cube] in supported
            and sim.cubes[cube] not in touched
            and np.linalg.norm(velocity[:3]) <= 0.01
            and np.linalg.norm(velocity[3:]) <= 0.25
        )
        blue_normal = sim.cube_rotations.as_matrix()[cube, 2, 2]
        if self.group == "blue_down":
            self._observe_second_quarter(resting_at_station, blue_normal)
        settled = resting_at_station and blue_normal >= 0.96
        self.hold = self.hold + 1 if settled else 0
        self.peak_hold = max(self.peak_hold, self.hold)
        return self.hold >= HOLD_STEPS and not self.staged_disturbed

    def _observe_second_quarter(self, resting_at_station, blue_normal):
        if self.side_release_step is None:
            self.side_hold = (
                self.side_hold + 1 if resting_at_station and abs(blue_normal) < 0.15 else 0
            )
            if self.side_hold == LIFT_HOLD_STEPS:
                self.side_release_step = self.steps
                self.transition_faults = self.controller_failures
        if self.side_release_step is not None and self.second_lift_step is None:
            self.lift_score.observe(self.sim)
            if self.lift_score.held[self.cube] >= LIFT_HOLD_STEPS:
                self.second_lift_step = self.steps


def _side_release_estimate(poses, pinch, jaw, min_height):
    if not (jaw >= 0.28 and pinch[2] >= min_height):
        return False
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]
    normal = np.cross(poses[:, 3:6], poses[:, 6:9])
    norm = np.linalg.norm(normal, axis=-1)
    resting = np.abs(centers[:, 2] - HALF_CUBE) <= 0.008
    station = np.linalg.norm(centers[:, :2] - TURN_XY, axis=-1) <= 0.018
    side = (norm > 1e-6) & (np.abs(normal[:, 2]) <= 0.22 * norm)
    return bool(np.any(resting & station & side))


def _run(policy, preprocess, prefix, start, cube, seed, group, args, *, occupied, second=None):
    sim, config = prefix.sim, policy.config
    _restore(sim, start)
    rollout = _TurnRollout(
        sim,
        seed,
        group,
        args.max_steps,
        config.use_joint_history,
        "held-turn",
        config.use_motion_history,
        spatial=True,
        recover_gripper=args.recover_gripper,
        learned_query_boundaries=config.use_learned_query_boundaries,
        recover_upward_line=args.recover_upward_line,
    )
    rollout.cube, rollout.hold, rollout.peak_hold = cube, 0, 0
    rollout.prefix, rollout.occupied = prefix, occupied
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history = prefix.history.copy()
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = prefix.motion_prehistory(rollout.controller)
    policy.reset()
    switched_at = None
    if second is not None:
        second[0].reset()
    while True:
        observations = [rollout.observe()]
        commands, poses = _predict_macro_batch(
            policy, preprocess, observations, args.motions_per_query, with_poses=second is not None
        )
        if second is not None and _side_release_estimate(
            poses[0],
            rollout._read_pinch(),
            observations[0]["observation.state"][-1],
            args.side_switch_height_mm / 1000,
        ):
            policy, preprocess = second
            rollout.learned_query_boundaries = policy.config.use_learned_query_boundaries
            switched_at = rollout.steps
            second = None
            commands, _ = _predict_macro_batch(
                policy, preprocess, observations, args.motions_per_query
            )
        if (result := rollout.run_predictions(commands[0])) is not None:
            keys = ("success", "steps", "controller_failures")
            summary = {key: result[key] for key in keys} | {
                "peak_hold": rollout.peak_hold,
                "disturbed_staged_cube": rollout.staged_disturbed,
            }
            if group == "blue_down":
                summary.update(
                    side_release_step=rollout.side_release_step,
                    second_lift_step=rollout.second_lift_step,
                    faults_at_side_release=rollout.transition_faults,
                )
            if args.switch_after_side_release:
                summary["rgb_handoff_step"] = switched_at
            return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry")
    parser.add_argument("turn_selector")
    parser.add_argument("--episodes", type=int, default=8, help="accepted starts per stratum")
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--seed-offset", type=int, default=98_000)
    parser.add_argument("--max-staged", type=int, choices=range(3), default=0)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--motions-per-query", type=int, default=1)
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--switch-after-side-release",
        action="store_true",
        help="Use geometry until RGB detects a side release at the station, then use turn_selector",
    )
    parser.add_argument("--side-switch-height-mm", type=float, default=55)
    parser.add_argument(
        "--group", choices=("blue_side", "blue_down"), help="Run one blue orientation"
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.episodes <= args.attempts <= 500:
        parser.error("Require 1 ≤ episodes ≤ attempts ≤ 500")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.switch_after_side_release and args.group != "blue_down":
        parser.error("An RGB intermediate-turn handoff probe requires --group blue_down")
    if not 25 <= args.side_switch_height_mm <= 100:
        parser.error("Side-switch clearance must be within 25–100 mm")

    import torch

    checkpoints = {"geometry": args.geometry, "turn_selector": args.turn_selector}
    policies = {name: _load_act(path, args.device)[:2] for name, path in checkpoints.items()}
    configs = [policy.config for policy, _ in policies.values()]
    if not all(getattr(config, "use_spatial_motions", False) for config in configs):
        parser.error("The probe requires spatial motion checkpoints")
    if not 0 < args.motions_per_query <= min(config.chunk_size for config in configs):
        parser.error("Motions per query must fit both checkpoints")
    runs = (
        {"geometry_then_turn_selector": policies["geometry"]}
        if args.switch_after_side_release
        else policies
    )

    strata = {}
    with DiamondSim() as sim, torch.inference_mode():
        for i, (domain, group) in enumerate(product(PLACEMENT_DOMAINS, ("blue_side", "blue_down"))):
            if args.group is not None and group != args.group:
                continue
            rejected, episodes = Counter(), []
            for seed in seeds("validation", args.seed_offset + 500 * i, args.attempts):
                try:
                    sim.reset(seed, group, domain=domain)
                except RuntimeError:
                    rejected["layout_sampling_failed"] += 1
                    continue
                staged_count = len(episodes) % (args.max_staged + 1)
                occupied = {}
                try:
                    if staged_count:
                        prefix, cube, occupied, _ = _prepare(sim, seed, group, staged_count)
                    else:
                        prefix, cube = _held_start(sim, seed, group)
                except ExpertFailure as error:
                    rejected[str(error).partition(" for cube ")[0]] += 1
                    continue
                start = _snapshot(
                    sim, prefix.history, len(prefix.action_log), "held_turn", staged_count
                )
                episode = dict(
                    seed=seed,
                    cube=cube,
                    arm_profile=sim.layout.arm_profile,
                    staged_cubes=staged_count,
                )
                for name, pair in runs.items():
                    episode[name] = _run(
                        *pair,
                        prefix,
                        start,
                        cube,
                        seed,
                        group,
                        args,
                        occupied=occupied,
                        second=policies["turn_selector"]
                        if args.switch_after_side_release
                        else None,
                    )
                episodes.append(episode)
                print(domain, group, seed, episode, flush=True)
                if len(episodes) == args.episodes:
                    break
            strata[f"{domain}/{group}"] = dict(
                requested=args.episodes,
                attempted=len(episodes) + sum(rejected.values()),
                admitted=len(episodes),
                rejected=dict(rejected),
                scores={name: placement._rate([ep[name] for ep in episodes]) for name in runs},
                episodes=episodes,
            )
    report = dict(checkpoints=checkpoints, max_steps=args.max_steps, strata=strata)
    report["motions_per_query"] = args.motions_per_query
    report["seed_offset"] = args.seed_offset
    report["max_staged"] = args.max_staged
    report["switch_after_side_release"] = args.switch_after_side_release
    if args.switch_after_side_release:
        report["side_switch_height_mm"] = args.side_switch_height_mm
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
