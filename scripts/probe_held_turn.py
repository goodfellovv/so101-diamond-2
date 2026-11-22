"""Compare two ACT checkpoints from paired physical side/down holds."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from so101_diamond import held_placement_eval as placement
from so101_diamond.expert import ExpertFailure
from so101_diamond.learning import _load_act, seeds
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, _MacroRollout, _predict_macros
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
    def _step_success(self, _assembly_succeeded):
        sim, cube = self.sim, self.cube
        position = sim.cube_positions[cube]
        dof = int(sim.cube_joints[cube].dofadr[0])
        velocity = sim.data.qvel[dof : dof + 6]
        supported, touched = placement._cube_contacts(sim)
        settled = (
            np.linalg.norm(position[:2] - TURN_XY) <= 0.018
            and abs(position[2] - HALF_CUBE) <= HEIGHT_TOLERANCE
            and sim.cube_rotations.as_matrix()[cube, 2, 2] >= 0.96
            and sim.cubes[cube] in supported
            and sim.cubes[cube] not in touched
            and np.linalg.norm(velocity[:3]) <= 0.01
            and np.linalg.norm(velocity[3:]) <= 0.25
        )
        self.hold = self.hold + 1 if settled else 0
        self.peak_hold = max(self.peak_hold, self.hold)
        return self.hold >= HOLD_STEPS


def _run(policy, preprocess, prefix, start, cube, seed, group, args):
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
        recover_joint_target=args.recover_joint_target,
        use_gripper_only_gate=args.use_gripper_only_gate,
        use_joint_endpoints=args.use_joint_endpoints,
    )
    rollout.cube, rollout.hold, rollout.peak_hold = cube, 0, 0
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history = prefix.history.copy()
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = prefix.motion_prehistory(rollout.controller)
    policy.reset()
    while True:
        commands = _predict_macros(policy, preprocess, [rollout.observe()], args.motions_per_query)
        if (result := rollout.run_predictions(commands[0])) is not None:
            keys = ("success", "steps", "controller_failures")
            return {key: result[key] for key in keys} | {
                "peak_hold": rollout.peak_hold,
                **rollout.joint_target_report(),
                **rollout.gripper_only_report(),
                **rollout.joint_endpoint_report(),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry")
    parser.add_argument("turn_selector")
    parser.add_argument("--episodes", type=int, default=8, help="accepted starts per stratum")
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--motions-per-query", type=int, default=1)
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--recover-joint-target", action="store_true")
    parser.add_argument("--use-gripper-only-gate", action="store_true")
    parser.add_argument("--use-joint-endpoints", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.episodes <= args.attempts <= 500:
        parser.error("Require 1 ≤ episodes ≤ attempts ≤ 500")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    import torch

    checkpoints = {"geometry": args.geometry, "turn_selector": args.turn_selector}
    policies = {name: _load_act(path, args.device)[:2] for name, path in checkpoints.items()}
    configs = [policy.config for policy, _ in policies.values()]
    if not all(getattr(config, "use_spatial_motions", False) for config in configs):
        parser.error("The probe requires spatial motion checkpoints")
    if (args.recover_joint_target or args.use_joint_endpoints) and not any(
        config.use_joint_target_head for config in configs
    ):
        parser.error("Joint endpoint execution needs at least one checkpoint with learned targets")
    if args.use_gripper_only_gate and not any(config.use_gripper_only_gate for config in configs):
        parser.error("Gripper-only execution needs at least one checkpoint with the trained gate")
    if not 0 < args.motions_per_query <= min(config.chunk_size for config in configs):
        parser.error("Motions per query must fit both checkpoints")

    strata = {}
    with DiamondSim() as sim, torch.inference_mode():
        for i, (domain, group) in enumerate(product(PLACEMENT_DOMAINS, ("blue_side", "blue_down"))):
            rejected, episodes = Counter(), []
            for seed in seeds("validation", 98_000 + 500 * i, args.attempts):
                try:
                    sim.reset(seed, group, domain=domain)
                except RuntimeError:
                    rejected["layout_sampling_failed"] += 1
                    continue
                try:
                    prefix, cube = _held_start(sim, seed, group)
                except ExpertFailure as error:
                    rejected[str(error).partition(" for cube ")[0]] += 1
                    continue
                start = _snapshot(sim, prefix.history, len(prefix.action_log), "held_turn", 0)
                episode = dict(seed=seed, cube=cube, arm_profile=sim.layout.arm_profile)
                for name, pair in policies.items():
                    episode[name] = _run(*pair, prefix, start, cube, seed, group, args)
                episodes.append(episode)
                print(domain, group, seed, episode, flush=True)
                if len(episodes) == args.episodes:
                    break
            strata[f"{domain}/{group}"] = dict(
                requested=args.episodes,
                attempted=len(episodes) + sum(rejected.values()),
                admitted=len(episodes),
                rejected=dict(rejected),
                scores={name: placement._rate([ep[name] for ep in episodes]) for name in policies},
                episodes=episodes,
            )
    report = dict(checkpoints=checkpoints, max_steps=args.max_steps, strata=strata)
    report["motions_per_query"] = args.motions_per_query
    if args.recover_joint_target:
        report["recover_joint_target"] = True
    if args.use_gripper_only_gate:
        report["use_gripper_only_gate"] = True
    if args.use_joint_endpoints:
        report["use_joint_endpoints"] = True
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
