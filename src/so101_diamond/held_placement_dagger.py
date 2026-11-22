"""Collect placement corrections from real failed RGB ACT rollouts."""

import argparse
from pathlib import Path

import numpy as np

from .expert import RELEASE, ExpertFailure
from .held_placement_demo import _held_snapshot, collect
from .held_placement_eval import MAX_STEPS, _cube_contacts, _PlacementRollout, _PlacementScore
from .joint_history import JOINT_HISTORY
from .learning import _load_act
from .macro_rollout import LIFT_HOLD_STEPS, _LiftScore, _predict_macros
from .motion_context import MOTION_HISTORY
from .partial_demo import staged_assignments
from .recovery import CANDIDATES_PER_ROLLOUT, _snapshot
from .sim import PLACEMENT_DOMAINS

MIN_HELD_HEIGHT_M = 0.030
MIN_TRANSLATION_M = 0.006
MIN_ROTATION_RAD = np.deg2rad(10)
NEAR_SLOT_M = 0.030


class _DaggerRollout(_PlacementRollout):
    def _step_success(self, assembly_succeeded):
        self.lift_score.observe(self.sim)
        return super()._step_success(assembly_succeeded)


def _vacant_distances(probe, position, vacant):
    return sorted((np.linalg.norm(position[:2] - probe._staging_xy(slot)), slot) for slot in vacant)


def _held_candidate(rollout, initial_position, initial_rotation):
    sim = rollout.sim
    score = rollout.placement_score
    cube, probe = score.cube, score.probe
    if score.disturbed or rollout.lift_score.held[cube] < LIFT_HOLD_STEPS:
        return None
    if rollout.last_command[-1] >= RELEASE:
        return None
    rotation = sim.cube_rotations[cube]
    if rotation.as_matrix()[2, 2] < 0.96:
        return None
    position = sim.cube_positions[cube]
    translation = np.linalg.norm(position - initial_position)
    angular_change = (initial_rotation.inv() * rotation).magnitude()
    if translation < MIN_TRANSLATION_M and angular_change < MIN_ROTATION_RAD:
        return None
    supported, touched = _cube_contacts(sim)
    active = sim.cubes[cube]
    others = set(sim.cubes) - {active}
    if active in supported or not others <= supported or others & touched:
        return None
    if staged_assignments(probe) != score.occupied:
        return None
    distances = _vacant_distances(probe, position, score.vacant)
    near = distances[0][0] <= NEAR_SLOT_M
    key = (*np.rint(position / 0.005), *np.rint(rotation.as_rotvec() / MIN_ROTATION_RAD))
    return key, bool(near), tuple(slot for _, slot in distances)


def _sampler(args):
    import torch

    policy, preprocess, _ = _load_act(args.checkpoint, args.device)
    config = policy.config
    if not getattr(config, "use_spatial_motions", False) or config.use_pose_memory:
        raise ValueError("Expected a spatial ACT checkpoint without fixed-cadence pose memory")
    if not 0 < args.motions_per_query <= config.chunk_size:
        raise ValueError("Motions per query must fit the checkpoint")

    @torch.inference_mode()
    def sample(prefix, cube, occupied, seed, group):
        sim = prefix.sim
        rollout = _DaggerRollout(
            sim,
            seed,
            group,
            args.prefix_steps,
            True,
            "held-placement",
            True,
            spatial=True,
            recover_gripper=args.recover_gripper,
            learned_query_boundaries=config.use_learned_query_boundaries,
            recover_upward_line=args.recover_upward_line,
        )
        rollout.placement_score = _PlacementScore(prefix, cube, occupied)
        rollout.lift_score = _LiftScore(sim, min_height=MIN_HELD_HEIGHT_M)
        rollout.last_command = sim.data.ctrl[sim.actions].copy()
        rollout.controller.target = rollout.last_command.copy()
        rollout.history = prefix.history.copy()
        rollout.motion_history.records[:] = prefix.motion_prehistory(rollout.controller)
        position = sim.cube_positions[cube].copy()
        rotation = sim.cube_rotations[cube]
        hard_start = None
        if args.include_hard_start:
            start = _held_snapshot(prefix, "held_dagger_hard_start", occupied)
            distances = _vacant_distances(prefix, position, rollout.placement_score.vacant)
            hard_start = start, tuple(slot for _, slot in distances)
        policy.reset()
        candidates = {}

        while True:
            if rollout.steps and (held := _held_candidate(rollout, position, rotation)) is not None:
                key, near, slots = held
                event = "held_dagger_near_staging" if near else "held_dagger_transit"
                start = _snapshot(
                    sim,
                    rollout.history,
                    len(prefix.action_log) + rollout.steps,
                    event,
                    len(occupied),
                    occupied_slots=tuple(sorted(occupied)),
                    motion_prehistory=rollout.motion_history.observe(),
                )
                candidates[key] = ((near, rollout.steps), start, slots)

            observation = rollout.observe()
            if not config.use_joint_history:
                observation.pop(JOINT_HISTORY)
            if not config.use_motion_history:
                observation.pop(MOTION_HISTORY)
            actions = _predict_macros(policy, preprocess, [observation], args.motions_per_query)
            if (result := rollout.run_predictions(actions[0])) is not None:
                if result["success"]:
                    raise ExpertFailure("policy_completed")
                ranked = sorted(candidates.values(), key=lambda row: row[0], reverse=True)
                starts = [(start, slots) for _, start, slots in ranked[:CANDIDATES_PER_ROLLOUT]]
                if hard_start is not None:
                    starts.append(hard_start)
                if not starts:
                    raise ExpertFailure("no_meaningful_held_query_boundary")
                return starts

    return sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="frozen ACT for held placement")
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=25)
    parser.add_argument("--attempts-per-stratum", type=int, default=500)
    parser.add_argument("--prefix-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--motions-per-query", type=int, default=3)
    parser.add_argument(
        "--include-hard-start",
        action="store_true",
        help="Try the original held start last after a failed ACT rollout",
    )
    parser.add_argument("--recover-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recover-upward-line", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.prefix_steps < 1:
        parser.error("Prefix length must be positive")
    options = {name: value for name, value in vars(args).items() if name != "root"}
    collect(
        args.root,
        args.domain,
        args.episodes_per_stratum,
        args.attempts_per_stratum,
        sample_failed=_sampler(args),
        actor_options=options,
    )


if __name__ == "__main__":
    main()
