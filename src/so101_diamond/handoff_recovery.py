"""Collect late recovery suffixes after learned assembly handoffs."""

import argparse
from pathlib import Path

import numpy as np

from .expert import Expert, ExpertFailure
from .held_placement_eval import _cube_contacts, _staging_disturbed
from .joint_history import JOINT_HISTORY
from .learning import _load_act, seeds
from .macro_rollout import (
    STAGING_CENTERS,
    _load_lift_observer,
    _MacroRollout,
    _predict_assembly_handoff,
    _validate_staged_policy,
)
from .motion_context import MOTION_HISTORY
from .motion_trace import MotionTracing
from .partial_demo import PartialAssemblyExpert, staged_assignments
from .placement_routing import LiftRecoveryRouting, PlacementRouting, TurnRouting
from .recovery import (
    CANDIDATES_PER_ROLLOUT,
    RecoveryPlan,
    _collect_corrections,
    _integration,
    _loose_rejection,
    _restore,
    _snapshot,
)
from .scene import CUBE_COUNT, GOAL_YAW
from .sim import FACE_NAMES, PLACEMENT_DOMAINS
from .waypoint_labels import WaypointTracing, traced_labels

SEED_OFFSETS = {"grid": 900_000, "continuous": 910_000}


class _LateTeacher(MotionTracing, WaypointTracing, PartialAssemblyExpert):
    def __init__(self, sim):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.preseated = staged_assignments(self)
        self.compressing = False

    def _step(self, action):
        super()._step(action)
        if not self.compressing and _staging_disturbed(
            self, self.preseated, *_cube_contacts(self.sim)
        ):
            raise ExpertFailure("preseated_cube_disturbed")

    def _compress(self):
        self.compressing = True
        super()._compress()


def _plan_late(sim, start):
    _restore(sim, start)
    if reason := _loose_rejection(sim):
        raise ExpertFailure(reason)
    teacher = _LateTeacher(sim)
    if tuple(sorted(teacher.preseated)) != start.occupied_slots or not teacher.run():
        raise ExpertFailure("strict_late_assembly_failed")
    actions, labels = traced_labels(teacher, include_phases=True)
    return RecoveryPlan(actions, labels, _integration(sim), "PartialAssemblyExpert", teacher.spans)


def _late_state(probe, near_m, min_yaw_deg):
    sim = probe.sim
    if reason := _loose_rejection(sim):
        return None, reason
    occupied = staged_assignments(probe)
    if len(occupied) != CUBE_COUNT - 1 or len(set(occupied.values())) != CUBE_COUNT - 1:
        return None, "not_three_staged"
    slot = next(i for i in range(CUBE_COUNT) if i not in occupied)
    cube = next(i for i in range(CUBE_COUNT) if i not in occupied.values())
    delta = sim.cube_positions[cube, :2] - STAGING_CENTERS[slot]
    if np.linalg.norm(delta) > near_m:
        return None, "fourth_cube_far_from_vacancy"
    rotation = sim.cube_rotations[cube].as_matrix()
    if rotation[2, 2] < 0.96:
        return None, "fourth_cube_not_blue_up"
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    error = (np.rad2deg(yaw - GOAL_YAW[slot]) + 180) % 360 - 180
    if abs(error) < min_yaw_deg:
        return None, "fourth_cube_yaw_within_threshold"
    key = (tuple(sorted(occupied.items())), *np.rint(delta / 0.005), round(error / 15))
    return (key, tuple(sorted(occupied))), "accepted"


def _route(rollout):
    if rollout.staged_cadence_step is not None:
        return "compression"
    for route in (rollout.placement_routing, rollout.turn_routing, rollout.lift_recovery_routing):
        if route is not None and route.started_at is not None:
            return route.name
    return "primary"


def _load_stack(args):
    primary = _load_act(args.checkpoint, args.device)[:2]
    policy, _ = primary
    config = policy.config
    if not getattr(config, "use_spatial_motions", False) or config.use_pose_memory:
        raise ValueError("Expected a spatial motion ACT without fixed-cadence pose memory")
    if not 0 < args.motions_per_query <= config.chunk_size:
        raise ValueError("Primary cadence must fit the motion chunk")
    actors = {}
    for name in ("placement", "turn", "lift_recovery", "staged"):
        checkpoint = getattr(args, f"{name}_checkpoint")
        if checkpoint is None:
            actors[name] = None
            continue
        actor = _load_act(checkpoint, args.device)[:2]
        _validate_staged_policy(policy, actor[0], label=name)
        count = getattr(args, f"{name}_motions_per_query")
        if not 0 < count <= actor[0].config.chunk_size:
            raise ValueError(f"{name} cadence must fit the motion chunk")
        actors[name] = actor
    if (actors["placement"] is not None or actors["turn"] is not None) and not getattr(
        config, "active_target_loss_weight", 0
    ):
        raise ValueError("Placement and turn handoffs require learned phase logits")
    observer = None
    if args.lift_observer_checkpoint is not None:
        if actors["lift_recovery"] is None:
            raise ValueError("A lift observer requires a lift recovery checkpoint")
        observer = _load_lift_observer(args.lift_observer_checkpoint, args.device, policy)
    return primary, actors, observer


def collect(args):
    import torch

    primary, actors, observer = _load_stack(args)
    policy, _ = primary
    config = policy.config

    @torch.inference_mode()
    def sample(sim, seed, group, rejected):
        rollout = _MacroRollout(
            sim,
            seed,
            group,
            args.prefix_steps,
            True,
            "assembly",
            True,
            spatial=True,
            recover_gripper=args.recover_gripper,
            learned_query_boundaries=config.use_learned_query_boundaries,
            recover_upward_line=args.recover_upward_line,
            staged_yaw_tolerance_deg=args.staged_yaw_tolerance_deg,
        )
        rollout.placement_routing = PlacementRouting() if actors["placement"] else None
        rollout.turn_routing = TurnRouting() if actors["turn"] else None
        rollout.lift_recovery_routing = LiftRecoveryRouting() if actors["lift_recovery"] else None
        policy.reset()
        for actor in actors.values():
            if actor is not None:
                actor[0].reset()

        probe, starts = Expert(sim), {}
        while True:
            if rollout.steps and len(starts) < CANDIDATES_PER_ROLLOUT:
                candidate, reason = _late_state(probe, args.near_slot_mm / 1000, args.min_yaw_deg)
                if candidate is None:
                    rejected[reason] += 1
                else:
                    key, slots = candidate
                    if key not in starts:
                        starts[key] = _snapshot(
                            sim,
                            rollout.history,
                            rollout.steps,
                            f"wrong_yaw:{_route(rollout)}",
                            len(slots),
                            occupied_slots=slots,
                            motion_prehistory=rollout.motion_history.observe(),
                        )

            observation = rollout.observe()
            if not config.use_joint_history:
                observation.pop(JOINT_HISTORY)
            if not config.use_motion_history:
                observation.pop(MOTION_HISTORY)
            commands = _predict_assembly_handoff(
                rollout,
                [observation],
                primary,
                actors["placement"],
                args.motions_per_query,
                args.placement_motions_per_query,
                turn=actors["turn"],
                turn_motions_per_query=args.turn_motions_per_query,
                lift_recovery=actors["lift_recovery"],
                lift_recovery_motions_per_query=args.lift_recovery_motions_per_query,
                lift_observer=observer,
                staged=actors["staged"],
                staged_motions_per_query=args.staged_motions_per_query
                if actors["staged"]
                else None,
            )
            if (result := rollout.run_predictions(commands[0])) is not None:
                if result["success"]:
                    return [], "completed"
                return list(starts.values()), "late_wrong_yaw" if starts else "no_late_wrong_yaw"

    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    options = {name: value for name, value in vars(args).items() if name != "root"}
    _collect_corrections(
        args.root,
        f"local/diamond-handoff-late-{args.domain}",
        args.checkpoint,
        args.group,
        args.episodes,
        seeds("train", offset, args.max_attempts),
        args.prefix_steps,
        sample,
        domain=args.domain,
        motion_options=options,
        plan_recovery=_plan_late,
        collection_outcome="late_handoff_recovery",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=240)
    parser.add_argument("--prefix-steps", type=int, default=2400)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--near-slot-mm", type=float, default=20)
    parser.add_argument("--min-yaw-deg", type=float, default=20)
    parser.add_argument("--motions-per-query", type=int, default=6)
    for name, cadence in (("placement", 3), ("turn", 3), ("lift-recovery", 6), ("staged", 3)):
        parser.add_argument(f"--{name}-checkpoint")
        parser.add_argument(f"--{name}-motions-per-query", type=int, default=cadence)
    parser.add_argument("--lift-observer-checkpoint")
    parser.add_argument("--staged-yaw-tolerance-deg", type=float, default=30)
    parser.add_argument("--recover-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recover-upward-line", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 < args.near_slot_mm < float("inf") or not 0 < args.min_yaw_deg <= 180:
        parser.error("Use a positive finite vacancy distance and yaw error in (0, 180]")
    if not 0 <= args.staged_yaw_tolerance_deg <= 180:
        parser.error("Staged yaw tolerance must be between 0 and 180 degrees")
    collect(args)


if __name__ == "__main__":
    main()
