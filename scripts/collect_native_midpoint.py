"""Collect exact teacher corrections at the published assembly profile's midpoint gate."""

import argparse
from pathlib import Path

from so101_diamond.expert import Expert
from so101_diamond.learning import _load_act, seeds
from so101_diamond.macro_rollout import (
    _MacroRollout,
    _predict_assembly_handoff,
    _validate_staged_policy,
)
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import (
    ASSEMBLY_RECOVERY_STALL_TICKS,
    AssemblyRecoveryRouting,
    LateAssemblyRouting,
    MidpointRecoveryRouting,
)
from so101_diamond.recovery import _collect_corrections, _loose_rejection, _snapshot
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

SEED_OFFSETS = {"grid": 850_000, "continuous": 860_000}
PREFIX_STEPS = 3600
CADENCE = {"primary": 6, "staged": 3, "early": 3, "late": 3}


class _MidpointEntry(Exception):
    """Stop native routing at entry, before selecting a midpoint command."""


class _CaptureRoute(MidpointRecoveryRouting):
    def start(self, step, slots, *, trigger="stalled"):
        super().start(step, slots, trigger=trigger)
        raise _MidpointEntry


def _sample(sim, seed, group, rejected, actors):
    for policy, _ in actors.values():
        policy.reset()
    primary = actors["primary"]
    config = primary[0].config
    rollout = _MacroRollout(
        sim,
        seed,
        group,
        PREFIX_STEPS,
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
    rollout.assembly_recovery_routing = AssemblyRecoveryRouting(stall_before_first_stage=True)
    rollout.late_assembly_routing = LateAssemblyRouting()
    rollout.midpoint_recovery_routing = _CaptureRoute()

    while True:
        try:
            commands = _predict_assembly_handoff(
                rollout,
                [rollout.observe()],
                primary,
                None,
                CADENCE["primary"],
                3,
                staged=actors["staged"],
                staged_motions_per_query=CADENCE["staged"],
                assembly_recovery=actors["early"],
                assembly_recovery_motions_per_query=CADENCE["early"],
                late_assembly=actors["late"],
                late_assembly_motions_per_query=CADENCE["late"],
                midpoint_recovery=primary,  # Routing stops before this actor is called.
            )
        except _MidpointEntry:
            break
        if (result := rollout.run_predictions(commands[0])) is not None:
            return [], "completed" if result["success"] else "no_midpoint_entry"

    # Simulator labels admit training states after the RGB and measured-joint route has fired.
    reason = _loose_rejection(sim)
    if reason is not None:
        rejected[reason] += 1
        return [], "midpoint_entry_rejected"
    occupied = tuple(sorted(staged_assignments(Expert(sim))))
    if len(occupied) not in (1, 2):
        rejected[f"physical_staged_{len(occupied)}"] += 1
        return [], "midpoint_entry_rejected"
    history, motions = rollout.history, rollout.motion_history
    assert history is not None and motions is not None
    start = _snapshot(
        sim,
        history,
        rollout.steps,
        "native_midpoint_entry",
        len(occupied),
        occupied_slots=occupied,
        motion_prehistory=motions.observe(),
    )
    return [start], "midpoint_entry"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="published primary Q checkpoint")
    parser.add_argument("root", type=Path)
    parser.add_argument("--staged-checkpoint", required=True)
    parser.add_argument("--assembly-recovery-checkpoint", required=True)
    parser.add_argument("--late-assembly-checkpoint", required=True)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--max-attempts", type=int, default=240)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    candidates = seeds("train", offset, args.max_attempts)
    if args.episodes < 1 or args.root.exists():
        parser.error("Require a positive episode quota and a new output root")

    import torch

    checkpoints = dict(
        primary=args.checkpoint,
        staged=args.staged_checkpoint,
        early=args.assembly_recovery_checkpoint,
        late=args.late_assembly_checkpoint,
    )
    actors = {name: _load_act(path, args.device)[:2] for name, path in checkpoints.items()}
    primary = actors["primary"][0]
    config = primary.config
    if (
        not (config.use_spatial_motions and config.use_joint_history and config.use_motion_history)
        or config.use_pose_memory
    ):
        parser.error("Primary checkpoint must use spatial motion and both histories")
    for name, (policy, _) in actors.items():
        _validate_staged_policy(primary, policy, label=name)
        if CADENCE[name] > policy.config.chunk_size:
            parser.error(f"{name} cadence exceeds the checkpoint's motion chunk")

    @torch.inference_mode()
    def sample(sim, seed, group, rejected):
        return _sample(sim, seed, group, rejected, actors)

    _collect_corrections(
        args.root,
        f"local/diamond-native-midpoint-{args.domain}",
        args.checkpoint,
        args.group,
        args.episodes,
        candidates,
        PREFIX_STEPS,
        sample,
        domain=args.domain,
        motion_options={
            "checkpoints": checkpoints,
            "cadence": CADENCE,
            "batch_size": 1,
            "prefix_steps": PREFIX_STEPS,
            "recover_gripper": True,
            "recover_upward_line": True,
            "staged_release_gate": "required",
            "staged_yaw_tolerance_deg": 30,
            "early_before_first_stage": True,
            "midpoint_stall_ticks": ASSEMBLY_RECOVERY_STALL_TICKS,
        },
    )


if __name__ == "__main__":
    main()
