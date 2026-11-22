"""Collect exact teacher corrections from published ACT assembly rollouts."""

import argparse
from pathlib import Path

import numpy as np

from so101_diamond.expert import Expert
from so101_diamond.learning import _load_act, seeds
from so101_diamond.macro_rollout import (
    LIFT_HOLD_STEPS,
    STAGED_RELEASE_MIN_JAW_RAD,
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
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

SEED_OFFSETS = {"grid": 850_000, "continuous": 860_000}
WRONG_RELEASE_OFFSETS = {"grid": 870_000, "continuous": 880_000}
NEAR_SLOT_M = 0.030
BLUE_UP_DOT = 0.96
MAX_RELEASE_DELAY_TICKS = 120
PREFIX_STEPS = 3600
CADENCE = {"primary": 6, "staged": 3, "early": 3, "late": 3}


class _MidpointEntry(Exception):
    """Stop native routing at entry, before selecting a midpoint command."""


class _CaptureRoute(MidpointRecoveryRouting):
    def start(self, step, slots, *, trigger="stalled"):
        super().start(step, slots, trigger=trigger)
        raise _MidpointEntry


class _WrongReleaseEntry(Exception):
    """Stop the offline rollout at a settled wrong placement."""


class _WrongReleaseRollout(_MacroRollout):
    def __init__(self, *args, rejected, **kwargs):
        super().__init__(*args, **kwargs)
        self._probe = Expert(self.sim)
        self._settled_slots = staged_assignments(self._probe)
        self._lift = None
        self._checked_step = 0
        self._rejected = rejected

    def _blue_up(self, cube):
        return self.sim.cube_rotations[cube].as_matrix()[2, 2] >= BLUE_UP_DOT

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        held = self.lift_score.held.nonzero()[0]
        if held.size > 1 or (
            held.size and self._lift is not None and held[0] != self._lift[0]
        ):
            self._lift = None
        if held.size == 1:
            cube = int(held[0])
            if self.lift_score.held[cube] >= LIFT_HOLD_STEPS and self._blue_up(cube):
                if self._lift is not None:
                    self._lift = cube, self.steps, self._lift[2]
                elif cube not in self._settled_slots.values():
                    staged = staged_assignments(self._probe)
                    if staged == self._settled_slots:
                        self._lift = cube, self.steps, staged
        return success

    def _settled_wrong_release(self):
        if self.steps == self._checked_step:
            return None
        self._checked_step = self.steps
        if self._lift is not None and self.steps - self._lift[1] > MAX_RELEASE_DELAY_TICKS:
            self._lift = None
        if _loose_rejection(self.sim) is not None:
            return None
        self._settled_slots = staged_assignments(self._probe)
        if self._lift is None:
            return None
        cube, _, staged = self._lift
        self._lift = None
        if self.sim.state[-1] < STAGED_RELEASE_MIN_JAW_RAD or not self._blue_up(cube):
            self._rejected["release_not_open_blue_up"] += 1
            return None
        if cube in self._settled_slots.values():
            return None
        if self._settled_slots != staged:
            self._rejected["release_disturbed_staging"] += 1
            return None
        xy = self.sim.cube_positions[cube, :2]
        if not any(
            np.linalg.norm(xy - self._probe._staging_xy(slot)) <= NEAR_SLOT_M
            for slot in range(CUBE_COUNT)
            if slot not in staged
        ):
            self._rejected["release_outside_staging_area"] += 1
            return None
        history, motions = self.history, self.motion_history
        assert history is not None and motions is not None
        return _snapshot(
            self.sim,
            history,
            self.steps,
            "native_wrong_release",
            len(staged),
            occupied_slots=tuple(sorted(staged)),
            motion_prehistory=motions.observe(),
        )

    def capture_release(self):
        if (start := self._settled_wrong_release()) is not None:
            raise _WrongReleaseEntry(start)

    def run_motion(self, prediction):
        result = super().run_motion(prediction)
        if result is None:
            self.capture_release()
        return result


def _sample(sim, seed, group, rejected, actors, event):
    for policy, _ in actors.values():
        policy.reset()
    primary = actors["primary"]
    config = primary[0].config
    wrong_release = event == "wrong-release"
    rollout_type = _WrongReleaseRollout if wrong_release else _MacroRollout
    rollout = rollout_type(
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
        **({"rejected": rejected} if wrong_release else {}),
    )
    rollout.assembly_recovery_routing = AssemblyRecoveryRouting(stall_before_first_stage=True)
    rollout.late_assembly_routing = LateAssemblyRouting()
    if not wrong_release:
        rollout.midpoint_recovery_routing = _CaptureRoute()

    while True:
        try:
            if wrong_release:
                rollout.capture_release()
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
                midpoint_recovery=None if wrong_release else primary,
            )
            if (result := rollout.run_predictions(commands[0])) is not None:
                if result["success"]:
                    return [], "completed"
                return [], "no_wrong_release" if wrong_release else "no_midpoint_entry"
        except _WrongReleaseEntry as release:
            return [release.args[0]], "wrong_release"
        except _MidpointEntry:
            break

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
    parser.add_argument(
        "--event",
        choices=("midpoint", "wrong-release"),
        default="midpoint",
        help="capture the original midpoint gate or a misaligned released blue-up cube",
    )
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--max-attempts", type=int, default=240)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    defaults = WRONG_RELEASE_OFFSETS if args.event == "wrong-release" else SEED_OFFSETS
    offset = defaults[args.domain] if args.seed_offset is None else args.seed_offset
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
        return _sample(sim, seed, group, rejected, actors, args.event)

    event_settings = (
        {
            "event": args.event,
            "near_slot_m": NEAR_SLOT_M,
            "release_max_delay_ticks": MAX_RELEASE_DELAY_TICKS,
            "blue_up_dot_threshold": BLUE_UP_DOT,
        }
        if args.event == "wrong-release"
        else {"midpoint_stall_ticks": ASSEMBLY_RECOVERY_STALL_TICKS}
    )
    _collect_corrections(
        args.root,
        f"local/diamond-native-{args.event}-{args.domain}",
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
            **event_settings,
        },
    )


if __name__ == "__main__":
    main()
