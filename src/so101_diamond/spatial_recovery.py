"""Collect strict teacher corrections at spatial ACT observation boundaries."""

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .expert import CLOSED, Expert
from .joint_history import JOINT_HISTORY
from .learning import _load_act, seeds
from .macro_rollout import _macro_inputs, _MacroRollout, _predict_macros
from .motion_context import MOTION_HISTORY, MOTION_OUTPUT_SIZE
from .partial_demo import staged_assignments
from .recovery import (
    CANDIDATES_PER_ROLLOUT,
    STALL_DELAY,
    RecoveryStart,
    _collect_corrections,
    _loose_rejection,
    _snapshot,
)
from .scene import CUBE_COUNT
from .sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim

SEED_OFFSETS = {"grid": 670_000, "continuous": 680_000}
EARLY_SEED_OFFSETS = {"grid": 770_000, "continuous": 780_000}
BOUNDED_SEED_OFFSETS = {"grid": 810_000, "continuous": 820_000}
TARGETED_SEED_BLOCK = 10_000
EVENT_PRIORITY = {
    "stall": 0,
    "post_displacement": 1,
    "post_staging": 2,
    "gripper_recovery": 3,
    "upward_line_recovery": 4,
    "post_miss": 5,
    "motion_rejected": 6,
}


def _intervention_event(
    rollout: _MacroRollout,
    occupied: tuple[int, ...],
    initial_xy: np.ndarray,
    initial_arm: np.ndarray,
    prior_faults: tuple[int, int, int],
) -> str | None:
    # Scene coordinates select training snapshots only. They are never policy features.
    if rollout.controller_failures > prior_faults[0]:
        return "motion_rejected"
    if rollout.gripper_recoveries > prior_faults[1]:
        return "gripper_recovery"
    if rollout.line_recovery_attempts > prior_faults[2]:
        return "upward_line_recovery"
    sim = rollout.sim
    pinch = sim.data.site("pinch").xpos
    cube_xy = sim.cube_positions[:, :2]
    if (
        rollout.last_command[-1] < CLOSED + 0.12
        and pinch[2] < 0.045
        and np.linalg.norm(cube_xy - pinch[:2], axis=1).min() < 0.045
    ):
        return "post_miss"
    if occupied:
        return "post_staging"
    if np.linalg.norm(cube_xy - initial_xy, axis=1).max() > 0.004:
        return "post_displacement"
    if rollout.steps >= STALL_DELAY and np.max(np.abs(sim.state - initial_arm)) > 0.025:
        return "stall"
    return None


def _failed_spatial_prefix(
    rollout: _MacroRollout,
    predict: Callable[[dict], np.ndarray],
    rejected: Counter[str],
    *,
    min_staged_cubes: int = 0,
    max_staged_cubes: int = CUBE_COUNT,
) -> tuple[list[RecoveryStart], str]:
    sim = rollout.sim
    history = rollout.history
    motion_history = rollout.motion_history
    assert history is not None and motion_history is not None
    initial_xy = sim.cube_positions[:, :2].copy()
    initial_arm = sim.state
    probe = Expert(sim)
    starts: dict[tuple[int, ...], RecoveryStart] = {}
    prior_faults = (0, 0, 0)

    while True:
        if rollout.steps:
            if reason := _loose_rejection(sim):
                rejected[reason] += 1
            else:
                occupied = tuple(sorted(staged_assignments(probe)))
                if not min_staged_cubes <= len(occupied) <= max_staged_cubes:
                    rejected["outside_staged_bounds"] += 1
                else:
                    event = _intervention_event(
                        rollout, occupied, initial_xy, initial_arm, prior_faults
                    )
                    previous = starts.get(occupied)
                    if event is not None and (
                        previous is None or EVENT_PRIORITY[event] > EVENT_PRIORITY[previous.event]
                    ):
                        starts[occupied] = _snapshot(
                            sim,
                            history,
                            rollout.steps,
                            event,
                            len(occupied),
                            occupied_slots=occupied,
                            motion_prehistory=motion_history.observe(),
                        )

        prior_faults = (
            rollout.controller_failures,
            rollout.gripper_recoveries,
            rollout.line_recovery_attempts,
        )
        result = rollout.run_predictions(predict(rollout.observe()))
        if result is not None:
            if result["success"]:
                return [], "completed"
            break

    ranked = sorted(
        starts.values(),
        key=lambda start: (start.staged_count, EVENT_PRIORITY[start.event]),
        reverse=True,
    )
    if not ranked:
        return [], "no_loose_state"
    selected = ranked[:CANDIDATES_PER_ROLLOUT]
    if () in starts and selected[-1].staged_count:
        # Retain one failed approach for the same episode as its highest-progress correction.
        selected[-1] = starts[()]
    return selected, "prefix_limit"


class _EarlyStallRollout(_MacroRollout):
    def _step_success(self, assembly_succeeded: bool) -> bool:
        if not self.peak_staging_cubes and not self.peak_goal_cubes:
            self._sample_progress()
        return super()._step_success(assembly_succeeded)


def _early_stalled_prefix(
    rollout: _MacroRollout,
    predict: Callable[[dict], np.ndarray],
    rejected: Counter[str],
    after: int,
) -> tuple[list[RecoveryStart], str]:
    sim, history, motions = rollout.sim, rollout.history, rollout.motion_history
    assert history is not None and motions is not None
    probe = Expert(sim)
    start = None

    while True:
        if start is None and rollout.steps >= after:
            if reason := _loose_rejection(sim):
                rejected[reason] += 1
            elif staged_assignments(probe):
                rejected["already_staged"] += 1
            else:
                event = (
                    "early_stall_after_lift" if rollout.first_physics_lift_step else "early_stall"
                )
                start = _snapshot(
                    sim,
                    history,
                    rollout.steps,
                    event,
                    0,
                    motion_prehistory=motions.observe(),
                )
        result = rollout.run_predictions(predict(rollout.observe()))
        if result is None:
            continue
        if result["success"]:
            return [], "completed"
        if result["peak_cubes_in_staging_tolerance"] or result["peak_cubes_in_goal_tolerance"]:
            return [], "assembly_progress"
        if start is None:
            return [], "no_early_stall_boundary"
        return [start], "early_stall_with_lift" if result["cubes_lifted"] else "early_stall"


def collect_spatial_recovery(
    checkpoint: str,
    root: Path,
    device: str,
    group: str,
    episodes: int,
    candidates: range,
    prefix_steps: int,
    *,
    domain: str = "grid",
    motions_per_query: int = 1,
    recover_gripper: bool = False,
    recover_upward_line: bool = False,
    early_stall_after: int | None = None,
    min_staged_cubes: int = 0,
    max_staged_cubes: int = CUBE_COUNT,
) -> None:
    import torch

    if motions_per_query < 1:
        raise ValueError("Motions per query must be positive")
    if early_stall_after is not None and not 0 < early_stall_after < prefix_steps:
        raise ValueError("The early-stall threshold must be positive and precede the prefix limit")
    if not 0 <= min_staged_cubes <= max_staged_cubes <= CUBE_COUNT:
        raise ValueError(f"Require 0 ≤ min staged cubes ≤ max staged cubes ≤ {CUBE_COUNT}")
    if early_stall_after is not None and min_staged_cubes:
        raise ValueError("Early-stall recovery requires a zero minimum staged count")
    if root.exists():
        raise ValueError(f"Recovery output already exists: {root}")
    policy, preprocess, _ = _load_act(checkpoint, device)
    config = policy.config
    if not getattr(config, "use_motion_macros", False) or not getattr(
        config, "use_spatial_motions", False
    ):
        raise ValueError("Expected a spatial motion ACT checkpoint")
    use_history = getattr(config, "use_joint_history", False)
    use_motion_history = getattr(config, "use_motion_history", False)
    learned_query_boundaries = getattr(config, "use_learned_query_boundaries", False)
    bounded = min_staged_cubes > 0 or max_staged_cubes < CUBE_COUNT

    @torch.inference_mode()
    def predict(observation: dict) -> np.ndarray:
        if not use_history:
            observation.pop(JOINT_HISTORY)
        if not use_motion_history:
            observation.pop(MOTION_HISTORY)
        if early_stall_after is not None or bounded:
            inputs = _macro_inputs(preprocess, [observation])
            commands = policy.predict_motion_chunk(inputs)
            if (
                commands.ndim != 3
                or commands.shape[0] != 1
                or commands.shape[1] < motions_per_query
                or commands.shape[2] != MOTION_OUTPUT_SIZE
            ):
                raise ValueError("Expected a single chunk of 20-value spatial motions")
            return commands[0, :motions_per_query].float().cpu().numpy()
        return _predict_macros(policy, preprocess, [observation], motions_per_query)[0]

    def sample(sim: DiamondSim, seed: int, name: str, rejected: Counter[str]):
        policy.reset()
        rollout_type = _MacroRollout if early_stall_after is None else _EarlyStallRollout
        rollout = rollout_type(
            sim,
            seed,
            name,
            prefix_steps,
            True,
            "assembly",
            True,
            spatial=True,
            recover_gripper=recover_gripper,
            learned_query_boundaries=learned_query_boundaries,
            recover_upward_line=recover_upward_line,
        )
        if early_stall_after is not None:
            return _early_stalled_prefix(rollout, predict, rejected, early_stall_after)
        return _failed_spatial_prefix(
            rollout,
            predict,
            rejected,
            min_staged_cubes=min_staged_cubes,
            max_staged_cubes=max_staged_cubes,
        )

    options = {
        "motions_per_query": motions_per_query,
        "recover_gripper": recover_gripper,
        **({"recover_upward_line": True} if recover_upward_line else {}),
        "learned_query_boundaries": learned_query_boundaries,
    }
    if early_stall_after is not None:
        options.update(
            early_stall_after=early_stall_after,
            prefix_steps=prefix_steps,
            max_staged_cubes=0,
            recover_joint_target=False,
        )
    elif bounded:
        options.update(
            min_staged_cubes=min_staged_cubes,
            max_staged_cubes=max_staged_cubes,
            prefix_steps=prefix_steps,
            recover_joint_target=False,
        )
    _collect_corrections(
        root,
        f"local/diamond-spatial-dagger-{domain}",
        checkpoint,
        group,
        episodes,
        candidates,
        prefix_steps,
        sample,
        domain=domain,
        motion_options=options,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=90)
    parser.add_argument("--prefix-steps", type=int, default=2400)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--motions-per-query", type=int, default=1)
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--min-staged-cubes", type=int, default=0)
    parser.add_argument("--max-staged-cubes", type=int, default=CUBE_COUNT)
    parser.add_argument(
        "--early-stall-after",
        type=int,
        help="earliest loose zero-staged boundary for a prefix with no staging or goal progress",
    )
    args = parser.parse_args()
    offsets = SEED_OFFSETS
    if args.early_stall_after is not None:
        offsets = EARLY_SEED_OFFSETS
    elif args.min_staged_cubes > 0 or args.max_staged_cubes < CUBE_COUNT:
        offsets = BOUNDED_SEED_OFFSETS
    if (
        offsets is not SEED_OFFSETS
        and args.seed_offset is None
        and args.max_attempts > TARGETED_SEED_BLOCK
    ):
        parser.error("Use an explicit --seed-offset for more than 10000 attempts")
    offset = offsets[args.domain] if args.seed_offset is None else args.seed_offset
    collect_spatial_recovery(
        args.checkpoint,
        args.root,
        args.device,
        args.group,
        args.episodes,
        seeds("train", offset, args.max_attempts),
        args.prefix_steps,
        domain=args.domain,
        motions_per_query=args.motions_per_query,
        recover_gripper=args.recover_gripper,
        recover_upward_line=args.recover_upward_line,
        early_stall_after=args.early_stall_after,
        min_staged_cubes=args.min_staged_cubes,
        max_staged_cubes=args.max_staged_cubes,
    )


if __name__ == "__main__":
    main()
