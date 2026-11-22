"""Collect strict teacher corrections at spatial ACT observation boundaries."""

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .expert import CLOSED, Expert
from .joint_history import JOINT_HISTORY
from .learning import _load_act, seeds
from .macro_rollout import LIFT_HOLD_STEPS, _MacroRollout, _predict_macros
from .motion_context import MOTION_HISTORY
from .partial_demo import staged_assignments
from .recovery import (
    CANDIDATES_PER_ROLLOUT,
    HELD_TURN_EVENT,
    STALL_DELAY,
    RecoveryStart,
    _collect_corrections,
    _loose_rejection,
    _snapshot,
)
from .scene import CUBE_COUNT
from .sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim

SEED_OFFSETS = {"grid": 670_000, "continuous": 680_000}
BELOW_MIN_STAGED = "below_min_staged_cubes"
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
    held_recovery: bool = False,
    held_turn_recovery: bool = False,
    min_staged_cubes: int = 0,
) -> tuple[list[RecoveryStart], str]:
    sim = rollout.sim
    history = rollout.history
    motion_history = rollout.motion_history
    assert history is not None and motion_history is not None
    initial_xy = sim.cube_positions[:, :2].copy()
    initial_arm = sim.state
    probe = Expert(sim)
    starts: dict[tuple[int, ...], RecoveryStart] = {}
    held_start: RecoveryStart | None = None
    prior_faults = (0, 0, 0)
    if min_staged_cubes:
        rejected.setdefault(BELOW_MIN_STAGED, 0)

    while True:
        if rollout.steps:
            held_cube = None
            allow_held_turn = False
            if held_recovery or held_turn_recovery:
                supported = np.flatnonzero(rollout.lift_score.held >= LIFT_HOLD_STEPS)
                if len(supported) == 1:
                    idx = int(supported[0])
                    blue_up = sim.cube_rotations[idx].as_matrix()[2, 2] >= 0.96
                    allow_held_turn = held_turn_recovery and not blue_up
                    if held_recovery or allow_held_turn:
                        held_cube = idx
            if reason := _loose_rejection(
                sim, held_cube=held_cube, allow_held_turn=allow_held_turn
            ):
                rejected[reason] += 1
            else:
                occupied = tuple(sorted(staged_assignments(probe)))
                if len(occupied) < min_staged_cubes:
                    rejected[BELOW_MIN_STAGED] += 1
                elif held_cube is not None:
                    if held_start is None or len(occupied) > held_start.staged_count:
                        held_start = _snapshot(
                            sim,
                            history,
                            rollout.steps,
                            HELD_TURN_EVENT if allow_held_turn else "held_recovery",
                            len(occupied),
                            occupied_slots=occupied,
                            motion_prehistory=motion_history.observe(),
                            held_cube=held_cube,
                        )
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
    if held_start is not None:
        return [held_start, *ranked[: CANDIDATES_PER_ROLLOUT - 1]], "prefix_limit"
    if not ranked:
        return [], "no_loose_state"
    selected = ranked[:CANDIDATES_PER_ROLLOUT]
    if () in starts and selected[-1].staged_count:
        # Retain one failed approach for the same episode as its highest-progress correction.
        selected[-1] = starts[()]
    return selected, "prefix_limit"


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
    held_recovery: bool = False,
    held_turn_recovery: bool = False,
    stage_after_held_turn: bool = False,
    min_staged_cubes: int = 0,
) -> None:
    import torch

    if motions_per_query < 1:
        raise ValueError("Motions per query must be positive")
    if not 0 <= min_staged_cubes <= CUBE_COUNT:
        raise ValueError(f"Minimum staged cubes must be between 0 and {CUBE_COUNT}")
    if stage_after_held_turn and not held_turn_recovery:
        raise ValueError("Staging after a held turn requires held turn recovery")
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

    @torch.inference_mode()
    def predict(observation: dict) -> np.ndarray:
        if not use_history:
            observation.pop(JOINT_HISTORY)
        if not use_motion_history:
            observation.pop(MOTION_HISTORY)
        return _predict_macros(policy, preprocess, [observation], motions_per_query)[0]

    def sample(sim: DiamondSim, seed: int, name: str, rejected: Counter[str]):
        policy.reset()
        rollout = _MacroRollout(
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
        return _failed_spatial_prefix(
            rollout,
            predict,
            rejected,
            held_recovery=held_recovery,
            held_turn_recovery=held_turn_recovery,
            min_staged_cubes=min_staged_cubes,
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
        motion_options={
            "motions_per_query": motions_per_query,
            "min_staged_cubes": min_staged_cubes,
            "recover_gripper": recover_gripper,
            **({"recover_upward_line": True} if recover_upward_line else {}),
            "learned_query_boundaries": learned_query_boundaries,
            **({"held_recovery": True} if held_recovery else {}),
            **({"held_turn_recovery": True} if held_turn_recovery else {}),
            **({"stage_after_held_turn": True} if stage_after_held_turn else {}),
        },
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
    parser.add_argument("--held-recovery", action="store_true")
    parser.add_argument("--held-turn-recovery", action="store_true")
    parser.add_argument("--stage-after-held-turn", action="store_true")
    parser.add_argument(
        "--min-staged-cubes",
        type=int,
        default=0,
        help="require at least this many cubes already seated at the intervention",
    )
    args = parser.parse_args()
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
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
        held_recovery=args.held_recovery,
        held_turn_recovery=args.held_turn_recovery,
        stage_after_held_turn=args.stage_after_held_turn,
        min_staged_cubes=args.min_staged_cubes,
    )


if __name__ == "__main__":
    main()
