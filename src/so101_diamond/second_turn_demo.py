"""Collect second-quarter turn targets after actual first-quarter ACT rollouts."""

import argparse
from pathlib import Path

from .expert import ExpertFailure
from .held_placement_eval import _cube_contacts, _staging_disturbed
from .held_turn_demo import _released_at_turn, collect
from .joint_history import JOINT_HISTORY
from .learning import _load_act
from .macro_rollout import LIFT_HOLD_STEPS, _MacroRollout, _predict_macros
from .motion_context import MOTION_HISTORY
from .recovery import _snapshot
from .sim import PLACEMENT_DOMAINS


class _FirstQuarterRollout(_MacroRollout):
    side_hold = 0
    saw_side_release = False
    staged_disturbed = False

    def _step_success(self, _assembly_succeeded):
        sim = self.sim
        contacts = _cube_contacts(sim)
        self.staged_disturbed |= _staging_disturbed(self.probe, self.occupied, *contacts)
        blue_z = sim.cube_rotations.as_matrix()[self.cube, 2, 2]
        on_side = abs(blue_z) <= 0.15 and _released_at_turn(sim, self.cube, *contacts)
        self.side_hold = self.side_hold + 1 if on_side else 0
        self.saw_side_release |= self.side_hold >= LIFT_HOLD_STEPS
        return False


def _sampler(args):
    import torch

    policy, preprocess, _ = _load_act(args.checkpoint, args.device)
    config = policy.config
    if not getattr(config, "use_spatial_motions", False) or config.use_pose_memory:
        raise ValueError("Expected a spatial motion ACT without fixed-cadence pose memory")
    if not 0 < args.motions_per_query <= config.chunk_size:
        raise ValueError("Motions per query must fit the first-quarter checkpoint")

    @torch.inference_mode()
    def sample(prefix, cube, occupied, seed):
        sim = prefix.sim
        rollout = _FirstQuarterRollout(
            sim,
            seed,
            "blue_down",
            args.prefix_steps,
            True,
            "held-turn",
            True,
            spatial=True,
            recover_gripper=args.recover_gripper,
            learned_query_boundaries=config.use_learned_query_boundaries,
            recover_upward_line=args.recover_upward_line,
        )
        rollout.probe, rollout.cube, rollout.occupied = prefix, cube, occupied
        rollout.last_command = sim.data.ctrl[sim.actions].copy()
        rollout.controller.target = rollout.last_command.copy()
        rollout.history = prefix.history.copy()
        rollout.motion_history.records[:] = prefix.motion_prehistory(rollout.controller)
        policy.reset()

        while True:
            observation = rollout.observe()
            if not config.use_joint_history:
                observation.pop(JOINT_HISTORY)
            if not config.use_motion_history:
                observation.pop(MOTION_HISTORY)
            actions = _predict_macros(policy, preprocess, [observation], args.motions_per_query)
            # The score observes control ticks, but captures only after the natural query boundary.
            result = rollout.run_predictions(actions[0])
            if rollout.staged_disturbed:
                raise ExpertFailure("first_quarter_disturbed_staged_cube")
            if result is not None:
                raise ExpertFailure(
                    "side_release_not_available_at_query"
                    if rollout.saw_side_release
                    else "no_side_release"
                )
            if (
                rollout.side_hold >= LIFT_HOLD_STEPS
                and float(sim.state[-1]) >= 0.28
                and rollout._read_pinch()[2] >= args.min_pinch_height_mm / 1000
            ):
                return _snapshot(
                    sim,
                    rollout.history,
                    len(prefix.action_log) + rollout.steps,
                    "second_quarter_turn",
                    len(occupied),
                    occupied_slots=tuple(sorted(occupied)),
                    motion_prehistory=rollout.motion_history.observe(),
                )

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="frozen ACT for the first quarter")
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes-per-stratum", type=int, default=30)
    parser.add_argument("--attempts-per-stratum", type=int, default=150)
    parser.add_argument("--max-staged", type=int, default=2)
    parser.add_argument("--prefix-steps", type=int, default=320)
    parser.add_argument("--min-pinch-height-mm", type=float, default=55)
    parser.add_argument("--motions-per-query", type=int, default=3)
    parser.add_argument("--recover-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recover-upward-line", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.prefix_steps < 1:
        parser.error("Prefix length must be positive")
    if not 0 <= args.min_pinch_height_mm < float("inf"):
        parser.error("Minimum pinch height must be finite and nonnegative")
    options = {name: value for name, value in vars(args).items() if name != "root"}
    collect(
        args.root,
        args.domain,
        args.episodes_per_stratum,
        args.attempts_per_stratum,
        args.max_staged,
        first_quarter=_sampler(args),
        first_quarter_options=options,
    )


if __name__ == "__main__":
    main()
