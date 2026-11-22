"""Collect strict expert assembly trajectories from a reset or the first supported lift."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import Expert, ExpertFailure
from .joint_history import JointHistory
from .learning import seeds
from .macro_rollout import LIFT_HOLD_STEPS, _LiftScore
from .motion import JointMove, MotionController, PoseMove
from .motion_context import HISTORY_COUNT, MotionHistory
from .motion_trace import MotionTracing
from .partial_demo import staged_assignments
from .recovery import (
    HELD_TURN_EVENT,
    RESET_REFERENCE_EVENT,
    RecoveryStart,
    _collect_corrections,
    _loose_rejection,
    _snapshot,
)
from .sim import FACE_NAMES, FACE_ROTATIONS, FPS, HOME, PLACEMENT_DOMAINS, DiamondSim, Layout

SEED_OFFSETS = {"grid": 700_000, "continuous": 710_000}
RESET_SEED_OFFSETS = {"grid": 720_000, "continuous": 730_000}
EXACT_DOWN_OFFSETS = {"grid": 740_000, "continuous": 750_000}
EXACT_DOWN_COUNTS = (2, 3, 4)
EXACT_DOWN_SEED_STRIDE = 3_000


def _layout_with_down_count(layout: Layout, seed: int, count: int) -> Layout:
    faces = layout.faces.copy()
    down = np.flatnonzero(faces == 1)
    missing = count - len(down)
    if missing == 0:
        return layout

    rng = np.random.default_rng([seed, count])
    if missing > 0:
        changed = rng.choice(np.flatnonzero(faces != 1), missing, replace=False)
        faces[changed] = 1
    else:
        changed = rng.choice(down, -missing, replace=False)
        faces[changed] = rng.choice((0, 2, 3, 4, 5), size=-missing)

    # Remove the original face rotation before applying the new face, keeping each sampled yaw.
    yaw = layout.rotations[changed] * FACE_ROTATIONS[layout.faces[changed]].inv()
    quaternions = layout.rotations.as_quat()
    quaternions[changed] = (yaw * FACE_ROTATIONS[faces[changed]]).as_quat()
    return replace(layout, faces=faces, rotations=Rotation.from_quat(quaternions))


class _PrefixFinished(Exception):
    def __init__(self, outcome: str, start: RecoveryStart | None = None) -> None:
        self.outcome = outcome
        self.start = start


class _ReferenceExpert(MotionTracing, Expert):
    def __init__(self, sim: DiamondSim, limit: int) -> None:
        super().__init__(sim)
        self.limit = limit
        self.joint_history = JointHistory()
        self.joint_history.reset(sim.state)
        self.lift = _LiftScore(sim)

    def _step(self, action: np.ndarray) -> None:
        if len(self.action_log) == self.limit:
            raise _PrefixFinished("prefix_limit")
        super()._step(action)
        self.joint_history.advance(self.sim.state)
        self.lift.observe(self.sim)
        if not self._inside_movement:
            self._check_boundary()

    def _move(self, target: np.ndarray, settle: int = 2) -> None:
        super()._move(target, settle)
        self._check_boundary()

    def _line(
        self, position: np.ndarray, orientation: Rotation, settle: int = 2, speed: float = 0.15
    ) -> None:
        super()._line(position, orientation, settle, speed)
        self._check_boundary()

    def _motion_prehistory(self) -> np.ndarray:
        sim = self.sim
        controller = MotionController(
            sim.model,
            initial=sim.state,
            nominal=HOME,
            frequency=FPS,
            read_pinch=lambda: sim.data.site_xpos[self.site],
            send=self._step,
        )
        history = MotionHistory()
        completed = [
            span for span in self.spans if span.stop - span.start == span.steps + span.motion.settle
        ]
        for span in completed[-HISTORY_COUNT:]:
            motion = span.motion
            if isinstance(motion, JointMove):
                position, frame, gripper = controller.forward_pose(motion.target)
                motion = PoseMove(position, frame, gripper, motion.steps, motion.settle)
            history.append(motion)
        return history.observe()

    def _check_boundary(self) -> None:
        supported = np.flatnonzero(self.lift.held >= LIFT_HOLD_STEPS)
        if len(supported) == 0:
            return
        if len(supported) != 1:
            raise _PrefixFinished("multiple_supported_cubes")
        idx = int(supported[0])
        needs_turn = self.sim.cube_rotations[idx].as_matrix()[2, 2] < 0.96
        if reason := _loose_rejection(self.sim, held_cube=idx, allow_held_turn=needs_turn):
            raise _PrefixFinished(reason)
        occupied = tuple(staged_assignments(self))
        start = _snapshot(
            self.sim,
            self.joint_history,
            len(self.action_log),
            HELD_TURN_EVENT if needs_turn else "held_recovery",
            len(occupied),
            occupied_slots=occupied,
            motion_prehistory=self._motion_prehistory(),
            held_cube=idx,
        )
        raise _PrefixFinished("supported_lift", start)


def collect_held_reference(
    root: Path,
    group: str,
    episodes: int,
    candidates: range,
    prefix_steps: int,
    *,
    domain: str = "grid",
    from_reset: bool = False,
    blue_down_count: int | None = None,
) -> None:
    if blue_down_count is not None and (
        blue_down_count not in EXACT_DOWN_COUNTS or not from_reset or group != "blue_down"
    ):
        raise ValueError(
            "An exact down count requires two to four cubes and --from-reset --group blue_down"
        )

    def sample(sim: DiamondSim, seed: int, _group: str, rejected: Counter[str]):
        if from_reset:
            if blue_down_count is not None:
                layout = _layout_with_down_count(sim.layout, seed, blue_down_count)
                if layout is not sim.layout:
                    sim.set_layout(layout)
                down = np.count_nonzero(sim.cube_rotations.as_matrix()[:, 2, 2] <= -0.96)
                if down != blue_down_count:
                    rejected["initial_blue_down_count_unstable"] += 1
                    return [], "initial_blue_down_count_unstable"
            history = JointHistory()
            history.reset(sim.state)
            start = _snapshot(
                sim,
                history,
                0,
                RESET_REFERENCE_EVENT,
                0,
                motion_prehistory=MotionHistory().observe(),
            )
            return [start], RESET_REFERENCE_EVENT
        try:
            _ReferenceExpert(sim, prefix_steps).run()
        except _PrefixFinished as done:
            starts = [] if done.start is None else [done.start]
            return starts, done.outcome
        except ExpertFailure as error:
            rejected[str(error).split(":")[0]] += 1
            return [], "expert_failure"
        return [], "no_supported_lift"

    reference = "full" if from_reset else "held"
    motion_options = (
        {"prefix_source": "reset", "prefix_steps": 0}
        if from_reset
        else {
            "prefix_source": "expert",
            "prefix_steps": prefix_steps,
            "stage_after_held_turn": True,
        }
    )
    name = f"{reference}-reference-{domain}"
    if blue_down_count is not None:
        motion_options["initial_blue_down_count"] = blue_down_count
        name += f"-down{blue_down_count}"
    _collect_corrections(
        root,
        f"local/diamond-{name}",
        None,
        group,
        episodes,
        candidates,
        None if from_reset else prefix_steps,
        sample,
        domain=domain,
        motion_options=motion_options,
        collection_outcome=f"{reference}_reference_assembly",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=90)
    parser.add_argument("--prefix-steps", type=int, default=600, help="limit for held prefixes")
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--from-reset", action="store_true", help="record complete expert runs")
    parser.add_argument(
        "--blue-down-count",
        type=int,
        choices=EXACT_DOWN_COUNTS,
        help="exact count for --from-reset --group blue_down",
    )
    args = parser.parse_args()
    offsets = RESET_SEED_OFFSETS if args.from_reset else SEED_OFFSETS
    offset = offsets[args.domain] if args.seed_offset is None else args.seed_offset
    if args.blue_down_count is not None and args.seed_offset is None:
        offset = EXACT_DOWN_OFFSETS[args.domain] + EXACT_DOWN_SEED_STRIDE * (
            args.blue_down_count - EXACT_DOWN_COUNTS[0]
        )
        if args.max_attempts > EXACT_DOWN_SEED_STRIDE:
            parser.error("Use --seed-offset for more than 3000 attempts per exact-count seed block")
    collect_held_reference(
        args.root,
        args.group,
        args.episodes,
        seeds("train", offset, args.max_attempts),
        args.prefix_steps,
        domain=args.domain,
        from_reset=args.from_reset,
        blue_down_count=args.blue_down_count,
    )


if __name__ == "__main__":
    main()
