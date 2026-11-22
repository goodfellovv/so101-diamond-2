"""Score ACT placing one physically held blue-up cube into a vacant staging slot."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import PICK_ORDER_DIRECTION, Expert, ExpertFailure
from .joint_history import JointHistory
from .learning import _load_act, _summary, seeds
from .macro_rollout import (
    LIFT_HOLD_STEPS,
    STAGED_RELEASE_MIN_JAW_RAD,
    _EpisodeDone,
    _LiftScore,
    _MacroRollout,
    _predict_macros,
    _SpecialistRefresh,
)
from .motion import JointMove, MotionController, PoseMove
from .motion_context import HISTORY_COUNT, QUERY_BOUNDARY_INDEX, MotionHistory
from .motion_trace import MotionTracing
from .partial_demo import staged_assignments
from .scene import CUBE_COUNT
from .sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

SEED_OFFSETS = {"grid": 92_000, "continuous": 94_000}
STRATUM_SEED_COUNT = 500
MAX_STEPS = 160
KEPT_SLOT_MIN_ARM_MOTION_RAD = 0.005


class _PickedForPlacement(Exception):
    """Stop the setup at the end of the designated staging grasp."""


def _cube_contacts(sim: DiamondSim) -> tuple[set[int], set[int]]:
    table = sim.model.geom("table").id
    supported, touched = set(), set()
    for contact in sim.data.contact:
        left, right = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
        if contact.geom1 == table:
            supported.add(right)
        elif contact.geom2 == table:
            supported.add(left)
        elif left and right:
            touched.update((left, right))
    return supported, touched


class _PlacementPrefix(MotionTracing, Expert):
    def __init__(self, sim: DiamondSim) -> None:
        super().__init__(sim)
        self.history = JointHistory()
        self.history.reset(sim.state)
        self.lift = _LiftScore(sim)
        self.capture_pick = False
        self.target_placement: tuple[int, int] | None = None

    def _step(self, action: np.ndarray) -> None:
        super()._step(action)
        self.history.advance(self.sim.state)
        self.lift.observe(self.sim)

    def _place(self, idx: int, slot: int) -> None:
        self.capture_pick = (idx, slot) == self.target_placement
        try:
            super()._place(idx, slot)
        finally:
            self.capture_pick = False

    def _pick(
        self, idx: int, cube_position: np.ndarray, orientation: Rotation
    ) -> tuple[np.ndarray, Rotation]:
        result = super()._pick(idx, cube_position, orientation)
        if self.capture_pick:
            raise _PickedForPlacement
        return result

    def start(self, seed: int, staged_count: int) -> tuple[int, int, dict[int, int]]:
        order = np.argsort(self.sim.cube_positions[:, :2] @ PICK_ORDER_DIRECTION).tolist()
        slots = np.random.default_rng(seed).permutation(CUBE_COUNT).tolist()
        cube, target_slot = self.target_placement = (order[staged_count], slots[staged_count])
        occupied = dict(zip(slots[:staged_count], order[:staged_count], strict=True))
        try:
            for idx, slot in zip(order[: staged_count + 1], slots[: staged_count + 1], strict=True):
                self._stage(idx, slot)
        except _PickedForPlacement:
            pass
        else:
            raise RuntimeError("Placement prefix did not encounter its designated grasp")

        if staged_assignments(self) != occupied:
            raise ExpertFailure("initial_staging_changed")
        if self.lift.held[cube] < LIFT_HOLD_STEPS:
            raise ExpertFailure("initial_two_pad_hold_missing")
        if self.sim.cube_rotations[cube].as_matrix()[2, 2] < 0.96:
            raise ExpertFailure("initial_cube_not_blue_up")
        supported, touched = _cube_contacts(self.sim)
        other_cubes = set(self.sim.cubes) - {self.sim.cubes[cube]}
        if not other_cubes <= supported or other_cubes & touched:
            raise ExpertFailure("initial_other_cubes_not_free_on_table")
        return cube, target_slot, occupied

    def motion_prehistory(self, controller: MotionController) -> np.ndarray:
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


def _staging_disturbed(
    probe: Expert, occupied: dict[int, int], supported: set[int], touched: set[int]
) -> bool:
    return any(
        probe.sim.cubes[cube] not in supported
        or probe.sim.cubes[cube] in touched
        or not probe._staged(cube, slot)
        for slot, cube in occupied.items()
    )


class _PlacementScore:
    def __init__(self, probe: Expert, cube: int, occupied: dict[int, int]) -> None:
        self.probe = probe
        self.cube = cube
        self.occupied = occupied
        self.vacant = tuple(slot for slot in range(CUBE_COUNT) if slot not in occupied)
        self.slot: int | None = None
        self.hold = 0
        self.disturbed = False

    def observe(self) -> bool:
        sim = self.probe.sim
        supported, touched = _cube_contacts(sim)
        self.disturbed |= _staging_disturbed(self.probe, self.occupied, supported, touched)
        slot = None
        active_body = sim.cubes[self.cube]
        if not self.disturbed and active_body in supported and active_body not in touched:
            slot = next((slot for slot in self.vacant if self.probe._staged(self.cube, slot)), None)
        self.hold = (self.hold if slot == self.slot else 0) + 1 if slot is not None else 0
        self.slot = slot
        return self.hold >= HOLD_STEPS


class _PlacementRollout(_MacroRollout):
    command_adjustment = None
    refresh_after_redirect = False
    refresh_at_kept_slot = False
    redirect_refreshes = 0
    kept_slot_gate_step = None
    kept_slot_refreshes = 0
    kept_slot_discarded_macros = 0
    _monitor_kept_grasp = False
    _kept_grasp_opened = False
    _last_queued_macro = 0

    def run_predictions(self, predictions: np.ndarray) -> dict | None:
        if self.refresh_after_redirect or self.refresh_at_kept_slot:
            self._last_queued_macro = self.macros + len(predictions)
        return super().run_predictions(predictions)

    def _jaw_closed(self) -> bool:
        return max(self.last_command[-1], self.sim.state[-1]) < STAGED_RELEASE_MIN_JAW_RAD

    def _send(self, command: np.ndarray) -> None:
        super()._send(command)
        if self._monitor_kept_grasp and not self._jaw_closed():
            self._kept_grasp_opened = True

    def _recovery_counts(self) -> tuple[int, int, int]:
        return (
            self.gripper_recoveries,
            self.line_recovery_attempts,
            self.joint_target_recoveries,
        )

    def _execute(self, prediction: np.ndarray) -> None:
        refresh = False
        kept_slot = False
        original = prediction
        if self.command_adjustment is not None:
            prediction, reason, observation = self.command_adjustment(
                prediction, self.sim.state, self.sim.observe, self.sim.limits,
                self.limit - self.steps,
            )
            self.adjustment_counts[reason] += 1
            if observation is not None:
                self.adjustment_observations.append({
                    "step": self.steps, "decision": reason, **observation,
                })
                if (
                    self.refresh_at_kept_slot
                    and self.kept_slot_gate_step is None
                    and observation.get("kept_slot_gate", False)
                ):
                    self.kept_slot_gate_step = self.steps
                    kept_slot = np.array_equal(prediction, original, equal_nan=True)
                refresh = (
                    (kept_slot or (self.refresh_after_redirect and observation.get("rerouted")))
                    and self.macros < self._last_queued_macro
                    and self._jaw_closed()
                    and not (
                        self.learned_query_boundaries and original[QUERY_BOUNDARY_INDEX] > 0
                    )
                )
        if refresh:
            steps, recoveries = self.steps, self._recovery_counts()
        if refresh and kept_slot:
            arm_before = self.sim.state[:-1].copy()
            command_before = self.last_command[:-1].copy()
            self._kept_grasp_opened = False
            self._monitor_kept_grasp = True
        try:
            super()._execute(prediction)
        finally:
            self._monitor_kept_grasp = False
        if (
            refresh
            and self.steps > steps
            and self._recovery_counts() == recoveries
            and self._jaw_closed()
        ):
            if kept_slot:
                if (
                    self._kept_grasp_opened
                    or np.max(np.abs(self.sim.state[:-1] - arm_before))
                    < KEPT_SLOT_MIN_ARM_MOTION_RAD
                    or np.max(np.abs(self.last_command[:-1] - command_before))
                    < KEPT_SLOT_MIN_ARM_MOTION_RAD
                ):
                    return
                self.kept_slot_refreshes += 1
                self.kept_slot_discarded_macros += self._last_queued_macro - self.macros
            else:
                self.redirect_refreshes += 1
            raise _SpecialistRefresh

    def _step_success(self, _assembly_succeeded: bool) -> bool:
        success = self.placement_score.observe()
        if self.placement_score.disturbed:
            raise _EpisodeDone(False)
        return success


def _run_case(
    policy, preprocess, prefix, cube, occupied, seed, group, args, *, command_adjustment=None
) -> dict:
    config = policy.config
    sim = prefix.sim
    rollout = _PlacementRollout(
        sim,
        seed,
        group,
        args.max_steps,
        config.use_joint_history,
        "held-placement",
        config.use_motion_history,
        spatial=True,
        recover_gripper=args.recover_gripper,
        learned_query_boundaries=config.use_learned_query_boundaries,
        recover_upward_line=args.recover_upward_line,
        recover_joint_target=args.recover_joint_target,
    )
    rollout.placement_score = score = _PlacementScore(prefix, cube, occupied)
    rollout.refresh_after_redirect = getattr(args, "refresh_after_redirect", False)
    rollout.refresh_at_kept_slot = getattr(args, "refresh_at_kept_slot", False)
    if command_adjustment is not None:
        rollout.command_adjustment = command_adjustment
        rollout.adjustment_counts = Counter()
        rollout.adjustment_observations = []
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history = prefix.history
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = prefix.motion_prehistory(rollout.controller)

    policy.reset()
    while True:
        observations = [rollout.observe()]
        commands = _predict_macros(policy, preprocess, observations, args.motions_per_query)[0]
        if (result := rollout.run_predictions(commands)) is not None:
            summary = {
                "seed": seed,
                "group": group,
                "arm_profile": sim.layout.arm_profile,
                "success": result["success"],
                "steps": result["steps"],
                "controller_failures": result["controller_failures"],
                **rollout.joint_target_report(),
                "released_slot": score.slot,
                "hold_steps": score.hold,
                "disturbed_staged_cube": score.disturbed,
            }
            if command_adjustment is not None:
                summary["carried_yaw"] = {
                    "decisions": dict(rollout.adjustment_counts),
                    "scored_observations": rollout.adjustment_observations,
                }
            if rollout.refresh_after_redirect:
                summary.update(
                    redirect_refreshes=rollout.redirect_refreshes, queries=rollout.queries
                )
            if rollout.refresh_at_kept_slot:
                summary.update(
                    kept_slot_gate_step=rollout.kept_slot_gate_step,
                    kept_slot_refreshes=rollout.kept_slot_refreshes,
                    kept_slot_discarded_macros=rollout.kept_slot_discarded_macros,
                    queries=rollout.queries,
                )
            return summary


def _rate(episodes: list[dict]) -> dict:
    if episodes:
        return _summary(sum(episode["success"] for episode in episodes), len(episodes))
    return {"successes": 0, "episodes": 0, "success_rate": None, "wilson_95": None}


def evaluate_held_placement(args: argparse.Namespace) -> dict:
    import torch

    policy, preprocess, _ = _load_act(args.checkpoint, args.device)
    config = policy.config
    if not (getattr(config, "use_spatial_motions", False) and config.use_motion_macros):
        raise ValueError("Expected an ACT checkpoint with spatial motion macros")
    if config.use_pose_memory:
        raise ValueError("Variable-length motions require disabling fixed-cadence RGB pose memory")
    if args.recover_joint_target and not config.use_joint_target_head:
        raise ValueError("Joint target recovery requires a checkpoint with learned joint targets")
    if args.motions_per_query > config.chunk_size:
        raise ValueError("Motions per query exceeds the predicted chunk length")

    strata = []
    with DiamondSim() as sim, torch.inference_mode():
        for domain in PLACEMENT_DOMAINS if args.domain == "both" else (args.domain,):
            for staged_count in range(CUBE_COUNT):
                episodes, rejected = [], Counter()
                offset = SEED_OFFSETS[domain] + STRATUM_SEED_COUNT * staged_count
                candidates = seeds("validation", offset, args.attempts_per_stratum)
                for trial, seed in enumerate(candidates):
                    group = FACE_NAMES[trial % len(FACE_NAMES)]
                    try:
                        sim.reset(seed, group, domain=domain)
                    except RuntimeError:
                        rejected["layout_sampling_failed"] += 1
                        continue
                    prefix = _PlacementPrefix(sim)
                    try:
                        cube, target_slot, occupied = prefix.start(seed, staged_count)
                    except ExpertFailure as error:
                        reason = str(error)
                        rejected[reason if reason.startswith("initial_") else "expert_failed"] += 1
                        continue
                    result = _run_case(
                        policy, preprocess, prefix, cube, occupied, seed, group, args
                    )
                    result.update(held_cube=cube, teacher_slot=target_slot, occupied=occupied)
                    episodes.append(result)
                    print(f"{domain} {staged_count} staged {seed} {result['success']}", flush=True)
                    if len(episodes) == args.episodes_per_stratum:
                        break
                strata.append(
                    {
                        "domain": domain,
                        "initial_staged": staged_count,
                        "seed_offset": offset,
                        "requested": args.episodes_per_stratum,
                        "admitted": len(episodes),
                        "attempted": len(episodes) + sum(rejected.values()),
                        "rejected": dict(rejected),
                        "quota_complete": len(episodes) == args.episodes_per_stratum,
                        "score": _rate(episodes),
                        "episodes": episodes,
                    }
                )
    return {
        "checkpoint": args.checkpoint,
        "objective": "held-placement",
        "split": "validation",
        "max_steps": args.max_steps,
        "motions_per_query": args.motions_per_query,
        "recover_gripper": args.recover_gripper,
        "recover_upward_line": args.recover_upward_line,
        **({"recover_joint_target": True} if args.recover_joint_target else {}),
        "overall": _rate([episode for stratum in strata for episode in stratum["episodes"]]),
        "strata": strata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--domain", choices=("both", *PLACEMENT_DOMAINS), default="both")
    parser.add_argument("--episodes-per-stratum", type=int, default=4)
    parser.add_argument("--attempts-per-stratum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--motions-per-query", type=int, default=1)
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--recover-joint-target", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.episodes_per_stratum <= args.attempts_per_stratum <= STRATUM_SEED_COUNT:
        parser.error("Require 1 ≤ episodes per stratum ≤ attempts per stratum ≤ 500")
    if not 0 < args.max_steps <= MAX_STEPS or args.motions_per_query < 1:
        parser.error("Require 1–160 steps and a positive motion count")
    report = evaluate_held_placement(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
