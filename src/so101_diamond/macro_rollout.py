"""Evaluate ACT motion predictions with the robot-only SO-101 controller."""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import cycle
from pathlib import Path

import mujoco
import numpy as np

from .compression_demo import StagedSim
from .cube_labels import POSE_SIZE, POSITION_ORIGIN_M, POSITION_SCALE_M
from .joint_history import JointHistory
from .learning import _episode_result, _load_act, _Rollout, _summary, seeds
from .motion import (
    SPEED,
    CartesianLine,
    JointMove,
    Motion,
    MotionController,
    MotionFailure,
    PoseMove,
)
from .motion_context import (
    JOINT_TARGET_SIZE,
    MOTION_HISTORY,
    MOTION_OUTPUT_SIZE,
    QUERY_BOUNDARY_INDEX,
    MotionHistory,
)
from .placement_routing import (
    ASSEMBLY_RECOVERY_STALL_TICKS,
    MIDPOINT_CONFIRM_MAX_GAP_TICKS,
    MIDPOINT_RECOVERY_TICK_LIMIT,
    STAGED_YAW_TOLERANCE_DEG,
    STAGING_CENTERS,
    AssemblyRecoveryRouting,
    LateAssemblyRouting,
    LiftRecoveryRouting,
    MidpointRecoveryRouting,
    PlacementRouting,
    TurnRouting,
    near_grasp_centers,
    rgb_staged_grasp_slot,
)
from .placement_routing import estimated_cubes_staged as _estimated_cubes_staged
from .scene import CUBE_COUNT, HALF_CUBE
from .sim import ANGLE_TOLERANCE, FACE_NAMES, FPS, HOME, PLACEMENT_DOMAINS, DiamondSim
from .stage_three import DEFAULT_TIMEOUT_TICKS, StageThreeRouting, load_stage_three_gate
from .waypoint_labels import TaskPhase

OBJECTIVE_STEP_LIMITS = {"assembly": 2400, "first-lift": 600, "compression": 900}
LIFT_Z_M = 0.060
LIFT_HOLD_STEPS = 3
LIFT_HOLD_THRESHOLD = 0.95
NEARBY_GRIPPER_TARGET_M = 0.035
UPWARD_LINE_MAX_DISTANCE_M = 0.035
UPWARD_LINE_MIN_HEIGHT_M = 0.050
JOINT_TARGET_MAX_POSITION_ERROR_M = 0.015
JOINT_TARGET_MAX_HEIGHT_ERROR_M = 0.008
TURN_ORIENTATION_THRESHOLD = 0.95
STAGED_RELEASE_MIN_JAW_RAD = 0.28
STAGED_RELEASE_MIN_PINCH_Z_M = 0.040
STAGED_RELEASE_MODES = ("off", "audit", "required")


def decode_motion(
    values: np.ndarray, limits: np.ndarray, remaining: int, *, spatial: bool = False
) -> Motion:
    """Decode one motion head output in robot units."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (MOTION_OUTPUT_SIZE,) or not np.isfinite(values).all():
        raise ValueError("Expected 20 finite motion predictions")
    if remaining < 1:
        raise ValueError("A motion requires at least one control tick")
    steps, settle = np.rint(np.expm1(np.clip(values[17:19], 0, np.log1p(remaining)))).astype(int)
    smooth = values[:2].argmax() == 0
    if smooth and not spatial:
        joints = np.clip(values[2:8], limits[:, 0], limits[:, 1])
        return JointMove(joints, int(steps), max(int(settle), int(steps == 0)))

    position = POSITION_ORIGIN_M + POSITION_SCALE_M * values[8:11]
    x = values[11:14]
    x_norm = np.linalg.norm(x)
    if x_norm < 1e-8:
        raise ValueError("Missing predicted first orientation axis")
    x = x / x_norm
    y = values[14:17] - x * np.dot(x, values[14:17])
    y_norm = np.linalg.norm(y)
    if y_norm < 1e-8:
        raise ValueError("Missing independent predicted second orientation axis")
    y = y / y_norm
    frame = np.column_stack((x, y, np.cross(x, y)))
    if smooth:
        gripper = float(np.clip(values[2], *limits[-1]))
        return PoseMove(position, frame, gripper, int(steps), max(int(settle), int(steps == 0)))
    speed = float(np.exp(np.clip(values[19], np.log(0.01), np.log(0.20))))
    return CartesianLine(position, frame, speed, int(settle))


class _EpisodeDone(Exception):
    def __init__(self, success: bool) -> None:
        self.success = success


class _SpecialistRefresh(Exception):
    """Interrupt the active specialist chunk for a fresh observation."""


class _SpecialistTimeout(_SpecialistRefresh):
    """Refresh the observation at an assembly specialist's last servo tick."""


class _StageThreeRefresh(_SpecialistRefresh):
    """Return to B1 from the actually issued prefix of a last-cube command."""


_PlacementTimeout = _SpecialistTimeout


class _LiftScore:
    """Evaluation-only score for one sustained two-pad lift."""

    def __init__(self, sim: DiamondSim) -> None:
        self.pads = {
            sim.model.geom(name).id: bit for name, bit in (("fixed_pad", 1), ("moving_pad", 2))
        }
        self.cubes = {body: index for index, body in enumerate(sim.cubes)}
        self.held = np.zeros(len(self.cubes), dtype=int)
        self.lifted = np.zeros(len(self.cubes), dtype=bool)
        self.peak_height_mm = 0.0

    def pad_support(self, sim: DiamondSim) -> np.ndarray:
        support = np.zeros(len(self.cubes), dtype=np.uint8)
        for contact in sim.data.contact:
            pad, other = contact.geom1, contact.geom2
            if other in self.pads:
                pad, other = other, pad
            cube = self.cubes.get(sim.model.geom_bodyid[other])
            if pad in self.pads and cube is not None:
                support[cube] |= self.pads[pad]
        return support

    def observe(self, sim: DiamondSim) -> bool:
        support = self.pad_support(sim)
        heights = sim.cube_positions[:, 2]
        self.peak_height_mm = max(self.peak_height_mm, 1000 * float(heights.max()))
        eligible = (support == 3) & (heights >= LIFT_Z_M)
        self.held = (self.held + 1) * eligible
        self.lifted |= self.held >= LIFT_HOLD_STEPS
        return bool(self.lifted.any())


class _MacroRollout(_Rollout):
    staged_handoff: dict | None = None
    first_physics_lift_step: int | None = None
    midpoint_recovery_routing: MidpointRecoveryRouting | None = None
    midpoint_staging_scores: dict[int, dict[str, int]] | None = None
    primary_adjustment = None
    adjust_primary = False
    stage_three_routing: StageThreeRouting | None = None

    def __init__(
        self,
        sim: DiamondSim,
        seed: int,
        group: str,
        limit: int,
        use_history: bool,
        objective: str,
        use_motion_history: bool,
        spatial: bool = False,
        recover_gripper: bool = False,
        *,
        learned_query_boundaries: bool = False,
        recover_upward_line: bool = False,
        recover_joint_target: bool = False,
        staged_yaw_tolerance_deg: float | None = None,
        protect_staged_grasps: bool = False,
        audit_staged_grasps: bool = False,
        staged_release_gate: str = "off",
    ) -> None:
        history = JointHistory() if use_history else None
        initial = sim.state
        if history is not None:
            history.reset(initial)
        super().__init__(sim, seed, group, history=history)
        self.limit = limit
        self.spatial = spatial
        self.recover_gripper = recover_gripper
        self.recover_upward_line = recover_upward_line
        self.recover_joint_target = recover_joint_target
        self.learned_query_boundaries = learned_query_boundaries
        self.queries = 0
        self.boundary_refreshes = 0
        self.staged_cadence_step: int | None = None
        self.staged_yaw_tolerance_deg = staged_yaw_tolerance_deg
        self.staged_release_gate = staged_release_gate
        if staged_release_gate != "off":
            self.staged_handoff = {"first_candidate": None, "first_latch": None, "blocked": 0}
            self.staged_handoff_kinematics = mujoco.MjData(sim.model)
        self.protect_staged_grasps = protect_staged_grasps
        self.audit_staged_grasps = audit_staged_grasps
        self.staged_grasp_poses: np.ndarray | None = None
        self.staged_grasps = {"rgb_candidates": 0, "vetoes": 0}
        if audit_staged_grasps:
            self.staged_grasps.update(eligible_closures=0, physics_targets=0, matching_slots=0)
        self.first_staged_grasp_candidate: int | None = None
        self.placement_routing: PlacementRouting | None = None
        self.turn_routing: TurnRouting | None = None
        self.lift_recovery_routing: LiftRecoveryRouting | None = None
        self.late_assembly_routing: LateAssemblyRouting | None = None
        self.assembly_recovery_routing: AssemblyRecoveryRouting | None = None
        self.first_lift_only = objective == "first-lift"
        self.lift_score = _LiftScore(sim)
        self.motion_history = MotionHistory() if use_motion_history else None
        self.macros = 0
        self.controller_failures = 0
        self.gripper_recoveries = 0
        self.line_recovery_attempts = 0
        self.joint_target_candidates = 0
        self.joint_target_recoveries = 0
        self.peak_staging_cubes = 0
        self.peak_goal_cubes = 0
        self.last_command = initial
        self.controller = MotionController(
            sim.model,
            initial=initial,
            nominal=HOME,
            frequency=FPS,
            read_pinch=self._read_pinch,
            send=self._send,
        )

    def observe(self, renderer: mujoco.Renderer | None = None) -> dict:
        observation = super().observe(renderer)
        if self.motion_history is not None:
            observation[MOTION_HISTORY] = self.motion_history.observe()
        return observation

    def use_staged_cadence(self, poses: np.ndarray) -> bool:
        if self.staged_cadence_step is None and _estimated_cubes_staged(
            poses, yaw_tolerance_deg=self.staged_yaw_tolerance_deg
        ):
            if self.staged_handoff is None or self._check_staged_release():
                self.staged_cadence_step = self.steps
        return self.staged_cadence_step is not None

    def _check_staged_release(self) -> bool:
        trace = self.staged_handoff
        assert trace is not None
        jaw = float(self.sim.state[-1])
        pinch_z = float(self._read_pinch(self.staged_handoff_kinematics)[2])
        released = jaw >= STAGED_RELEASE_MIN_JAW_RAD and pinch_z >= STAGED_RELEASE_MIN_PINCH_Z_M
        accept = released or self.staged_release_gate == "audit"
        if accept or trace["first_candidate"] is None:
            # Physics is only logged. The decision above uses measured joints and robot FK.
            staged = self._physical_staging(self.sim.cube_positions)
            snapshot = {
                "step": self.steps,
                "jaw_rad": jaw,
                "pinch_z_m": pinch_z,
                "release_clearance": released,
                "physics_staged_cubes": int(staged.any(0).sum()),
                "physics_two_pad_cube_indices": np.flatnonzero(
                    self.lift_score.pad_support(self.sim) == 3
                ).tolist(),
            }
            if trace["first_candidate"] is None:
                trace["first_candidate"] = snapshot
            if accept:
                trace["first_latch"] = snapshot
        if not accept:
            trace["blocked"] += 1
        return accept

    def _read_pinch(self, data: mujoco.MjData | None = None) -> np.ndarray:
        if data is None:
            data = self.controller.kinematics
        data.qpos[self.sim.joint_addresses] = self.sim.state
        mujoco.mj_kinematics(self.sim.model, data)
        return data.site_xpos[self.controller.site]

    def _send(self, command: np.ndarray) -> None:
        self.last_command = np.clip(command, self.sim.limits[:, 0], self.sim.limits[:, 1])
        success = self.sim.step(self.last_command)
        self.steps += 1
        if self.primary_adjustment is not None:
            self.primary_adjustment.observe_jaw(float(self.sim.state[-1]))
        if self.history is not None:
            self.history.advance(self.sim.state)
        success = self._step_success(success)
        if success or self.steps == self.limit:
            raise _EpisodeDone(success)
        routes = (
            self.placement_routing,
            self.turn_routing,
            self.late_assembly_routing,
            self.assembly_recovery_routing,
            self.midpoint_recovery_routing,
        )
        if any(route is not None and route.timed_out(self.steps) for route in routes):
            raise _SpecialistTimeout
        lift = self.lift_recovery_routing
        if lift is not None and lift.started_at is not None:
            if lift.timed_out(self.steps):
                raise _SpecialistTimeout
            if lift.refresh_on_ascent(self._read_pinch()[2], self.sim.state[-1]):
                raise _SpecialistRefresh
        stage_three = self.stage_three_routing
        if (
            stage_three is not None
            and stage_three.active
            and stage_three.advance(self.steps, float(self.sim.state[-1]))
        ):
            raise _StageThreeRefresh

    def _step_success(self, assembly_succeeded: bool) -> bool:
        lifted = self.lift_score.observe(self.sim)
        if lifted and self.first_physics_lift_step is None:
            self.first_physics_lift_step = self.steps
        return lifted if self.first_lift_only else assembly_succeeded

    def _sample_progress(self) -> None:
        if self.first_lift_only:
            return
        goal = self.sim.goal_pose_metrics()["cubes_within_pose_tolerance"]
        self.peak_goal_cubes = max(self.peak_goal_cubes, goal)
        centers = self.sim.cube_positions
        seated = self._physical_staging(centers)
        self.peak_staging_cubes = max(self.peak_staging_cubes, int(seated.any(0).sum()))
        if self.midpoint_staging_scores is not None:
            self._score_midpoint_staging(seated)

    def _score_midpoint_staging(self, seated: np.ndarray) -> None:
        """Score a released stage at a motion boundary, independently of RGB routing."""
        route = self.midpoint_recovery_routing
        if route is None or route.started_at is None:
            return
        assert self.midpoint_staging_scores is not None
        released = seated.copy()
        if released.any():
            from .held_placement_eval import _cube_contacts

            supported, touched = _cube_contacts(self.sim)
            for cube, (body, joint) in enumerate(
                zip(self.sim.cubes, self.sim.cube_joints, strict=True)
            ):
                dof = int(joint.dofadr[0])
                velocity = self.sim.data.qvel[dof : dof + 6]
                if (
                    body not in supported
                    or body in touched
                    or np.linalg.norm(velocity[:3]) > 0.01
                    or np.linalg.norm(velocity[3:]) > 0.25
                ):
                    released[cube] = False
        count = int(released.any(0).sum())
        record = self.midpoint_staging_scores.setdefault(
            route.started_at,
            {"physics_released_staged_at_start": count, "physics_peak_released_staged": count},
        )
        record["physics_peak_released_staged"] = max(record["physics_peak_released_staged"], count)

    def midpoint_recovery_report(self) -> dict:
        route = self.midpoint_recovery_routing
        assert route is not None
        report = route.report(self.steps)
        if self.midpoint_staging_scores is not None:
            for interval in report["midpoint_recovery_intervals"]:
                interval.update(self.midpoint_staging_scores[interval["start_step"]])
        return report

    def _physical_staging(self, centers: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
        frames = self.sim.cube_rotations.as_matrix()
        goals = self.sim.goal_rotations.as_matrix()
        orientation = (np.einsum("iac,jac->ij", frames, goals) - 1) / 2
        return (
            (distances <= 0.007)
            & (np.abs(centers[:, 2:3] - HALF_CUBE) <= 0.004)
            & (orientation >= np.cos(1.5 * ANGLE_TOLERANCE))
        )

    def _staged_grasp_veto(self, motion: PoseMove) -> bool:
        if (
            not (self.protect_staged_grasps or self.audit_staged_grasps)
            or self.staged_grasp_poses is None
            or self.staged_cadence_step is not None
            or motion.gripper > 0.22
            or self.last_command[-1] < 0.32
            or self.sim.state[-1] < 0.34
        ):
            return False
        pinch = self._read_pinch()
        target = motion.position
        if (
            not (0.012 <= pinch[2] <= 0.034 and 0.012 <= target[2] <= 0.034)
            or np.linalg.norm(pinch[:2] - target[:2]) > 0.012
            or abs(pinch[2] - target[2]) > 0.012
        ):
            return False
        slot = rgb_staged_grasp_slot(self.staged_grasp_poses, pinch, target)
        if self.audit_staged_grasps:
            centers = self.sim.cube_positions
            near = near_grasp_centers(centers, pinch, target)
            actual = self._physical_staging(centers)[near].any(axis=0)
            self.staged_grasps["eligible_closures"] += 1
            self.staged_grasps["physics_targets"] += int(actual.any())
            if slot is not None and actual[slot]:
                self.staged_grasps["matching_slots"] += 1
        if slot is None:
            return False
        self.staged_grasps["rgb_candidates"] += 1
        if self.first_staged_grasp_candidate is None:
            self.first_staged_grasp_candidate = self.steps
        if self.protect_staged_grasps:
            self.staged_grasps["vetoes"] += 1
        return self.protect_staged_grasps

    def _bounded_joint_move(self, motion: JointMove) -> JointMove:
        span = np.max(np.abs(motion.target - self.last_command) / SPEED)
        minimum_steps = int(np.ceil(span * FPS * 1.5))
        return JointMove(motion.target, max(motion.steps, minimum_steps), motion.settle)

    def _gripper_only(self, motion: PoseMove) -> PoseMove:
        position, frame, _ = self.controller.forward_pose(self.last_command)
        if np.linalg.norm(motion.position - position) > NEARBY_GRIPPER_TARGET_M:
            raise MotionFailure("Rejected pose is outside the gripper recovery range")
        target = np.r_[self.last_command[:5], motion.gripper]
        recovery = self._bounded_joint_move(JointMove(target, motion.steps, motion.settle))
        self.gripper_recoveries += 1
        self.controller.execute(recovery)
        return PoseMove(position, frame, motion.gripper, recovery.steps, recovery.settle)

    def _recover_joint_target(self, motion: PoseMove, arm: np.ndarray) -> PoseMove | None:
        self.joint_target_candidates += 1
        target = np.r_[arm, motion.gripper]
        limits = self.sim.limits
        if (
            not np.isfinite(target).all()
            or np.any(target < limits[:, 0])
            or np.any(target > limits[:, 1])
        ):
            return None
        position, frame, gripper = self.controller.forward_pose(target)
        delta = position - motion.position
        if (
            np.linalg.norm(delta) > JOINT_TARGET_MAX_POSITION_ERROR_M
            or abs(delta[2]) > JOINT_TARGET_MAX_HEIGHT_ERROR_M
            or not self.controller.joint_path_above_table(target, self.sim.state)
        ):
            return None
        recovery = self._bounded_joint_move(JointMove(target, motion.steps, motion.settle))
        self.joint_target_recoveries += 1
        before = self.steps
        try:
            self.controller.execute(recovery)
        except _SpecialistRefresh as refresh:
            if self.motion_history is not None and not isinstance(refresh, _StageThreeRefresh):
                elapsed = self.steps - before
                actual = self.controller.forward_pose(self.last_command)
                self.motion_history.append(
                    PoseMove(
                        *actual, min(elapsed, recovery.steps), max(0, elapsed - recovery.steps)
                    )
                )
            raise
        return PoseMove(position, frame, gripper, recovery.steps, recovery.settle)

    def joint_target_report(self) -> dict[str, int]:
        if not self.recover_joint_target:
            return {}
        return {
            "joint_target_candidates": self.joint_target_candidates,
            "joint_target_recoveries": self.joint_target_recoveries,
        }

    def _retry_upward_line(self, motion: CartesianLine) -> CartesianLine:
        delta = motion.position - self._read_pinch()
        if (
            motion.position[2] < UPWARD_LINE_MIN_HEIGHT_M
            or delta[2] <= 0
            or np.linalg.norm(delta) > UPWARD_LINE_MAX_DISTANCE_M
        ):
            raise MotionFailure("Rejected line is outside the upward recovery range")
        self.controller.target = self.last_command.astype(float)
        self.line_recovery_attempts += 1
        self.controller.execute(motion, relax_line_rotation=True)
        _, effective_frame, _ = self.controller.forward_pose(self.last_command)
        return replace(motion, frame=effective_frame)

    def _execute(self, prediction: np.ndarray) -> None:
        remaining = self.limit - self.steps
        if self.adjust_primary:
            prediction = self.primary_adjustment.apply(
                prediction,
                self.sim.state,
                self.primary_observe,
                self.sim.limits,
                remaining,
                self.steps,
            )
        prediction = np.asarray(prediction)
        joint_target = None
        if prediction.shape == (MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE,):
            joint_target = prediction[MOTION_OUTPUT_SIZE:]
            prediction = prediction[:MOTION_OUTPUT_SIZE]
        motion = decode_motion(prediction, self.sim.limits, remaining, spatial=self.spatial)
        if isinstance(motion, PoseMove) and self._staged_grasp_veto(motion):
            self._send(self.last_command)
            raise _SpecialistRefresh
        if isinstance(motion, JointMove):
            # Preserve the arm's nominal velocity for uncertain duration predictions.
            motion = self._bounded_joint_move(motion)
        elif isinstance(motion, CartesianLine):
            # Bound allocation for malformed predictions before creating interpolation ticks.
            distance = np.linalg.norm(motion.position - self._read_pinch())
            if distance * FPS > max(10_000, remaining) * motion.speed:
                raise MotionFailure("Predicted Cartesian segment is out of reach")
        self.controller.target = self.last_command.astype(float)
        before = self.steps
        try:
            self.controller.execute(motion)
        except MotionFailure:
            if isinstance(motion, PoseMove) and self.steps == before:
                recovered = (
                    self._recover_joint_target(motion, joint_target)
                    if self.recover_joint_target and joint_target is not None
                    else None
                )
                if recovered is not None:
                    motion = recovered
                elif self.recover_gripper:
                    motion = self._gripper_only(motion)
                else:
                    raise
            elif self.recover_upward_line and isinstance(motion, CartesianLine):
                motion = self._retry_upward_line(motion)
            else:
                raise
        self._sample_progress()
        if self.motion_history is not None:
            self.motion_history.append(motion)

    def _record_recovery_motion(self, *, rejected: bool) -> None:
        for route in (self.lift_recovery_routing, self.assembly_recovery_routing):
            if route is not None:
                route.record_motion(rejected=rejected)

    def run_motion(self, prediction: np.ndarray) -> dict | None:
        self.macros += 1
        before = self.steps
        try:
            try:
                self._execute(prediction)
            except (ValueError, MotionFailure):
                self.controller_failures += 1
                self._record_recovery_motion(rejected=True)
                self._send(self.last_command)
            except _StageThreeRefresh:
                self.controller.target = self.last_command.astype(float)
                if self.motion_history is not None:
                    # The next query sees only the prefix actually issued during this motion.
                    elapsed = self.steps - before
                    motion = decode_motion(
                        prediction[:MOTION_OUTPUT_SIZE],
                        self.sim.limits,
                        self.limit - before,
                        spatial=self.spatial,
                    )
                    if isinstance(motion, JointMove):
                        actual = JointMove(self.last_command, elapsed, 0)
                    else:
                        position, frame, jaw = self.controller.forward_pose(self.last_command)
                        if isinstance(motion, CartesianLine):
                            actual = CartesianLine(position, frame, motion.speed, 0)
                        else:
                            actual = PoseMove(position, frame, jaw, elapsed, 0)
                    self.motion_history.append(actual)
                raise
            else:
                self._record_recovery_motion(rejected=False)
        except _EpisodeDone as done:
            self._sample_progress()
            result = _episode_result(self.sim, self.seed, self.group, done.success, self.steps)
            result.update(macros=self.macros, controller_failures=self.controller_failures)
            if self.recover_gripper:
                result["gripper_recoveries"] = self.gripper_recoveries
            if self.recover_upward_line:
                result["line_recovery_attempts"] = self.line_recovery_attempts
            result.update(self.joint_target_report())
            if self.protect_staged_grasps or self.audit_staged_grasps:
                result["staged_grasps"] = self.staged_grasps
                result["first_staged_grasp_candidate_step"] = self.first_staged_grasp_candidate
            if self.learned_query_boundaries:
                result.update(queries=self.queries, boundary_refreshes=self.boundary_refreshes)
            if self.first_lift_only:
                result.update(
                    supported_lift_step=self.steps if done.success else 0,
                    peak_height_mm=self.lift_score.peak_height_mm,
                )
            else:
                result.update(
                    cubes_lifted=int(self.lift_score.lifted.sum()),
                    peak_cubes_in_staging_tolerance=self.peak_staging_cubes,
                    peak_cubes_in_goal_tolerance=self.peak_goal_cubes,
                )
            return result
        return None

    def run_predictions(self, predictions: np.ndarray) -> dict | None:
        self.queries += 1
        refresh_hook = (
            getattr(self.primary_adjustment, "refresh_after_motion", None)
            if self.adjust_primary
            else None
        )
        for index, prediction in enumerate(predictions):
            failures = self.controller_failures
            recoveries = self.gripper_recoveries, self.line_recovery_attempts
            joint_recoveries = self.joint_target_recoveries
            pending = len(predictions) - index - 1
            check_refresh = refresh_hook is not None and pending > 0
            if check_refresh:
                start_step = self.steps
                start_jaw = max(self.last_command[-1], self.sim.state[-1])
            try:
                result = self.run_motion(prediction)
            except _SpecialistRefresh:
                self._sample_progress()
                return None
            if (
                result is not None
                or self.controller_failures != failures
                or (self.gripper_recoveries, self.line_recovery_attempts) != recoveries
                or self.joint_target_recoveries != joint_recoveries
            ):
                # Reobserve whenever the commanded motion could not be executed as predicted.
                return result
            if (
                self.learned_query_boundaries
                and pending > 0
                and prediction[QUERY_BOUNDARY_INDEX] > 0
            ):
                self.boundary_refreshes += 1
                return None
            if check_refresh and self.steps > start_step:
                jaw = max(self.last_command[-1], self.sim.state[-1])
                if refresh_hook(start_step, self.steps, start_jaw, jaw, pending):
                    return None
        return None


def _predict_macros(policy, preprocess, observations: list[dict], count: int) -> np.ndarray:
    commands, _ = _predict_macro_batch(policy, preprocess, observations, count)
    return commands


def _predict_macro_batch(
    policy, preprocess, observations: list[dict], count: int, *, with_poses: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    commands, poses, _ = _predict_macro_outputs(
        policy, preprocess, observations, count, with_poses=with_poses
    )
    return commands, poses


def _macro_inputs(preprocess, observations: list[dict]) -> dict:
    import torch

    batch = {}
    single = len(observations) == 1
    for key, value in observations[0].items():
        frames = value if single else np.stack([example[key] for example in observations])
        tensor = torch.from_numpy(frames)
        if key.startswith("observation.images."):
            channels_first = (2, 0, 1) if single else (0, 3, 1, 2)
            tensor = tensor.permute(channels_first).float().div_(255)
        batch[key] = tensor.unsqueeze(0) if single else tensor
    return preprocess(batch)


def _pose_estimates(estimated, count: int) -> np.ndarray:
    if estimated.shape != (count, CUBE_COUNT, POSE_SIZE):
        raise ValueError("Expected a batch of estimated cube poses")
    return estimated.float().cpu().numpy()


def _predict_macro_outputs(
    policy,
    preprocess,
    observations: list[dict],
    count: int,
    *,
    with_poses: bool = False,
    with_phase: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    inputs = _macro_inputs(preprocess, observations)
    poses = None
    phases = None
    joint_target = getattr(getattr(policy, "config", None), "use_joint_target_head", False)
    if with_phase or joint_target:
        options = {"with_joint_fallback": True} if joint_target else {}
        output, estimated, logits = policy.predict_motion_chunk_with_routing(inputs, **options)
    elif with_poses:
        output, estimated = policy.predict_motion_chunk_with_poses(inputs)
    else:
        output = policy.predict_motion_chunk(inputs)
    if with_phase:
        if logits is None or logits.shape != (len(observations), len(TaskPhase)):
            raise ValueError("Expected learned phase logits from the primary checkpoint")
        phases = logits.float().cpu().numpy()
    if with_poses or with_phase:
        poses = _pose_estimates(estimated, len(observations))
    if output.ndim != 3 or output.shape[0] != len(observations):
        raise ValueError("Expected motion predictions for the active rollouts")
    if output.shape[1] < count:
        raise ValueError("Motions per query exceeds the predicted chunk length")
    width = MOTION_OUTPUT_SIZE + (JOINT_TARGET_SIZE if joint_target else 0)
    if output.shape[2] != width:
        raise ValueError(f"Expected motion prediction width {width}")
    return output[:, :count].float().cpu().numpy(), poses, phases


def _load_pose_observer(
    checkpoint: str, device: str, primary, *, label: str = "lift"
) -> Callable[[list[dict]], np.ndarray]:
    import torch

    policy, preprocess, _ = _load_act(checkpoint, device)
    config = policy.config
    if getattr(config, "use_pose_memory", False):
        raise ValueError(f"The {label} observer cannot use fixed-cadence pose memory")
    if (
        config.image_features != primary.config.image_features
        or config.robot_state_feature != primary.config.robot_state_feature
    ):
        raise ValueError(
            f"Primary and {label} observer checkpoints must use matching RGB and joints"
        )
    encoder = getattr(policy, "pose_encoder", None)
    camera_keys = tuple(getattr(policy, "pose_camera_keys", ()))
    if not callable(encoder) or not camera_keys or set(camera_keys) != set(config.image_features):
        raise ValueError(f"The {label} observer requires an RGB pose encoder")
    encoder.eval()

    @torch.inference_mode()
    def estimate(observations: list[dict]) -> np.ndarray:
        inputs = _macro_inputs(preprocess, observations)
        poses = encoder([inputs[key] for key in camera_keys], inputs["observation.state"])
        return _pose_estimates(poses, len(observations))[0]

    return estimate


_load_lift_observer = _load_pose_observer


def _load_lift_hold_classifier(
    checkpoint: str, device: str
) -> Callable[[dict[str, np.ndarray]], bool]:
    from .held_orientation import HeldFace, load_held_orientation

    classify = load_held_orientation(checkpoint, device)

    def accepts(observation: dict[str, np.ndarray]) -> bool:
        probability = 1.0 - float(classify(observation)[HeldFace.ABSENT])
        return LIFT_HOLD_THRESHOLD <= probability <= 1.0

    return accepts


def _load_turn_classifier(
    checkpoint: str, device: str, threshold: float
) -> Callable[[dict[str, np.ndarray]], bool]:
    from .held_orientation import HeldFace, load_held_orientation

    classify = load_held_orientation(checkpoint, device)

    def accepts(observation: dict[str, np.ndarray]) -> bool:
        probability = float(classify(observation)[HeldFace.DOWN])
        return threshold <= probability <= 1

    return accepts


def _validate_staged_policy(primary, specialist, *, label: str = "staged") -> None:
    if not callable(getattr(specialist, "predict_motion_chunk", None)) or not all(
        getattr(policy.config, "use_motion_macros", False) for policy in (primary, specialist)
    ):
        raise ValueError("Both checkpoints must predict ACT motion chunks")
    if getattr(specialist.config, "use_pose_memory", False):
        raise ValueError(f"The {label} checkpoint cannot use fixed-cadence pose memory")
    schema_flags = ("use_spatial_motions", "use_joint_history", "use_motion_history")
    if (
        primary.config.image_features != specialist.config.image_features
        or primary.config.robot_state_feature != specialist.config.robot_state_feature
        or any(
            getattr(primary.config, flag, False) != getattr(specialist.config, flag, False)
            for flag in schema_flags
        )
    ):
        raise ValueError(
            f"Primary and {label} checkpoints must use matching RGB and motion schemas"
        )


def _predict_specialist(
    rollout: _MacroRollout,
    observations: list[dict],
    specialist: tuple,
    count: int,
    *,
    commands: np.ndarray | None = None,
) -> np.ndarray:
    if getattr(rollout, "primary_adjustment", None) is not None:
        rollout.adjust_primary = False
    stage_three = rollout.stage_three_routing
    if stage_three is not None and stage_three.actor is not specialist:
        stage_three.finish(rollout.steps, "preempted")
    policy, preprocess = specialist
    rollout.staged_grasp_poses = None
    rollout.learned_query_boundaries = getattr(policy.config, "use_learned_query_boundaries", False)
    if commands is None:
        return _predict_macros(policy, preprocess, observations, count)
    return commands


def _predict_handoff(
    rollout: _MacroRollout,
    observations: list[dict],
    primary: tuple,
    specialist: tuple,
    motions_per_query: int,
    staged_motions_per_query: int,
) -> np.ndarray:
    if rollout.staged_cadence_step is None:
        commands, poses = _predict_macro_batch(
            *primary, observations, motions_per_query, with_poses=True
        )
        if not rollout.use_staged_cadence(poses[0]):
            rollout.staged_grasp_poses = poses[0]
            return commands

    return _predict_specialist(rollout, observations, specialist, staged_motions_per_query)


def _primary_chunk(rollout, primary, commands, estimate, count, *, compressing=False):
    if rollout.stage_three_routing is not None:
        rollout.stage_three_routing.finish(rollout.steps, "preempted")
    rollout.learned_query_boundaries = getattr(
        primary[0].config, "use_learned_query_boundaries", False
    )
    rollout.staged_grasp_poses = None if compressing else estimate
    if getattr(rollout, "primary_adjustment", None) is not None:
        rollout.adjust_primary = not compressing
    return commands[:, :count]


def _predict_assembly_handoff(
    rollout: _MacroRollout,
    observations: list[dict],
    primary: tuple,
    placement: tuple | None,
    motions_per_query: int,
    placement_motions_per_query: int,
    *,
    turn: tuple | None = None,
    second_turn: tuple | None = None,
    turn_observer: Callable[[list[dict]], np.ndarray] | None = None,
    turn_classifier: Callable[[dict[str, np.ndarray]], bool] | None = None,
    turn_motions_per_query: int = 3,
    lift_recovery: tuple | None = None,
    lift_recovery_motions_per_query: int = 6,
    lift_observer: Callable[[list[dict]], np.ndarray] | None = None,
    lift_hold_classifier: Callable[[dict[str, np.ndarray]], bool] | None = None,
    late_assembly: tuple | None = None,
    late_assembly_motions_per_query: int = 3,
    assembly_recovery: tuple | None = None,
    assembly_recovery_motions_per_query: int = 3,
    midpoint_recovery: tuple | None = None,
    midpoint_recovery_motions_per_query: int = 1,
    staged: tuple | None = None,
    staged_motions_per_query: int | None = None,
) -> np.ndarray:
    if rollout.staged_cadence_step is not None:
        assert staged_motions_per_query is not None
        return _predict_specialist(
            rollout, observations, staged or primary, staged_motions_per_query
        )

    pinch = rollout._read_pinch()
    jaw = float(observations[0]["observation.state"][-1])
    midpoint = rollout.midpoint_recovery_routing if midpoint_recovery is not None else None
    if midpoint is not None:
        if midpoint.timed_out(rollout.steps):
            midpoint.finish(rollout.steps, "timeout")
        if any(
            route is not None and route.started_at is not None
            for route in (
                rollout.placement_routing,
                rollout.turn_routing,
                rollout.lift_recovery_routing,
                rollout.late_assembly_routing,
                rollout.assembly_recovery_routing,
            )
        ):
            midpoint.veto_specialist()
    recovery = None
    if assembly_recovery is not None:
        recovery = rollout.assembly_recovery_routing
        assert recovery is not None
        if recovery.timed_out(rollout.steps):
            recovery.finish(rollout.steps, "timeout")
    late = None
    if late_assembly is not None:
        late = rollout.late_assembly_routing
        assert late is not None
        if late.timed_out(rollout.steps):
            late.finish(rollout.steps, "timeout")
    lift = None
    if lift_recovery is not None:
        lift = rollout.lift_recovery_routing
        assert lift is not None
        if lift.timed_out(rollout.steps):
            lift.finish(rollout.steps, "timeout")
        elif lift.started_at is not None:
            if lift_hold_classifier is not None:
                confirmed = lift.can_observe_classifier(pinch, jaw) and lift_hold_classifier(
                    observations[0]
                )
                if confirmed:
                    lift.first_rgb_lift_step = rollout.steps
            else:
                confirmed = lift.can_observe_lift(pinch, jaw)
                if confirmed and lift_observer is not None:
                    estimate = lift_observer(observations)
                    confirmed = lift.observe_lift(rollout.steps, estimate, pinch, jaw)
            if not confirmed:
                return _predict_specialist(
                    rollout, observations, lift_recovery, lift_recovery_motions_per_query
                )
            if lift_hold_classifier is not None or lift_observer is not None:
                lift.finish(rollout.steps, "lifted")
    routes = []
    if placement is not None:
        assert rollout.placement_routing is not None
        routes.append((rollout.placement_routing, placement, placement_motions_per_query))
    if turn is not None:
        assert rollout.turn_routing is not None
        routes.append((rollout.turn_routing, turn, turn_motions_per_query))
    active = next((item for item in routes if item[0].started_at is not None), None)
    first_turn_commands = None
    if active is not None:
        route, actor, cadence = active
        if route.timed_out(rollout.steps):
            route.finish(rollout.steps, "timeout")
            active = None
        else:
            if second_turn is not None and isinstance(route, TurnRouting):
                if route.second_turn_step is not None:
                    actor = second_turn
                elif route.side_release_clearance(pinch, jaw):
                    first_turn_commands, turn_poses = _predict_macro_batch(
                        *actor, observations, cadence, with_poses=True
                    )
                    if route.side_released(turn_poses[0], pinch, jaw):
                        route.second_turn_step = rollout.steps
                        return _predict_specialist(rollout, observations, second_turn, cadence)
                active = route, actor, cadence
            if not route.release_clearance(pinch, jaw):
                return _predict_specialist(
                    rollout, observations, actor, cadence, commands=first_turn_commands
                )

    count = motions_per_query
    if staged is None and staged_motions_per_query is not None:
        count = max(count, staged_motions_per_query)
    commands, poses, phases = _predict_macro_outputs(
        *primary, observations, count, with_poses=True, with_phase=bool(routes)
    )
    estimate = poses[0]
    all_staged = recovery is not None and (
        recovery.observe_progress(rollout.steps, estimate) == CUBE_COUNT
    )
    if lift is not None:
        lifted = lift.observe_lift(rollout.steps, estimate, pinch, jaw)
        if lift.started_at is not None:
            if not lifted:
                return _predict_specialist(
                    rollout, observations, lift_recovery, lift_recovery_motions_per_query
                )
            lift.finish(rollout.steps, "lifted")
    if active is not None:
        route, actor, cadence = active
        if not route.released(estimate, pinch, jaw):
            return _predict_specialist(
                rollout, observations, actor, cadence, commands=first_turn_commands
            )
        route.finish(rollout.steps, "released")

    compression_ready = staged_motions_per_query is not None and rollout.use_staged_cadence(
        estimate
    )
    if midpoint is not None and midpoint.started_at is not None:
        if compression_ready:
            midpoint.finish(rollout.steps, "staged")
        else:
            slots = midpoint.observe(rollout.steps, estimate, pinch, jaw)
            midpoint_commands = None
            if midpoint.exit_observer is not None:
                midpoint_commands, midpoint_estimates = _predict_macro_batch(
                    *midpoint_recovery,
                    observations,
                    midpoint_recovery_motions_per_query,
                    with_poses=True,
                )
                slots = midpoint.exit_observer.observe(
                    rollout.steps, midpoint_estimates[0], pinch, jaw
                )
            if slots is not None and midpoint.entry_slots < slots:
                midpoint.finish(rollout.steps, "slot_gain")
                return _primary_chunk(rollout, primary, commands, estimate, motions_per_query)
            return _predict_specialist(
                rollout,
                observations,
                midpoint_recovery,
                midpoint_recovery_motions_per_query,
                commands=midpoint_commands,
            )
    if recovery is not None and recovery.started_at is not None:
        if compression_ready or all_staged:
            recovery.finish(rollout.steps, "staged")
        else:
            return _predict_specialist(
                rollout, observations, assembly_recovery, assembly_recovery_motions_per_query
            )

    if compression_ready:
        if late is not None and late.started_at is not None:
            late.finish(rollout.steps, "staged")
        if staged is not None:
            return _predict_specialist(rollout, observations, staged, staged_motions_per_query)
        motions_per_query = staged_motions_per_query
    elif late is not None and (
        late.started_at is not None or late.can_enter(rollout.steps, estimate, pinch, jaw)
    ):
        if late.started_at is None:
            late.started_at = rollout.steps
        return _predict_specialist(
            rollout, observations, late_assembly, late_assembly_motions_per_query
        )
    elif phases is not None and np.isfinite(phases[0]).all():
        phase = int(phases[0].argmax())
        for route, actor, cadence in routes:
            if isinstance(route, TurnRouting) and (
                turn_classifier is not None or turn_observer is not None
            ):
                if not route.can_observe_entry(rollout.steps, phase, pinch, jaw):
                    continue
                if turn_classifier is not None:
                    eligible = turn_classifier(observations[0])
                else:
                    eligible = route.can_enter(
                        rollout.steps, phase, turn_observer(observations), pinch, jaw
                    )
            else:
                eligible = route.can_enter(rollout.steps, phase, estimate, pinch, jaw)
            if eligible:
                route.started_at = rollout.steps
                return _predict_specialist(rollout, observations, actor, cadence)
    if lift is not None and rollout.staged_cadence_step is None and lift.can_enter(rollout.steps):
        lift.start(rollout.steps, pinch[2])
        return _predict_specialist(
            rollout, observations, lift_recovery, lift_recovery_motions_per_query
        )
    if not (compression_ready or all_staged):
        trigger = recovery.trigger(rollout.steps) if recovery is not None else None
        if midpoint is not None and (
            trigger is None or (trigger == "rejections" and midpoint.intercept_rejections)
        ):
            slots = midpoint.observe(rollout.steps, estimate, pinch, jaw)
            midpoint_trigger = trigger or "stalled"
            midpoint.rejection_triggers += int(trigger == "rejections")
            if midpoint.can_enter(rollout.steps, slots, trigger=midpoint_trigger):
                if recovery is not None and trigger == "rejections":
                    recovery.rejection_streak = 0
                midpoint.start(rollout.steps, slots, trigger=midpoint_trigger)
                if rollout.midpoint_staging_scores is not None:
                    rollout._score_midpoint_staging(
                        rollout._physical_staging(rollout.sim.cube_positions)
                    )
                return _predict_specialist(
                    rollout, observations, midpoint_recovery, midpoint_recovery_motions_per_query
                )
        if recovery is not None and trigger is not None:
            recovery.start(rollout.steps, trigger)
            return _predict_specialist(
                rollout, observations, assembly_recovery, assembly_recovery_motions_per_query
            )

    stage_three = rollout.stage_three_routing
    if (
        stage_three is not None
        and not compression_ready
        and stage_three.select(rollout.steps, observations[0])
    ):
        return _predict_specialist(
            rollout, observations, stage_three.actor, stage_three.motions_per_query
        )
    return _primary_chunk(
        rollout, primary, commands, estimate, motions_per_query, compressing=compression_ready
    )


_predict_placement_handoff = _predict_assembly_handoff


def evaluate_macro(
    checkpoint: str,
    device: str,
    group: str,
    candidates: range,
    limit: int,
    batch_size: int = 1,
    *,
    domain: str = "grid",
    objective: str = "assembly",
    motions_per_query: int = 1,
    staged_motions_per_query: int | None = None,
    staged_checkpoint: str | None = None,
    staged_yaw_tolerance_deg: float | None = None,
    placement_checkpoint: str | None = None,
    placement_motions_per_query: int = 3,
    turn_checkpoint: str | None = None,
    second_turn_checkpoint: str | None = None,
    turn_observer_checkpoint: str | None = None,
    turn_orientation_classifier: str | None = None,
    turn_orientation_threshold: float = TURN_ORIENTATION_THRESHOLD,
    turn_motions_per_query: int = 3,
    lift_recovery_checkpoint: str | None = None,
    lift_recovery_motions_per_query: int = 6,
    lift_observer_checkpoint: str | None = None,
    lift_hold_classifier: str | None = None,
    lift_start_at_reset: bool = False,
    lift_calibrated_handoff: bool = False,
    late_assembly_checkpoint: str | None = None,
    late_assembly_motions_per_query: int = 3,
    stage_three_checkpoint: str | None = None,
    stage_three_slots_checkpoint: str | None = None,
    stage_three_carried_checkpoint: str | None = None,
    stage_three_motions_per_query: int = 3,
    stage_three_timeout_ticks: int = DEFAULT_TIMEOUT_TICKS,
    assembly_recovery_checkpoint: str | None = None,
    assembly_recovery_motions_per_query: int = 3,
    assembly_recovery_before_first_stage: bool = False,
    midpoint_recovery_checkpoint: str | None = None,
    midpoint_recovery_motions_per_query: int = 1,
    midpoint_confirm_gap_ticks: int = 0,
    midpoint_intercept_rejections: bool = False,
    midpoint_recovery_ticks: int = MIDPOINT_RECOVERY_TICK_LIMIT,
    midpoint_stall_ticks: int = ASSEMBLY_RECOVERY_STALL_TICKS,
    midpoint_recovery_exit_poses: str = "primary",
    audit_midpoint_staging: bool = False,
    recover_gripper: bool = False,
    recover_upward_line: bool = False,
    recover_joint_target: bool = False,
    protect_staged_grasps: bool = False,
    audit_staged_grasps: bool = False,
    staged_release_gate: str = "off",
    primary_adjustment_factory: Callable | None = None,
) -> dict:
    """Execute an initial part of each predicted motion chunk and score measured outcomes."""
    import torch

    if limit < 1 or batch_size < 1 or motions_per_query < 1 or not candidates:
        raise ValueError("Episodes, step limit, batch size and motions per query must be positive")
    if group not in ("mixed", *FACE_NAMES) or domain not in PLACEMENT_DOMAINS:
        raise ValueError("Unknown layout group or domain")
    if objective not in OBJECTIVE_STEP_LIMITS:
        raise ValueError("Unknown evaluation objective")
    if primary_adjustment_factory is not None and (
        objective != "assembly" or batch_size != 1 or assembly_recovery_checkpoint is None
    ):
        raise ValueError("Primary adjustment requires batch-one assembly with recovery routing")
    stage_three_paths = (
        stage_three_checkpoint, stage_three_slots_checkpoint, stage_three_carried_checkpoint
    )
    if any(path is not None for path in stage_three_paths) and (
        not all(stage_three_paths)
        or objective != "assembly"
        or batch_size != 1
        or stage_three_motions_per_query < 1
        or stage_three_timeout_ticks < 1
    ):
        raise ValueError(
            "Stage three requires all three checkpoints, assembly, batch size 1 and positive limits"
        )
    staged_grasp_diagnostics = protect_staged_grasps or audit_staged_grasps
    if staged_grasp_diagnostics and objective != "assembly":
        raise ValueError("Staged grasp protection and audit require assembly")
    if late_assembly_checkpoint is not None:
        if objective != "assembly" or batch_size != 1 or late_assembly_motions_per_query < 1:
            raise ValueError("Late assembly requires assembly, batch size 1 and positive cadence")
        if staged_motions_per_query is None:
            staged_motions_per_query = motions_per_query
        if staged_yaw_tolerance_deg is None:
            staged_yaw_tolerance_deg = STAGED_YAW_TOLERANCE_DEG
    if staged_motions_per_query is not None and (
        objective != "assembly" or staged_motions_per_query < 1
    ):
        raise ValueError("Staged motions per query must be positive and require assembly")
    if staged_checkpoint is not None and (
        objective != "assembly" or staged_motions_per_query is None or batch_size != 1
    ):
        raise ValueError("A staged checkpoint requires assembly, staged cadence and batch size 1")
    if staged_release_gate not in STAGED_RELEASE_MODES:
        raise ValueError("Unknown staged release mode")
    if staged_release_gate != "off" and staged_checkpoint is None:
        raise ValueError("Compression release clearance requires a staged checkpoint")
    if staged_yaw_tolerance_deg is not None and (
        staged_motions_per_query is None or not 0 <= staged_yaw_tolerance_deg <= 180
    ):
        raise ValueError("Staged yaw tolerance must be between 0 and 180 degrees and needs cadence")
    if placement_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or placement_motions_per_query < 1
    ):
        raise ValueError("Placement routing requires assembly, batch size 1 and positive cadence")
    if turn_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or turn_motions_per_query < 1
    ):
        raise ValueError("Turn routing requires assembly, batch size 1 and positive cadence")
    if second_turn_checkpoint is not None and turn_checkpoint is None:
        raise ValueError("Second-turn routing requires a first turn checkpoint")
    if turn_observer_checkpoint is not None and (
        turn_checkpoint is None or second_turn_checkpoint is None or batch_size != 1
    ):
        raise ValueError("A turn observer requires both turn checkpoints and batch size 1")
    if turn_orientation_classifier is not None:
        if turn_checkpoint is None or second_turn_checkpoint is None or batch_size != 1:
            raise ValueError(
                "A turn orientation classifier requires both turn actors and batch size 1"
            )
        if not 0 < turn_orientation_threshold <= 1:
            raise ValueError("Turn orientation threshold must be in (0, 1]")
    if lift_recovery_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or lift_recovery_motions_per_query < 1
    ):
        raise ValueError("Lift recovery requires assembly, batch size 1 and positive cadence")
    if lift_observer_checkpoint is not None and lift_recovery_checkpoint is None:
        raise ValueError("A lift observer requires a lift-recovery checkpoint")
    if lift_recovery_checkpoint is None and (
        lift_hold_classifier is not None or lift_start_at_reset
    ):
        raise ValueError("Lift classifier and reset entry require a lift-recovery checkpoint")
    if lift_hold_classifier is not None and lift_observer_checkpoint is not None:
        raise ValueError("Choose one lift confirmation model")
    if lift_calibrated_handoff and lift_hold_classifier is None:
        raise ValueError("Calibrated lift handoff requires a held classifier")
    if assembly_recovery_before_first_stage and assembly_recovery_checkpoint is None:
        raise ValueError("Early stall recovery requires an assembly-recovery checkpoint")
    if assembly_recovery_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or assembly_recovery_motions_per_query < 1
    ):
        raise ValueError("Assembly recovery requires assembly, batch size 1 and positive cadence")
    if midpoint_recovery_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or midpoint_recovery_motions_per_query < 1
    ):
        raise ValueError("Midpoint recovery requires assembly, batch size 1 and positive cadence")
    if not 0 <= midpoint_confirm_gap_ticks <= MIDPOINT_CONFIRM_MAX_GAP_TICKS:
        raise ValueError(
            f"Midpoint confirmation gap must be 0–{MIDPOINT_CONFIRM_MAX_GAP_TICKS} ticks"
        )
    if midpoint_confirm_gap_ticks and midpoint_recovery_checkpoint is None:
        raise ValueError("A midpoint confirmation gap requires a midpoint recovery checkpoint")
    if midpoint_intercept_rejections and (
        midpoint_recovery_checkpoint is None or assembly_recovery_checkpoint is None
    ):
        raise ValueError("Midpoint rejection interception requires both recovery checkpoints")
    if midpoint_recovery_ticks < 1:
        raise ValueError("Midpoint recovery ticks must be positive")
    if midpoint_stall_ticks < 1:
        raise ValueError("Midpoint stall ticks must be positive")
    if (
        midpoint_stall_ticks != ASSEMBLY_RECOVERY_STALL_TICKS
        and midpoint_recovery_checkpoint is None
    ):
        raise ValueError("Changing midpoint stall ticks requires a midpoint recovery checkpoint")
    if midpoint_recovery_exit_poses not in ("primary", "midpoint"):
        raise ValueError("Midpoint recovery exit poses must be primary or midpoint")
    use_midpoint_exit_poses = midpoint_recovery_exit_poses == "midpoint"
    if use_midpoint_exit_poses and midpoint_recovery_checkpoint is None:
        raise ValueError("Midpoint exit poses require a midpoint recovery checkpoint")
    if midpoint_recovery_checkpoint is None and (
        midpoint_recovery_ticks != MIDPOINT_RECOVERY_TICK_LIMIT or audit_midpoint_staging
    ):
        raise ValueError("Midpoint duration and staging audit require a midpoint checkpoint")
    simulation = DiamondSim
    if objective == "compression":
        if group not in ("mixed", "blue_up"):
            raise ValueError("Compression starts require the blue_up group")
        simulation = StagedSim
        group = "blue_up"
    policy, preprocess, _ = _load_act(checkpoint, device)
    if not callable(getattr(policy, "predict_motion_chunk", None)):
        raise ValueError("Expected an ACT checkpoint with a motion head")
    if (
        staged_motions_per_query is not None
        or staged_grasp_diagnostics
        or stage_three_checkpoint is not None
    ) and not callable(getattr(policy, "predict_motion_chunk_with_poses", None)):
        raise ValueError("Staging options require RGB pose estimates from the motion policy")
    if getattr(policy.config, "use_pose_memory", False):
        raise ValueError("Variable-length motions require disabling fixed-cadence RGB pose memory")
    use_history = getattr(policy.config, "use_joint_history", False)
    use_motion_history = getattr(policy.config, "use_motion_history", False)
    spatial = getattr(policy.config, "use_spatial_motions", False)
    if staged_grasp_diagnostics and not spatial:
        raise ValueError("Staged grasp protection and audit require a spatial motion policy")
    learned_query_boundaries = getattr(policy.config, "use_learned_query_boundaries", False)
    if recover_gripper and not spatial:
        raise ValueError("Gripper recovery requires a spatial motion policy")
    if placement_checkpoint is not None or turn_checkpoint is not None:
        if not callable(getattr(policy, "predict_motion_chunk_with_routing", None)) or not getattr(
            policy.config, "active_target_loss_weight", 0
        ):
            task = "Placement" if placement_checkpoint is not None else "Turn"
            raise ValueError(f"{task} routing requires learned phase logits in the primary ACT")
    lift_observer = None
    if lift_observer_checkpoint is not None:
        lift_observer = _load_lift_observer(lift_observer_checkpoint, device, policy)
    lift_classifier = None
    if lift_hold_classifier is not None:
        lift_classifier = _load_lift_hold_classifier(lift_hold_classifier, device)
    turn_observer = None
    if turn_observer_checkpoint is not None and turn_orientation_classifier is None:
        if turn_observer_checkpoint == lift_observer_checkpoint:
            turn_observer = lift_observer
        else:
            turn_observer = _load_pose_observer(
                turn_observer_checkpoint, device, policy, label="turn"
            )
    turn_classifier = None
    if turn_orientation_classifier is not None:
        turn_classifier = _load_turn_classifier(
            turn_orientation_classifier, device, turn_orientation_threshold
        )
    placement = None
    if placement_checkpoint is not None:
        placement_policy, placement_preprocess, _ = _load_act(placement_checkpoint, device)
        _validate_staged_policy(policy, placement_policy, label="placement")
        if placement_motions_per_query > placement_policy.config.chunk_size:
            raise ValueError("Placement cadence exceeds the placement checkpoint's chunk length")
        placement = placement_policy, placement_preprocess
    turn = second_turn = None
    if turn_checkpoint is not None:
        turn_policy, turn_preprocess, _ = _load_act(turn_checkpoint, device)
        _validate_staged_policy(policy, turn_policy, label="turn")
        if turn_motions_per_query > turn_policy.config.chunk_size:
            raise ValueError("Turn cadence exceeds the turn checkpoint's chunk length")
        turn = turn_policy, turn_preprocess
        if second_turn_checkpoint is not None:
            if not callable(getattr(turn_policy, "predict_motion_chunk_with_poses", None)):
                raise ValueError(
                    "The first turn ACT must provide RGB poses for second-turn routing"
                )
            second_policy, second_preprocess, _ = _load_act(second_turn_checkpoint, device)
            _validate_staged_policy(policy, second_policy, label="second turn")
            if turn_motions_per_query > second_policy.config.chunk_size:
                raise ValueError("Turn cadence exceeds the second turn checkpoint's chunk length")
            second_turn = second_policy, second_preprocess
    lift_recovery = None
    if lift_recovery_checkpoint is not None:
        if not callable(getattr(policy, "predict_motion_chunk_with_poses", None)):
            raise ValueError("Lift recovery requires RGB pose estimates from the primary ACT")
        lift_policy, lift_preprocess, _ = _load_act(lift_recovery_checkpoint, device)
        _validate_staged_policy(policy, lift_policy, label="first-lift")
        if lift_recovery_motions_per_query > lift_policy.config.chunk_size:
            raise ValueError("Lift recovery cadence exceeds the checkpoint's chunk length")
        lift_recovery = lift_policy, lift_preprocess
    late_assembly = None
    if late_assembly_checkpoint is not None:
        late_policy, late_preprocess, _ = _load_act(late_assembly_checkpoint, device)
        _validate_staged_policy(policy, late_policy, label="late assembly")
        if late_assembly_motions_per_query > late_policy.config.chunk_size:
            raise ValueError("Late assembly cadence exceeds the checkpoint's chunk length")
        late_assembly = late_policy, late_preprocess
    stage_three = None
    stage_three_gate = None
    if stage_three_checkpoint is not None:
        stage_three_policy, stage_three_preprocess, _ = _load_act(stage_three_checkpoint, device)
        _validate_staged_policy(policy, stage_three_policy, label="stage-three assembly")
        if stage_three_motions_per_query > stage_three_policy.config.chunk_size:
            raise ValueError("Stage-three assembly cadence exceeds the checkpoint's chunk length")
        stage_three = stage_three_policy, stage_three_preprocess
        stage_three_gate = load_stage_three_gate(
            stage_three_slots_checkpoint, stage_three_carried_checkpoint, device
        )
    assembly_recovery = None
    if assembly_recovery_checkpoint is not None:
        if not callable(getattr(policy, "predict_motion_chunk_with_poses", None)):
            raise ValueError("Assembly recovery requires RGB pose estimates from the primary ACT")
        recovery_policy, recovery_preprocess, _ = _load_act(assembly_recovery_checkpoint, device)
        _validate_staged_policy(policy, recovery_policy, label="assembly recovery")
        if assembly_recovery_motions_per_query > recovery_policy.config.chunk_size:
            raise ValueError("Assembly recovery cadence exceeds the checkpoint's chunk length")
        assembly_recovery = recovery_policy, recovery_preprocess
    midpoint_recovery = None
    if midpoint_recovery_checkpoint is not None:
        if not callable(getattr(policy, "predict_motion_chunk_with_poses", None)):
            raise ValueError("Midpoint recovery requires RGB pose estimates from the primary ACT")
        midpoint_policy, midpoint_preprocess, _ = _load_act(midpoint_recovery_checkpoint, device)
        _validate_staged_policy(policy, midpoint_policy, label="midpoint recovery")
        if use_midpoint_exit_poses and not callable(
            getattr(midpoint_policy, "predict_motion_chunk_with_poses", None)
        ):
            raise ValueError("The midpoint recovery checkpoint must provide RGB poses for its exit")
        if midpoint_recovery_motions_per_query > midpoint_policy.config.chunk_size:
            raise ValueError("Midpoint recovery cadence exceeds the checkpoint's chunk length")
        midpoint_recovery = midpoint_policy, midpoint_preprocess
    specialist = None
    if staged_checkpoint is not None:
        staged_policy, staged_preprocess, _ = _load_act(staged_checkpoint, device)
        _validate_staged_policy(policy, staged_policy)
        if staged_motions_per_query > staged_policy.config.chunk_size:
            raise ValueError("Staged cadence exceeds the staged checkpoint's chunk length")
        specialist = staged_policy, staged_preprocess
    if recover_joint_target and not any(
        getattr(actor[0].config, "use_joint_target_head", False)
        for actor in (
            (policy, preprocess),
            specialist,
            placement,
            turn,
            second_turn,
            lift_recovery,
            late_assembly,
            stage_three,
            assembly_recovery,
            midpoint_recovery,
        )
        if actor is not None
    ):
        raise ValueError("Joint target recovery requires a checkpoint with learned joint targets")

    groups = FACE_NAMES if group == "mixed" else (group,)
    pending = iter(zip(candidates, cycle(groups), strict=False))
    first = simulation()
    size = min(batch_size, len(candidates))
    by_seed = {}

    def start(sim: DiamondSim, request: tuple[int, str]) -> _MacroRollout:
        seed, name = request
        sim.reset(seed, name, domain=domain)
        rollout = _MacroRollout(
            sim,
            seed,
            name,
            limit,
            use_history,
            objective,
            use_motion_history,
            spatial,
            recover_gripper,
            learned_query_boundaries=learned_query_boundaries,
            recover_upward_line=recover_upward_line,
            recover_joint_target=recover_joint_target,
            staged_yaw_tolerance_deg=staged_yaw_tolerance_deg,
            protect_staged_grasps=protect_staged_grasps,
            audit_staged_grasps=audit_staged_grasps,
            staged_release_gate=staged_release_gate,
        )
        if placement is not None:
            rollout.placement_routing = PlacementRouting()
        if turn is not None:
            rollout.turn_routing = TurnRouting(second_turn_enabled=second_turn is not None)
        if lift_recovery is not None:
            rollout.lift_recovery_routing = LiftRecoveryRouting(
                start_at_reset=lift_start_at_reset, calibrated_handoff=lift_calibrated_handoff
            )
        if late_assembly is not None:
            rollout.late_assembly_routing = LateAssemblyRouting()
        if stage_three is not None:
            rollout.stage_three_routing = StageThreeRouting(
                stage_three,
                stage_three_gate,
                stage_three_motions_per_query,
                stage_three_timeout_ticks,
            )
        if assembly_recovery is not None:
            rollout.assembly_recovery_routing = AssemblyRecoveryRouting(
                stall_before_first_stage=assembly_recovery_before_first_stage
            )
        if midpoint_recovery is not None:
            rollout.midpoint_recovery_routing = MidpointRecoveryRouting(
                tick_limit=midpoint_recovery_ticks,
                stall_ticks=midpoint_stall_ticks,
                confirm_gap_ticks=midpoint_confirm_gap_ticks,
                intercept_rejections=midpoint_intercept_rejections,
                use_midpoint_exit_poses=use_midpoint_exit_poses,
            )
            if audit_midpoint_staging:
                rollout.midpoint_staging_scores = {}
        if primary_adjustment_factory is not None:
            rollout.primary_adjustment = primary_adjustment_factory()
        return rollout

    active = [start(first, next(pending))]
    active.extend(start(simulation(model=first.model), next(pending)) for _ in range(size - 1))
    max_motions = max(motions_per_query, staged_motions_per_query or motions_per_query)
    routed = any(
        actor is not None
        for actor in (
            placement,
            turn,
            lift_recovery,
            late_assembly,
            stage_three,
            assembly_recovery,
            midpoint_recovery,
        )
    )
    with (
        mujoco.Renderer(first.model, first.image_size, first.image_size) as renderer,
        ThreadPoolExecutor(max_workers=size) as pool,
        torch.inference_mode(),
    ):
        while active:
            observations = [rollout.observe(renderer) for rollout in active]
            if primary_adjustment_factory is not None:
                rollout = active[0]
                rollout.adjust_primary = False
                rollout.primary_observe = partial(rollout.sim.observe, renderer=renderer)
            if routed:
                chunks = _predict_assembly_handoff(
                    active[0],
                    observations,
                    (policy, preprocess),
                    placement,
                    motions_per_query,
                    placement_motions_per_query,
                    turn=turn,
                    second_turn=second_turn,
                    turn_observer=turn_observer,
                    turn_classifier=turn_classifier,
                    turn_motions_per_query=turn_motions_per_query,
                    lift_recovery=lift_recovery,
                    lift_recovery_motions_per_query=lift_recovery_motions_per_query,
                    lift_observer=lift_observer,
                    lift_hold_classifier=lift_classifier,
                    late_assembly=late_assembly,
                    late_assembly_motions_per_query=late_assembly_motions_per_query,
                    assembly_recovery=assembly_recovery,
                    assembly_recovery_motions_per_query=assembly_recovery_motions_per_query,
                    midpoint_recovery=midpoint_recovery,
                    midpoint_recovery_motions_per_query=midpoint_recovery_motions_per_query,
                    staged=specialist,
                    staged_motions_per_query=staged_motions_per_query,
                )
            elif specialist is not None:
                chunks = _predict_handoff(
                    active[0],
                    observations,
                    (policy, preprocess),
                    specialist,
                    motions_per_query,
                    staged_motions_per_query,
                )
            else:
                commands, poses = _predict_macro_batch(
                    policy,
                    preprocess,
                    observations,
                    max_motions,
                    with_poses=staged_motions_per_query is not None or staged_grasp_diagnostics,
                )
                if poses is None:
                    chunks = commands
                else:
                    chunks = []
                    for rollout, chunk, estimate in zip(active, commands, poses, strict=True):
                        count = motions_per_query
                        compressing = (
                            staged_motions_per_query is not None
                            and rollout.use_staged_cadence(estimate)
                        )
                        if compressing:
                            count = staged_motions_per_query
                        rollout.staged_grasp_poses = None if compressing else estimate
                        chunks.append(chunk[:count])
            updated = []
            advance = map if primary_adjustment_factory is not None else pool.map
            completed = advance(_MacroRollout.run_predictions, active, chunks)
            for rollout, result in zip(active, completed, strict=True):
                if result is None:
                    updated.append(rollout)
                    continue
                if staged_motions_per_query is not None:
                    result["staged_cadence_step"] = rollout.staged_cadence_step
                if rollout.staged_handoff is not None:
                    result["staged_handoff"] = rollout.staged_handoff
                if rollout.placement_routing is not None:
                    result.update(rollout.placement_routing.report(rollout.steps))
                if rollout.turn_routing is not None:
                    result.update(rollout.turn_routing.report(rollout.steps))
                if rollout.lift_recovery_routing is not None:
                    result.update(rollout.lift_recovery_routing.report(rollout.steps))
                    result["first_physics_lift_step"] = rollout.first_physics_lift_step
                if rollout.late_assembly_routing is not None:
                    result.update(rollout.late_assembly_routing.report(rollout.steps))
                if rollout.stage_three_routing is not None:
                    result["stage_three"] = rollout.stage_three_routing.report(rollout.steps)
                if rollout.assembly_recovery_routing is not None:
                    result.update(rollout.assembly_recovery_routing.report(rollout.steps))
                if rollout.midpoint_recovery_routing is not None:
                    result.update(rollout.midpoint_recovery_report())
                if rollout.primary_adjustment is not None:
                    result["slot_reroute"] = rollout.primary_adjustment.report()
                by_seed[rollout.seed] = result
                status = "success" if result["success"] else "failure"
                print(
                    f"{rollout.seed} {domain} {rollout.group} {status} {rollout.steps}",
                    flush=True,
                )
                if (request := next(pending, None)) is not None:
                    updated.append(start(rollout.sim, request))
            active = updated

    episodes = [by_seed[seed] for seed in candidates]
    stage_three_report = {}
    if stage_three is not None:
        activations = [
            {"seed": episode["seed"], "step": start["step"]}
            for episode in episodes
            if (start := episode["stage_three"]["first_activation"]) is not None
        ]
        stage_three_report["stage_three"] = {
            "checkpoint": stage_three_checkpoint,
            "slots_checkpoint": stage_three_slots_checkpoint,
            "carried_checkpoint": stage_three_carried_checkpoint,
            "motions_per_query": stage_three_motions_per_query,
            "timeout_ticks": stage_three_timeout_ticks,
            "activation_count": len(activations),
            "activation_steps": activations,
        }
    grasp_report = {}
    if staged_grasp_diagnostics:
        counts = {
            key: sum(ep["staged_grasps"][key] for ep in episodes)
            for key in episodes[0]["staged_grasps"]
        }
        grasp_report["staged_grasps"] = {
            "protection": protect_staged_grasps,
            "audit": audit_staged_grasps,
            **counts,
        }
    return {
        "checkpoint": checkpoint,
        "domain": domain,
        "objective": objective,
        "max_steps": limit,
        "motions_per_query": motions_per_query,
        **(
            {"staged_motions_per_query": staged_motions_per_query}
            if staged_motions_per_query is not None
            else {}
        ),
        **({"staged_checkpoint": staged_checkpoint} if staged_checkpoint is not None else {}),
        **(
            {
                "staged_release_gate": staged_release_gate,
                "staged_release_min_jaw_rad": STAGED_RELEASE_MIN_JAW_RAD,
                "staged_release_min_pinch_z_m": STAGED_RELEASE_MIN_PINCH_Z_M,
            }
            if staged_release_gate != "off"
            else {}
        ),
        **(
            {
                "placement_checkpoint": placement_checkpoint,
                "placement_motions_per_query": placement_motions_per_query,
            }
            if placement_checkpoint is not None
            else {}
        ),
        **(
            {"turn_checkpoint": turn_checkpoint, "turn_motions_per_query": turn_motions_per_query}
            if turn_checkpoint is not None
            else {}
        ),
        **(
            {"second_turn_checkpoint": second_turn_checkpoint}
            if second_turn_checkpoint is not None
            else {}
        ),
        **(
            {"turn_observer_checkpoint": turn_observer_checkpoint}
            if turn_observer is not None
            else {}
        ),
        **(
            {
                "turn_orientation_classifier": turn_orientation_classifier,
                "turn_orientation_threshold": turn_orientation_threshold,
            }
            if turn_orientation_classifier is not None
            else {}
        ),
        **(
            {
                "lift_recovery_checkpoint": lift_recovery_checkpoint,
                "lift_recovery_motions_per_query": lift_recovery_motions_per_query,
            }
            if lift_recovery_checkpoint is not None
            else {}
        ),
        **(
            {"lift_observer_checkpoint": lift_observer_checkpoint}
            if lift_observer_checkpoint is not None
            else {}
        ),
        **(
            {"lift_hold_classifier": lift_hold_classifier}
            if lift_hold_classifier is not None
            else {}
        ),
        **({"lift_start_at_reset": True} if lift_start_at_reset else {}),
        **({"lift_calibrated_handoff": True} if lift_calibrated_handoff else {}),
        **(
            {
                "late_assembly_checkpoint": late_assembly_checkpoint,
                "late_assembly_motions_per_query": late_assembly_motions_per_query,
            }
            if late_assembly_checkpoint is not None
            else {}
        ),
        **(
            {
                "assembly_recovery_checkpoint": assembly_recovery_checkpoint,
                "assembly_recovery_motions_per_query": assembly_recovery_motions_per_query,
            }
            if assembly_recovery_checkpoint is not None
            else {}
        ),
        **(
            {
                "midpoint_recovery_checkpoint": midpoint_recovery_checkpoint,
                "midpoint_recovery_motions_per_query": midpoint_recovery_motions_per_query,
                "midpoint_confirm_gap_ticks": midpoint_confirm_gap_ticks,
                "midpoint_recovery_ticks": midpoint_recovery_ticks,
                "midpoint_stall_ticks": midpoint_stall_ticks,
            }
            if midpoint_recovery_checkpoint is not None
            else {}
        ),
        **({"midpoint_intercept_rejections": True} if midpoint_intercept_rejections else {}),
        **({"audit_midpoint_staging": True} if audit_midpoint_staging else {}),
        **(
            {"midpoint_recovery_exit_poses": midpoint_recovery_exit_poses}
            if use_midpoint_exit_poses
            else {}
        ),
        **(
            {"assembly_recovery_before_first_stage": True}
            if assembly_recovery_before_first_stage
            else {}
        ),
        **(
            {"staged_yaw_tolerance_deg": staged_yaw_tolerance_deg}
            if staged_yaw_tolerance_deg is not None
            else {}
        ),
        "recover_gripper": recover_gripper,
        **grasp_report,
        **stage_three_report,
        **({"recover_upward_line": True} if recover_upward_line else {}),
        **(
            {
                "recover_joint_target": True,
                "joint_target_candidates": sum(ep["joint_target_candidates"] for ep in episodes),
                "joint_target_recoveries": sum(ep["joint_target_recoveries"] for ep in episodes),
            }
            if recover_joint_target
            else {}
        ),
        "overall": _summary(sum(ep["success"] for ep in episodes), len(episodes)),
        "groups": {
            name: _summary(sum(ep["success"] for ep in selected), len(selected))
            for name in groups
            if (selected := [ep for ep in episodes if ep["group"] == name])
        },
        "arm_profiles": {
            name: _summary(sum(ep["success"] for ep in selected), len(selected))
            for name in sorted({ep["arm_profile"] for ep in episodes})
            if (selected := [ep for ep in episodes if ep["arm_profile"] == name])
        },
        "episodes": episodes,
    }


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("checkpoint")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument(
        "--objective",
        choices=OBJECTIVE_STEP_LIMITS,
        default="assembly",
        help="compression starts with four randomly staged blue-up cubes",
    )
    parser.add_argument("--split", choices=("validation", "test"))
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--motions-per-query", type=int, default=1)
    parser.add_argument(
        "--staged-motions-per-query",
        type=int,
        help="change assembly cadence once RGB estimates show four staged cubes",
    )
    parser.add_argument("--staged-checkpoint", help="ACT checkpoint to use after RGB staging")
    parser.add_argument(
        "--staged-release-gate",
        choices=STAGED_RELEASE_MODES,
        default="off",
        help="audit RGB handoff or require an open jaw and raised pinch before switching",
    )
    parser.add_argument(
        "--placement-checkpoint", help="ACT checkpoint for holding and placing cubes"
    )
    parser.add_argument("--placement-motions-per-query", type=int, default=3)
    parser.add_argument("--turn-checkpoint", help="ACT checkpoint for held-cube reorientation")
    parser.add_argument(
        "--second-turn-checkpoint", help="ACT checkpoint after RGB observes a side release"
    )
    parser.add_argument("--turn-observer-checkpoint", help="RGB pose encoder for first turn entry")
    parser.add_argument(
        "--turn-orientation-classifier",
        help="Held orientation safetensors for first turn entry in place of the pose observer",
    )
    parser.add_argument(
        "--turn-orientation-threshold", type=float, default=TURN_ORIENTATION_THRESHOLD
    )
    parser.add_argument("--turn-motions-per-query", type=int, default=3)
    parser.add_argument("--lift-recovery-checkpoint", help="ACT checkpoint for first-lift recovery")
    parser.add_argument("--lift-recovery-motions-per-query", type=int, default=6)
    parser.add_argument("--lift-observer-checkpoint", help="RGB pose encoder for confirming a lift")
    parser.add_argument(
        "--lift-hold-classifier",
        help="Held orientation safetensors for lift confirmation in place of the pose observer",
    )
    parser.add_argument(
        "--lift-start-at-reset", action="store_true", help="Start with the first-lift ACT actor"
    )
    parser.add_argument(
        "--lift-calibrated-handoff",
        action="store_true",
        help="Confirm held cubes at a 65 mm pinch height and jaw angles of 0.14 to 0.42 rad",
    )
    parser.add_argument(
        "--late-assembly-checkpoint", help="ACT checkpoint for correcting the final staged cube"
    )
    parser.add_argument("--late-assembly-motions-per-query", type=int, default=3)
    parser.add_argument("--stage-three-checkpoint", help="ACT specialist for the last held cube")
    parser.add_argument("--stage-three-slots-checkpoint", help="RGB/q slot-state weights")
    parser.add_argument("--stage-three-carried-checkpoint", help="RGB/q carried-cube weights")
    parser.add_argument("--stage-three-motions-per-query", type=int, default=3)
    parser.add_argument("--stage-three-timeout-ticks", type=int, default=DEFAULT_TIMEOUT_TICKS)
    parser.add_argument(
        "--assembly-recovery-checkpoint", help="ACT checkpoint for stalled or rejected assembly"
    )
    parser.add_argument("--assembly-recovery-motions-per-query", type=int, default=3)
    parser.add_argument(
        "--midpoint-recovery-checkpoint",
        help="ACT checkpoint for a stalled assembly with one or two released cubes",
    )
    parser.add_argument("--midpoint-recovery-motions-per-query", type=int, default=1)
    parser.add_argument(
        "--midpoint-recovery-ticks",
        type=int,
        default=MIDPOINT_RECOVERY_TICK_LIMIT,
        help="maximum servo ticks for one midpoint ACT intervention",
    )
    parser.add_argument(
        "--midpoint-stall-ticks",
        type=int,
        default=ASSEMBLY_RECOVERY_STALL_TICKS,
        help="servo ticks without a confirmed new slot before midpoint ACT may enter",
    )
    parser.add_argument(
        "--midpoint-recovery-exit-poses",
        choices=("primary", "midpoint"),
        default="primary",
        help="RGB pose head used to confirm a released slot gain during midpoint recovery",
    )
    parser.add_argument(
        "--audit-midpoint-staging",
        action="store_true",
        help="score released physical staging during midpoint ACT without changing commands",
    )
    parser.add_argument(
        "--midpoint-confirm-gap-ticks",
        type=int,
        default=0,
        help=f"allow clear RGB confirmations within {MIDPOINT_CONFIRM_MAX_GAP_TICKS} ticks",
    )
    parser.add_argument(
        "--midpoint-intercept-rejections",
        action="store_true",
        help="route new broad recovery rejections to midpoint ACT with clear partial staging",
    )
    parser.add_argument(
        "--assembly-recovery-before-first-stage",
        action="store_true",
        help="Route stalls to recovery only until RGB observes the first staged cube",
    )
    parser.add_argument(
        "--staged-yaw-tolerance-deg",
        type=float,
        help="allowed RGB heading error before switching staged cadence",
    )
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--recover-joint-target", action="store_true")
    parser.add_argument("--protect-staged-grasps", action="store_true")
    parser.add_argument("--audit-staged-grasps", action="store_true")
    parser.add_argument("--report", required=True, type=Path)


def run_cli(args: argparse.Namespace) -> None:
    first_lift = args.objective == "first-lift"
    split = args.split or ("validation" if first_lift else "test")
    offset = args.seed_offset if args.seed_offset is not None else (300 if first_lift else 0)
    max_steps = args.max_steps
    if max_steps is None:
        max_steps = OBJECTIVE_STEP_LIMITS[args.objective]
    report = evaluate_macro(
        args.checkpoint,
        args.device,
        args.group,
        seeds(split, offset, args.episodes),
        max_steps,
        args.batch_size,
        domain=args.domain,
        objective=args.objective,
        motions_per_query=args.motions_per_query,
        staged_motions_per_query=args.staged_motions_per_query,
        staged_checkpoint=args.staged_checkpoint,
        staged_yaw_tolerance_deg=args.staged_yaw_tolerance_deg,
        placement_checkpoint=args.placement_checkpoint,
        placement_motions_per_query=args.placement_motions_per_query,
        turn_checkpoint=args.turn_checkpoint,
        second_turn_checkpoint=args.second_turn_checkpoint,
        turn_observer_checkpoint=args.turn_observer_checkpoint,
        turn_orientation_classifier=args.turn_orientation_classifier,
        turn_orientation_threshold=args.turn_orientation_threshold,
        turn_motions_per_query=args.turn_motions_per_query,
        lift_recovery_checkpoint=args.lift_recovery_checkpoint,
        lift_recovery_motions_per_query=args.lift_recovery_motions_per_query,
        lift_observer_checkpoint=args.lift_observer_checkpoint,
        lift_hold_classifier=args.lift_hold_classifier,
        lift_start_at_reset=args.lift_start_at_reset,
        lift_calibrated_handoff=args.lift_calibrated_handoff,
        late_assembly_checkpoint=args.late_assembly_checkpoint,
        late_assembly_motions_per_query=args.late_assembly_motions_per_query,
        stage_three_checkpoint=args.stage_three_checkpoint,
        stage_three_slots_checkpoint=args.stage_three_slots_checkpoint,
        stage_three_carried_checkpoint=args.stage_three_carried_checkpoint,
        stage_three_motions_per_query=args.stage_three_motions_per_query,
        stage_three_timeout_ticks=args.stage_three_timeout_ticks,
        assembly_recovery_checkpoint=args.assembly_recovery_checkpoint,
        assembly_recovery_motions_per_query=args.assembly_recovery_motions_per_query,
        assembly_recovery_before_first_stage=args.assembly_recovery_before_first_stage,
        midpoint_recovery_checkpoint=args.midpoint_recovery_checkpoint,
        midpoint_recovery_motions_per_query=args.midpoint_recovery_motions_per_query,
        midpoint_confirm_gap_ticks=args.midpoint_confirm_gap_ticks,
        midpoint_intercept_rejections=args.midpoint_intercept_rejections,
        midpoint_recovery_ticks=args.midpoint_recovery_ticks,
        midpoint_stall_ticks=args.midpoint_stall_ticks,
        midpoint_recovery_exit_poses=args.midpoint_recovery_exit_poses,
        audit_midpoint_staging=args.audit_midpoint_staging,
        recover_gripper=args.recover_gripper,
        recover_upward_line=args.recover_upward_line,
        recover_joint_target=args.recover_joint_target,
        protect_staged_grasps=args.protect_staged_grasps,
        audit_staged_grasps=args.audit_staged_grasps,
        staged_release_gate=args.staged_release_gate,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    summary = {key: report[key] for key in ("objective", "domain", "overall", "groups")}
    print(json.dumps(summary, indent=2))
