"""Evaluate ACT motion predictions with the robot-only SO-101 controller."""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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
    GRIPPER_ONLY_LOGIT_THRESHOLD,
    JOINT_TARGET_SIZE,
    MOTION_HISTORY,
    MOTION_OUTPUT_SIZE,
    QUERY_BOUNDARY_INDEX,
    MotionHistory,
)
from .placement_routing import LiftRecoveryRouting, PlacementRouting, TurnRouting
from .scene import CUBE_COUNT, GOAL_XY, GOAL_YAW, HALF_CUBE, QUADRANTS, STAGING_OFFSET
from .sim import ANGLE_TOLERANCE, FACE_NAMES, FPS, HOME, PLACEMENT_DOMAINS, DiamondSim
from .waypoint_labels import TaskPhase

OBJECTIVE_STEP_LIMITS = {"assembly": 2400, "first-lift": 600, "compression": 900}
LIFT_Z_M = 0.060
LIFT_HOLD_STEPS = 3
NEARBY_GRIPPER_TARGET_M = 0.035
UPWARD_LINE_MAX_DISTANCE_M = 0.035
UPWARD_LINE_MIN_HEIGHT_M = 0.050
JOINT_TARGET_MAX_POSITION_ERROR_M = 0.015
JOINT_TARGET_MAX_HEIGHT_ERROR_M = 0.008
STAGING_CENTERS = GOAL_XY + STAGING_OFFSET * QUADRANTS


def _estimated_cubes_staged(poses: np.ndarray, *, yaw_tolerance_deg: float | None = None) -> bool:
    if not np.isfinite(poses).all():
        return False
    centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]
    if np.any(np.abs(centers[:, 2] - HALF_CUBE) > 0.007):
        return False
    normals = np.cross(poses[:, 3:6], poses[:, 6:9])
    magnitude = np.linalg.norm(normals, axis=-1)
    if np.any((magnitude < 1e-6) | (normals[:, 2] < 0.90 * magnitude)):
        return False
    distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
    slots = distances.argmin(axis=-1)
    # The staging tolerance circles are disjoint, so each close cube has one slot.
    if len(np.unique(slots)) != CUBE_COUNT or np.any(
        distances[np.arange(CUBE_COUNT), slots] > 0.011
    ):
        return False
    if yaw_tolerance_deg is None:
        return True
    x_axes = poses[:, 3:5].astype(np.float64)
    yaw = np.arctan2(x_axes[:, 1], x_axes[:, 0])
    error = (yaw - GOAL_YAW[slots] + np.pi) % (2 * np.pi) - np.pi
    return bool(np.all(np.abs(error) <= np.deg2rad(yaw_tolerance_deg)))


def _motion_ticks(values: np.ndarray, remaining: int) -> tuple[int, int]:
    if remaining < 1:
        raise ValueError("A motion requires at least one control tick")
    durations = np.asarray(values[17:19], dtype=np.float64)
    steps, settle = np.rint(np.expm1(np.clip(durations, 0, np.log1p(remaining)))).astype(int)
    return int(steps), int(settle)


def decode_motion(
    values: np.ndarray,
    limits: np.ndarray,
    remaining: int,
    *,
    spatial: bool = False,
    stationary_arm: np.ndarray | None = None,
) -> Motion:
    """Decode one motion head output in robot units."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (MOTION_OUTPUT_SIZE,) or not np.isfinite(values).all():
        raise ValueError("Expected 20 finite motion predictions")
    steps, settle = _motion_ticks(values, remaining)
    smooth = values[:2].argmax() == 0
    if smooth and (not spatial or stationary_arm is not None):
        target = values[2:8] if stationary_arm is None else np.r_[stationary_arm, values[2]]
        joints = np.clip(target, limits[:, 0], limits[:, 1])
        return JointMove(joints, steps, max(settle, int(steps == 0)))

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
        return PoseMove(position, frame, gripper, steps, max(settle, int(steps == 0)))
    speed = float(np.exp(np.clip(values[19], np.log(0.01), np.log(0.20))))
    return CartesianLine(position, frame, speed, settle)


class _EpisodeDone(Exception):
    def __init__(self, success: bool) -> None:
        self.success = success


class _SpecialistRefresh(Exception):
    """Interrupt the active specialist chunk for a fresh observation."""


class _SpecialistTimeout(_SpecialistRefresh):
    """Refresh the observation at an assembly specialist's last servo tick."""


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

    def observe(self, sim: DiamondSim) -> bool:
        support = np.zeros(len(self.cubes), dtype=np.uint8)
        for contact in sim.data.contact:
            pad, other = contact.geom1, contact.geom2
            if other in self.pads:
                pad, other = other, pad
            cube = self.cubes.get(sim.model.geom_bodyid[other])
            if pad in self.pads and cube is not None:
                support[cube] |= self.pads[pad]
        heights = sim.cube_positions[:, 2]
        self.peak_height_mm = max(self.peak_height_mm, 1000 * float(heights.max()))
        eligible = (support == 3) & (heights >= LIFT_Z_M)
        self.held = (self.held + 1) * eligible
        self.lifted |= self.held >= LIFT_HOLD_STEPS
        return bool(self.lifted.any())


class _MacroRollout(_Rollout):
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
        use_gripper_only_gate: bool = False,
        use_joint_endpoints: bool = False,
        staged_yaw_tolerance_deg: float | None = None,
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
        self.use_gripper_only_gate = use_gripper_only_gate
        self.use_joint_endpoints = use_joint_endpoints
        self.learned_query_boundaries = learned_query_boundaries
        self.queries = 0
        self.boundary_refreshes = 0
        self.staged_cadence_step: int | None = None
        self.staged_yaw_tolerance_deg = staged_yaw_tolerance_deg
        self.placement_routing: PlacementRouting | None = None
        self.turn_routing: TurnRouting | None = None
        self.lift_recovery_routing: LiftRecoveryRouting | None = None
        self.first_lift_only = objective == "first-lift"
        self.lift_score = _LiftScore(sim)
        self.motion_history = MotionHistory() if use_motion_history else None
        self.macros = 0
        self.controller_failures = 0
        self.gripper_recoveries = 0
        self.line_recovery_attempts = 0
        self.joint_target_candidates = 0
        self.joint_target_recoveries = 0
        self.gripper_only_motions = 0
        self.joint_endpoint_candidates = 0
        self.joint_endpoint_motions = 0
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
            self.staged_cadence_step = self.steps
        return self.staged_cadence_step is not None

    def _read_pinch(self) -> np.ndarray:
        data = self.controller.kinematics
        data.qpos[self.sim.joint_addresses] = self.sim.state
        mujoco.mj_kinematics(self.sim.model, data)
        return data.site_xpos[self.controller.site]

    def _send(self, command: np.ndarray) -> None:
        self.last_command = np.clip(command, self.sim.limits[:, 0], self.sim.limits[:, 1])
        success = self.sim.step(self.last_command)
        self.steps += 1
        if self.history is not None:
            self.history.advance(self.sim.state)
        success = self._step_success(success)
        if success or self.steps == self.limit:
            raise _EpisodeDone(success)
        if (
            self.placement_routing is not None and self.placement_routing.timed_out(self.steps)
        ) or (self.turn_routing is not None and self.turn_routing.timed_out(self.steps)):
            raise _SpecialistTimeout
        lift = self.lift_recovery_routing
        if lift is not None and lift.started_at is not None:
            if lift.timed_out(self.steps):
                raise _SpecialistTimeout
            if lift.refresh_on_ascent(self._read_pinch()[2], self.sim.state[-1]):
                raise _SpecialistRefresh

    def _step_success(self, assembly_succeeded: bool) -> bool:
        lifted = self.lift_score.observe(self.sim)
        return lifted if self.first_lift_only else assembly_succeeded

    def _sample_progress(self) -> None:
        if self.first_lift_only:
            return
        goal = self.sim.goal_pose_metrics()["cubes_within_pose_tolerance"]
        self.peak_goal_cubes = max(self.peak_goal_cubes, goal)
        centers = self.sim.cube_positions
        distances = np.linalg.norm(centers[:, None, :2] - STAGING_CENTERS, axis=-1)
        frames = self.sim.cube_rotations.as_matrix()
        goals = self.sim.goal_rotations.as_matrix()
        orientation = (np.einsum("iac,jac->ij", frames, goals) - 1) / 2
        seated = (
            (distances <= 0.007)
            & (np.abs(centers[:, 2:3] - HALF_CUBE) <= 0.004)
            & (orientation >= np.cos(1.5 * ANGLE_TOLERANCE))
        )
        self.peak_staging_cubes = max(self.peak_staging_cubes, int(seated.any(0).sum()))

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

    def _checked_joint_target(
        self, motion: JointMove, *, matching_position: np.ndarray | None = None
    ) -> JointMove | None:
        target = motion.target
        limits = self.sim.limits
        if (
            not np.isfinite(target).all()
            or np.any(target < limits[:, 0])
            or np.any(target > limits[:, 1])
        ):
            return None
        if matching_position is not None:
            position, _, _ = self.controller.forward_pose(target)
            delta = position - matching_position
            if (
                np.linalg.norm(delta) > JOINT_TARGET_MAX_POSITION_ERROR_M
                or abs(delta[2]) > JOINT_TARGET_MAX_HEIGHT_ERROR_M
            ):
                return None
        if not self.controller.joint_path_above_table(target, self.sim.state):
            return None
        return self._bounded_joint_move(motion)

    def _execute_joint_endpoint(self, move: JointMove) -> PoseMove:
        before = self.steps
        try:
            self.controller.execute(move)
        except _SpecialistRefresh:
            if self.motion_history is not None:
                elapsed = self.steps - before
                actual = self.controller.forward_pose(self.last_command)
                self.motion_history.append(
                    PoseMove(*actual, min(elapsed, move.steps), max(0, elapsed - move.steps))
                )
            raise
        pose = self.controller.forward_pose(move.target)
        return PoseMove(*pose, move.steps, move.settle)

    def joint_target_report(self) -> dict[str, int]:
        if not self.recover_joint_target:
            return {}
        return {
            "joint_target_candidates": self.joint_target_candidates,
            "joint_target_recoveries": self.joint_target_recoveries,
        }

    def gripper_only_report(self) -> dict[str, int]:
        if not self.use_gripper_only_gate:
            return {}
        return {"gripper_only_motions": self.gripper_only_motions}

    def joint_endpoint_report(self) -> dict[str, int]:
        if not self.use_joint_endpoints:
            return {}
        return {
            "joint_endpoint_candidates": self.joint_endpoint_candidates,
            "joint_endpoint_motions": self.joint_endpoint_motions,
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
        prediction = np.asarray(prediction)
        joint_target = None
        if prediction.shape in (
            (MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE,),
            (MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE + 1,),
        ):
            joint_target = prediction[-JOINT_TARGET_SIZE:]
            prediction = prediction[:-JOINT_TARGET_SIZE]
        stationary_arm = None
        if prediction.shape == (MOTION_OUTPUT_SIZE + 1,):
            gripper_logit = prediction[-1]
            if (
                self.spatial
                and self.use_gripper_only_gate
                and np.isfinite(gripper_logit)
                and gripper_logit > GRIPPER_ONLY_LOGIT_THRESHOLD
            ):
                stationary_arm = self.last_command[:5]
            prediction = prediction[:MOTION_OUTPUT_SIZE]
        try_joint_endpoint = (
            self.use_joint_endpoints
            and self.spatial
            and joint_target is not None
            and stationary_arm is None
            and np.isfinite(prediction[[0, 1, 2, 17, 18]]).all()
            and prediction[:2].argmax() == 0
        )
        direct = None
        if try_joint_endpoint:
            # The joint endpoint supplies the entire arm pose. Only the kind, jaw
            # and duration are taken from the ordinary spatial prediction.
            self.controller.target = self.last_command.astype(float)
            self.joint_endpoint_candidates += 1
            steps, settle = _motion_ticks(prediction, remaining)
            grip = np.clip(prediction[2], *self.sim.limits[-1])
            proposed = JointMove(np.r_[joint_target, grip], steps, max(settle, int(steps == 0)))
            direct = self._checked_joint_target(proposed)
        motion = (
            direct
            if direct is not None
            else decode_motion(
                prediction,
                self.sim.limits,
                remaining,
                spatial=self.spatial,
                stationary_arm=stationary_arm,
            )
        )
        gripper_only = stationary_arm is not None and isinstance(motion, JointMove)
        if isinstance(motion, JointMove) and direct is None:
            # Preserve the arm's nominal velocity for uncertain duration predictions.
            motion = self._bounded_joint_move(motion)
        elif isinstance(motion, CartesianLine):
            # Bound allocation for malformed predictions before creating interpolation ticks.
            distance = np.linalg.norm(motion.position - self._read_pinch())
            if distance * FPS > max(10_000, remaining) * motion.speed:
                raise MotionFailure("Predicted Cartesian segment is out of reach")
        self.controller.target = self.last_command.astype(float)
        before = self.steps
        if gripper_only:
            self.gripper_only_motions += 1
        try:
            if direct is None:
                self.controller.execute(motion)
            else:
                self.joint_endpoint_motions += 1
                motion = self._execute_joint_endpoint(direct)
        except MotionFailure:
            if isinstance(motion, PoseMove) and self.steps == before:
                recovered = None
                if (
                    self.recover_joint_target
                    and joint_target is not None
                    and not try_joint_endpoint
                ):
                    self.joint_target_candidates += 1
                    target = np.r_[joint_target, motion.gripper]
                    proposed = JointMove(target, motion.steps, motion.settle)
                    recovered = self._checked_joint_target(
                        proposed, matching_position=motion.position
                    )
                if recovered is not None:
                    self.joint_target_recoveries += 1
                    motion = self._execute_joint_endpoint(recovered)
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
            if gripper_only:
                pose = self.controller.forward_pose(motion.target)
                motion = PoseMove(*pose, motion.steps, motion.settle)
            self.motion_history.append(motion)

    def run_motion(self, prediction: np.ndarray) -> dict | None:
        self.macros += 1
        try:
            try:
                self._execute(prediction)
            except (ValueError, MotionFailure):
                self.controller_failures += 1
                if self.lift_recovery_routing is not None:
                    self.lift_recovery_routing.record_motion(rejected=True)
                self._send(self.last_command)
            else:
                if self.lift_recovery_routing is not None:
                    self.lift_recovery_routing.record_motion(rejected=False)
        except _EpisodeDone as done:
            self._sample_progress()
            result = _episode_result(self.sim, self.seed, self.group, done.success, self.steps)
            result.update(macros=self.macros, controller_failures=self.controller_failures)
            if self.recover_gripper:
                result["gripper_recoveries"] = self.gripper_recoveries
            if self.recover_upward_line:
                result["line_recovery_attempts"] = self.line_recovery_attempts
            result.update(self.joint_target_report())
            result.update(self.gripper_only_report())
            result.update(self.joint_endpoint_report())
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
        for index, prediction in enumerate(predictions):
            failures = self.controller_failures
            recoveries = self.gripper_recoveries, self.line_recovery_attempts
            joint_recoveries = self.joint_target_recoveries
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
                and index + 1 < len(predictions)
                and prediction[QUERY_BOUNDARY_INDEX] > 0
            ):
                self.boundary_refreshes += 1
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
    config = getattr(policy, "config", None)
    options = {}
    width = MOTION_OUTPUT_SIZE
    if getattr(config, "use_gripper_only_gate", False):
        options["with_gripper_only_gate"] = True
        width += 1
    if getattr(config, "use_joint_target_head", False):
        options["with_joint_fallback"] = True
        width += JOINT_TARGET_SIZE
    if with_phase or options:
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
    if output.shape[2] != width:
        raise ValueError(f"Expected motion prediction width {width}")
    return output[:, :count].float().cpu().numpy(), poses, phases


def _load_lift_observer(
    checkpoint: str, device: str, primary
) -> Callable[[list[dict]], np.ndarray]:
    import torch

    policy, preprocess, _ = _load_act(checkpoint, device)
    config = policy.config
    if getattr(config, "use_pose_memory", False):
        raise ValueError("The lift observer cannot use fixed-cadence pose memory")
    if (
        config.image_features != primary.config.image_features
        or config.robot_state_feature != primary.config.robot_state_feature
    ):
        raise ValueError("Primary and lift observer checkpoints must use matching RGB and joints")
    encoder = getattr(policy, "pose_encoder", None)
    camera_keys = tuple(getattr(policy, "pose_camera_keys", ()))
    if not callable(encoder) or not camera_keys or set(camera_keys) != set(config.image_features):
        raise ValueError("The lift observer requires an RGB pose encoder")
    encoder.eval()

    @torch.inference_mode()
    def estimate(observations: list[dict]) -> np.ndarray:
        inputs = _macro_inputs(preprocess, observations)
        poses = encoder([inputs[key] for key in camera_keys], inputs["observation.state"])
        return _pose_estimates(poses, len(observations))[0]

    return estimate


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
    rollout: _MacroRollout, observations: list[dict], specialist: tuple, count: int
) -> np.ndarray:
    policy, preprocess = specialist
    rollout.learned_query_boundaries = getattr(policy.config, "use_learned_query_boundaries", False)
    return _predict_macros(policy, preprocess, observations, count)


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
            return commands

    return _predict_specialist(rollout, observations, specialist, staged_motions_per_query)


def _predict_assembly_handoff(
    rollout: _MacroRollout,
    observations: list[dict],
    primary: tuple,
    placement: tuple | None,
    motions_per_query: int,
    placement_motions_per_query: int,
    *,
    turn: tuple | None = None,
    turn_motions_per_query: int = 3,
    lift_recovery: tuple | None = None,
    lift_recovery_motions_per_query: int = 6,
    lift_observer: Callable[[list[dict]], np.ndarray] | None = None,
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
    lift = None
    if lift_recovery is not None:
        lift = rollout.lift_recovery_routing
        assert lift is not None
        if lift.timed_out(rollout.steps):
            lift.finish(rollout.steps, "timeout")
        elif lift.started_at is not None:
            if not lift.can_observe_lift(pinch, jaw):
                return _predict_specialist(
                    rollout, observations, lift_recovery, lift_recovery_motions_per_query
                )
            if lift_observer is not None:
                estimate = lift_observer(observations)
                if not lift.observe_lift(rollout.steps, estimate, pinch, jaw):
                    return _predict_specialist(
                        rollout, observations, lift_recovery, lift_recovery_motions_per_query
                    )
                lift.finish(rollout.steps, "lifted")
    routes = []
    if placement is not None:
        assert rollout.placement_routing is not None
        routes.append((rollout.placement_routing, placement, placement_motions_per_query))
    if turn is not None:
        assert rollout.turn_routing is not None
        routes.append((rollout.turn_routing, turn, turn_motions_per_query))
    active = next((item for item in routes if item[0].started_at is not None), None)
    if active is not None:
        route, actor, cadence = active
        if route.timed_out(rollout.steps):
            route.finish(rollout.steps, "timeout")
            active = None
        elif not route.release_clearance(pinch, jaw):
            return _predict_specialist(rollout, observations, actor, cadence)

    count = motions_per_query
    if staged is None and staged_motions_per_query is not None:
        count = max(count, staged_motions_per_query)
    commands, poses, phases = _predict_macro_outputs(
        *primary, observations, count, with_poses=True, with_phase=bool(routes)
    )
    estimate = poses[0]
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
            return _predict_specialist(rollout, observations, actor, cadence)
        route.finish(rollout.steps, "released")

    if staged_motions_per_query is not None and rollout.use_staged_cadence(estimate):
        if staged is not None:
            return _predict_specialist(rollout, observations, staged, staged_motions_per_query)
        motions_per_query = staged_motions_per_query
    elif phases is not None and np.isfinite(phases[0]).all():
        phase = int(phases[0].argmax())
        for route, actor, cadence in routes:
            if route.can_enter(rollout.steps, phase, estimate, pinch, jaw):
                route.started_at = rollout.steps
                return _predict_specialist(rollout, observations, actor, cadence)
    if lift is not None and rollout.staged_cadence_step is None and lift.can_enter(rollout.steps):
        lift.start(rollout.steps, pinch[2])
        return _predict_specialist(
            rollout, observations, lift_recovery, lift_recovery_motions_per_query
        )

    rollout.learned_query_boundaries = getattr(
        primary[0].config, "use_learned_query_boundaries", False
    )
    return commands[:, :motions_per_query]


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
    turn_motions_per_query: int = 3,
    lift_recovery_checkpoint: str | None = None,
    lift_recovery_motions_per_query: int = 6,
    lift_observer_checkpoint: str | None = None,
    recover_gripper: bool = False,
    recover_upward_line: bool = False,
    recover_joint_target: bool = False,
    use_gripper_only_gate: bool = False,
    use_joint_endpoints: bool = False,
) -> dict:
    """Execute an initial part of each predicted motion chunk and score measured outcomes."""
    import torch

    if limit < 1 or batch_size < 1 or motions_per_query < 1 or not candidates:
        raise ValueError("Episodes, step limit, batch size and motions per query must be positive")
    if group not in ("mixed", *FACE_NAMES) or domain not in PLACEMENT_DOMAINS:
        raise ValueError("Unknown layout group or domain")
    if objective not in OBJECTIVE_STEP_LIMITS:
        raise ValueError("Unknown evaluation objective")
    if staged_motions_per_query is not None and (
        objective != "assembly" or staged_motions_per_query < 1
    ):
        raise ValueError("Staged motions per query must be positive and require assembly")
    if staged_checkpoint is not None and (
        objective != "assembly" or staged_motions_per_query is None or batch_size != 1
    ):
        raise ValueError("A staged checkpoint requires assembly, staged cadence and batch size 1")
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
    if lift_recovery_checkpoint is not None and (
        objective != "assembly" or batch_size != 1 or lift_recovery_motions_per_query < 1
    ):
        raise ValueError("Lift recovery requires assembly, batch size 1 and positive cadence")
    if lift_observer_checkpoint is not None and lift_recovery_checkpoint is None:
        raise ValueError("A lift observer requires a lift-recovery checkpoint")
    simulation = DiamondSim
    if objective == "compression":
        if group not in ("mixed", "blue_up"):
            raise ValueError("Compression starts require the blue_up group")
        simulation = StagedSim
        group = "blue_up"
    policy, preprocess, _ = _load_act(checkpoint, device)
    if not callable(getattr(policy, "predict_motion_chunk", None)):
        raise ValueError("Expected an ACT checkpoint with a motion head")
    if staged_motions_per_query is not None and not callable(
        getattr(policy, "predict_motion_chunk_with_poses", None)
    ):
        raise ValueError("Staged cadence requires RGB pose estimates from the motion policy")
    if getattr(policy.config, "use_pose_memory", False):
        raise ValueError("Variable-length motions require disabling fixed-cadence RGB pose memory")
    use_history = getattr(policy.config, "use_joint_history", False)
    use_motion_history = getattr(policy.config, "use_motion_history", False)
    spatial = getattr(policy.config, "use_spatial_motions", False)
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
    placement = None
    if placement_checkpoint is not None:
        placement_policy, placement_preprocess, _ = _load_act(placement_checkpoint, device)
        _validate_staged_policy(policy, placement_policy, label="placement")
        if placement_motions_per_query > placement_policy.config.chunk_size:
            raise ValueError("Placement cadence exceeds the placement checkpoint's chunk length")
        placement = placement_policy, placement_preprocess
    turn = None
    if turn_checkpoint is not None:
        turn_policy, turn_preprocess, _ = _load_act(turn_checkpoint, device)
        _validate_staged_policy(policy, turn_policy, label="turn")
        if turn_motions_per_query > turn_policy.config.chunk_size:
            raise ValueError("Turn cadence exceeds the turn checkpoint's chunk length")
        turn = turn_policy, turn_preprocess
    lift_recovery = None
    if lift_recovery_checkpoint is not None:
        if not callable(getattr(policy, "predict_motion_chunk_with_poses", None)):
            raise ValueError("Lift recovery requires RGB pose estimates from the primary ACT")
        lift_policy, lift_preprocess, _ = _load_act(lift_recovery_checkpoint, device)
        _validate_staged_policy(policy, lift_policy, label="first-lift")
        if lift_recovery_motions_per_query > lift_policy.config.chunk_size:
            raise ValueError("Lift recovery cadence exceeds the checkpoint's chunk length")
        lift_recovery = lift_policy, lift_preprocess
    specialist = None
    if staged_checkpoint is not None:
        staged_policy, staged_preprocess, _ = _load_act(staged_checkpoint, device)
        _validate_staged_policy(policy, staged_policy)
        if staged_motions_per_query > staged_policy.config.chunk_size:
            raise ValueError("Staged cadence exceeds the staged checkpoint's chunk length")
        specialist = staged_policy, staged_preprocess
    actor_configs = [
        actor[0].config
        for actor in ((policy, preprocess), specialist, placement, turn, lift_recovery)
        if actor is not None
    ]
    if (recover_joint_target or use_joint_endpoints) and not any(
        getattr(config, "use_joint_target_head", False) for config in actor_configs
    ):
        raise ValueError("Joint endpoint execution needs a checkpoint with learned targets")
    if use_gripper_only_gate and not any(
        getattr(config, "use_gripper_only_gate", False) for config in actor_configs
    ):
        raise ValueError("Gripper-only execution requires a checkpoint with the trained gate")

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
            use_gripper_only_gate=use_gripper_only_gate,
            use_joint_endpoints=use_joint_endpoints,
            staged_yaw_tolerance_deg=staged_yaw_tolerance_deg,
        )
        if placement is not None:
            rollout.placement_routing = PlacementRouting()
        if turn is not None:
            rollout.turn_routing = TurnRouting()
        if lift_recovery is not None:
            rollout.lift_recovery_routing = LiftRecoveryRouting()
        return rollout

    active = [start(first, next(pending))]
    active.extend(start(simulation(model=first.model), next(pending)) for _ in range(size - 1))
    max_motions = max(motions_per_query, staged_motions_per_query or motions_per_query)
    with (
        mujoco.Renderer(first.model, first.image_size, first.image_size) as renderer,
        ThreadPoolExecutor(max_workers=size) as pool,
        torch.inference_mode(),
    ):
        while active:
            observations = [rollout.observe(renderer) for rollout in active]
            if placement is not None or turn is not None or lift_recovery is not None:
                chunks = _predict_assembly_handoff(
                    active[0],
                    observations,
                    (policy, preprocess),
                    placement,
                    motions_per_query,
                    placement_motions_per_query,
                    turn=turn,
                    turn_motions_per_query=turn_motions_per_query,
                    lift_recovery=lift_recovery,
                    lift_recovery_motions_per_query=lift_recovery_motions_per_query,
                    lift_observer=lift_observer,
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
                    with_poses=staged_motions_per_query is not None,
                )
                if poses is None:
                    chunks = commands
                else:
                    chunks = []
                    for rollout, chunk, estimate in zip(active, commands, poses, strict=True):
                        count = motions_per_query
                        if rollout.use_staged_cadence(estimate):
                            count = staged_motions_per_query
                        chunks.append(chunk[:count])
            updated = []
            completed = pool.map(_MacroRollout.run_predictions, active, chunks)
            for rollout, result in zip(active, completed, strict=True):
                if result is None:
                    updated.append(rollout)
                    continue
                if staged_motions_per_query is not None:
                    result["staged_cadence_step"] = rollout.staged_cadence_step
                if rollout.placement_routing is not None:
                    result.update(rollout.placement_routing.report(rollout.steps))
                if rollout.turn_routing is not None:
                    result.update(rollout.turn_routing.report(rollout.steps))
                if rollout.lift_recovery_routing is not None:
                    result.update(rollout.lift_recovery_routing.report(rollout.steps))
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
            {"staged_yaw_tolerance_deg": staged_yaw_tolerance_deg}
            if staged_yaw_tolerance_deg is not None
            else {}
        ),
        "recover_gripper": recover_gripper,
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
        **(
            {
                "use_gripper_only_gate": True,
                "gripper_only_motions": sum(ep["gripper_only_motions"] for ep in episodes),
            }
            if use_gripper_only_gate
            else {}
        ),
        **(
            {
                "use_joint_endpoints": True,
                "joint_endpoint_candidates": sum(
                    ep["joint_endpoint_candidates"] for ep in episodes
                ),
                "joint_endpoint_motions": sum(ep["joint_endpoint_motions"] for ep in episodes),
            }
            if use_joint_endpoints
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
        "--placement-checkpoint", help="ACT checkpoint for holding and placing cubes"
    )
    parser.add_argument("--placement-motions-per-query", type=int, default=3)
    parser.add_argument("--turn-checkpoint", help="ACT checkpoint for held-cube reorientation")
    parser.add_argument("--turn-motions-per-query", type=int, default=3)
    parser.add_argument("--lift-recovery-checkpoint", help="ACT checkpoint for first-lift recovery")
    parser.add_argument("--lift-recovery-motions-per-query", type=int, default=6)
    parser.add_argument("--lift-observer-checkpoint", help="RGB pose encoder for confirming a lift")
    parser.add_argument(
        "--staged-yaw-tolerance-deg",
        type=float,
        help="allowed RGB heading error before switching staged cadence",
    )
    parser.add_argument("--recover-gripper", action="store_true")
    parser.add_argument("--recover-upward-line", action="store_true")
    parser.add_argument("--recover-joint-target", action="store_true")
    parser.add_argument("--use-gripper-only-gate", action="store_true")
    parser.add_argument(
        "--use-joint-endpoints",
        action="store_true",
        help="prefer predicted joint endpoints for smooth spatial motions",
    )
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
        turn_motions_per_query=args.turn_motions_per_query,
        lift_recovery_checkpoint=args.lift_recovery_checkpoint,
        lift_recovery_motions_per_query=args.lift_recovery_motions_per_query,
        lift_observer_checkpoint=args.lift_observer_checkpoint,
        recover_gripper=args.recover_gripper,
        recover_upward_line=args.recover_upward_line,
        recover_joint_target=args.recover_joint_target,
        use_gripper_only_gate=args.use_gripper_only_gate,
        use_joint_endpoints=args.use_joint_endpoints,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    summary = {key: report[key] for key in ("objective", "domain", "overall", "groups")}
    print(json.dumps(summary, indent=2))
