"""Diagnostic-only final-slot correction at a queued native ACT opening."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE

MAX_SHIFT_M = 0.006
MAX_YAW_RAD = np.deg2rad(12)
MAX_HEIGHT_SHIFT_M = 0.002
MAX_EXTRA_TICKS = 12


@dataclass(frozen=True)
class Readout:
    pinch: np.ndarray
    frame: np.ndarray
    offset: np.ndarray
    cube_frame: np.ndarray
    staged: np.ndarray
    held: float
    orientation: float

    def report(self) -> dict:
        return {
            "held_probability": finite(self.held),
            "orientation_probability": finite(self.orientation),
            "stage_probabilities": [finite(p) for p in self.staged],
            "center_m": [finite(x) for x in self.pinch + self.frame @ self.offset],
            "yaw_deg": finite(np.rad2deg(_yaw(self.frame @ self.cube_frame))),
        }


def finite(value) -> float | None:
    return float(value) if np.isfinite(value) else None


def _yaw(frame) -> float:
    return float(np.arctan2(frame[1, 0], frame[0, 0]))


def alignment_target(rgb: Readout, opening) -> tuple:
    """Return one sensor-derived target or a concrete skip reason."""
    staged = np.flatnonzero(rgb.staged >= 0.75)
    vacant = np.flatnonzero(rgb.staged <= 0.25)
    if len(staged) != CUBE_COUNT - 1 or len(vacant) != 1:
        return "ambiguous_vacancy", None
    if not rgb.held >= 0.90 or not rgb.orientation >= 0.70:
        return "uncertain_carry", None
    if not all(
        np.isfinite(value).all() for value in (rgb.pinch, rgb.frame, rgb.offset, rgb.cube_frame)
    ):
        return "invalid_readout", None
    cube_frame = rgb.frame @ rgb.cube_frame
    if cube_frame[2, 2] < 0.90:
        return "cube_not_upright", None
    center = rgb.pinch + rgb.frame @ rgb.offset
    if abs(center[2] - HALF_CUBE) > 0.007:
        return "outside_release_height", None
    slot = int(vacant[0])
    nominal = opening.position + opening.frame @ rgb.offset
    distances = np.linalg.norm(STAGING_CENTERS - nominal[:2], axis=-1)
    if distances.argmin() != slot or distances[slot] > 0.020:
        return "queued_slot_disagrees", None
    yaw_delta = (GOAL_YAW[slot] - _yaw(cube_frame) + np.pi) % (2 * np.pi) - np.pi
    frame = Rotation.from_rotvec([0, 0, yaw_delta]).as_matrix() @ rgb.frame
    # Do not deliberately lower a held cube through the table.
    height = max(center[2], HALF_CUBE + 0.0005)
    position = np.r_[STAGING_CENTERS[slot], height] - frame @ rgb.offset
    shift = position - rgb.pinch
    if (
        np.linalg.norm(shift) > MAX_SHIFT_M
        or abs(shift[2]) > MAX_HEIGHT_SHIFT_M
        or abs(yaw_delta) > MAX_YAW_RAD
    ):
        return "correction_exceeds_bounds", None
    if np.linalg.norm(shift) < 0.001 and abs(yaw_delta) < np.deg2rad(1):
        return "already_aligned", None
    return "eligible", (slot, position, frame, float(np.rad2deg(yaw_delta)))


def load_readout(carried_checkpoint, staged_checkpoint, device):
    import torch
    from safetensors import safe_open

    from so101_diamond.carried_pose import CarriedPose
    from so101_diamond.held_orientation import CAMERA_KEYS, STATE
    from so101_diamond.sim import IMAGE_SIZE
    from so101_diamond.staged_slots import StagedSlots

    with safe_open(carried_checkpoint, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            meta.get("input") != "rgb+q"
            or meta.get("orientation") != "cubic24"
            or meta.get("geometry_scorer") != "true"
            or int(meta.get("render_size", IMAGE_SIZE)) != IMAGE_SIZE
        ):
            raise ValueError("Expected native-resolution geometric RGB+q carried-pose weights")
        temperature = float(meta.get("orientation_temperature", "1"))
        if not 0 < temperature < np.inf:
            raise ValueError("Carried orientation temperature must be positive and finite")
        carried = CarriedPose(rotation_classes=True, geometry_scorer=True)
        carried.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    with safe_open(staged_checkpoint, framework="pt", device="cpu") as checkpoint:
        if (checkpoint.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Expected StagedSlots weights")
        staged = StagedSlots()
        staged.load_state_dict({key: checkpoint.get_tensor(key) for key in checkpoint.keys()})
    carried.to(device).eval()
    staged.to(device).eval()

    @torch.inference_mode()
    def observe(observation):
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        images = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(device)
        joints = torch.from_numpy(observation[STATE])[None].to(device)
        pinch, frame = carried.pinch(joints)
        held, offset, classes = carried.heads(carried.crop(images, pinch), joints)
        probability, selected = (classes.float() / temperature).softmax(-1).max(-1)
        return Readout(
            pinch[0].cpu().numpy(),
            frame[0].cpu().numpy(),
            offset[0].cpu().numpy(),
            carried.orientations[selected[0]].cpu().numpy(),
            staged(images, joints).softmax(-1)[0, :, 2].cpu().numpy(),
            held.sigmoid().item(),
            probability.item(),
        )

    return observe


def _digest(value: np.ndarray) -> str:
    return sha256(value.tobytes()).hexdigest()


class PreOpenTrial:
    def __init__(self, mode, observe, *, reference=None):
        self.mode = mode
        self.observe = observe
        self.reference = reference
        self.plan = None
        self.queue = None
        self.queue_start = 0
        self.support = None
        self.monitor_support = False
        self.report = {"decision": "no_opening", "extra_ticks": 0, "support_changed": False}

    @staticmethod
    def _support(rollout) -> list[int]:
        return np.flatnonzero(rollout.lift_score.pad_support(rollout.sim) == 3).tolist()

    def observe_tick(self, rollout) -> None:
        # Physics here is diagnostic telemetry only.
        if self.monitor_support and self._support(rollout) != self.support:
            self.report["support_changed"] = True

    def _fork(self, rollout, prediction) -> dict:
        from so101_diamond.recovery import _integration

        assert self.queue is not None
        assert rollout.history is not None and rollout.motion_history is not None
        return {
            "step": rollout.steps,
            "query": rollout.queries,
            "macro": rollout.macros,
            "queue_index": rollout.macros - self.queue_start - 1,
            "integration_sha256": _digest(_integration(rollout.sim)),
            "joint_history_sha256": _digest(rollout.history.samples()),
            "motion_history_sha256": _digest(rollout.motion_history.observe()),
            "last_command_sha256": _digest(rollout.last_command),
            "queued_predictions_sha256": _digest(self.queue),
            "opening_prediction": [finite(value) for value in prediction],
        }

    def _prepare(self, rollout, opening):
        from so101_diamond.motion import JointMove, MotionController, MotionFailure
        from so101_diamond.sim import FPS, HOME

        if not rollout.sim.state[-1] <= 0.25:
            return "jaw_not_closed"
        rgb = self.observe(rollout.sim.observe())
        self.report["before"] = rgb.report()
        decision, target = alignment_target(rgb, opening)
        if target is None:
            return decision
        slot, position, frame, yaw_delta = target
        q = rollout.last_command.astype(float)
        # An independent FK/IK workspace leaves the untouched actor's solver bit-exact.
        check = MotionController(
            rollout.sim.model,
            initial=q,
            nominal=HOME,
            frequency=FPS,
            read_pinch=lambda: rgb.pinch,
            send=lambda _: None,
        )
        try:
            arm = check._solve_frame(position, frame, q[:5])
        except MotionFailure:
            return "alignment_ik_rejected"
        target_joints = np.r_[arm, q[-1]]
        if not check.joint_path_above_table(target_joints, rollout.sim.state):
            return "alignment_clearance_rejected"
        move = rollout._bounded_joint_move(JointMove(target_joints, 6, 2))
        ticks = move.steps + move.settle
        if ticks > MAX_EXTRA_TICKS:
            return "alignment_duration_outside_bound"
        if rollout.limit - rollout.steps <= ticks + opening.steps + opening.settle:
            return "insufficient_horizon"
        self.plan = move
        self.report.update(
            slot=slot,
            corrected_pinch_m=position.tolist(),
            yaw_delta_deg=yaw_delta,
            planned_extra_ticks=ticks,
        )
        return "eligible"

    def execute(self, rollout, prediction) -> bool:
        """Handle the diagnostic opening only. False leaves the queued native open intact."""
        from so101_diamond.macro_rollout import (
            STAGED_RELEASE_MIN_JAW_RAD,
            decode_motion,
        )
        from so101_diamond.motion import JointMove, PoseMove
        from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

        if "fork" in self.report or rollout.last_command[-1] >= STAGED_RELEASE_MIN_JAW_RAD:
            return False
        try:
            opening = decode_motion(
                prediction[:MOTION_OUTPUT_SIZE],
                rollout.sim.limits,
                rollout.limit - rollout.steps,
                spatial=True,
            )
        except ValueError:
            return False
        if not isinstance(opening, PoseMove) or opening.gripper < STAGED_RELEASE_MIN_JAW_RAD:
            return False
        self.report["fork"] = self._fork(rollout, prediction)
        self.support = self._support(rollout)
        self.report["initial_two_pad_cubes"] = self.support
        if self.reference is None:
            routes = (rollout.late_assembly_routing, rollout.assembly_recovery_routing)
            specialist = rollout.staged_cadence_step is not None or any(
                route.started_at is not None or route.intervals for route in routes
            )
            self.report["decision"] = (
                "prior_specialist" if specialist else self._prepare(rollout, opening)
            )
            return False
        if self.report["fork"] != self.reference.report.get("fork"):
            self.report["decision"] = "fork_mismatch"
            return False
        self.report["decision"] = self.reference.report["decision"]
        move = self.reference.plan
        if move is None:
            return False
        ticks = move.steps + move.settle
        self.report["planned_extra_ticks"] = ticks
        if self.mode == "settle":
            move = JointMove(rollout.last_command.copy(), 0, ticks)
        before = rollout.steps
        self.monitor_support = True
        self.report["decision"] = "alignment_interrupted"
        try:
            self._execute_joints(rollout, move)
        finally:
            self.monitor_support = False
            self.report["extra_ticks"] = rollout.steps - before
            self.report["alignment_horizon_ended"] = rollout.steps >= rollout.limit
        self.report["decision"] = "completed"
        self.report["after"] = self.observe(rollout.sim.observe()).report()
        if self.mode == "settle":
            return False
        # Retain the issued correction while executing the original opening's jaw schedule.
        target = np.r_[rollout.last_command[:5], opening.gripper]
        jaw = rollout._bounded_joint_move(JointMove(target, opening.steps, opening.settle))
        self._execute_joints(rollout, jaw)
        rollout._sample_progress()
        return True

    @staticmethod
    def _execute_joints(rollout, move) -> None:
        from so101_diamond.motion import PoseMove

        rollout.controller.target = rollout.last_command.astype(float)
        rollout.controller.execute(move)
        actual = rollout.controller.forward_pose(rollout.last_command)
        rollout.motion_history.append(PoseMove(*actual, move.steps, move.settle))
