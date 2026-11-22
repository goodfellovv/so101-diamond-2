"""Read-only actuator tracking at ACT gripper-opening boundaries."""

from collections import Counter
from contextlib import contextmanager

import mujoco
import numpy as np
from audit_first_held_command import pose_metrics, pose_record

from so101_diamond.macro_rollout import (
    STAGED_RELEASE_MIN_JAW_RAD,
    _EpisodeDone,
    _SpecialistRefresh,
    decode_motion,
)
from so101_diamond.motion import CartesianLine, JointMove, MotionFailure, PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_OUTPUT_SIZE


class ReleaseTracking:
    def __init__(self, sim, cube):
        self.sim = sim
        self.cube = cube
        # Forward kinematics cannot alter either the simulator or the native IK workspace.
        self.data = mujoco.MjData(sim.model)
        self.site = sim.model.site("pinch").id
        self.events = []
        self.previous = None
        self.query = 0
        self.query_motion = 0

    def _fk(self, joints):
        self.data.qpos[self.sim.joint_addresses] = joints
        mujoco.mj_kinematics(self.sim.model, self.data)
        return (
            self.data.site_xpos[self.site].copy(),
            self.data.site_xmat[self.site].reshape(3, 3).copy(),
            float(joints[-1]),
        )

    def _target(self, motion, jaw):
        if isinstance(motion, JointMove):
            return self._fk(motion.target)
        if isinstance(motion, PoseMove):
            return motion.position, motion.frame, float(motion.gripper)
        if isinstance(motion, CartesianLine):
            return motion.position, motion.frame, jaw
        return None

    def _event(self, rollout, motion):
        issued = self._fk(rollout.last_command)
        measured = self._fk(self.sim.state)
        request = self._target(motion, issued[2])
        previous = None
        if self.previous is not None:
            prior, metadata = self.previous
            previous = dict(metadata)
            target = self._target(prior, issued[2])
            if target is not None and metadata["status"] in ("completed", "recovered"):
                previous["target"] = pose_record(target)
                previous["issued_to_act_target"] = pose_metrics(issued, target)
        return {
            "step": rollout.steps,
            "macro_index": rollout.macros,
            "query_index": rollout.queries,
            "query_motion_index": self.query_motion,
            "fixture_cube_two_pad_support": bool(
                rollout.lift_score.pad_support(self.sim)[self.cube] == 3
            ),
            "measured": pose_record(measured),
            "last_issued": pose_record(issued),
            "measured_to_last_issued": pose_metrics(measured, issued),
            "opening_target": pose_record(request),
            "preceding_motion": previous,
        }

    @contextmanager
    def capture(self, rollout, prediction):
        # Decode in the same order as _MacroRollout. A Cartesian line never opens the jaw.
        values = np.asarray(prediction)
        if values.shape == (MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE,):
            values = values[:MOTION_OUTPUT_SIZE]
        try:
            motion = decode_motion(
                values, self.sim.limits, rollout.limit - rollout.steps, spatial=rollout.spatial
            )
        except ValueError:
            motion = None
        self.query_motion = self.query_motion + 1 if rollout.queries == self.query else 0
        self.query = rollout.queries
        step = rollout.steps
        event = None
        if (
            isinstance(motion, PoseMove)
            and rollout.last_command[-1] < STAGED_RELEASE_MIN_JAW_RAD <= motion.gripper
        ):
            event = self._event(rollout, motion)
            self.events.append(event)
        recoveries = _recoveries(rollout)
        status = "interrupted"
        try:
            yield
        except (MotionFailure, ValueError):
            status = "rejected"
            raise
        except _SpecialistRefresh:
            status = "refreshed"
            raise
        except _EpisodeDone as done:
            status = "verified_release" if done.success else "episode_ended"
            raise
        else:
            status = "recovered" if _recoveries(rollout) != recoveries else "completed"
        finally:
            metadata = {
                "status": status,
                "kind": type(motion).__name__ if motion is not None else None,
                "start_step": step,
                "control_ticks": rollout.steps - step,
            }
            self.previous = (motion, metadata)
            if event is not None:
                event["opening_execution"] = metadata.copy()
                if status in ("completed", "recovered"):
                    issued = self._fk(rollout.last_command)
                    event["opening_execution"]["issued_to_act_target"] = pose_metrics(
                        issued, self._target(motion, issued[2])
                    )


def _recoveries(rollout):
    return (
        rollout.gripper_recoveries,
        rollout.line_recovery_attempts,
        rollout.joint_target_recoveries,
    )


def summarize_release_tracking(cases):
    def quantiles(values):
        values = list(values)
        if not values:
            return None
        median, p90 = np.percentile(values, (50, 90)).tolist()
        return {"count": len(values), "median": median, "p90": p90}

    summary = {}
    for verified in (True, False):
        selected = [case for case in cases if case["any_verified_release"] == verified]
        events = [event for case in selected for event in case["release_tracking"]]
        held = [event for event in events if event["fixture_cube_two_pad_support"]]
        previous = [
            event["preceding_motion"]
            for event in held
            if event["preceding_motion"] is not None
            and event["preceding_motion"]["status"] == "completed"
        ]
        metrics = ("xy_mm", "z_mm", "frame_deg")
        key = "verified_release" if verified else "no_verified_release"
        summary[key] = {
            "episodes": len(selected),
            "episodes_with_opening": sum(bool(case["release_tracking"]) for case in selected),
            "opening_requests": len(events),
            "two_pad_opening_requests": len(held),
            "execution_status": dict(
                Counter(event["opening_execution"]["status"] for event in held)
            ),
            "measured_to_last_issued": {
                name: quantiles(event["measured_to_last_issued"][name] for event in held)
                for name in metrics
            },
            "last_issued_to_previous_act_target": {
                name: quantiles(motion["issued_to_act_target"][name] for motion in previous)
                for name in metrics
            },
        }
    return summary
