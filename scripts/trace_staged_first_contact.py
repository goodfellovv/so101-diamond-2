"""Instrument first contacts in the existing staged-grasp probe."""

import argparse
import importlib.util
import sys
from pathlib import Path

import mujoco
import numpy as np

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.macro_rollout import _EpisodeDone, _predict_macro_batch, decode_motion
from so101_diamond.motion import CartesianLine, JointMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS


def _list(values):
    return np.asarray(values, dtype=float).round(6).tolist()


def install_trace(probe, *, stop_at_disturbance):
    latest_rollout = None

    class TracedRollout(probe._StagedRollout):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nonlocal latest_rollout
            latest_rollout = self
            self._trace = {}
            self._query_tick = None
            self._trace_rgb = None
            self._predicted = None
            self._executing = None
            self._macro_start = None
            self._trace_kinematics = mujoco.MjData(self.sim.model)
            self._execute_original = self.controller.execute
            self.controller.execute = self._trace_execute

        def observe(self, renderer=None):
            self._query_tick = self.steps
            self._trace_rgb = None
            return super().observe(renderer)

        def run_predictions(self, predictions):
            outcome = super().run_predictions(predictions)
            if outcome is not None:
                outcome["first_contact_trace"] = self._trace
            return outcome

        def run_motion(self, prediction):
            if "first_original_cube_lift" not in self._trace:
                self._macro_start = self.steps
                try:
                    self._predicted = decode_motion(
                        prediction[:MOTION_OUTPUT_SIZE],
                        self.sim.limits,
                        self.limit - self.steps,
                        spatial=self.spatial,
                    )
                except ValueError:
                    self._predicted = None
            return super().run_motion(prediction)

        def _trace_execute(self, motion, **kwargs):
            self._executing = motion
            try:
                return self._execute_original(motion, **kwargs)
            finally:
                self._executing = None

        def _step_success(self, assembly_succeeded):
            success = super()._step_success(assembly_succeeded)
            if "first_original_cube_lift" in self._trace:
                return success

            contacts = self._contacts()
            first_robot_touch = "first_robot_cube_contact" not in self._trace and any(
                pair["robot"] for pair in contacts
            )
            first_staged_touch = "first_robot_original_cube_contact" not in self._trace and any(
                pair["robot"] and pair["original_slot"] is not None for pair in contacts
            )
            disturbed = self.first_original_disturbance == self.steps
            lifted = [cube for cube in self.occupied.values() if self.lift_score.lifted[cube]]
            if first_robot_touch or first_staged_touch or disturbed or lifted:
                event = self._event(contacts)
                if first_robot_touch:
                    self._trace["first_robot_cube_contact"] = event
                if first_staged_touch:
                    self._trace["first_robot_original_cube_contact"] = event
                if lifted:
                    self._trace["first_original_cube_lift"] = event | {"lifted_cubes": lifted}
                if disturbed:
                    self._trace["first_disturbance"] = event
                    if stop_at_disturbance:
                        self._trace["stopped_after_first_disturbance"] = True
                        raise _EpisodeDone(False)
            return success

        def _motion(self, motion):
            if motion is None:
                return None
            result = {"kind": type(motion).__name__, "settle": motion.settle}
            if isinstance(motion, JointMove):
                position = self._pinch(motion.target)
                result["target_q_rad"] = _list(motion.target)
                jaw = motion.target[-1]
            else:
                position = motion.position
                jaw = self.last_command[-1] if isinstance(motion, CartesianLine) else motion.gripper
            if isinstance(motion, CartesianLine):
                result["speed_m_s"] = float(motion.speed)
            else:
                result["steps"] = motion.steps
            return result | {"target_pinch_m": _list(position), "target_jaw_rad": float(jaw)}

        def _pinch(self, joints):
            data = self._trace_kinematics
            data.qpos[self.sim.joint_addresses] = joints
            mujoco.mj_kinematics(self.sim.model, data)
            return data.site_xpos[self.controller.site].copy()

        def _contacts(self):
            model = self.sim.model
            table = model.geom("table").id
            base = model.body("base").id
            cubes = {body: cube for cube, body in enumerate(self.sim.cubes)}
            slots = {cube: slot for slot, cube in self.occupied.items()}
            pairs = []
            for contact in self.sim.data.contact:
                geoms = [int(contact.geom1), int(contact.geom2)]
                if table in geoms:
                    continue
                bodies = model.geom_bodyid[geoms]
                for cube_side in (0, 1):
                    cube = cubes.get(bodies[cube_side])
                    if cube is None:
                        continue
                    other = bodies[1 - cube_side]
                    robot = bool(model.body_rootid[other] == base)
                    if robot or cube in slots:
                        pairs.append(
                            {
                                "cube": cube,
                                "original_slot": slots.get(cube),
                                "robot": robot,
                                "robot_or_other_body": model.body(int(other)).name,
                                "other_cube": cubes.get(other),
                                "geom_ids": geoms,
                                "geom_names": [model.geom(geom).name for geom in geoms],
                                "distance_m": float(contact.dist),
                                "position_m": _list(contact.pos),
                                "active": contact.efc_address >= 0,
                            }
                        )
            return pairs

        def _event(self, contacts):
            state = self.sim.state
            pinch = self._pinch(state)
            expected = self._motion(self._predicted)
            executing = self._motion(self._executing)
            target = (executing or expected or {}).get("target_pinch_m")
            rgb_poses = (
                self.staged_grasp_poses if self.staged_grasp_poses is not None else self._trace_rgb
            )
            rgb = None
            if rgb_poses is not None and np.isfinite(rgb_poses).all():
                centers = POSITION_ORIGIN_M + POSITION_SCALE_M * rgb_poses[:, :3]
                heading = np.arctan2(rgb_poses[:, 4], rgb_poses[:, 3])
                blue = np.cross(rgb_poses[:, 3:6], rgb_poses[:, 6:9])
                rgb = {
                    "query_tick": self._query_tick,
                    "centers_m": _list(centers),
                    "dist_to_pinch_xy_m": _list(np.linalg.norm(centers[:, :2] - pinch[:2], axis=1)),
                    "dist_to_target_xy_m": None
                    if target is None
                    else _list(np.linalg.norm(centers[:, :2] - np.asarray(target)[:2], axis=1)),
                    "heading_deg": _list(np.rad2deg(heading)),
                    "blue_normal_z": _list(
                        blue[:, 2] / np.maximum(np.linalg.norm(blue, axis=1), 1e-6)
                    ),
                }

            supported, touched = probe.placement._cube_contacts(self.sim)
            original = []
            for slot, cube in sorted(self.occupied.items()):
                body = self.sim.cubes[cube]
                center = self.sim.cube_positions[cube]
                rotation_error = self.sim.goal_rotations[slot].inv() * self.sim.cube_rotations[cube]
                original.append(
                    {
                        "slot": slot,
                        "cube": cube,
                        "center_m": _list(center),
                        "xy_slot_error_m": float(
                            np.linalg.norm(center[:2] - STAGING_CENTERS[slot])
                        ),
                        "angle_error_deg": float(np.rad2deg(rotation_error.magnitude())),
                        "table_supported": body in supported,
                        "touched": body in touched,
                        "matches_staging": bool(self.probe._staged(cube, slot)),
                    }
                )
            return {
                "tick": self.steps,
                "query_tick": self._query_tick,
                "macro_start_tick": self._macro_start,
                "predicted_motion": expected,
                "executing_motion": executing or {"kind": "Hold"},
                "measured_pinch_m": _list(pinch),
                "measured_jaw_rad": float(state[-1]),
                "issued_jaw_rad": float(self.last_command[-1]),
                "contacts": contacts,
                "original_cubes": original,
                "rgb": rgb,
            }

    def predict_with_rgb(policy, preprocess, observations, count):
        commands, poses = _predict_macro_batch(
            policy, preprocess, observations, count, with_poses=True
        )
        if latest_rollout is not None:
            latest_rollout._trace_rgb = poses[0]
        return commands

    probe._StagedRollout = TracedRollout
    probe._predict_macros = predict_with_rgb


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe-script", type=Path, default=Path("probe_staged_grasps.py"))
    parser.add_argument("--stop-at-first-disturbance", action="store_true")
    options, probe_args = parser.parse_known_args()
    spec = importlib.util.spec_from_file_location("staged_grasp_probe", options.probe_script)
    if spec is None or spec.loader is None or not options.probe_script.is_file():
        parser.error(f"Cannot load probe script {options.probe_script}")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    install_trace(probe, stop_at_disturbance=options.stop_at_first_disturbance)
    sys.argv[1:] = probe_args
    probe.main()


if __name__ == "__main__":
    main()
