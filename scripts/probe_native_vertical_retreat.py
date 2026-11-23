"""Certify one vertical retreat on the sealed free-jaw B1 training failure."""

import numpy as np
from scipy.spatial.transform import Rotation

from audit_native_controller_rejections import ROTATION_RESIDUAL_SCALE
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_native_release_lift import (
    MAX_CUBE_ROTATION_DEG,
    MAX_CUBE_SHIFT_M,
    _contact_receipt,
    _contact_state,
)
from probe_native_rotation_only_line import (
    NATIVE_POSITION_TOLERANCE_M,
    OPEN_JAW_RAD,
    _base_parser,
    _marker,
    _run,
    _train_inputs,
)

from so101_diamond import macro_rollout as macro
from so101_diamond import motion
from so101_diamond.expert import Expert
from so101_diamond.held_placement_eval import _staging_disturbed
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.sim import DiamondSim, FPS, HOME

DOMAIN = "continuous"
SEED = 887040
ANCHOR = (951, 16)
RETREAT_Z_M = 0.078
SPEED_M_S = 0.05
SETTLE_TICKS = 4
MAX_TICKS = 40
MAX_MEASURED_ERROR_M = 0.005
MAX_CUBE_LINEAR_M_S = 0.01
MAX_CUBE_ANGULAR_RAD_S = 0.25


def _settled_velocities(sim):
    dofs = [int(joint.dofadr[0]) for joint in sim.cube_joints]
    speed = np.stack([sim.data.qvel[dof:dof + 6] for dof in dofs])
    return np.linalg.norm(speed[:, :3], axis=1), np.linalg.norm(speed[:, 3:], axis=1)


def _certify_retreat(live, rejected, _marker):
    initial = live.last_command.copy()
    snapshot = _snapshot(live.sim, live.history, live.steps, "vertical_retreat", live.peak_staging_cubes)
    route = live.assembly_recovery_routing
    if route is None or route.started_at is None:
        raise RuntimeError("Archived assembly recovery is no longer active")
    limit = min(MAX_TICKS, live.limit - live.steps - 1, route.started_at + route.tick_limit - live.steps - 1)
    with DiamondSim(model=live.sim.model) as sim:
        sim.layout = live.sim.layout
        _restore(sim, snapshot)
        expert, lift = Expert(sim), macro._LiftScore(sim)
        protected = staged_assignments(expert)
        initial_positions, initial_rotations = sim.cube_positions.copy(), sim.cube_rotations

        def pinch():
            return sim.data.site("pinch").xpos.copy()

        screen = motion.MotionController(
            sim.model, initial=initial, nominal=HOME, frequency=FPS, read_pinch=pinch, send=lambda _: None,
        )
        start = pinch()
        _, frame, _ = screen.forward_pose(sim.state)
        target = start.copy()
        target[2] = RETREAT_Z_M
        retreat = motion.CartesianLine(target, frame, SPEED_M_S, SETTLE_TICKS)
        steps = motion.line_steps(start, target, FPS, SPEED_M_S)
        contact = _contact_state(sim, lift, set())
        initial_contacts = _contact_receipt(sim, contact)
        max_speed = max_measured_speed = max_shift = max_angle = max_path_error = max_wrist_error = 0.0
        max_cube_linear = max_cube_angular = 0.0
        actions = []
        previous = initial
        jaw = np.clip(np.float32(initial[-1]), *sim.limits[-1])

        def certificate(status, **extra):
            return dict(
                status=status, ticks=len(actions), original_rejected_xyz_m=rejected.position.tolist(),
                start_pinch_xyz_m=start.tolist(), target_pinch_xyz_m=target.tolist(),
                final_pinch_xyz_m=pinch().tolist(), preserved_wrist_frame=frame.tolist(),
                preserved_commanded_jaw_rad=float(jaw), final_measured_jaw_rad=float(sim.state[-1]),
                protected_slots=protected, initial_contacts=initial_contacts,
                final_contacts=_contact_receipt(sim, contact),
                max_issued_joint_speed_ratio=max_speed, max_measured_joint_speed_ratio=max_measured_speed,
                max_cube_shift_m=max_shift, max_cube_rotation_deg=max_angle,
                max_cube_linear_m_s=max_cube_linear, max_cube_angular_rad_s=max_cube_angular,
                max_commanded_vertical_path_error_m=max_path_error,
                max_measured_wrist_error_deg=max_wrist_error, **extra,
            )

        def check_scene():
            nonlocal max_cube_linear, max_cube_angular, max_shift, max_angle
            supported, touched, pads, unexpected = contact
            linear, angular = _settled_velocities(sim)
            max_cube_linear = max(max_cube_linear, float(linear.max()))
            max_cube_angular = max(max_cube_angular, float(angular.max()))
            max_shift = max(max_shift, float(np.linalg.norm(sim.cube_positions - initial_positions, axis=1).max()))
            cube_angles = (initial_rotations.inv() * sim.cube_rotations).magnitude()
            max_angle = max(max_angle, float(np.rad2deg(cube_angles.max())))
            if np.any(pads) or unexpected:
                raise motion.MotionFailure("robot_contact_during_retreat_certificate")
            if not set(sim.cubes) <= supported:
                raise motion.MotionFailure("cube_table_support_missing")
            if _staging_disturbed(expert, protected, supported, touched):
                raise motion.MotionFailure("protected_cube_contact_or_departure")
            if not (np.all(linear <= MAX_CUBE_LINEAR_M_S) and np.all(angular <= MAX_CUBE_ANGULAR_RAD_S)):
                raise motion.MotionFailure("cube_velocity_exceeds_settled_bounds")
            if max_shift > MAX_CUBE_SHIFT_M or max_angle > MAX_CUBE_ROTATION_DEG:
                raise motion.MotionFailure("cube_shift_or_rotation_exceeded")
            if sim.state[-1] < OPEN_JAW_RAD:
                raise motion.MotionFailure("measured_jaw_not_open")

        if len(protected) != len(set(protected.values())):
            return certificate("abstain", reason="ambiguous_initial_protected_slots"), None
        if jaw < OPEN_JAW_RAD:
            return certificate("abstain", reason="commanded_jaw_not_open"), None
        if not start[2] < target[2]:
            return certificate("abstain", reason="retreat_target_not_above_start"), None
        if steps + SETTLE_TICKS > limit:
            return certificate("abstain", reason="native_deadline_or_40_tick_cap"), None
        try:
            check_scene()
        except motion.MotionFailure as error:
            return certificate("abstain", reason=f"initial_{error}"), None

        def send(action):
            nonlocal contact, previous, max_speed, max_measured_speed, max_path_error, max_wrist_error
            if len(actions) >= limit:
                raise motion.MotionFailure("native_deadline_or_40_tick_cap")
            issued = np.clip(action, *sim.limits.T)
            if issued[-1] != jaw:
                raise motion.MotionFailure("commanded_jaw_changed")
            measured = sim.state.copy()
            ratio = float(np.max(np.abs(issued - previous) * FPS / motion.SPEED))
            max_speed = max(max_speed, ratio)
            if ratio > 1.0001:
                raise motion.MotionFailure("native_joint_speed_exceeded")
            screen.target = previous
            if not screen.joint_path_above_table(issued, measured):
                raise motion.MotionFailure("native_joint_path_table_clearance")
            issued_xyz, issued_frame, _ = screen.forward_pose(issued)
            nominal = start + min(1.0, (len(actions) + 1) / steps) * (target - start)
            error = float(np.linalg.norm(issued_xyz - nominal))
            max_path_error = max(max_path_error, error)
            if error > NATIVE_POSITION_TOLERANCE_M + 1e-6:
                raise motion.MotionFailure("issued_pinch_left_vertical_path")
            if np.linalg.norm(issued_frame - frame) * ROTATION_RESIDUAL_SCALE > motion.IK_ROTATION_RESIDUAL + 1e-6:
                raise motion.MotionFailure("issued_wrist_changed")
            done = sim.step(issued)
            contact = _contact_state(sim, lift, set())
            actions.append(action.copy())
            previous = issued
            measured_ratio = float(np.max(np.abs(sim.state - measured) * FPS / motion.SPEED))
            max_measured_speed = max(max_measured_speed, measured_ratio)
            if measured_ratio > 1.0001:
                raise motion.MotionFailure("native_measured_joint_speed_exceeded")
            if done:
                raise motion.MotionFailure("goal_completed_inside_teacher_retreat")
            check_scene()
            actual = pinch()
            lateral_error = np.linalg.norm(actual[:2] - start[:2])
            if lateral_error > MAX_MEASURED_ERROR_M or actual[2] < start[2] - MAX_MEASURED_ERROR_M:
                raise motion.MotionFailure("measured_pinch_left_vertical_retreat")
            _, measured_frame, _ = screen.forward_pose(sim.state)
            wrist_error = Rotation.from_matrix(frame.T @ measured_frame).magnitude()
            max_wrist_error = max(max_wrist_error, float(np.rad2deg(wrist_error)))
            if np.linalg.norm(measured_frame - frame) * ROTATION_RESIDUAL_SCALE > motion.IK_ROTATION_RESIDUAL:
                raise motion.MotionFailure("measured_wrist_changed")

        controller = motion.MotionController(
            sim.model, initial=initial, nominal=HOME, frequency=FPS, read_pinch=pinch, send=send,
        )
        try:
            controller.execute(retreat)
            if len(actions) != steps + SETTLE_TICKS:
                raise motion.MotionFailure("incomplete_retreat")
            if np.linalg.norm(pinch() - target) > MAX_MEASURED_ERROR_M:
                raise motion.MotionFailure("measured_retreat_endpoint_not_reached")
        except motion.MotionFailure as error:
            return certificate("abstain", reason=str(error)), None
        terminal = _integration(sim)
        return certificate(
            "certified", reason="safe_vertical_retreat_completed",
            splice_controls_sha256=_digest(np.stack(actions)), terminal_integration_sha256=_digest(terminal),
        ), (actions, retreat, terminal)


def main():
    parser = _base_parser(__doc__)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    if args.domain != DOMAIN:
        parser.error("Vertical retreat is restricted to the fixed continuous train case")
    args.motion_kind = "CartesianLine"
    archive, cases = _train_inputs(args)
    indexed = {row["seed"]: row for row in cases}
    marker = _marker(indexed[SEED], args.motion_kind)
    if marker["status"] != "archived" or (marker["tick"], marker["query_index"]) != ANCHOR:
        raise ValueError("The fixed train retreat anchor differs")
    completed = {}
    if not args.preflight_only:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
            feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
        )
        completed = _run(
            args, {SEED: archive[SEED]}, factory, {SEED: marker}, indexed, certify=_certify_retreat,
        )
    case = completed.get(SEED, marker)
    write_json(args.output, dict(
        teacher="vertical-retreat", split="train", official_score_eligible=False,
        original_endpoint_preserved=False, domain=DOMAIN, audit_sha256=args.audit_sha256,
        preflight_only=args.preflight_only, seed=SEED, max_ticks=MAX_TICKS,
        requested_retreat_z_m=RETREAT_Z_M, completed_exact_stock_replays=len(completed), case=case,
    ))


if __name__ == "__main__":
    main()
