"""Certify one table-supported jaw release and vertical lift on sealed B1 train states."""

from functools import partial

import numpy as np
from scipy.spatial.transform import Rotation

from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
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
from so101_diamond.expert import OPEN, Expert
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.sim import DiamondSim, FPS, HOME

ANCHORS = {
    "grid": {886037: (2860, 53), 886038: (1933, 42)},
    "continuous": {887037: (736, 12)},
}
OPEN_RAMP_TICKS = 6
CLEAR_TICKS = 3
CLEAR_LIMIT_TICKS = 12
CAP_TICKS = 64
MORE_JAW_RAD = 0.10
MAX_JAW_RAD = OPEN + 0.15
MAX_CUBE_SHIFT_M = 0.002
MAX_CUBE_ROTATION_DEG = 5
MAX_SOURCE_SHIFT_M = 0.006
MAX_SOURCE_ROTATION_DEG = 12
SETTLED_LINEAR_M_S = 0.01
SETTLED_ANGULAR_RAD_S = 0.25
BOUNDED_SOURCE_PROFILE = "bounded-source-reposition"
MAX_OPEN_PINCH_DRIFT_M = 0.003
MAX_OPEN_WRIST_DRIFT_DEG = 5
LIFT_HEIGHT_M = 0.030
LIFT_MIN_TARGET_Z_M = 0.055
LIFT_SPEED_M_S = 0.05
LIFT_SETTLE_TICKS = 4
MAX_MEASURED_LIFT_ERROR_M = 0.005


def _contact_state(sim, lift, allowed):
    supported, touched = _cube_contacts(sim)
    pads = lift.pad_support(sim)
    background = (0, *sim.cubes)
    unexpected = []
    for item in sim.data.contact:
        g1, g2 = item.geom1, item.geom2
        b1, b2 = sim.model.geom_bodyid[[g1, g2]]
        if b1 in background and b2 in background:
            continue
        if (g1 in lift.pads and b2 in allowed) or (g2 in lift.pads and b1 in allowed):
            continue
        unexpected.append([sim.model.geom(g1).name or str(g1), sim.model.geom(g2).name or str(g2)])
    return supported, touched, pads, unexpected


def _contact_receipt(sim, state):
    supported, touched, pads, unexpected = state
    return dict(
        pad_mask_by_cube=pads.tolist(),
        table_supported_cubes=[i for i, body in enumerate(sim.cubes) if body in supported],
        touched_cubes=[i for i, body in enumerate(sim.cubes) if body in touched],
        unexpected_robot_contacts=unexpected,
    )


def _certify_release_lift(live, _requested, _marker, *, bounded_source=False):
    initial = live.last_command.copy()
    boundary = _snapshot(live.sim, live.history, live.steps, "release_lift", live.peak_staging_cubes)
    route = live.assembly_recovery_routing
    if route is None or route.started_at is None:
        raise RuntimeError("Archived assembly recovery is no longer active")
    limit = min(CAP_TICKS, live.limit - live.steps - 1, route.started_at + route.tick_limit - live.steps - 1)

    with DiamondSim(model=live.sim.model) as sim:
        sim.layout = live.sim.layout
        _restore(sim, boundary)
        probe, lift = Expert(sim), macro._LiftScore(sim)
        protected = staged_assignments(probe)
        source_pads = lift.pad_support(sim)
        sources = np.flatnonzero(source_pads)
        allowed_bodies = {sim.cubes[i] for i in sources}
        contact = _contact_state(sim, lift, allowed_bodies)
        initial_receipt = _contact_receipt(sim, contact)

        def pinch():
            return sim.data.site("pinch").xpos.copy()

        initial_pinch = pinch()
        q = sim.state.copy()
        initial_positions, initial_rotations = sim.cube_positions.copy(), sim.cube_rotations
        requested_open = max(OPEN, max(q[-1], initial[-1]) + MORE_JAW_RAD)
        open_joint = float(min(sim.limits[-1, 1], MAX_JAW_RAD, requested_open))
        context = dict(
            source_cubes=sources.tolist(), protected_slots=protected, initial_contacts=initial_receipt,
            original_commanded_jaw_rad=float(initial[-1]), original_measured_jaw_rad=float(q[-1]),
            opening_target_jaw_rad=open_joint, start_pinch_m=initial_pinch.tolist(),
        )
        phase = "admission"
        actions = []
        shift = np.zeros(len(sim.cubes))
        rotation = np.zeros(len(sim.cubes))
        shift_limit = np.full(len(sim.cubes), MAX_CUBE_SHIFT_M)
        rotation_limit = np.full(len(sim.cubes), MAX_CUBE_ROTATION_DEG)
        max_command_ratio = max_measured_ratio = max_pinch_drift = 0.0
        source_terminal = None

        def result(status, **extra):
            if bounded_source:
                extra.update(
                    max_shift_m_by_cube=shift.tolist(), max_rotation_deg_by_cube=rotation.tolist(),
                    source_terminal=source_terminal,
                )
            return dict(
                status=status, **context, phase=phase, ticks=len(actions), max_cube_shift_m=float(shift.max()),
                max_cube_rotation_deg=float(rotation.max()), max_issued_joint_speed_ratio=max_command_ratio,
                max_measured_joint_speed_ratio=max_measured_ratio, max_open_pinch_drift_m=max_pinch_drift,
                final_contacts=_contact_receipt(sim, contact), **extra,
            )

        if not len(sources):
            return result("abstain", reason="no_observed_pad_contact"), None
        if any(source_pads[i] == 3 and live.lift_score.held[i] >= macro.LIFT_HOLD_STEPS for i in sources):
            return result("abstain", reason="already_sustained_held_cube"), None
        if len(protected) != len(set(protected.values())) or set(sources) & set(protected.values()):
            return result("abstain", reason="ambiguous_or_contacted_protected_slot"), None
        supported, touched, _, unexpected = contact
        if not allowed_bodies <= supported:
            return result("abstain", reason="initial_source_cube_not_table_supported"), None
        if unexpected:
            return result("abstain", reason="initial_non_pad_robot_contact"), None
        if not set(sim.cubes) <= supported or _staging_disturbed(probe, protected, supported, touched):
            return result("abstain", reason="initial_cube_support_or_protected_slot_not_intact"), None
        if open_joint - max(initial[-1], q[-1]) < 0.01:
            return result("abstain", reason="insufficient_bounded_jaw_opening_range"), None
        if bounded_source:
            if len(sources) != 1:
                return result("abstain", reason="reposition_requires_one_unprotected_source_cube"), None
            source = int(sources[0])
            shift_limit[source] = MAX_SOURCE_SHIFT_M
            rotation_limit[source] = MAX_SOURCE_ROTATION_DEG

        screen = motion.MotionController(
            sim.model, initial=initial, nominal=HOME, frequency=FPS, read_pinch=pinch, send=lambda _: None,
        )
        command_pinch, command_frame, _ = screen.forward_pose(initial)
        _, initial_frame, _ = screen.forward_pose(q)
        arm_target = np.clip(initial.astype(np.float32), *sim.limits.T)[:5]
        previous = initial
        lift_start = lift_target = None
        lift_start_tick = lift_steps = 0

        def send(action):
            nonlocal contact, previous, max_command_ratio, max_measured_ratio, max_pinch_drift
            if len(actions) >= limit:
                raise motion.MotionFailure("native_route_or_teacher_time_bound")
            issued = np.clip(action, *sim.limits.T)
            lifting = phase == "lift"
            if not lifting and not np.array_equal(issued[:5], arm_target):
                raise motion.MotionFailure("arm_command_changed_during_open")
            if not lifting and issued[-1] < previous[-1]:
                raise motion.MotionFailure("jaw_reclosed_during_open")
            if lifting and issued[-1] != np.clip(np.float32(open_joint), *sim.limits[-1]):
                raise motion.MotionFailure("jaw_command_changed_during_lift")
            measured = sim.state.copy()
            ratio = float(np.max(np.abs(issued - previous) * FPS / motion.SPEED))
            max_command_ratio = max(max_command_ratio, ratio)
            if ratio > 1.0001:
                raise motion.MotionFailure("native_joint_speed_exceeded")
            screen.target = previous
            if not screen.joint_path_above_table(issued, measured):
                raise motion.MotionFailure("native_joint_path_table_clearance")
            if lifting:
                issued_xyz = screen.forward_pose(issued)[0]
                frac = min(1.0, (len(actions) - lift_start_tick + 1) / lift_steps)
                nominal = lift_start + frac * (lift_target - lift_start)
                if np.linalg.norm(issued_xyz - nominal) > NATIVE_POSITION_TOLERANCE_M + 1e-6:
                    raise motion.MotionFailure("commanded_lift_left_vertical_path")
            done = sim.step(issued)
            contact = _contact_state(sim, lift, set() if lifting else allowed_bodies)
            actions.append(action.copy())
            previous = issued
            supported, touched, pads, unexpected = contact
            measured_ratio = float(np.max(np.abs(sim.state - measured) * FPS / motion.SPEED))
            max_measured_ratio = max(max_measured_ratio, measured_ratio)
            np.maximum(shift, np.linalg.norm(sim.cube_positions - initial_positions, axis=1), out=shift)
            delta = (initial_rotations.inv() * sim.cube_rotations).magnitude()
            np.maximum(rotation, np.rad2deg(delta), out=rotation)
            if done:
                raise motion.MotionFailure("goal_completed_inside_teacher_splice")
            if measured_ratio > 1.0001:
                raise motion.MotionFailure("native_measured_joint_speed_exceeded")
            if not set(sim.cubes) <= supported:
                raise motion.MotionFailure("cube_lost_table_support")
            if _staging_disturbed(probe, protected, supported, touched):
                raise motion.MotionFailure("protected_cube_contact_or_departure")
            if unexpected or np.any(pads if lifting else pads & ~source_pads):
                raise motion.MotionFailure("new_pad_or_non_pad_robot_contact")
            exceeded = (shift > shift_limit) | (rotation > rotation_limit)
            if np.any(exceeded):
                if not bounded_source:
                    raise motion.MotionFailure("cube_shift_or_rotation_exceeded")
                if exceeded.sum() == 1 and exceeded[source]:
                    raise motion.MotionFailure("source_cube_shift_or_rotation_exceeded")
                raise motion.MotionFailure("other_cube_shift_or_rotation_exceeded")
            actual = pinch()
            if lifting:
                if np.linalg.norm(actual[:2] - lift_start[:2]) > MAX_MEASURED_LIFT_ERROR_M:
                    raise motion.MotionFailure("measured_lift_left_vertical_path")
                if actual[2] < lift_start[2] - MAX_MEASURED_LIFT_ERROR_M:
                    raise motion.MotionFailure("measured_lift_descended")
            else:
                max_pinch_drift = max(max_pinch_drift, float(np.linalg.norm(actual - initial_pinch)))
                _, measured_frame, _ = screen.forward_pose(sim.state)
                angle = Rotation.from_matrix(initial_frame.T @ measured_frame).magnitude()
                if max_pinch_drift > MAX_OPEN_PINCH_DRIFT_M or np.rad2deg(angle) > MAX_OPEN_WRIST_DRIFT_DEG:
                    raise motion.MotionFailure("measured_arm_drift_during_open")

        controller = motion.MotionController(
            sim.model, initial=initial, nominal=HOME, frequency=FPS, read_pinch=pinch, send=send,
        )
        released = initial.copy()
        released[-1] = open_joint
        try:
            phase = "open_ramp"
            controller.execute(motion.JointMove(released, OPEN_RAMP_TICKS, 0))
            phase = "clear_hold"
            clear = 0
            for hold_ticks in range(1, CLEAR_LIMIT_TICKS + 1):
                controller._step(released)
                clear = clear + 1 if not np.any(contact[2]) and sim.state[-1] >= OPEN_JAW_RAD else 0
                if clear >= CLEAR_TICKS:
                    break
            else:
                raise motion.MotionFailure("pad_contact_not_cleared_while_open")
            release_pose = motion.PoseMove(command_pinch, command_frame, open_joint, OPEN_RAMP_TICKS, hold_ticks)
            clear_contacts = _contact_receipt(sim, contact)
            lift_start = pinch()
            _, lift_frame, _ = screen.forward_pose(sim.state)
            lift_target = lift_start.copy()
            lift_target[2] = max(lift_start[2] + LIFT_HEIGHT_M, LIFT_MIN_TARGET_Z_M)
            lift_start_tick = len(actions)
            lift_steps = motion.line_steps(lift_start, lift_target, FPS, LIFT_SPEED_M_S)
            upward_motion = motion.CartesianLine(lift_target, lift_frame, LIFT_SPEED_M_S, LIFT_SETTLE_TICKS)
            phase = "lift"
            controller.execute(upward_motion)
            if len(actions) - lift_start_tick != lift_steps + LIFT_SETTLE_TICKS:
                raise motion.MotionFailure("incomplete_vertical_lift")
            if np.linalg.norm(pinch() - lift_target) > MAX_MEASURED_LIFT_ERROR_M:
                raise motion.MotionFailure("measured_lift_endpoint_not_reached")
            if bounded_source:
                dof = int(sim.cube_joints[source].dofadr[0])
                linear = float(np.linalg.norm(sim.data.qvel[dof:dof + 3]))
                angular = float(np.linalg.norm(sim.data.qvel[dof + 3:dof + 6]))
                supported = sim.cubes[source] in contact[0]
                source_terminal = dict(table_supported=supported, linear_m_s=linear, angular_rad_s=angular)
                if not (supported and linear <= SETTLED_LINEAR_M_S and angular <= SETTLED_ANGULAR_RAD_S):
                    raise motion.MotionFailure("source_cube_not_settled_on_table_at_endpoint")
        except motion.MotionFailure as error:
            message = str(error)
            reason = "vertical_lift_strict_IK_rejected" if message.startswith("Unreachable pinch pose") else message
            return result("abstain", reason=reason, final_pinch_m=pinch().tolist()), None

        phase = "complete"
        terminal = _integration(sim)
        return result(
            "certified", clear_contacts=clear_contacts, clear_hold_ticks=hold_ticks,
            lift_ticks=len(actions) - lift_start_tick, lift_start_m=lift_start.tolist(),
            lift_target_m=lift_target.tolist(), final_pinch_m=pinch().tolist(),
            splice_controls_sha256=_digest(np.stack(actions)), terminal_integration_sha256=_digest(terminal),
        ), (actions, (release_pose, upward_motion), terminal)


def main():
    parser = _base_parser(__doc__)
    parser.add_argument("--profile", choices=("conservative", BOUNDED_SOURCE_PROFILE), default="conservative")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    args.motion_kind = "CartesianLine"
    archive, cases = _train_inputs(args)
    fixed = ANCHORS[args.domain]
    case_by_seed = {row["seed"]: row for row in cases}
    markers = {seed: _marker(case_by_seed[seed], args.motion_kind) for seed in fixed}
    if any(
        marker["status"] != "archived" or (marker["tick"], marker["query_index"]) != fixed[seed]
        for seed, marker in markers.items()
    ):
        raise ValueError("The fixed train release-lift anchors differ")
    completed = {}
    bounded_source = args.profile == BOUNDED_SOURCE_PROFILE
    if not args.preflight_only:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
            feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
        )
        completed = _run(
            args, {seed: archive[seed] for seed in fixed}, factory, markers, case_by_seed,
            certify=partial(_certify_release_lift, bounded_source=bounded_source),
        )
    report = dict(
        teacher="release-lift", split="train", official_score_eligible=False,
        domain=args.domain, audit_sha256=args.audit_sha256, preflight_only=args.preflight_only,
        selected=len(fixed), replayed=len(completed),
        certified=sum(r["status"] == "certified" for r in completed.values()),
        cases=[dict(seed=seed, **completed.get(seed, marker)) for seed, marker in markers.items()],
    )
    if bounded_source:
        report.update(
            profile=args.profile, max_source_shift_m=MAX_SOURCE_SHIFT_M, max_source_rotation_deg=MAX_SOURCE_ROTATION_DEG,
            max_other_cube_shift_m=MAX_CUBE_SHIFT_M, max_other_cube_rotation_deg=MAX_CUBE_ROTATION_DEG,
            settled_linear_m_s=SETTLED_LINEAR_M_S, settled_angular_rad_s=SETTLED_ANGULAR_RAD_S,
        )
    write_json(args.output, report)


if __name__ == "__main__":
    main()
