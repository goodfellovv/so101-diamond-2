"""Certified rotation-only teacher splice on exact native B1 train replays."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from audit_native_controller_rejections import (
    HOLD_RUN_TICKS,
    NATIVE_POSITION_RESIDUAL,
    POSITION_RESIDUAL_PER_METRE,
    ROSTER,
    _Trace,
    _observe_native,
)
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_compensated_grasp_full import OFFSETS, TERMINAL
from probe_native_teacher_pickup import _archive, _check_stock

from so101_diamond import macro_rollout as macro
from so101_diamond import motion
from so101_diamond.expert import Expert
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.signed_grasp import sha256_file
from so101_diamond.sim import DiamondSim, FPS, HOME

HIGH_CLEARANCE_M = 0.050
MAX_ROTATION_DEG = 22
MAX_LINE_TICKS = 80
SLEW_SAMPLE_COUNTS = (24, 48, 96, 160)
SLEW_SEED = 887040
SLEW_ANCHOR = (951, 16)
NATIVE_POSITION_TOLERANCE_M = NATIVE_POSITION_RESIDUAL / POSITION_RESIDUAL_PER_METRE
PROGRESS_WINDOW_TICKS = 320
OPEN_JAW_RAD = 0.28
NATIVE_MIN_LINE_SPEED_M_S = 0.01


def _marker(case, kind):
    """Select the earliest recurring, exactly held, rotation-limited recovery motion."""
    for (role, reason_idx, held), span in groupby(
        case["rejections"], key=lambda row: (row["role"], row["reason_index"], row["exact_hold"]),
    ):
        reason = case["counts"][reason_idx]
        flags = reason["fit_pass_flags"]
        if not (
            held and role == "assembly_recovery" and reason["kind"] == kind
            and [True, False] in flags and [True, True] not in flags
        ):
            continue
        run = 0
        for rejection in span:
            if not run or rejection["start"] != previous_stop:
                first = rejection
                run = 0
            run += 1
            previous_stop = rejection["stop"]
            if run != HOLD_RUN_TICKS:
                continue
            evidence = reason["first"]
            if first["start"] != evidence["tick"] or first["query_index"] != evidence["query_index"]:
                return dict(status="no_geometry_at_first_recurring_boundary", tick=first["start"])
            return dict(status="archived", reason_index=reason_idx, **evidence)
    return dict(status="no_recurring_rotation_only_recovery_motion")


def _no_unexpected_contact(sim, pads, held):
    held_body = None if held is None else sim.cubes[held]
    background = (0, *sim.cubes)
    for contact in sim.data.contact:
        g1, g2 = contact.geom1, contact.geom2
        b1, b2 = sim.model.geom_bodyid[[g1, g2]]
        if b1 in background and b2 in background:
            continue
        if not ((g1 in pads and b2 == held_body) or (g2 in pads and b1 == held_body)):
            return False
    return True


def _physical_state(sim, probe, lift, held, protected):
    supported, touched = _cube_contacts(sim)
    support = lift.pad_support(sim)
    expected = np.zeros(len(sim.cubes), dtype=support.dtype)
    if held is not None:
        expected[held] = 3
        if sim.cubes[held] in supported:
            raise motion.MotionFailure("held_cube_touches_table")
    loose = {body for i, body in enumerate(sim.cubes) if i != held}
    if not np.array_equal(support, expected):
        raise motion.MotionFailure("same_two_pad_contact_not_retained")
    if _staging_disturbed(probe, protected, supported, touched):
        raise motion.MotionFailure("protected_cube_contact_or_departure")
    if not loose <= supported or not _no_unexpected_contact(sim, lift.pads, held):
        raise motion.MotionFailure("unexpected_robot_contact_or_loose_cube_unsupported")


def _fit_frames(controller, position, frame, initial):
    solve = motion.least_squares
    fits = []

    def capture(*args, **kwargs):
        result = solve(*args, **kwargs)
        if np.linalg.norm(result.fun[:3]) <= NATIVE_POSITION_RESIDUAL:
            fits.append(result.x.copy())
        return result

    with patch.object(motion, "least_squares", capture):
        try:
            controller._solve_frame(position, frame, initial[:5])
        except motion.MotionFailure:
            pass
    return [controller.forward_pose(np.r_[joints, initial[-1]])[1] for joints in fits]


def _frames(controller, requested_motion, failed_point, initial, *, measured_frame=None):
    requested = Rotation.from_matrix(requested_motion.frame)
    _, current, _ = controller.forward_pose(initial)
    starts = [current, *_fit_frames(controller, failed_point, requested_motion.frame, initial)]
    if not np.array_equal(failed_point, requested_motion.position):
        starts.extend(_fit_frames(controller, requested_motion.position, requested_motion.frame, initial))
    candidates = {}
    if measured_frame is not None:
        starts.insert(0, measured_frame)
        candidates[requested_motion.frame.round(8).tobytes()] = (0.0, requested_motion.frame)
    for frame in starts:
        delta = (requested.inv() * Rotation.from_matrix(frame)).as_rotvec()
        degrees = float(np.rad2deg(np.linalg.norm(delta)))
        if degrees < 0.01:
            continue
        for angle in (min(degrees, MAX_ROTATION_DEG), min(degrees * 0.5, MAX_ROTATION_DEG)):
            projected = (requested * Rotation.from_rotvec(delta * (angle / degrees))).as_matrix()
            candidates.setdefault(projected.round(8).tobytes(), (angle, projected))
    return sorted(candidates.values(), key=lambda item: item[0])


def _execute_slew(controller, line, start, start_frame, steps):
    origin = Rotation.from_matrix(start_frame)
    delta = (origin.inv() * Rotation.from_matrix(line.frame)).as_rotvec()
    for i in range(1, steps + 1):
        fraction = i / steps
        angular_fraction = fraction * fraction * (3 - 2 * fraction)
        position = start + fraction * (line.position - start)
        frame = (origin * Rotation.from_rotvec(angular_fraction * delta)).as_matrix()
        joints = controller._solve_frame(position, frame, controller.target[:5])
        controller.target = np.r_[joints, controller.target[-1]]
        controller._step(controller.target)
    for _ in range(line.settle):
        controller._step(controller.target)


def _fixed_frame_first_tick(controller, line, start, initial, steps):
    first_xyz = start + (line.position - start) / steps
    try:
        joints = controller._solve_frame(first_xyz, line.frame, initial[:5])
    except motion.MotionFailure:
        return dict(status="strict_IK_rejected")
    ratio = float(np.max(np.abs(joints - initial[:5]) * FPS / motion.SPEED[:5]))
    return dict(status="solved", joint_speed_ratio=ratio)


def _certify(live, requested, marker, *, measured_slew=False):
    support = live.lift_score.pad_support(live.sim)
    touched = np.flatnonzero(support)
    held = None
    if len(touched):
        if len(touched) != 1 or support[touched[0]] != 3 or live.lift_score.held[touched[0]] < macro.LIFT_HOLD_STEPS:
            return dict(status="abstain", reason="initial_contact_has_no_unique_sustained_hold"), None
        held = int(touched[0])
    initial = live.last_command.copy()
    boundary = _snapshot(live.sim, live.history, live.steps, "rotation_only_motion", live.peak_staging_cubes)
    failed_point = np.asarray(marker["solve"]["position_m"])
    is_line = isinstance(requested, motion.CartesianLine)
    speed = requested.speed if is_line else None
    target_jaw = initial[-1] if is_line else requested.gripper
    errors = Counter()
    with DiamondSim(model=live.sim.model) as sim:
        sim.layout = live.sim.layout
        _restore(sim, boundary)
        probe, lift = Expert(sim), macro._LiftScore(sim)
        protected = staged_assignments(probe)
        if len(protected) != len(set(protected.values())):
            return dict(status="abstain", reason="ambiguous_protected_cube_identity"), None
        try:
            _physical_state(sim, probe, lift, held, protected)
        except motion.MotionFailure as error:
            return dict(status="abstain", reason=f"initial_{error}"), None

        def pinch():
            return sim.data.site("pinch").xpos.copy()

        start = pinch()
        high = min(start[2], requested.position[2], failed_point[2]) >= HIGH_CLEARANCE_M
        context = dict(
            start_m=start.tolist(), target_m=requested.position.tolist(), failed_point_m=failed_point.tolist(),
            clearance_group="high" if high else "low", original_jaw_rad=float(initial[-1]),
            target_jaw_rad=float(target_jaw), original_speed_m_s=speed, held_cube=held, protected=protected,
        )
        if not is_line and (not high or held is not None or min(initial[-1], sim.state[-1], target_jaw) < OPEN_JAW_RAD):
            return dict(status="abstain", reason="pose_is_outside_the_high_open_control", **context), None
        route = live.assembly_recovery_routing
        if route is None or route.started_at is None:
            return dict(status="abstain", reason="native_recovery_inactive", **context), None
        tick_cap = SLEW_SAMPLE_COUNTS[-1] + requested.settle if measured_slew else MAX_LINE_TICKS
        limit = min(tick_cap, live.limit - live.steps - 1, route.started_at + route.tick_limit - live.steps - 1)
        expected_jaw = np.clip(np.float32(target_jaw), *sim.limits[-1])
        screen = motion.MotionController(sim.model, initial=initial, nominal=HOME, frequency=FPS,
                                         read_pinch=pinch, send=lambda _: None)
        start_frame = None
        if measured_slew:
            if held is not None or min(initial[-1], sim.state[-1]) < OPEN_JAW_RAD:
                return dict(status="abstain", reason="slew_requires_empty_open_jaw", **context), None
            _, start_frame, _ = screen.forward_pose(sim.state)
            context.update(
                frame_profile="measured-slew", initial_measured_frame=start_frame.tolist(),
                motion_history_representation="terminal frame and actual mean straight-line speed",
                initial_arm_tracking_max_rad=float(np.max(np.abs(sim.state[:5] - initial[:5]))),
            )
        frames = _frames(screen, requested, failed_point, initial, measured_frame=start_frame)
        if measured_slew:
            distance = float(np.linalg.norm(requested.position - start))
            native_steps = motion.line_steps(start, requested.position, FPS, speed)
            profiles = [(FPS * distance / ticks, ticks) for ticks in SLEW_SAMPLE_COUNTS if ticks >= native_steps]
        else:
            scales = (1.0, 0.5) if is_line else (1.0,)
            profiles = [(max(NATIVE_MIN_LINE_SPEED_M_S, speed * scale) if is_line else None, None) for scale in scales]
        saw_velocity_failure = False
        first_rejected_sample = {}
        for profile_index, (candidate_speed, slew_steps) in enumerate(profiles):
            if profile_index and not measured_slew and (not saw_velocity_failure or candidate_speed >= speed):
                break
            line_steps = slew_steps
            if is_line and line_steps is None:
                line_steps = motion.line_steps(start, requested.position, FPS, candidate_speed)
            min_ticks = (line_steps if is_line else requested.steps) + requested.settle
            if min_ticks > limit:
                errors["native_motion_exceeds_assay_or_recovery_tick_bound"] += 1
                continue
            for angle, frame in frames:
                _restore(sim, boundary)
                actions = []
                previous = initial
                max_ratio = max_measured_ratio = max_path_error = 0.0

                def send(action):
                    nonlocal previous, max_ratio, max_measured_ratio, max_path_error
                    issued = np.clip(action, *sim.limits.T)
                    if len(actions) >= limit:
                        raise motion.MotionFailure("joint_tape_exceeded_tick_bound")
                    if (is_line and issued[-1] != expected_jaw) or (not is_line and issued[-1] < OPEN_JAW_RAD):
                        raise motion.MotionFailure("joint_tape_changed_jaw_constraint")
                    ratio = float(np.max(np.abs(issued - previous) * FPS / motion.SPEED))
                    max_ratio = max(max_ratio, ratio)
                    if ratio > 1.0001:
                        raise motion.MotionFailure("native_joint_speed_exceeded")
                    screen.target = previous
                    if not screen.joint_path_above_table(issued, sim.state):
                        raise motion.MotionFailure("native_joint_path_table_clearance")
                    issued_xyz = screen.forward_pose(issued)[0]
                    if is_line:
                        fraction = min(1.0, (len(actions) + 1) / line_steps)
                        nominal = start + fraction * (requested.position - start)
                        error = float(np.linalg.norm(issued_xyz - nominal))
                        max_path_error = max(max_path_error, error)
                        if error > NATIVE_POSITION_TOLERANCE_M + 1e-6:
                            raise motion.MotionFailure("commanded_xyz_path_changed")
                    elif issued_xyz[2] < HIGH_CLEARANCE_M:
                        raise motion.MotionFailure("pose_path_leaves_high_clearance")
                    measured = sim.state.copy()
                    if sim.step(issued):
                        raise motion.MotionFailure("native_goal_completed_inside_teacher_motion")
                    measured_ratio = float(np.max(np.abs(sim.state - measured) * FPS / motion.SPEED))
                    max_measured_ratio = max(max_measured_ratio, measured_ratio)
                    if measured_ratio > 1.0001:
                        raise motion.MotionFailure("native_measured_joint_speed_exceeded")
                    if not is_line and pinch()[2] < HIGH_CLEARANCE_M:
                        raise motion.MotionFailure("measured_pose_leaves_high_clearance")
                    _physical_state(sim, probe, lift, held, protected)
                    actions.append(action.copy())
                    previous = issued

                controller = motion.MotionController(sim.model, initial=initial, nominal=HOME, frequency=FPS,
                                                     read_pinch=pinch, send=send)
                corrected = (
                    replace(requested, frame=frame, speed=candidate_speed)
                    if is_line else replace(requested, frame=frame)
                )
                try:
                    if measured_slew:
                        _execute_slew(controller, corrected, start, start_frame, line_steps)
                    else:
                        controller.execute(corrected)
                    if not actions or (is_line and len(actions) != min_ticks) or previous[-1] != expected_jaw:
                        raise motion.MotionFailure("incomplete_native_motion_or_jaw")
                    issued_xyz, issued_frame, _ = controller.forward_pose(previous)
                    if np.linalg.norm(issued_xyz - requested.position) > NATIVE_POSITION_TOLERANCE_M + 1e-6:
                        raise motion.MotionFailure("commanded_xyz_endpoint_changed")
                    if measured_slew:
                        terminal_delta = Rotation.from_matrix(requested.frame.T @ issued_frame).magnitude()
                        issued_angle = float(np.rad2deg(terminal_delta))
                        if issued_angle > MAX_ROTATION_DEG + 1e-5:
                            raise motion.MotionFailure("issued_terminal_rotation_outside_assay_bound")
                except motion.MotionFailure as error:
                    reason = str(error)
                    saw_velocity_failure |= reason in (
                        "native_joint_speed_exceeded", "native_measured_joint_speed_exceeded",
                    )
                    reason = "strict_IK_rejected" if reason.startswith("Unreachable pinch pose") else reason
                    errors[reason] += 1
                    if measured_slew and reason not in first_rejected_sample:
                        first_rejected_sample[reason] = dict(
                            path_ticks=line_steps, completed_ticks=len(actions), issued_joint_speed_ratio=max_ratio,
                            measured_joint_speed_ratio=max_measured_ratio, target_deviation_deg=angle,
                        )
                    continue
                slew_info = {}
                if measured_slew:
                    slew_info = dict(
                        issued_terminal_rotation_deviation_deg=issued_angle,
                        same_duration_fixed_frame_first_tick=_fixed_frame_first_tick(
                            screen, corrected, start, initial, line_steps,
                        ),
                        first_rejected_sample=first_rejected_sample,
                    )
                return dict(
                    status="certified", **context, **slew_info, rotation_deviation_deg=angle,
                    speed_scale=candidate_speed / speed if is_line else 1.0,
                    ticks=len(actions), max_joint_speed_ratio=max_ratio, commanded_endpoint_m=issued_xyz.tolist(),
                    max_measured_joint_speed_ratio=max_measured_ratio,
                    max_commanded_path_error_m=max_path_error if is_line else None,
                    requested_frame=requested.frame.tolist(), corrected_frame=frame.tolist(),
                    splice_controls_sha256=_digest(np.stack(actions)), terminal_integration_sha256=_digest(_integration(sim)),
                    measured_endpoint_m=pinch().tolist(), rejected_candidates=dict(errors),
                ), (actions, corrected, _integration(sim))
    return dict(
        status="abstain", reason="no_certified_continuous_frame", **context,
        candidate_frames=len(frames), rejected_candidates=dict(errors),
        **(dict(first_rejected_sample=first_rejected_sample) if measured_slew else {}),
    ), None


def _run(args, original, factory, markers, passive_cases, *, certify=None, after_splice=None):
    plans, boundaries, certificates = {}, {}, {}
    routing_receipts = {}
    if certify is None:
        certify = partial(_certify, measured_slew=args.frame_profile == "measured-slew")

    class NoOp(_Trace):
        def run_motion(self, prediction):
            marker = markers[self.seed]
            if self.steps == marker["tick"] and len(self.tape) - 1 == marker["query_index"]:
                query = self.tape[-1]
                expected = (marker["actuator_prefix"], marker["observation_sha256"], marker["chunk_sha256"])
                if (
                    self.steps == marker["query_tick"] and self.controls.hexdigest() != expected[0]
                ) or (query["actuators_before"], query["observation"], query["chunk"]) != expected:
                    raise RuntimeError(f"Archived motion prefix differs at {self.seed}")
                if self.seed in boundaries:
                    raise RuntimeError(f"The line boundary was visited twice at {self.seed}")
                boundaries[self.seed] = _boundary(self, prediction)
                requested = macro.decode_motion(
                    prediction, self.sim.limits, self.limit - self.steps, spatial=self.spatial,
                )
                if self.adjust_primary or type(requested).__name__ != args.motion_kind:
                    raise RuntimeError(f"Archived unadjusted recovery macro differs at {self.seed}")
                certificates[self.seed], plan = certify(self, requested, marker)
                if plan is not None:
                    plans[self.seed] = plan
            return super().run_motion(prediction)

    stock = _observe_native(args, original, factory, rollout_class=NoOp)["episodes"]
    if {row["seed"] for row in stock} != original.keys() or boundaries.keys() != original.keys():
        raise RuntimeError("A selected archival boundary was missed")
    for row in stock:
        seed = row["seed"]
        _check_stock(row, original[seed])
        for field in ("rejections", "progress"):
            observed = row["rejection_audit"][field]
            if json.dumps(observed, sort_keys=True) != json.dumps(passive_cases[seed][field], sort_keys=True):
                raise RuntimeError(f"No-op {field} differ from passive B1 at {seed}")
        marker = markers[seed]
        reason = row["rejection_audit"]["counts"][marker["reason_index"]]
        if json.dumps(reason["first"], sort_keys=True) != json.dumps(
            {k: v for k, v in marker.items() if k not in ("status", "reason_index")}, sort_keys=True,
        ):
            raise RuntimeError(f"The passive rejection observation differs at {seed}")

    class Teacher(_Trace):
        def run_motion(self, prediction):
            if self.steps != markers[self.seed]["tick"] or len(self.tape) - 1 != markers[self.seed]["query_index"]:
                return super().run_motion(prediction)
            if _boundary(self, prediction) != boundaries[self.seed]:
                raise RuntimeError(f"Teacher boundary differs at {self.seed}")
            actions, motion_history, terminal = plans[self.seed]
            if not isinstance(motion_history, tuple):
                motion_history = (motion_history,)
            self.macros += len(motion_history)
            for action in actions:
                self._send(action)
            if not np.array_equal(_integration(self.sim), terminal):
                raise RuntimeError(f"Teacher splice failed clone/live dynamic parity at {self.seed}")
            self.controller.target = self.last_command.astype(float)
            for executed_motion in motion_history:
                self.motion_history.append(executed_motion)
            self._sample_progress()
            self._record_recovery_motion(rejected=False)
            certificates[self.seed]["post_splice"] = dict(tick=self.steps, actuators=self.controls.hexdigest())
            if after_splice is not None:
                if self.seed in routing_receipts:
                    raise RuntimeError(f"Post-splice routing callback repeated at {self.seed}")
                routing_receipts[self.seed] = after_splice(self, certificates[self.seed])
            raise macro._SpecialistRefresh

    tested = _observe_native(
        args, {seed: original[seed] for seed in plans}, factory, rollout_class=Teacher,
    )["episodes"] if plans else []
    if {row["seed"] for row in tested} != plans.keys():
        raise RuntimeError("A certified teacher splice is missing")
    candidates = {row["seed"]: row for row in tested}
    results = {}
    for row in stock:
        seed = row["seed"]
        marker, certificate = markers[seed], certificates[seed]
        candidate = candidates.get(seed)
        if candidate is not None:
            prefix = marker["query_index"] + 1
            native_queries = row["repair_pilot"]["queries"]
            changed_queries = candidate["repair_pilot"]["queries"]
            fresh = changed_queries[prefix]
            if native_queries[:prefix] != changed_queries[:prefix] or (
                fresh["tick"], fresh["actuators_before"]
            ) != (certificate["post_splice"]["tick"], certificate["post_splice"]["actuators"]):
                raise RuntimeError(f"Teacher prefix or fresh native query differs at {seed}")
            certificate["first_native_query"] = fresh
        results[seed] = dict(
            status=certificate["status"], marker=marker, boundary=boundaries[seed], certificate=certificate,
            full_stock_actuator_parity=True, stock=_outcome(row, marker["tick"]),
            candidate=None if candidate is None else _outcome(candidate, marker["tick"]),
        )
        if seed in routing_receipts:
            results[seed]["post_splice_routing"] = routing_receipts[seed] | dict(
                candidate_full_actuator_sha256=candidate["repair_pilot"]["actuator_sha256"],
                candidate_recovery_intervals=candidate["assembly_recovery_intervals"],
            )
    return results


def _boundary(rollout, prediction):
    return dict(
        tick=rollout.steps, q=rollout.sim.state.tolist(), ctrl=rollout.last_command.tolist(),
        query_index=len(rollout.tape) - 1, actuators=rollout.controls.hexdigest(),
        integration_sha256=_digest(_integration(rollout.sim)), output_sha256=_digest(prediction),
        joints_sha256=_digest(rollout.history.samples()), motion_sha256=_digest(rollout.motion_history.observe()),
    )


def _outcome(row, boundary):
    progress = [event for event in row["rejection_audit"]["progress"] if event[0] > boundary]
    return dict(
        **{key: row[key] for key in (*TERMINAL, "controller_failures")},
        first_later_progress=next(iter(progress), None),
        first_later_stage=next((event for event in progress if event[1] == "new_peak_stage"), None),
        progress_within_320=[event for event in progress if event[0] <= boundary + PROGRESS_WINDOW_TICKS],
    )


def _base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("bundle", "paired_report", "passive_audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--domain", choices=tuple(ROSTER), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    return parser


def _train_inputs(args):
    if sha256_file(args.passive_audit) != args.audit_sha256:
        raise ValueError("The fixed passive train audit does not match its SHA256")
    vars(args).update(
        split="train", seed_offset=OFFSETS[args.domain], episodes=48, mode="off",
        task="repair", stock_compression="off", compress_after_stage_three=False,
        audit_staged_grasps=False, protect_staged_grasps=False, recover_after_staged_grasp=True,
    )
    archive = _archive(args, ROSTER)
    passive = json.loads(args.passive_audit.read_bytes())
    cases = passive["cases"]
    if (
        passive["split"] != "train" or passive["domain"] != args.domain or passive["official_score_eligible"]
        or passive["full_actuator_parity"] != len(cases) or [r["seed"] for r in cases] != list(ROSTER[args.domain])
        or any(row["actuator_sha256"] != archive[row["seed"]]["q"]["actuator_sha256"] for row in cases)
    ):
        raise ValueError("Expected the sealed, exact passive train roster")
    return archive, cases


def main():
    parser = _base_parser(__doc__)
    parser.add_argument("--motion-kind", choices=("CartesianLine", "PoseMove"), default="CartesianLine")
    parser.add_argument("--frame-profile", choices=("fixed", "measured-slew"), default="fixed")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    measured_slew = args.frame_profile == "measured-slew"
    if measured_slew and (args.motion_kind != "CartesianLine" or args.domain != "continuous"):
        parser.error("Measured-slew is restricted to the fixed continuous CartesianLine case")
    archive, cases = _train_inputs(args)
    markers = {row["seed"]: _marker(row, args.motion_kind) for row in cases}
    if measured_slew:
        anchor = markers[SLEW_SEED]
        if anchor["status"] != "archived" or (anchor["tick"], anchor["query_index"]) != SLEW_ANCHOR:
            raise ValueError("The fixed measured-slew train anchor differs")
        markers = {
            seed: marker if seed == SLEW_SEED else dict(status="outside_fixed_slew_family", archive_marker=marker)
            for seed, marker in markers.items()
        }
    selected = {seed: row for seed, row in archive.items() if markers[seed]["status"] == "archived"}
    if selected and not args.preflight_only:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
            feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
        )
        completed = _run(args, selected, factory, markers, {row["seed"]: row for row in cases})
    else:
        completed = {}
    write_json(args.output, dict(
        split="train", domain=args.domain, official_score_eligible=False, audit_sha256=args.audit_sha256,
        motion_kind=args.motion_kind, preflight_only=args.preflight_only,
        selected=len(selected), replayed=len(completed),
        certified=sum(row["status"] == "certified" for row in completed.values()),
        cases=[dict(seed=seed, **completed.get(seed, marker)) for seed, marker in markers.items()],
        **(dict(frame_profile=args.frame_profile, slew_sample_counts=SLEW_SAMPLE_COUNTS) if measured_slew else {}),
    ))


if __name__ == "__main__":
    main()
