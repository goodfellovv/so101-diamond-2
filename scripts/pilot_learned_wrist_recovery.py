"""Opt-in paired B1 pilot for one evidence-matched retimed high/open wrist retry."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest, _PilotRollout, _run_b1
from native_held_release import write_json
from probe_learned_wrist_frame import CASES, PASSIVE_SHA, artifact, propose, sha256_file
from probe_native_rotation_only_line import (
    JOINT_SPEED_FAILURES,
    NATIVE_POSITION_TOLERANCE_M,
    _archive,
    _boundary,
    _record_pose_schedule,
)

from so101_diamond import macro_rollout as macro
from so101_diamond.motion import SPEED, MotionController, MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

ROLE = "assembly_recovery"
MIN_START_TARGET_HEIGHT_M = 0.09
MIN_PATH_HEIGHT_M = 0.05
MIN_JAW_RAD = 0.28
MAX_TICKS = 80
AUDIT_KEY = "learned_wrist_retry"
MOVE_DURATION_MULTIPLIER = 1.25
PREVIEW_SPEED_RATIO = 0.90
PROOF_SHA256 = "2068af034decb44632cd2baa6c590beb4664d5d6b765dc9e95bf6e166d611df4"
HEAD_RECEIPT_SHA256 = "ce29d4875d54e603a811d7291db52795b0d1f6aa742f24c09bc4445310358ed7"
HEAD_WEIGHTS_SHA256 = "2352413548c007f5c4d157a39462310bc10b00e571f12bdf0832a462b672b9bc"


def _retimed_pose(rollout, requested, checker):
    receipt = {}

    def forbidden_send(_):
        raise RuntimeError("A dry-run interpolation clock tried to send an actuator command")

    def discard_interpolation(target, settle, *, steps):
        # Plan with the canonical IK and schedule only. The full retimed tape is previewed next.
        if not np.isfinite(target).all() or settle != requested.settle or steps < 1:
            raise MotionFailure("unusable_native_pose_schedule")

    clock = MotionController(
        rollout.sim.model,
        initial=rollout.last_command,
        nominal=checker.nominal,
        frequency=checker.frequency,
        read_pinch=lambda: None,
        send=forbidden_send,
    )
    clock._move = discard_interpolation
    _record_pose_schedule(clock, receipt)
    clock.execute(requested)
    original = receipt["interpolation_steps"]
    steps = int(np.ceil(original * MOVE_DURATION_MULTIPLIER))
    return replace(requested, steps=steps), dict(
        original_decoded_move_steps=requested.steps,
        canonical_original_move_steps=original,
        move_duration_multiplier=MOVE_DURATION_MULTIPLIER,
        retimed_move_steps=steps,
        unchanged_settle_steps=requested.settle,
    )


def _preview(rollout, requested, measured, start, maximum):
    if requested.steps + requested.settle > maximum:
        raise MotionFailure("native_motion_timing_exceeds_pilot_bound")
    position, _, _ = start.forward_pose(measured)
    previous = rollout.last_command.copy()
    issued = []
    max_ratio = 0.0

    def capture(command):
        nonlocal previous, max_ratio
        expected = np.clip(command, *rollout.sim.limits.T)
        if len(issued) >= maximum or expected[-1] < MIN_JAW_RAD:
            raise MotionFailure("native_tape_exceeds_bound_or_jaw_is_closed")
        ratio = float(np.max(np.abs(expected - previous) * start.frequency / SPEED))
        if ratio > PREVIEW_SPEED_RATIO:
            raise MotionFailure("native_actuator_speed_preview_margin_exceeded")
        start.target = previous.copy()
        if not start.joint_path_above_table(expected, measured if not issued else previous):
            raise MotionFailure("native_joint_path_table_clearance")
        point, _, _ = start.forward_pose(expected)
        if point[2] < MIN_PATH_HEIGHT_M:
            raise MotionFailure("native_pose_path_below_clearance")
        max_ratio = max(max_ratio, ratio)
        previous = expected
        issued.append(expected)

    controller = MotionController(
        rollout.sim.model,
        initial=rollout.last_command,
        nominal=start.nominal,
        frequency=start.frequency,
        read_pinch=lambda: position,
        send=capture,
    )
    controller.execute(requested)
    if not issued:
        raise MotionFailure("native_controller_emitted_no_controls")
    endpoint, _, _ = start.forward_pose(issued[-1])
    endpoint_error = float(np.linalg.norm(endpoint - requested.position))
    if endpoint_error > NATIVE_POSITION_TOLERANCE_M + 1e-6:
        raise MotionFailure("native_target_xyz_not_preserved")
    expected_jaw = np.clip(np.float32(requested.gripper), *rollout.sim.limits[-1])
    if issued[-1][-1] != expected_jaw:
        raise MotionFailure("native_target_jaw_not_preserved")
    tape = np.stack(issued)
    receipt = dict(
        status="kinematically_prevalidated",
        ticks=len(issued),
        actuator_sha256=_digest(tape),
        max_speed_ratio=max_ratio,
        commanded_endpoint_xyz_m=endpoint.tolist(),
        native_xyz_error_m=endpoint_error,
        timing=dict(
            requested_steps=requested.steps,
            unchanged_settle_ticks=requested.settle,
        ),
    )
    return tape, receipt


class WristRetry(_PilotRollout):
    pilot_mode = "off"
    head = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.wrist_event = None

    def _execute(self, prediction):
        if (
            self.pilot_mode == "off"
            or self.wrist_event is not None
            or self.adjust_primary
            or self.tape[-1]["selected"] != ROLE
        ):
            return super()._execute(prediction)
        tick = self.steps
        prefix = self.controls.hexdigest()
        try:
            return super()._execute(prediction)
        except MotionFailure as error:
            if self.steps != tick or self.controls.hexdigest() != prefix:
                raise
            retry = self._retry_offer(prediction, error)
            if retry is None or self.pilot_mode == "shadow":
                raise
            corrected, tape = retry
            return self._execute_retry(corrected, tape)

    def _retry_offer(self, prediction, error):
        route = self.assembly_recovery_routing
        if route is None or route.started_at is None:
            return None
        remaining = self.limit - self.steps
        try:
            motion = macro.decode_motion(
                np.asarray(prediction)[:MOTION_OUTPUT_SIZE],
                self.sim.limits,
                remaining,
                spatial=self.spatial,
            )
        except ValueError:
            return None
        if not isinstance(motion, PoseMove):
            return None
        q = self.sim.state.copy()
        if min(q[-1], self.last_command[-1], motion.gripper) < MIN_JAW_RAD:
            return None
        checker = MotionController(
            self.sim.model,
            initial=self.last_command,
            nominal=self.controller.nominal,
            frequency=self.controller.frequency,
            read_pinch=lambda: None,
            send=lambda _: None,
        )
        measured_xyz = checker.forward_pose(q)[0]
        if min(measured_xyz[2], motion.position[2]) < MIN_START_TARGET_HEIGHT_M:
            return None
        query = self.tape[-1]
        self.wrist_event = dict(
            boundary=_boundary(self, prediction),
            issuing_query=query,
            native_error=str(error),
            measured_pinch_xyz_m=measured_xyz.tolist(),
            attempt=1,
            source_role=ROLE,
        )
        frames, proposal = propose(self.head, self, motion, checker)
        self.wrist_event["proposal"] = proposal
        if not frames:
            self.wrist_event["preview"] = dict(status="refused", reason=proposal["status"])
            return None
        if len(frames) != 1:
            raise RuntimeError("The deployment pilot may try only one model frame")
        pose = replace(motion, frame=frames[0][1])
        maximum = min(
            MAX_TICKS, remaining - 1, route.started_at + route.tick_limit - self.steps - 1
        )
        try:
            pose, timing = _retimed_pose(self, pose, checker)
            self.wrist_event["retimed_schedule"] = timing
            tape, evidence = _preview(self, pose, q, checker, maximum)
        except MotionFailure as failure:
            self.wrist_event["preview"] = dict(status="refused", reason=str(failure))
            return None
        self.wrist_event["preview"] = evidence
        return pose, tape

    def _execute_retry(self, pose, tape):
        saved_send = self.controller.send
        self.controller.target = self.last_command.astype(float)
        start = self.steps
        event = self.wrist_event
        issued = []

        def send(command):
            offset = self.steps - start
            actual = np.clip(command, *self.sim.limits.T)
            if offset >= len(tape) or not np.array_equal(actual, tape[offset]):
                raise RuntimeError("Canonical actual controller diverged from its exact preview")
            try:
                saved_send(command)
            finally:
                if self.steps == start + offset + 1:
                    issued.append(actual)

        self.controller.send = send
        try:
            self.controller.execute(pose)
        except (macro._SpecialistRefresh, macro._EpisodeDone) as interruption:
            elapsed = self.steps - start
            if elapsed:
                pos, frame, jaw = self.controller.forward_pose(self.last_command)
                self.motion_history.append(PoseMove(pos, frame, jaw, elapsed, 0))
            self.controller.target = self.last_command.astype(float)
            event["applied"] = dict(
                status="native_terminal"
                if isinstance(interruption, macro._EpisodeDone)
                else "awaiting_fresh_query",
                interrupted=True,
                ticks=elapsed,
                end_tick=self.steps,
                end_actuators_sha256=self.controls.hexdigest(),
                executed_actuator_sha256=_digest(np.asarray(issued)),
            )
            raise
        except MotionFailure as failure:
            raise RuntimeError(
                "Live canonical IK differed from its prevalidated dry tape"
            ) from failure
        finally:
            self.controller.send = saved_send
        if self.steps - start != len(tape):
            raise RuntimeError("Canonical controller did not finish its certified kinematic tape")
        self.motion_history.append(pose)
        self._sample_progress()
        self._record_recovery_motion(rejected=False)
        event["applied"] = dict(
            status="awaiting_fresh_query",
            interrupted=False,
            ticks=len(tape),
            end_tick=self.steps,
            end_actuators_sha256=self.controls.hexdigest(),
            executed_actuator_sha256=_digest(np.stack(issued)),
        )
        raise macro._SpecialistRefresh

    def run_predictions(self, predictions):
        event = self.wrist_event
        if event is not None and event.get("applied", {}).get("status") == "awaiting_fresh_query":
            receipt = self.tape[-1]
            applied = event["applied"]
            if (
                receipt["tick"] != applied["end_tick"]
                or receipt["actuators_before"] != applied["end_actuators_sha256"]
                or receipt["observation"] == event["issuing_query"]["observation"]
            ):
                raise RuntimeError(
                    "The projected motion did not return to a fresh native observation"
                )
            applied.update(status="fresh_native_resume", first_native_query=receipt)
        result = super().run_predictions(predictions)
        if result is not None:
            result[AUDIT_KEY] = self.wrist_event
        return result


def _proof(path, expected_sha, head_receipt_sha):
    if expected_sha != PROOF_SHA256 or sha256_file(path) != PROOF_SHA256:
        raise ValueError("Unexpected learned physical proof receipt")
    report = json.loads(path.read_bytes())
    case = report["comparison"]
    certificate = case["certificate"]
    baseline, retry = case["stock"], case["candidate"]
    if (
        not report["selected_mechanism_diagnostic"]
        or report["official_score_eligible"]
        or report["domain"] != "grid"
        or report["family"] != CASES["grid"][0]
        or report["marker"]["tick"] != CASES["grid"][1]
        or report["head_receipt_sha256"] != head_receipt_sha
        or head_receipt_sha != HEAD_RECEIPT_SHA256
        or report["head_weights_sha256"] != HEAD_WEIGHTS_SHA256
        or report["passive_audit_sha256"] != PASSIVE_SHA["grid"]
        or not report["retime_open_pose"]
        or not report["no_analytical_fallback"]
        or report["max_learned_proposals"] != 1
        or not report["intervention_applied"]
        or not case["full_stock_actuator_parity"]
        or certificate["status"] != "certified"
        or "first_native_query" not in certificate
        or certificate["held_cube"] is not None
        or min(certificate["start_m"][2], certificate["target_m"][2]) < MIN_START_TARGET_HEIGHT_M
        or min(certificate["original_jaw_rad"], certificate["target_jaw_rad"]) < MIN_JAW_RAD
        or not 0 < certificate["ticks"] <= MAX_TICKS
        or certificate["max_measured_joint_speed_ratio"] > 1.0
        or certificate["max_joint_speed_ratio"] > PREVIEW_SPEED_RATIO
        or not retry["first_later_progress"]
        or retry["cubes_lifted"] <= baseline["cubes_lifted"]
        or retry["peak_cubes_in_staging_tolerance"] <= baseline["peak_cubes_in_staging_tolerance"]
    ):
        raise ValueError("Expected measured-safe progress from the matching physical certificate")
    first, last = certificate["open_pose_timing_attempts"]
    if (
        first["duration_multiplier"] != 1.0
        or first["status"] not in JOINT_SPEED_FAILURES
        or last["duration_multiplier"] != MOVE_DURATION_MULTIPLIER
        or last["status"] != "certified"
        or last["settle_ticks"] != first["settle_ticks"]
        or last["interpolation_steps"]
        != int(np.ceil(first["interpolation_steps"] * MOVE_DURATION_MULTIPLIER))
        or certificate["ticks"] != last["interpolation_steps"] + last["settle_ticks"]
        or certificate["learned_proposal"]["learned_frame"] != certificate["corrected_frame"]
    ):
        raise ValueError("Retimed pilot must reproduce the one-frame certificate's timing profile")
    return dict(
        receipt_sha256=PROOF_SHA256,
        family=report["family"],
        strict_gain=report["strict_gain"],
        measured_speed_ratio=certificate["max_measured_joint_speed_ratio"],
        unscaled_move_steps=first["interpolation_steps"],
        retimed_move_steps=last["interpolation_steps"],
        settle_steps=last["settle_ticks"],
        stock=baseline,
        retimed=retry,
    )


def run(args):
    if args.output.exists():
        raise ValueError("Choose a new output JSON")
    if not 1 <= args.episodes <= 16:
        raise ValueError("The pilot accepts between one and sixteen families per domain")
    if args.head_receipt_sha256 != HEAD_RECEIPT_SHA256:
        raise ValueError("Expected the fixed V2 head receipt")
    proof = None
    if args.pilot_mode == "active":
        if not all((args.physical_proof, args.physical_proof_sha256)):
            raise ValueError("Active pilot requires the exact successful learned physical proof")
        proof = _proof(args.physical_proof, args.physical_proof_sha256, args.head_receipt_sha256)
    _archive(args, {args.domain: (CASES[args.domain][0],)})
    head, artifact_receipt = artifact(args.head_dir, args.head_receipt_sha256)
    if artifact_receipt["weights_sha256"] != HEAD_WEIGHTS_SHA256:
        raise ValueError("V2 head weights differ from the fixed physical evidence")
    torch.set_num_threads(1)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )

    class Pilot(WristRetry):
        pilot_mode = args.pilot_mode

    Pilot.head = head
    vars(args).update(
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        audit_staged_grasps=False,
        protect_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    result = _run_b1(args, factory, None, None, rollout_class=Pilot)
    result.update(
        split=args.split,
        domain=args.domain,
        seed_offset=args.seed_offset,
        official_score_eligible=False,
        wrist_pilot_mode=args.pilot_mode,
        head_receipt_sha256=args.head_receipt_sha256,
        geometry_sha256=artifact_receipt["geometry_sha256"],
        head_weights_sha256=HEAD_WEIGHTS_SHA256,
        corrected_move_duration_multiplier=MOVE_DURATION_MULTIPLIER,
        maximum_preview_speed_ratio=PREVIEW_SPEED_RATIO,
        physical_progress_proof=proof,
        frozen_actor_report_sha256=sha256_file(args.paired_report),
        physical_proof_sha256=args.physical_proof_sha256 if args.pilot_mode == "active" else None,
    )
    write_json(args.output, result)


def verify(off, shadow, active):
    reports = [json.loads(path.read_bytes()) for path in (off, shadow, active)]
    controls, observational, treated = reports
    keys = (
        "split",
        "domain",
        "seed_offset",
        "max_steps",
        "head_receipt_sha256",
        "head_weights_sha256",
        "geometry_sha256",
        "frozen_actor_report_sha256",
        "corrected_move_duration_multiplier",
        "maximum_preview_speed_ratio",
    )
    modes = [r["wrist_pilot_mode"] for r in reports]
    if (
        modes != ["off", "shadow", "active"]
        or controls["max_steps"] != 3600
        or any([r[key] for key in keys] != [controls[key] for key in keys] for r in reports[1:])
        or any(r["official_score_eligible"] for r in reports)
        or controls["head_weights_sha256"] != HEAD_WEIGHTS_SHA256
        or controls["corrected_move_duration_multiplier"] != MOVE_DURATION_MULTIPLIER
        or controls["maximum_preview_speed_ratio"] != PREVIEW_SPEED_RATIO
        or treated["physical_progress_proof"]["receipt_sha256"] != PROOF_SHA256
    ):
        raise ValueError("Three matching B1 pilot reports are required")
    counts = Counter()

    def clean(row):
        return {key: value for key, value in row.items() if key != AUDIT_KEY}

    for base, no_change, retry in zip(*(r["episodes"] for r in reports), strict=True):
        if base[AUDIT_KEY] is not None or clean(base) != clean(no_change):
            raise ValueError(f"Shadow changed raw B1 outcome/tape at {base['seed']}")
        counts["off_shadow_raw_parity"] += 1
        observed, changed = (row[AUDIT_KEY] for row in (no_change, retry))
        expected = {k: v for k, v in (changed or {}).items() if k != "applied"} if changed else None
        if expected != observed or any(
            retry[key] != base[key] for key in ("seed", "domain", "group", "arm_profile")
        ):
            raise ValueError(f"Shadow and active pre-macro evidence differs at {base['seed']}")
        applied = (changed or {}).get("applied")
        if applied is None:
            if clean(base) != clean(retry):
                raise ValueError(f"Inactive retry changed the native episode at {base['seed']}")
            counts["no_application_raw_parity"] += 1
        else:
            counts[applied["status"]] += 1
            preview = changed["preview"]
            timing = changed["retimed_schedule"]
            if (
                preview["status"] != "kinematically_prevalidated"
                or preview["max_speed_ratio"] > PREVIEW_SPEED_RATIO
                or timing["move_duration_multiplier"] != MOVE_DURATION_MULTIPLIER
                or timing["retimed_move_steps"]
                != int(np.ceil(timing["canonical_original_move_steps"] * MOVE_DURATION_MULTIPLIER))
                or preview["ticks"]
                != timing["retimed_move_steps"] + timing["unchanged_settle_steps"]
                or applied["status"] not in ("fresh_native_resume", "native_terminal")
                or not 0 < applied["ticks"] <= preview["ticks"]
                or applied["end_tick"] - changed["boundary"]["tick"] != applied["ticks"]
                or (applied["status"] == "native_terminal" and not retry["success"])
                or (
                    not applied["interrupted"]
                    and (
                        applied["ticks"] != preview["ticks"]
                        or applied["executed_actuator_sha256"] != preview["actuator_sha256"]
                    )
                )
            ):
                raise ValueError(
                    f"Applied actuator tape differs from the canonical preview at {base['seed']}"
                )
            prefix = changed["boundary"]["query_index"] + 1
            q0, q1 = (row["repair_pilot"]["queries"] for row in (base, retry))
            if q0[:prefix] != q1[:prefix] or q1[prefix - 1] != changed["issuing_query"]:
                raise ValueError(f"Applied retry changed the native query prefix at {base['seed']}")
            if (
                applied["status"] == "fresh_native_resume"
                and q1[prefix] != applied["first_native_query"]
            ):
                raise ValueError(f"Fresh RGB+q receipt differs at {base['seed']}")
        counts["episodes"] += 1
        counts["off_successes"] += base["success"]
        counts["active_successes"] += retry["success"]
        counts["strict_gains"] += retry["success"] and not base["success"]
        counts["strict_losses"] += base["success"] and not retry["success"]
    return dict(
        split=controls["split"],
        official_score_eligible=False,
        domain=controls["domain"],
        physical_progress_proof=treated["physical_progress_proof"],
        source_report_sha256={
            name: sha256_file(path) for name, path in zip(modes, (off, shadow, active), strict=True)
        },
        counts=dict(counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("evaluate")
    for name in ("bundle", "paired_report", "head_dir", "output"):
        score.add_argument(name, type=Path)
    score.add_argument("--head-receipt-sha256", required=True)
    score.add_argument("--pilot-mode", choices=("off", "shadow", "active"), required=True)
    score.add_argument("--domain", choices=tuple(CASES), required=True)
    score.add_argument("--split", choices=("train", "validation"), required=True)
    score.add_argument("--seed-offset", type=int, required=True)
    score.add_argument("--episodes", type=int, required=True)
    score.add_argument("--device", default="cuda")
    score.add_argument("--physical-proof", type=Path)
    score.add_argument("--physical-proof-sha256")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        score.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    check = commands.add_parser("verify")
    for name in ("off", "shadow", "active", "output"):
        check.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "evaluate":
        run(args)
    else:
        if args.output.exists():
            raise ValueError("Choose a new verification JSON")
        write_json(args.output, verify(args.off, args.shadow, args.active))


if __name__ == "__main__":
    main()
