"""Compare a shadow RGB drop detector with physical labels on unchanged B1 rollouts."""

import argparse
import json
from collections import Counter
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from carried_yaw_pilot import intended_slot, load_adjustment
from collect_native_causal_recovery import FAULT_MAX_AGE, VARIANT, _FailureWatch
from collect_native_down_turn import JAW_RELEASE_RAD, _native_prefixes
from native_held_release import write_json

from so101_diamond import macro_rollout
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_turn_demo import _released_at_turn
from so101_diamond.learning import seeds
from so101_diamond.motion import JointMove, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import TurnRouting
from so101_diamond.scene import TURN_XY
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS
from so101_diamond.waypoint_labels import TaskPhase

OFFSETS = {"grid": 945_000, "continuous": 946_000}
TURN_CONTROL_OFFSETS = {"grid": 949_000, "continuous": 949_500}
HELD_MIN = 0.90
EMPTY_MAX = 0.20
STAGED_MIN = 0.75
UNSTAGED_MAX = 0.25
CLOSED_JAW_MAX = 0.25
EARLY_LOSS_ALIGN_TICKS = 12
STAGE_GAIN_TICKS = 320
TURN_REGION_M = 0.020
BLUE_UP_POSTERIOR_MIN = 0.70
BLUE_UP_DOT_MIN = 0.90
TURN_HOLD_HEIGHT_M = 0.055
TURN_TRUTH_BLUE_UP_MIN = 0.96


def _report_scalar(value):
    if isinstance(value, np.generic):
        scalar = value.item()
        if not isinstance(scalar, np.generic):
            return scalar
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _target_region(pinch):
    slot = intended_slot(pinch)
    near_turn = np.linalg.norm(pinch[:2] - TURN_XY) <= TURN_REGION_M
    return dict(
        pinch_xyz_m=pinch.tolist(),
        region=("turn" if slot is None else "ambiguous")
        if near_turn
        else ("staging" if slot is not None else "unknown"),
        slot=None if near_turn else slot,
    )


@dataclass
class DropGate:
    min_pinch_m: float
    armed_at: int | None = None
    lost_at: int | None = None
    clear: tuple[int, tuple[int, ...]] | None = None

    def sample(self, row):
        step = row["step"]
        if row["actor"] != "q" or (
            self.armed_at is not None and step - self.armed_at > FAULT_MAX_AGE
        ):
            self.armed_at = self.lost_at = self.clear = None
        if row["actor"] != "q" or row["held"] is None:
            return "unobserved", None
        issued_closed = row["issued_jaw"] < JAW_RELEASE_RAD
        if row["held"] >= HELD_MIN and issued_closed and row["jaw"] <= CLOSED_JAW_MAX:
            self.armed_at, self.lost_at, self.clear = step, None, None
            return "held_closed", None
        if self.armed_at is None:
            return "no_closed_hold", None
        until = max(row["last_open_intent"], row["last_issued_open"])
        if self.lost_at is None:
            if until >= self.armed_at:
                self.armed_at = None
                return "opening_before_loss", None
            if row["held"] <= EMPTY_MAX and issued_closed:
                self.lost_at = step
                return "loss_while_closed", None
            return "awaiting_loss", None
        scores = row["staged"]
        slots = tuple(i for i, score in enumerate(scores or ()) if score >= STAGED_MIN)
        clear = (
            row["held"] <= EMPTY_MAX
            and row["jaw"] >= JAW_RELEASE_RAD
            and row["pinch_z"] >= self.min_pinch_m
            and scores is not None
            and len(slots) <= 2
            and all(score <= UNSTAGED_MAX or score >= STAGED_MIN for score in scores)
        )
        if not clear:
            self.clear = None
            return "awaiting_release_clearance", None
        previous, self.clear = self.clear, (step, slots)
        if previous is None or previous[0] >= step or previous[1] != slots:
            return "release_pending_confirmation", None
        event = dict(step=step, held_at=self.armed_at, lost_at=self.lost_at, slots=slots)
        self.armed_at = self.lost_at = self.clear = None
        return "activation", event


class _ShadowWatch(_FailureWatch):
    sample_every_ticks = 0
    audit_turn = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detector = DropGate(self.min_pinch_m)
        self.periodic_detector = DropGate(self.min_pinch_m) if self.sample_every_ticks else None
        self.actor = None
        self.last_issued_open = self.last_open_intent = -1
        self.trace, self.activations, self.drops = [], [], []
        self.periodic_trace, self.periodic_activations = [], []
        self.classify = None
        self.last_closed_at = -FAULT_MAX_AGE
        self.hold_started_at = self.opened_at = None
        self.open_command = self.prior_target = self.q_phase = None
        self.openings = []
        self.audit_fk = copy(self.controller)
        self.audit_fk.kinematics = mujoco.MjData(self.sim.model)
        self._controller_execute = self.controller.execute
        self.controller.execute = self._observe_executed_motion
        self.turn_cases = []
        self.turn_command = None
        self.turn_release_case, self.turn_settle_ticks = None, 0

    def _capture(self):
        pass

    def _step_success(self, succeeded):
        success = super()._step_success(succeeded)
        if self.last_command[-1] >= JAW_RELEASE_RAD:
            if self.hold_started_at is not None:
                self.opened_at = self.steps
                self.open_command = self.last_command.copy()
                self.hold_started_at = None
            self.last_issued_open = self.steps
        elif self.hold_started_at is None:
            self.hold_started_at = self.steps
            self.prior_target = None
        if self.audit_turn:
            self._turn_tick()
        if self.periodic_detector is not None:
            self._audit_servo()
        if self.fault and self.fault["kind"] == "drop" and self.fault["step"] == self.steps:
            self.drops.append(
                {**self.fault, "actor": self.actor, "physical_staged": len(self.stable)}
            )
        return success

    def _observe_executed_motion(self, motion, **options):
        before, hold = self.steps, self.hold_started_at
        issued_closed = self.last_command[-1] < JAW_RELEASE_RAD
        if self.audit_turn:
            self.turn_command = self._turn_target(motion, issued_closed)
        try:
            return self._controller_execute(motion, **options)
        finally:
            self.turn_command = None
            if issued_closed and self.steps > before:
                self._record_target(motion, before, hold)

    def _turn_target(self, motion, issued_closed):
        if isinstance(motion, JointMove):
            jaw = motion.target[-1]
            position = self.audit_fk.forward_pose(motion.target)[0]
        elif isinstance(motion, PoseMove):
            jaw, position = motion.gripper, motion.position
        else:
            return None
        if issued_closed == (jaw < JAW_RELEASE_RAD):
            return None
        target = _target_region(position)
        if target["region"] != "turn":
            return None
        attached = np.flatnonzero(self.attached).tolist() if issued_closed else []
        return dict(
            command_start=self.steps,
            action=type(motion).__name__,
            actor=self.actor,
            target=target,
            opening=issued_closed,
            q_query_phase=self.q_phase if self.actor == "q" else None,
            physical_cube=attached[0] if len(attached) == 1 else None,
        )

    def _turn_tick(self):
        step, command = self.steps, self.turn_command
        case = self.turn_cases[-1] if self.turn_cases else None
        if self.opened_at == step:
            station_open = (
                command is not None
                and command["opening"]
                and _target_region(self.audit_fk.forward_pose(self.last_command)[0])["region"]
                == "turn"
            )
            if (
                case is not None
                and case["next_open"] is None
                and (case["first_regrasp"] is not None or station_open)
            ):
                case["next_open"] = step
                if case["first_regrasp"] is not None:
                    self.turn_release_case, self.turn_settle_ticks = case, 0
            if station_open:
                self.turn_cases.append(
                    dict(
                        opening_step=step,
                        opening=command.copy(),
                        first_regrasp=None,
                        next_open=None,
                        physical_same_cube_lift_at=None,
                        physical_same_cube_blue_up_hold_at=None,
                        physical_same_cube_blue_up_released_at=None,
                    )
                )
            return
        if self.hold_started_at == step:
            self.turn_release_case = None
        if case is None or step - case["opening_step"] > STAGE_GAIN_TICKS or case["next_open"]:
            return
        if (
            case["first_regrasp"] is None
            and self.hold_started_at == step
            and command is not None
            and not command["opening"]
        ):
            case["first_regrasp"] = dict(
                step=step,
                **{key: value for key, value in command.items() if key != "physical_cube"},
            )
        # Physical identity and orientation are retrospective labels for this executed grasp.
        cube = case["opening"]["physical_cube"]
        regrasp = case["first_regrasp"]
        if (
            cube is not None
            and regrasp is not None
            and self.hold_started_at == regrasp["step"]
            and self.lift_score.held[cube] >= macro_rollout.LIFT_HOLD_STEPS
        ):
            if case["physical_same_cube_lift_at"] is None:
                case["physical_same_cube_lift_at"] = step
            if (
                case["physical_same_cube_blue_up_hold_at"] is None
                and self.sim.cube_rotations.as_matrix()[cube, 2, 2] >= TURN_TRUTH_BLUE_UP_MIN
            ):
                case["physical_same_cube_blue_up_hold_at"] = step

    def _measure_staging(self, supported, touched):
        super()._measure_staging(supported, touched)
        case = self.turn_release_case
        if case is None or self.steps > case["opening_step"] + STAGE_GAIN_TICKS:
            return
        cube = case["opening"]["physical_cube"]
        upright = (
            cube is not None
            and _released_at_turn(self.sim, cube, supported, touched)
            and self.sim.cube_rotations.as_matrix()[cube, 2, 2] >= TURN_TRUTH_BLUE_UP_MIN
        )
        self.turn_settle_ticks = self.turn_settle_ticks + 1 if upright else 0
        if self.turn_settle_ticks >= HOLD_STEPS:
            case["physical_same_cube_blue_up_released_at"] = self.steps
            self.turn_release_case = None

    def _record_target(self, motion, before, hold):
        opening = self.opened_at is not None and before < self.opened_at <= self.steps
        if isinstance(motion, JointMove):
            position = self.audit_fk.forward_pose(motion.target)[0]
        else:
            position = motion.position
        target = _target_region(position)
        if opening:
            self.openings.append(
                dict(
                    command_start=before,
                    first_issued_open=self.opened_at,
                    hold_started_at=hold,
                    actor=self.actor,
                    action=type(motion).__name__,
                    target=target,
                    preceding_closed_target=self.prior_target,
                    opening_command=_target_region(
                        self.audit_fk.forward_pose(self.open_command)[0]
                    ),
                    q_query_phase=self.q_phase if self.actor == "q" else None,
                )
            )
        elif target["region"] in ("staging", "turn"):
            self.prior_target = dict(step=before, action=type(motion).__name__, **target)

    def _audit_servo(self):
        jaw = float(self.sim.state[-1])
        if jaw < JAW_RELEASE_RAD or self.last_command[-1] < JAW_RELEASE_RAD:
            self.last_closed_at = self.steps
        if (
            self.steps % self.sample_every_ticks == 0
            and self.steps - self.last_closed_at <= FAULT_MAX_AGE
            and self.classify is not None
        ):
            observation = self.primary_observe()
            self._sample(
                self.periodic_detector,
                self.periodic_trace,
                self.periodic_activations,
                observation,
                self.classify(observation, with_slots=jaw >= JAW_RELEASE_RAD),
                "servo",
            )

    def run_motion(self, prediction):
        if (self.actor == "q" or self.periodic_detector is not None) and self.last_command[
            -1
        ] < JAW_RELEASE_RAD:
            try:
                motion = macro_rollout.decode_motion(
                    prediction[:MOTION_OUTPUT_SIZE],
                    self.sim.limits,
                    self.limit - self.steps,
                    spatial=self.spatial,
                )
            except ValueError:
                pass
            else:
                if isinstance(motion, JointMove):
                    jaw = motion.target[-1]
                elif isinstance(motion, PoseMove):
                    jaw = motion.gripper
                else:
                    jaw = self.last_command[-1]
                if jaw >= JAW_RELEASE_RAD:
                    self.last_open_intent = self.steps
        return super().run_motion(prediction)

    def audit_query(self, observation, classify, q_phase=None, q_poses=None):
        self.classify = classify
        self.q_phase = q_phase
        if self.adjust_primary:
            self.actor = "q"
        elif self.staged_cadence_step is not None:
            self.actor = "compression"
        elif self.late_assembly_routing.started_at is not None:
            self.actor = "late"
        elif self.assembly_recovery_routing.started_at is not None:
            self.actor = "early"
        else:
            self.actor = "other"
        evidence = classify(observation) if self.actor == "q" or self.audit_turn else {"held": None}
        if self.audit_turn and q_poses is not None and np.isfinite(q_poses).all():
            pinch = np.asarray(evidence["pinch_xyz_m"])
            jaw = float(observation[STATE][-1])
            if TurnRouting.side_release_clearance(pinch, jaw):
                turn = TurnRouting()
                evidence["turn_side_released"] = bool(turn.side_released(q_poses, pinch, jaw))
                evidence["turn_blue_up_released"] = bool(turn.released(q_poses, pinch, jaw))
        self._sample(self.detector, self.trace, self.activations, observation, evidence, "query")
        if self.periodic_detector is not None:
            self._sample(
                self.periodic_detector,
                self.periodic_trace,
                self.periodic_activations,
                observation,
                evidence,
                "query",
            )

    def _sample(self, detector, trace, activations, observation, evidence, source):
        row = dict(
            step=self.steps,
            actor=self.actor,
            jaw=float(observation[STATE][-1]),
            issued_jaw=float(self.last_command[-1]),
            last_open_intent=self.last_open_intent,
            last_issued_open=self.last_issued_open,
            source=source,
            **evidence,
        )
        row["status"], event = detector.sample(row)
        trace.append(row)
        if event is not None:
            activations.append({**event, "source": source})

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result.pop("causal_recovery")
            result["drop_audit"] = _score(
                [drop.copy() for drop in self.drops], self.activations, self.trace
            )
            evidence_trace = self.trace
            if self.periodic_detector is not None:
                dense = _score(self.drops, self.periodic_activations, self.periodic_trace)
                result["periodic_drop_audit"] = dense
                _compare_coverage(result["drop_audit"], dense)
                evidence_trace = self.periodic_trace
            _align_openings(result["drop_audit"], self.openings)
            if "periodic_drop_audit" in result:
                _align_openings(result["periodic_drop_audit"], self.openings)
            for opening in self.openings:
                opening["target_slot_outcome"] = _slot_outcome(
                    evidence_trace,
                    opening["target"]["slot"],
                    opening["first_issued_open"],
                    self.min_pinch_m,
                )
                prior = opening["preceding_closed_target"]
                if prior is not None and prior["slot"] != opening["target"]["slot"]:
                    opening["preceding_target_slot_outcome"] = _slot_outcome(
                        evidence_trace,
                        prior["slot"],
                        opening["first_issued_open"],
                        self.min_pinch_m,
                    )
            result["executed_openings"] = self.openings
            if self.audit_turn:
                result["turn_follow_through"] = _score_turn_cases(
                    self.turn_cases,
                    evidence_trace,
                    self.steps,
                )
        return result


def _score(drops, activations, trace):
    unmatched = {i for i, drop in enumerate(drops) if drop["actor"] == "q"}
    matched = set()
    for event in activations:
        nearby = {
            i
            for i in unmatched | matched
            if event["held_at"] <= drops[i]["step"] <= event["lost_at"]
        }
        match = next(
            (i for i in sorted(nearby & unmatched, reverse=True)),
            None,
        )
        event["true_drop_step"] = None if match is None else drops[match]["step"]
        if match is None and nearby & matched:
            event["duplicate_drop_step"] = drops[max(nearby & matched)]["step"]
        if match is not None:
            unmatched.remove(match)
            matched.add(match)
    for index, drop in enumerate(drops):
        if drop["actor"] != "q":
            drop["detector_status"] = "specialist_drop"
        elif index not in unmatched:
            drop["detector_status"] = "activated"
        else:
            step = drop["step"]
            queries = [row for row in trace if row["actor"] == "q"]
            earlier = [row for row in queries if step - FAULT_MAX_AGE <= row["step"] < step]
            later = [row for row in queries if step <= row["step"] <= step + FAULT_MAX_AGE]
            if not earlier:
                status = "no_recent_q_query_before_drop"
            elif not later:
                status = "no_recent_q_query_after_drop"
            elif not any(row["status"] == "held_closed" for row in earlier):
                status = "no_recent_rgb_closed_hold"
            elif not any(row["status"] == "loss_while_closed" for row in later):
                status = "no_rgb_closed_loss"
            else:
                status = "no_confirmed_release"
            drop["detector_status"] = status
    available = {drops[index]["step"]: drops[index] for index in unmatched}
    for event in activations:
        if event["true_drop_step"] is not None or "duplicate_drop_step" in event:
            continue
        predicted = event["lost_at"]
        nearby = (
            tick
            for tick in available
            if predicted < tick <= min(predicted + EARLY_LOSS_ALIGN_TICKS, event["step"])
        )
        if (lead := min(nearby, default=None)) is not None:
            event["lead_12_tick_drop_step"] = lead
            available.pop(lead)["lead_12_tick_activation_step"] = event["step"]
    return {"physical_drops": drops, "activations": activations, "queries": trace}


def _slot_outcome(trace, slot, issued, min_pinch):
    if slot is None:
        return None
    before = None
    previous = None
    confirmed = None
    for row in trace:
        step, scores = row["step"], row.get("staged")
        if not issued - FAULT_MAX_AGE <= step <= issued + STAGE_GAIN_TICKS:
            continue
        if scores is None or row["jaw"] < JAW_RELEASE_RAD or row["pinch_z"] < min_pinch:
            continue
        score = scores[slot]
        if step < issued:
            before = (step, score)
        elif score < STAGED_MIN:
            previous = None
        elif previous is None:
            previous = step
        elif step > previous:
            confirmed = step
            break
    prior = None
    if before is not None:
        if before[1] >= STAGED_MIN:
            prior = "staged"
        elif before[1] <= UNSTAGED_MAX:
            prior = "not_staged"
    return dict(
        slot=slot,
        prior_state=prior,
        prior_sample_step=None if before is None else before[0],
        prior_probability=None if before is None else before[1],
        confirmed_staged_step=confirmed,
        newly_staged_step=confirmed if prior == "not_staged" else None,
    )


def _score_turn_cases(cases, trace, episode_steps):
    for case in cases:
        start = case["opening_step"]
        end = min(start + STAGE_GAIN_TICKS, episode_steps)
        attempt = case["first_regrasp"]
        regrasp = attempt["step"] if attempt is not None else end + 1
        release = case["next_open"] or end + 1
        before = [row for row in trace if start <= row["step"] < min(regrasp, release, end + 1)]
        during = [row for row in trace if regrasp <= row["step"] < min(release, end + 1)]
        after = []
        for row in trace:
            if release <= row["step"] <= end:
                if row["issued_jaw"] < JAW_RELEASE_RAD:
                    break
                after.append(row)

        fresh = [
            row
            for row in during
            if row.get("blue_up_posterior") is not None
            and row["issued_jaw"] < JAW_RELEASE_RAD
            and row["jaw"] <= CLOSED_JAW_MAX
            and row["pinch_z"] >= TURN_HOLD_HEIGHT_M
        ]
        held = [row for row in fresh if row["held"] is not None and row["held"] >= HELD_MIN]
        good = [row for row in held if row["blue_up_posterior"] >= BLUE_UP_POSTERIOR_MIN]

        def sensed_at(rows, flag, source=None):
            return next(
                (
                    row["step"]
                    for row in rows
                    if row.get(flag) and (source is None or row["source"] == source)
                ),
                None,
            )

        first_query = next((row["step"] for row in good if row["source"] == "query"), None)
        first_servo = next((row["step"] for row in good if row["source"] == "servo"), None)
        blue_after = sensed_at(after, "turn_blue_up_released")
        side_after = sensed_at(after, "turn_side_released")
        if first_query is not None:
            outcome = "fresh_query_held_blue_up"
        elif first_servo is not None:
            outcome = "servo_only_held_blue_up"
        elif blue_after is not None:
            outcome = "blue_up_released_after_regrasp"
        elif side_after is not None:
            outcome = "side_released_after_regrasp"
        elif attempt is None:
            outcome = (
                "blue_up_released_before_regrasp"
                if sensed_at(before, "turn_blue_up_released") is not None
                else "no_station_regrasp_observed"
            )
        elif not fresh:
            outcome = "no_fresh_held_view"
        else:
            outcome = "regrasp_uncertain"
        case["rgb"] = dict(
            outcome=outcome,
            side_released_before_at=sensed_at(before, "turn_side_released"),
            blue_up_released_before_at=sensed_at(before, "turn_blue_up_released"),
            side_released_after_at=side_after,
            blue_up_released_after_at=blue_after,
            fresh_query_held_blue_up_at=first_query,
            servo_held_blue_up_at=first_servo,
            highest_fresh_held_probability=max(
                (row["held"] for row in fresh if row["held"] is not None),
                default=None,
            ),
            highest_held_blue_up_posterior=max(
                (row["blue_up_posterior"] for row in held),
                default=None,
            ),
            fresh_queries=sum(row["source"] == "query" for row in fresh),
            fresh_servo_samples=sum(row["source"] == "servo" for row in fresh),
            clear_station_queries=sum("turn_side_released" in row for row in (*before, *after)),
        )
        case["observation_end"] = end
    return cases


def _turn_summary(trials, accepted):
    labels, targets = Counter(), []
    for trial in trials:
        cases = trial["turn_follow_through"]
        for case in cases:
            if (
                case["physical_same_cube_blue_up_hold_at"] is not None
                or case["physical_same_cube_blue_up_released_at"] is not None
            ):
                physical = "healthy_first_regrasp"
            elif case["opening"]["physical_cube"] is None:
                physical = "unknown_opened_cube"
            else:
                physical = "no_same_cube_blue_up_lift_observed"
            labels[f"{physical}/{case['rgb']['outcome']}"] += 1
        if fixture := accepted.get(trial["seed"]):
            repeated = trial["repeated_native"]["original_drop_exact_matches"]
            drop = (repeated or {}).get("drop_audit") or {}
            opening_tick = drop.get("executed_opening_step")
            opening = next(
                (
                    item
                    for item in trial["executed_openings"]
                    if item["first_issued_open"] == opening_tick
                ),
                {},
            )
            if opening.get("target", {}).get("region") == "turn":
                match = next((case for case in cases if case["opening_step"] == opening_tick), None)
                targets.append(
                    dict(
                        seed=trial["seed"],
                        physical_fault_step=drop["step"],
                        fixture_step=fixture["prefix_steps"],
                        opening_step=opening_tick,
                        evidence=match,
                    )
                )
    return dict(
        opportunities=sum(len(trial["turn_follow_through"]) for trial in trials),
        physical_vs_rgb=labels,
        exact_original_turn_targets=targets,
    )


def _align_openings(audit, openings):
    def find(held, event, limit, actor):
        return next(
            (
                row["first_issued_open"]
                for row in openings
                if row["actor"] == actor
                and row["hold_started_at"] is not None
                and row["hold_started_at"] <= held <= event <= row["first_issued_open"] <= limit
            ),
            None,
        )

    for event in audit["activations"]:
        event["executed_opening_step"] = find(
            event["held_at"],
            event["lost_at"],
            event["step"],
            "q",
        )
    for drop in audit["physical_drops"]:
        step = drop["step"]
        drop["executed_opening_step"] = find(step, step, step + FAULT_MAX_AGE, drop["actor"])


def _drop_evidence(drop, trace):
    step = drop["step"]
    role = [
        row
        for row in trace
        if row["actor"] == drop["actor"]
        and row["held"] is not None
        and row["issued_jaw"] < JAW_RELEASE_RAD
        and abs(step - row["step"]) <= FAULT_MAX_AGE
    ]
    earlier = [row for row in role if row["step"] < step and row["jaw"] <= CLOSED_JAW_MAX]
    later = [row for row in role if row["step"] >= step]
    high = max(earlier, key=lambda row: row["held"], default=None)
    low = min(later, key=lambda row: row["held"], default=None)
    high_candidates = [row for row in earlier if row["held"] >= HELD_MIN]
    last_high = max(high_candidates, key=lambda row: row["step"], default=None)
    transition = last_high is not None and any(
        row["held"] <= EMPTY_MAX
        and row["step"] - last_high["step"] <= FAULT_MAX_AGE
        and max(row["last_issued_open"], row["last_open_intent"]) < last_high["step"]
        for row in later
    )
    return {
        "max_held_before": high["held"] if high else None,
        "max_held_before_step": high["step"] if high else None,
        "min_held_after": low["held"] if low else None,
        "min_held_after_step": low["step"] if low else None,
        "closed_transition": transition,
    }


def _compare_coverage(queries, periodic):
    for query, dense in zip(queries["physical_drops"], periodic["physical_drops"], strict=True):
        query["held_evidence"] = _drop_evidence(query, queries["queries"])
        dense["held_evidence"] = _drop_evidence(dense, periodic["queries"])
        dense["new_closed_transition"] = (
            dense["held_evidence"]["closed_transition"]
            and not query["held_evidence"]["closed_transition"]
        )
        dense["new_activation"] = (
            dense["detector_status"] == "activated" and query["detector_status"] != "activated"
        )


def _counts(audits):
    events = [event for audit in audits for event in audit["activations"]]
    return dict(
        drop_status=Counter(
            drop["detector_status"] for audit in audits for drop in audit["physical_drops"]
        ),
        true_activations=sum(event["true_drop_step"] is not None for event in events),
        false_activations=sum(
            event["true_drop_step"] is None and "duplicate_drop_step" not in event
            for event in events
        ),
        duplicate_activations=sum("duplicate_drop_step" in event for event in events),
        lead_12_tick_matches=sum("lead_12_tick_drop_step" in event for event in events),
        lead_12_tick_offsets=[
            event["lead_12_tick_drop_step"] - event["lost_at"]
            for event in events
            if "lead_12_tick_drop_step" in event
        ],
        latency_ticks=[
            event["step"] - event["true_drop_step"]
            for event in events
            if event["true_drop_step"] is not None
        ],
    )


def _marginal(trials):
    roles = {}
    for trial in trials:
        query, dense = trial["drop_audit"], trial["periodic_drop_audit"]
        for before, after in zip(query["physical_drops"], dense["physical_drops"], strict=True):
            counts = roles.setdefault(after["actor"], Counter())
            counts["physical_drops"] += 1
            for name, evidence in (("query", before), ("with_servo", after)):
                counts[f"{name}_closed_transition"] += evidence["held_evidence"][
                    "closed_transition"
                ]
                counts[f"{name}_activation"] += evidence["detector_status"] == "activated"
            counts["new_closed_transitions"] += after["new_closed_transition"]
            counts["new_activations"] += after["new_activation"]
    return roles


def _replay_matches(trial, reference):
    def physical(row):
        return [
            (event["step"], event["cube"], event["actor"], event["physical_staged"])
            for event in row["drop_audit"]["physical_drops"]
        ]

    return dict(
        same_native_result=all(
            trial[key] == reference[key]
            for key in (
                "group",
                "success",
                "steps",
                "macros",
                "controller_failures",
                "slot_reroute",
            )
        ),
        same_drop_events=physical(trial) == physical(reference),
    )


def _repeat_requests(original, accepted, count):
    selected = set(list(dict.fromkeys([*accepted, *original]))[:count])
    if not selected or not selected <= original.keys():
        raise ValueError("The manifest has no matching native trial records")
    groups = {}
    ordered = [seed for seed in original if seed in selected]
    for seed in ordered:
        group = original[seed]["group"]
        if group not in FACE_NAMES:
            raise ValueError(f"Invalid source face group for seed {seed}: {group!r}")
        groups.setdefault(group, []).append(seed)
    return ordered, groups


def _repeated_native(trial, prior, accepted):
    fields = ("group", "arm_profile", "success", "steps")
    different = {key: (prior[key], trial[key]) for key in fields if prior[key] != trial[key]}
    if different:
        raise RuntimeError(f"Native replay changed for seed {trial['seed']}: {different}")
    fault = prior["causal_recovery"].get("physical_fault")
    drop = None
    if fault is not None and fault["kind"] == "drop":
        drop = {}
        for key in ("drop_audit", "periodic_drop_audit"):
            if key in trial:
                event = next(
                    (
                        row
                        for row in trial[key]["physical_drops"]
                        if row["step"] == fault["step"] and row["cube"] == fault["cube"]
                    ),
                    None,
                )
                drop[key] = event
    return {
        "same_result_and_step_count": True,
        "same_recorded_group": True,
        "accepted_fixture": accepted,
        "original_fault": fault,
        "original_drop_exact_matches": drop,
    }


def _observer(args, *, factory=None):
    import torch

    if factory is None:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint,
            args.device,
            feasibility_path=args.slot_feasibility_checkpoint,
            staged_path=args.staged_slots_checkpoint,
        )
    carried, _, _, _, staged = factory.args

    @torch.inference_mode()
    def classify(observation, *, with_slots=True, with_distribution=False):
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(args.device)
        joints = torch.from_numpy(observation[STATE])[None].to(args.device)
        pinch, frame = carried.pinch(joints)
        held, _, classes = carried.heads(carried.crop(rgb, pinch), joints)
        slot_probabilities = staged(rgb, joints).softmax(-1)[0] if with_slots else None
        scores = slot_probabilities[:, 2].cpu().numpy() if with_slots else None
        probability = held[0].sigmoid().item()
        evidence = {
            "held": probability if np.isfinite(probability) else None,
            "staged": scores.tolist() if scores is not None and np.isfinite(scores).all() else None,
            "pinch_z": float(pinch[0, 2]),
        }
        if with_distribution:
            distribution = slot_probabilities.cpu().numpy() if with_slots else None
            evidence["slot_probabilities"] = (
                distribution.tolist()
                if distribution is not None and np.isfinite(distribution).all()
                else None
            )
        if args.audit_turn_follow_through:
            directions = (carried.orientations[:, :, 2] * frame[0, 2]).sum(dim=-1)
            classes = classes.float().softmax(-1)[0]
            blue_up = classes[directions >= BLUE_UP_DOT_MIN].sum().item()
            evidence.update(
                pinch_xyz_m=pinch[0].tolist(),
                blue_up_posterior=blue_up if np.isfinite(blue_up) else None,
            )
        return evidence

    return classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--repeat-fixture-manifest", type=Path)
    parser.add_argument("--reference-audit", type=Path)
    parser.add_argument(
        "--audit-turn-follow-through",
        action="store_true",
        help="audit the first actual station regrasp after an opening using frozen RGB evidence",
    )
    parser.add_argument(
        "--sample-every-ticks",
        type=int,
        default=0,
        help="sample RGB every N servo ticks during closure and the open tail (0: ACT queries)",
    )
    parser.add_argument("--min-pinch-height-mm", type=float, default=55)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(witness_steps=0)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 32 or not 40 <= args.min_pinch_height_mm <= 80:
        parser.error("Use 1–32 episodes and pinch clearance in 40–80 mm")
    if not 0 <= args.sample_every_ticks <= FAULT_MAX_AGE // 2:
        parser.error("Use 0–60 ticks between samples")
    original_trials, accepted, groups = {}, {}, {}
    if args.repeat_fixture_manifest:
        if args.seed_offset is not None:
            parser.error("Choose a seed offset or a repeated fixture manifest")
        manifest = json.loads(args.repeat_fixture_manifest.read_text())
        if (
            manifest["variant"] != VARIANT
            or manifest["domain"] != args.domain
            or manifest["split"] != "train"
        ):
            parser.error("Use a native causal training manifest for this domain")
        original_trials = {row["seed"]: row for row in manifest["trials"]}
        accepted = {row["seed"]: row for row in manifest["episodes"]}
        try:
            candidates, groups = _repeat_requests(original_trials, accepted, args.episodes)
        except ValueError as error:
            parser.error(str(error))
    else:
        offsets = TURN_CONTROL_OFFSETS if args.audit_turn_follow_through else OFFSETS
        offset = offsets[args.domain] if args.seed_offset is None else args.seed_offset
        candidates = seeds("train", offset, args.episodes)
    reference_trials = {}
    if args.reference_audit is not None:
        reference = json.loads(args.reference_audit.read_text())
        reference_trials = {row["seed"]: row for row in reference["episodes"]}
        if groups and reference.get("repeat_groups") != "recorded":
            parser.error("Repeat comparison requires a reference replayed with recorded groups")
        if reference["domain"] != args.domain or any(
            seed not in reference_trials for seed in candidates
        ):
            parser.error("The reference audit must cover the same domain and all selected seeds")
        if groups and any(
            reference_trials[seed]["group"] != original_trials[seed]["group"] for seed in candidates
        ):
            parser.error("The reference uses different native fixture groups")
    classify = _observer(args)
    original = macro_rollout._predict_assembly_handoff

    class Watch(_ShadowWatch):
        sample_every_ticks = args.sample_every_ticks
        audit_turn = args.audit_turn_follow_through

    def audit_query(rollout, observations, primary, *args, **kwargs):
        policy = primary[0]
        predict = getattr(policy, "predict_motion_chunk_with_routing", None)
        if predict is None:
            predictions = original(rollout, observations, primary, *args, **kwargs)
            rollout.audit_query(observations[0], classify)
            return predictions
        phase = q_poses = None

        def record_phase(*args, **kwargs):
            nonlocal phase, q_poses
            result = predict(*args, **kwargs)
            logits = result[2]
            if logits is not None and logits.shape == (1, len(TaskPhase)):
                row = logits[0].detach().float().cpu().numpy()
                if np.isfinite(row).all():
                    phase = dict(
                        step=rollout.steps,
                        argmax=TaskPhase(int(row.argmax())).name,
                        place_logit=float(row[TaskPhase.PLACE]),
                        turn_logit=float(row[TaskPhase.TURN]),
                    )
            poses = result[1]
            if rollout.audit_turn and getattr(poses, "shape", None) == (
                1,
                macro_rollout.CUBE_COUNT,
                macro_rollout.POSE_SIZE,
            ):
                q_poses = macro_rollout._pose_estimates(poses, 1)[0]
            return result

        with patch.object(policy, "predict_motion_chunk_with_routing", record_phase):
            predictions = original(rollout, observations, primary, *args, **kwargs)
        rollout.audit_query(observations[0], classify, phase, q_poses)
        return predictions

    with patch.object(macro_rollout, "_predict_assembly_handoff", audit_query):
        by_seed = {}
        for group, group_seeds in (groups or {"mixed": candidates}).items():
            _, results = _native_prefixes(args, group_seeds, watch=Watch, group=group)
            by_seed.update((trial["seed"], trial) for trial in results)
        trials = [by_seed[seed] for seed in candidates]
    if original_trials:
        for trial in trials:
            seed = trial["seed"]
            trial["repeated_native"] = _repeated_native(
                trial, original_trials[seed], seed in accepted
            )
    if reference_trials:
        for trial in trials:
            trial["reference_audit_match"] = _replay_matches(trial, reference_trials[trial["seed"]])
    audits = [trial["drop_audit"] for trial in trials]
    periodic = {}
    if args.sample_every_ticks:
        periodic = dict(
            periodic_counts=_counts([trial["periodic_drop_audit"] for trial in trials]),
            marginal_by_actor=_marginal(trials),
        )
    turn = (
        {"turn_follow_through": _turn_summary(trials, accepted)}
        if args.audit_turn_follow_through
        else {}
    )
    write_json(
        args.report,
        {
            "domain": args.domain,
            "split": "train",
            "seeds": list(candidates),
            "repeat_fixture_manifest": str(args.repeat_fixture_manifest or ""),
            "repeat_groups": "recorded" if groups else None,
            "reference_audit": str(args.reference_audit or ""),
            "sample_every_ticks": args.sample_every_ticks,
            "bundle": str(args.bundle.resolve()),
            "carried_yaw_checkpoint": str(args.carried_yaw_checkpoint.resolve()),
            "slot_feasibility_checkpoint": str(args.slot_feasibility_checkpoint.resolve()),
            "staged_slots_checkpoint": str(args.staged_slots_checkpoint.resolve()),
            "thresholds": dict(
                held_min=HELD_MIN,
                empty_max=EMPTY_MAX,
                staged_min=STAGED_MIN,
                unstaged_max=UNSTAGED_MAX,
                min_pinch_height_mm=args.min_pinch_height_mm,
                fault_max_age_ticks=FAULT_MAX_AGE,
                early_loss_lead_ticks=EARLY_LOSS_ALIGN_TICKS,
                stage_gain_window_ticks=STAGE_GAIN_TICKS,
                turn_region_m=TURN_REGION_M,
            ),
            "episodes": trials,
            "counts": dict(
                completed=sum(trial["success"] for trial in trials),
                **_counts(audits),
            ),
            **periodic,
            **turn,
        },
        default=_report_scalar,
    )


if __name__ == "__main__":
    main()
