"""Compare the fixed B1 bundle with and without sensor-only slot rerouting."""

import argparse
import json
import math
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
from carried_yaw_pilot import load_adjustment
from native_held_release import _check_policy, write_json

from so101_diamond.learning import _load_act, _summary, seeds
from so101_diamond.macro_rollout import (
    STAGED_RELEASE_MIN_JAW_RAD,
    STAGED_RELEASE_MIN_PINCH_Z_M,
    _predict_macro_batch,
    _predict_macros,
    _predict_specialist,
    _PrimaryRedirectRefresh,
    _validate_staged_policy,
    decode_motion,
    evaluate_macro,
)
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import DESIRED_STAGING_SLOT, MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import (
    ASSEMBLY_RECOVERY_REJECTIONS,
    ASSEMBLY_RECOVERY_STALL_TICKS,
    ASSEMBLY_RECOVERY_TICK_LIMIT,
    SPECIALIST_RETRY_DELAY,
    STAGING_CENTERS,
    PlacementRouting,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

EXPLICIT_CADENCE = 6
STAGED_PROBABILITY_MIN = 0.75
ENTRY_PLAN_JAW_MAX_RAD = 0.25


def _slot_observation(observation, slot):
    return observation | {DESIRED_STAGING_SLOT: np.asarray(slot, dtype=np.int64)}


def _entry_plan_report(commands, limits, remaining, slot, measured_jaw, command_jaw):
    from held_carried_goal_yaw import MIN_UP_ALIGNMENT, STAGING_RADIUS_M

    checks = []
    jaw = command_jaw
    for prediction in commands[:2]:
        try:
            motion = decode_motion(prediction[:MOTION_OUTPUT_SIZE], limits, remaining, spatial=True)
        except ValueError as error:
            checks.append({"valid": False, "decode_error": str(error)})
            continue
        if isinstance(motion, PoseMove):
            jaw = motion.gripper
        distance = float(np.linalg.norm(motion.position[:2] - STAGING_CENTERS[slot]))
        alignment = float(motion.frame[2, 2])
        checks.append(
            {
                "kind": type(motion).__name__,
                "xy_error_mm": distance * 1_000,
                "position_z_m": float(motion.position[2]),
                "up_alignment": alignment,
                "jaw_rad": float(jaw) if np.isfinite(jaw) else None,
                "valid": bool(
                    distance <= STAGING_RADIUS_M
                    and alignment >= MIN_UP_ALIGNMENT
                    and np.isfinite(jaw)
                    and jaw <= ENTRY_PLAN_JAW_MAX_RAD
                ),
            }
        )
    start_closed = all(
        np.isfinite(jaw) and jaw <= ENTRY_PLAN_JAW_MAX_RAD for jaw in (measured_jaw, command_jaw)
    )
    return {
        "accepted": start_closed and len(checks) == 2 and all(check["valid"] for check in checks),
        "start_measured_jaw_rad": measured_jaw if np.isfinite(measured_jaw) else None,
        "start_command_jaw_rad": command_jaw if np.isfinite(command_jaw) else None,
        "start_closed": start_closed,
        "commands": checks,
    }


def _q_slot_report(commands, limits, remaining, measured_jaw, command_jaw, eligible_slots):
    if commands is None:
        return {"status": "q_plan_unavailable"}
    reports = {
        slot: _entry_plan_report(commands, limits, remaining, slot, measured_jaw, command_jaw)
        for slot in range(CUBE_COUNT)
    }
    matches = [slot for slot, report in reports.items() if report["accepted"]]
    if len(matches) != 1:
        return {
            "status": "q_goal_not_unique",
            "matching_slots": matches,
            "q_plans_by_slot": reports,
        }
    slot = matches[0]
    return {
        "status": "supported" if slot in eligible_slots else "q_goal_not_eligible",
        "q_slot": slot,
        "q_plan": reports[slot],
    }


def _placement_sensor_clear(route, rollout, observations, primary):
    jaw = float(observations[0]["observation.state"][-1])
    if not jaw >= STAGED_RELEASE_MIN_JAW_RAD:
        return False
    pinch = rollout._read_pinch()
    if not route.release_clearance(pinch, jaw):
        return False
    _, poses = _predict_macro_batch(*primary, observations, 1, with_poses=True)
    return route.released(poses[0], pinch, jaw)


def _stable_staging_assignments(sim):
    from so101_diamond.expert import Expert
    from so101_diamond.held_placement_eval import _cube_contacts
    from so101_diamond.partial_demo import staged_assignments

    supported, touched = _cube_contacts(sim)
    return {
        slot: cube
        for slot, cube in staged_assignments(Expert(sim)).items()
        if sim.cubes[cube] in supported and sim.cubes[cube] not in touched
    }


def _placement_clear_audit(entry, staged, slot):
    held = entry["two_pad_cubes"]
    previous = entry["staged"]
    lost = [cell for cell, cube in previous.items() if staged.get(cell) != cube]
    return {
        "staged": staged,
        "intended_slot_strict_pose": staged.get(slot) == held[0] if len(held) == 1 else None,
        "retained_prior_staging": not lost if previous else None,
        "lost_prior_slots": sorted(lost),
    }


class AssemblyReroute:
    def __init__(self, factory, *, refresh_after_redirect=False):
        self.adjust = factory()
        self.decisions = []
        self.redirected_commands = 0
        self.changed_commands = 0
        self.carry_resets = 0
        self.last_redirect = None
        self.refresh_events = []
        self.refresh_after_motion = self._refresh_after_motion if refresh_after_redirect else None

    def observe_jaw(self, jaw):
        self.carry_resets += self.adjust.observe_jaw(jaw)

    def apply(self, prediction, joints, observe, limits, remaining, step):
        adjusted, reason, detail = self.adjust(prediction, joints, observe, limits, remaining)
        redirected = detail.get("rerouted", False) if detail is not None else False
        if detail is not None:
            if decision := detail.get("slot_feasibility"):
                self.decisions.append({"step": step, **decision})
        changed = reason == "applied" and adjusted.tobytes() != prediction.tobytes()
        self.redirected_commands += redirected
        if redirected and changed and self._start_explicit_carry(detail, step):
            self.last_redirect = None
            raise _PrimaryRedirectRefresh
        self.changed_commands += changed
        self.last_redirect = (step, self.carry_resets) if redirected and changed else None
        return adjusted

    def _start_explicit_carry(self, detail, step):
        return False

    def _refresh_after_motion(self, start_step, end_step, start_jaw, end_jaw, pending):
        if self.last_redirect != (start_step, self.carry_resets) or (
            max(start_jaw, end_jaw) >= STAGED_RELEASE_MIN_JAW_RAD
        ):
            return False
        self.refresh_events.append({"step": end_step, "discarded_queued_macros": pending})
        return True

    def report(self):
        return {
            "scored_carries": len(self.decisions),
            "locked_carries": sum(row["locked_slot"] is not None for row in self.decisions),
            "redirected_commands": self.redirected_commands,
            "changed_commands": self.changed_commands,
            "carry_resets": self.carry_resets,
            "redirect_refreshes": len(self.refresh_events),
            "discarded_queued_macros": sum(
                event["discarded_queued_macros"] for event in self.refresh_events
            ),
            "refresh_events": self.refresh_events,
            "decisions": self.decisions,
        }


class ExplicitSlotReroute(AssemblyReroute):
    def __init__(
        self,
        factory,
        actor,
        *,
        min_staged,
        refresh_after_redirect=False,
        yaw_estimator=None,
        audit_placement=False,
    ):
        super().__init__(factory, refresh_after_redirect=refresh_after_redirect)
        self.actor = actor
        self.min_staged = min_staged
        self.explicit_placement_route = PlacementRouting()
        self.carry = None
        self.activations = []
        self.actor_macro_start = None
        self.insufficient_staging = 0
        self.yaw_estimator = yaw_estimator
        self.yaw_adjustment = None
        self.audit_placement = audit_placement

    def _start_explicit_carry(self, detail, step):
        scores = detail.get("staged_probabilities", ())
        staged_count = sum(score >= STAGED_PROBABILITY_MIN for score in scores)
        if staged_count < self.min_staged:
            self.insufficient_staging += 1
            return False
        self._begin_carry(step, detail["locked_slot"], detail.get("q_slot"), scores, staged_count)
        return True

    def _begin_carry(self, step, slot, q_slot, scores, staged_count):
        if type(slot) is not int or not 0 <= slot < CUBE_COUNT:
            raise RuntimeError("The explicit actor requires a valid staging slot")
        self.carry = {
            "start_step": step,
            "goal_slot": slot,
            "q_slot": q_slot,
            "staged_probabilities": scores,
            "staged_count": staged_count,
            "actor_queries": 0,
            "actor_macro_attempts": 0,
            "discarded_q_macros": 0,
            "release_step": None,
            "end_step": None,
            "end_reason": None,
        }
        self.actor_macro_start = None
        self.yaw_adjustment = None
        self.explicit_placement_route.started_at = step
        self.activations.append(self.carry)

    def apply(self, prediction, joints, observe, limits, remaining, step):
        # After timeout, let Q continue the same carry until sensor-confirmed release.
        if self.carry is not None:
            return prediction
        return super().apply(prediction, joints, observe, limits, remaining, step)

    def record_discarded_primary(self, count):
        self.carry["discarded_q_macros"] = count

    def _finish(self, rollout, reason):
        self.explicit_placement_route.finish(rollout.steps, reason)
        self.carry["end_step"] = rollout.steps
        self.carry["end_reason"] = reason
        if self.actor_macro_start is not None:
            self.carry["actor_macro_attempts"] = rollout.macros - self.actor_macro_start
        if self.yaw_estimator is not None:
            self.carry["yaw_modified_commands"] = (
                self.yaw_adjustment.modified_commands if self.yaw_adjustment is not None else 0
            )

    def _check_carry_end(self, rollout, observations, primary):
        if self.carry is None:
            return
        route = self.explicit_placement_route
        if route.timed_out(rollout.steps):
            self._finish(rollout, "timeout")
        if _placement_sensor_clear(route, rollout, observations, primary):
            if route.started_at is not None:
                self._finish(rollout, "released")
                if entry := self.carry.get("physical_entry"):
                    self.carry["physical_at_clear"] = _placement_clear_audit(
                        entry, _stable_staging_assignments(rollout.sim), self.carry["goal_slot"]
                    )
            self.carry["release_step"] = rollout.steps
            self.carry = None

    def _carry_commands(self, rollout, observations, primary, *, commands=None):
        if self.carry is None or self.explicit_placement_route.started_at is None:
            return None
        observation = observations[0]
        if self.actor_macro_start is None:
            if commands is None:
                _validate_staged_policy(primary[0], self.actor[0], label="explicit slot")
            self.actor_macro_start = rollout.macros
            if self.audit_placement:
                pads = rollout.lift_score.pad_support(rollout.sim)
                self.carry["physical_entry"] = {
                    "staged": _stable_staging_assignments(rollout.sim),
                    "two_pad_cubes": np.flatnonzero(pads == 3).tolist(),
                }
            if self.yaw_estimator is not None:
                from held_carried_goal_yaw import FrozenGoalYaw

                heading, evidence = self.yaw_estimator(observation)
                self.carry["yaw_estimate"] = evidence
                if heading is not None:
                    self.yaw_adjustment = FrozenGoalYaw(heading, self.carry["goal_slot"])
        self.carry["actor_queries"] += 1
        rollout.adjust_primary = False
        rollout.explicit_prediction_adjustment = self.yaw_adjustment
        return _predict_specialist(
            rollout,
            [_slot_observation(observation, self.carry["goal_slot"])],
            self.actor,
            EXPLICIT_CADENCE,
            commands=commands,
        )

    def locked_carry(self, rollout, observations, primary):
        self._check_carry_end(rollout, observations, primary)
        return self._carry_commands(rollout, observations, primary)

    def finish_episode(self, rollout):
        route = self.explicit_placement_route
        if route.started_at is not None:
            self._finish(rollout, "timeout" if route.timed_out(rollout.steps) else "episode_end")

    def report(self):
        return super().report() | {
            "explicit_slot": {
                "activations": self.activations,
                "insufficient_staging": self.insufficient_staging,
                **({"yaw_enabled": True} if self.yaw_estimator is not None else {}),
                **({"physical_audit_enabled": True} if self.audit_placement else {}),
            }
        }


class FreshQYaw:
    def __init__(self, counts, staged_probabilities, estimator):
        self.counts = counts
        self.staged_probabilities = staged_probabilities
        self.estimator = estimator
        self.route = PlacementRouting()
        self.correction = None
        self.events = []
        self.used_counts = set()
        self.checks = Counter()
        self.first_by_status = {}

    def _record(self, status, step, **evidence):
        self.checks[status] += 1
        self.first_by_status.setdefault(status, {"step": step, **evidence})

    def consider(self, rollout, observation, primary_commands):
        if self.correction is not None or self.used_counts.issuperset(self.counts):
            return
        jaw = float(observation["observation.state"][-1])
        if not jaw <= ENTRY_PLAN_JAW_MAX_RAD:
            return
        q_plan = _q_slot_report(
            primary_commands,
            rollout.sim.limits,
            rollout.limit - rollout.steps,
            jaw,
            float(rollout.last_command[-1]),
            range(CUBE_COUNT),
        )
        if q_plan["status"] != "supported":
            self._record(q_plan["status"], rollout.steps, q_plan=q_plan)
            return
        scores = self.staged_probabilities(observation)
        staged = scores >= STAGED_PROBABILITY_MIN
        count = int(staged.sum())
        if not np.isfinite(scores).all() or not (scores[~staged] <= 0.25).all():
            self._record("staging_uncertain", rollout.steps)
            return
        if count not in self.counts or count in self.used_counts:
            return
        heading, optical = self.estimator(observation)
        self._record(optical["status"], rollout.steps, staged_count=count, optical=optical)
        if heading is None:
            return

        from held_carried_goal_yaw import FrozenGoalYaw

        slot = q_plan["q_slot"]
        self.correction = FrozenGoalYaw(heading, slot)
        self.route.started_at = rollout.steps
        self.used_counts.add(count)
        self.events.append(
            {
                "start_step": rollout.steps,
                "goal_slot": slot,
                "staged_count": count,
                "staged_probabilities": scores.tolist(),
                "q_plan": q_plan["q_plan"],
                "optical": optical,
            }
        )

    def finish(self, step, reason):
        if self.correction is None:
            return
        if self.route.timed_out(step):
            step = self.route.started_at + self.route.tick_limit
            reason = "timeout"
        self.route.finish(step, reason)
        self.events[-1].update(
            end_step=step, end_reason=reason, modified_commands=self.correction.modified_commands
        )
        self.correction = None

    def check_release(self, rollout, observation, estimate):
        if self.correction is None:
            return
        if self.route.timed_out(rollout.steps):
            self.finish(rollout.steps, "timeout")
            return
        jaw = float(observation["observation.state"][-1])
        if estimate is not None and jaw >= STAGED_RELEASE_MIN_JAW_RAD:
            if self.route.released(estimate, rollout._read_pinch(), jaw):
                self.finish(rollout.steps, "released")

    def apply(self, prediction, limits, remaining, step):
        # A command issued before the cap finishes with native controller timing.
        if self.route.timed_out(step):
            self.finish(step, "timeout")
        if self.correction is None:
            return prediction
        return self.correction(prediction, limits, remaining)

    def report(self):
        return {
            "staged_counts": self.counts,
            "checks": dict(self.checks),
            "first_by_status": self.first_by_status,
            "events": self.events,
        }


class FreshStageTwoReroute(ExplicitSlotReroute):
    def __init__(
        self,
        factory,
        actor,
        *,
        shadow,
        refresh_after_redirect,
        yaw_estimator=None,
        staged_counts=(2,),
        stage_three_unique_empty=False,
        audit_placement=False,
        guard_plan=False,
        try_alternates=False,
        keep_stage_zero_q_slot=False,
        q_yaw_counts=(),
        q_yaw_estimator=None,
    ):
        super().__init__(
            factory,
            actor,
            min_staged=0,
            refresh_after_redirect=refresh_after_redirect,
            yaw_estimator=yaw_estimator,
            audit_placement=audit_placement,
        )
        self.shadow = shadow
        self.staged_counts = staged_counts
        self.stage_three_unique_empty = stage_three_unique_empty
        self.guard_plan = guard_plan
        self.try_alternates = try_alternates
        self.keep_stage_zero_q_slot = keep_stage_zero_q_slot
        self.q_yaw = (
            FreshQYaw(q_yaw_counts, self.adjust.staged_probabilities, q_yaw_estimator)
            if q_yaw_counts
            else None
        )
        self.primary_selected = False
        self.checks = Counter()
        self.first_by_status = {}
        self.first_staged_hold = None
        self.first_eligible = None
        self.eligible_by_count = {}
        self.plan_checks = Counter()
        self.plan_slot_checks = Counter()
        self.q_goal_checks = Counter()
        self.first_q_goal_checks = {}
        self.rejected_plans = {}

    def _start_explicit_carry(self, detail, step):
        return False

    def locked_carry(self, rollout, observations, primary):
        self.primary_selected = False
        self._check_carry_end(rollout, observations, primary)
        return None

    def apply(self, prediction, joints, observe, limits, remaining, step):
        adjusted = super().apply(prediction, joints, observe, limits, remaining, step)
        if self.q_yaw is not None:
            return self.q_yaw.apply(adjusted, limits, remaining, step)
        return adjusted

    def _preview_plan(self, rollout, observation, primary, slot):
        _validate_staged_policy(primary[0], self.actor[0], label="explicit slot")
        chunk = _predict_macros(
            *self.actor, [_slot_observation(observation, slot)], EXPLICIT_CADENCE
        )
        report = _entry_plan_report(
            chunk[0],
            rollout.sim.limits,
            rollout.limit - rollout.steps,
            slot,
            float(observation["observation.state"][-1]),
            float(rollout.last_command[-1]),
        )
        return chunk, report

    def _select_entry_plan(self, rollout, observation, primary, event, *, allow_alternates=True):
        original = event["goal_slot"]
        ranked = event.get("eligible_slots", ()) if self.try_alternates and allow_alternates else ()
        slots = (original, *(slot for slot in ranked if slot != original))
        attempts = []
        for slot in slots:
            chunk, plan = self._preview_plan(rollout, observation, primary, slot)
            role = "original" if slot == original else "alternate"
            attempts.append({"slot": slot, "role": role, "plan": plan})
            if self.try_alternates:
                status = "accepted" if plan["accepted"] else "rejected"
                self.plan_slot_checks[f"{role}_{status}"] += 1
            if plan["accepted"]:
                return slot, chunk, attempts
        return None, None, attempts

    def _check_stage_zero_q_goal(self, rollout, observation, primary_commands, event):
        eligible_slots = event.get("eligible_slots", ())
        report = _q_slot_report(
            primary_commands,
            rollout.sim.limits,
            rollout.limit - rollout.steps,
            float(observation["observation.state"][-1]),
            float(rollout.last_command[-1]),
            eligible_slots,
        ) | {"ranked_goal_slot": event["goal_slot"], "eligible_slots": list(eligible_slots)}
        status = report["status"]
        self.q_goal_checks[status] += 1
        self.first_q_goal_checks.setdefault(status, {"step": rollout.steps, **report})
        return report

    def select_fresh_primary(
        self, rollout, observations, primary, *, primary_commands=None, primary_estimate=None
    ):
        self.primary_selected = True
        if self.q_yaw is not None and self.carry is None:
            self.q_yaw.check_release(rollout, observations[0], primary_estimate)
            self.q_yaw.consider(rollout, observations[0], primary_commands)
            if self.q_yaw.correction is not None:
                return None
        planned_chunk = None
        remaining = tuple(
            count for count in self.staged_counts if count not in self.eligible_by_count
        )
        if self.carry is None and remaining:
            rank_slots = self.try_alternates or (self.keep_stage_zero_q_slot and 0 in remaining)
            evidence = self.adjust.stage_two_target(
                observations[0],
                staged_counts=remaining,
                stage_three_unique_empty=self.stage_three_unique_empty,
                **({"rank_eligible_slots": True} if rank_slots else {}),
            )
            self.checks[evidence["status"]] += 1
            event = {"step": rollout.steps, **evidence}
            if "held_probability" in evidence:
                self.first_by_status.setdefault(evidence["status"], event)
            if self.first_staged_hold is None and evidence.get("held_probability", 0) >= 0.90:
                self.first_staged_hold = event
            if evidence["status"] == "eligible":
                scores = event["staged_probabilities"]
                count = sum(score >= STAGED_PROBABILITY_MIN for score in scores)
                plan = None
                selection = {}
                q_slot = None
                keep_q_goal = self.keep_stage_zero_q_slot and count == 0
                if keep_q_goal:
                    q_report = self._check_stage_zero_q_goal(
                        rollout, observations[0], primary_commands, event
                    )
                    if q_report["status"] != "supported":
                        return None
                    q_slot = q_report["q_slot"]
                    selection["stage_zero_q_goal"] = q_report
                    event = event | {"goal_slot": q_slot, "goal_selection": "stage_zero_q_slot"}
                if self.guard_plan:
                    goal, planned_chunk, attempts = self._select_entry_plan(
                        rollout, observations[0], primary, event, allow_alternates=not keep_q_goal
                    )
                    accepted = goal is not None
                    status = "accepted" if accepted else "rejected"
                    self.plan_checks[status] += 1
                    if self.try_alternates:
                        selection["entry_plan_selection"] = {
                            "original_slot": event["goal_slot"],
                            "attempts": attempts,
                            "accepted_slot": goal,
                        }
                    if not accepted:
                        details = {"plan": attempts[0]["plan"], **selection}
                        self.rejected_plans.setdefault(count, event | details)
                        return None
                    plan = attempts[-1]["plan"]
                    if goal != event["goal_slot"]:
                        event = event | {"goal_slot": goal}
                self.eligible_by_count[count] = event
                if self.first_eligible is None:
                    self.first_eligible = event
                if not self.shadow:
                    self._begin_carry(rollout.steps, event["goal_slot"], q_slot, scores, count)
                    if "goal_selection" in event:
                        self.carry["goal_selection"] = event["goal_selection"]
                    if plan is not None:
                        self.carry["entry_plan"] = plan
                        self.carry.update(selection)
        return self._carry_commands(rollout, observations, primary, commands=planned_chunk)

    def after_route(self, rollout):
        if self.explicit_placement_route.started_at is not None and not self.primary_selected:
            self._finish(rollout, "preempted")
        if self.q_yaw is not None and not self.primary_selected:
            self.q_yaw.finish(rollout.steps, "preempted")

    def finish_episode(self, rollout):
        super().finish_episode(rollout)
        if self.q_yaw is not None:
            self.q_yaw.finish(rollout.steps, "episode_end")

    def report(self):
        return super().report() | {
            **({"fresh_q_yaw": self.q_yaw.report()} if self.q_yaw is not None else {}),
            "fresh_stage_two": {
                "shadow": self.shadow,
                "checks": dict(self.checks),
                "first_by_status": self.first_by_status,
                "first_staged_hold": self.first_staged_hold,
                "first_eligible": self.first_eligible,
                **(
                    {"first_eligible_by_staged_count": self.eligible_by_count}
                    if self.staged_counts != (2,)
                    else {}
                ),
                **(
                    {"plan_checks": dict(self.plan_checks), "rejected_plans": self.rejected_plans}
                    if self.guard_plan
                    else {}
                ),
                **(
                    {"plan_slot_checks": dict(self.plan_slot_checks)} if self.try_alternates else {}
                ),
                **(
                    {
                        "stage_zero_q_goal_checks": dict(self.q_goal_checks),
                        "first_stage_zero_q_goal_checks": self.first_q_goal_checks,
                    }
                    if self.keep_stage_zero_q_slot
                    else {}
                ),
            },
        }


def _reroute_counts(episodes):
    rerouting = [row["slot_reroute"] for row in episodes]
    explicit = [row["explicit_slot"] for row in rerouting if "explicit_slot" in row]
    actor_report = {}
    if explicit:
        events = [event for row in explicit for event in row["activations"]]
        actor_report = {
            "explicit_activations": len(events),
            "episodes_with_explicit_activation": sum(bool(row["activations"]) for row in explicit),
            "explicit_releases": sum(event["end_reason"] == "released" for event in events),
            "explicit_timeouts": sum(event["end_reason"] == "timeout" for event in events),
            "explicit_actor_macro_attempts": sum(event["actor_macro_attempts"] for event in events),
            "explicit_discarded_q_macros": sum(event["discarded_q_macros"] for event in events),
            "explicit_rejected_staging": sum(row["insufficient_staging"] for row in explicit),
        }
        if any(row.get("yaw_enabled") for row in explicit):
            actor_report["explicit_yaw_modified_commands"] = sum(
                event.get("yaw_modified_commands", 0) for event in events
            )
        if any(row.get("physical_audit_enabled") for row in explicit):
            audits = [
                event["physical_at_clear"] for event in events if "physical_at_clear" in event
            ]
            actor_report.update(
                explicit_audited_clears=len(audits),
                explicit_unique_held_audited_clears=sum(
                    audit["intended_slot_strict_pose"] is not None for audit in audits
                ),
                explicit_intended_strict_clears=sum(
                    audit["intended_slot_strict_pose"] is True for audit in audits
                ),
                explicit_prior_slots_retained_clears=sum(
                    audit["retained_prior_staging"] is True for audit in audits
                ),
            )
    fresh = [row["fresh_stage_two"] for row in rerouting if "fresh_stage_two" in row]
    if fresh:
        actor_report.update(
            fresh_stage_two_eligible_episodes=sum(
                row["first_eligible"] is not None for row in fresh
            ),
            fresh_stage_two_queries=sum(sum(row["checks"].values()) for row in fresh),
            fresh_stage_two_preemptions=sum(
                event["end_reason"] == "preempted"
                for row in explicit
                for event in row["activations"]
            ),
        )
        if any("plan_checks" in row for row in fresh):
            actor_report["fresh_plan_rejections"] = sum(
                row["plan_checks"].get("rejected", 0) for row in fresh
            )
        if any("plan_slot_checks" in row for row in fresh):
            alternates = [row.get("plan_slot_checks", {}) for row in fresh]
            actor_report.update(
                fresh_plan_alternate_attempts=sum(
                    counts.get("alternate_accepted", 0) + counts.get("alternate_rejected", 0)
                    for counts in alternates
                ),
                fresh_plan_alternate_accepts=sum(
                    counts.get("alternate_accepted", 0) for counts in alternates
                ),
            )
        if any("stage_zero_q_goal_checks" in row for row in fresh):
            q_goals = [row.get("stage_zero_q_goal_checks", {}) for row in fresh]
            actor_report.update(
                fresh_stage_zero_q_goal_checks=sum(sum(counts.values()) for counts in q_goals),
                fresh_stage_zero_q_goal_rejections=sum(
                    sum(count for status, count in counts.items() if status != "supported")
                    for counts in q_goals
                ),
            )
    q_yaw = [row["fresh_q_yaw"] for row in rerouting if "fresh_q_yaw" in row]
    if q_yaw:
        events = [event for row in q_yaw for event in row["events"]]
        actor_report.update(
            fresh_q_yaw_activations=len(events),
            fresh_q_yaw_activated_episodes=sum(bool(row["events"]) for row in q_yaw),
            fresh_q_yaw_modified_commands=sum(event["modified_commands"] for event in events),
            fresh_q_yaw_releases=sum(event["end_reason"] == "released" for event in events),
            fresh_q_yaw_timeouts=sum(event["end_reason"] == "timeout" for event in events),
            fresh_q_yaw_preemptions=sum(event["end_reason"] == "preempted" for event in events),
        )
    return {
        "episodes_with_lock": sum(row["locked_carries"] > 0 for row in rerouting),
        "episodes_with_redirect": sum(row["redirected_commands"] > 0 for row in rerouting),
        "episodes_with_refresh": sum(row.get("redirect_refreshes", 0) > 0 for row in rerouting),
        "redirect_refreshes": sum(row.get("redirect_refreshes", 0) for row in rerouting),
        "discarded_queued_macros": sum(row.get("discarded_queued_macros", 0) for row in rerouting),
        **actor_report,
        **{
            key: sum(row[key] for row in rerouting)
            for key in (
                "scored_carries",
                "locked_carries",
                "redirected_commands",
                "changed_commands",
                "carry_resets",
            )
        },
    }


def _validate_coverage(report, domain, expected):
    if (
        report["objective"] != "assembly"
        or report["domain"] != domain
        or [row["seed"] for row in report["episodes"]] != list(expected)
    ):
        raise ValueError(f"Missing or mismatched strict assembly outcomes for {domain}")


def _candidate_counts(report, domain, expected):
    _validate_coverage(report, domain, expected)
    rows = report["episodes"]
    if any(
        row["domain"] != domain or row["group"] != FACE_NAMES[index % len(FACE_NAMES)]
        for index, row in enumerate(rows)
    ):
        raise ValueError(f"Candidate coverage disagrees with the requested {domain} conditions")
    successes = sum(row["success"] for row in rows)
    return {
        "episodes": len(rows),
        "candidate_successes": successes,
        "candidate_successes_by_3600": successes,
        "candidate_successes_after_3600": 0,
        "candidate_reached_four_stages": sum(
            row["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for row in rows
        ),
        **_reroute_counts(rows),
    }


def paired_counts(baseline, candidate, domain, expected):
    for report in (baseline, candidate):
        _validate_coverage(report, domain, expected)
    pairs = list(zip(baseline["episodes"], candidate["episodes"], strict=True))
    conditions = ("domain", "seed", "group", "arm_profile")
    if any(
        first["domain"] != domain or any(first[key] != second[key] for key in conditions)
        for first, second in pairs
    ):
        raise ValueError(f"Unpaired initial conditions in {domain}")
    return {
        "episodes": len(pairs),
        "baseline_successes": sum(a["success"] for a, _ in pairs),
        "candidate_successes": sum(b["success"] for _, b in pairs),
        "gains": sum(b["success"] and not a["success"] for a, b in pairs),
        "losses": sum(a["success"] and not b["success"] for a, b in pairs),
        "baseline_reached_four_stages": sum(
            a["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for a, _ in pairs
        ),
        "candidate_reached_four_stages": sum(
            b["peak_cubes_in_staging_tolerance"] == CUBE_COUNT for _, b in pairs
        ),
        **_reroute_counts(candidate["episodes"]),
    }


def _baseline_slice(path, split, domain, expected, primary, b1):
    report = json.loads(path.read_text())
    settings = {key: value for key, value in b1.items() if key != "batch_size"}
    settings.update(
        checkpoint=primary,
        domain=domain,
        max_steps=3600,
        split=split,
        staged_release_min_jaw_rad=STAGED_RELEASE_MIN_JAW_RAD,
        staged_release_min_pinch_z_m=STAGED_RELEASE_MIN_PINCH_Z_M,
    )
    auxiliaries = {"seed_offset", "shards", "episodes", "overall", "groups", "arm_profiles"}
    if set(report) - settings.keys() - auxiliaries or any(
        report.get(key) != value for key, value in settings.items()
    ):
        raise ValueError(f"Expected a strict, unmodified B1 {split} baseline in {path}")
    original = report["episodes"]
    recorded = seeds(split, report["seed_offset"], len(original))
    if [row["seed"] for row in original] != list(recorded) or any(
        row["domain"] != domain
        or row["group"] != FACE_NAMES[i % len(FACE_NAMES)]
        or type(row["success"]) is not bool
        or type(row["peak_cubes_in_staging_tolerance"]) is not int
        or not isinstance(row["arm_profile"], str)
        for i, row in enumerate(original)
    ):
        raise ValueError(f"Invalid seed coverage or episode conditions in {path}")
    if (
        expected.start not in recorded
        or expected.stop > recorded.stop
        or (expected.start - recorded.start) % len(FACE_NAMES)
    ):
        raise ValueError(
            f"Baseline does not cover the requested aligned mixed-group slice in {path}"
        )
    rows = original[expected.start - recorded.start : expected.stop - recorded.start]

    def summarize(episodes):
        return _summary(sum(row["success"] for row in episodes), len(episodes))

    if report["overall"] != summarize(original):
        raise ValueError(f"Baseline summary disagrees with its episode outcomes in {path}")
    report.pop("shards", None)
    return {
        **report,
        "episodes": rows,
        "overall": summarize(rows),
        "groups": {
            key: summarize(group_rows)
            for key in FACE_NAMES
            if (group_rows := [row for row in rows if row["group"] == key])
        },
        "arm_profiles": {
            key: summarize([row for row in rows if row["arm_profile"] == key])
            for key in sorted({row["arm_profile"] for row in rows})
        },
        "seed_offset": expected.start - seeds(split, 0, 1).start,
        "source_baseline": str(path.resolve()),
    }


def evaluate(args):
    bundle = args.bundle.resolve()
    primary = str(bundle / "q")
    refresh = getattr(args, "refresh_after_redirect", False)
    candidate_only = getattr(args, "candidate_only", False)
    recovery_cadence = getattr(args, "assembly_recovery_cadence", None)
    recovery_ticks = getattr(args, "assembly_recovery_ticks", None)
    if any(value is not None and value < 1 for value in (recovery_cadence, recovery_ticks)):
        raise ValueError("Assembly recovery cadence and tick limit must be positive")
    if candidate_only and args.baseline_dir is not None:
        raise ValueError("Candidate-only and cached stock baseline reports are mutually exclusive")
    explicit_path = getattr(args, "explicit_slot_checkpoint", None)
    explicit_min_staged = getattr(args, "explicit_min_staged", 0)
    fresh = getattr(args, "fresh_stage_two", False)
    shadow = getattr(args, "fresh_stage_two_shadow", False)
    requested_staged_counts = getattr(args, "fresh_staged_counts", None)
    staged_counts = tuple(sorted(set(requested_staged_counts or (2,))))
    stage_three_unique_empty = getattr(args, "fresh_stage_three_unique_empty", False)
    audit_placement = getattr(args, "audit_explicit_placement", False)
    guard_plan = getattr(args, "fresh_plan_guard", False)
    try_alternates = getattr(args, "fresh_plan_try_alternates", False)
    keep_stage_zero_q_slot = getattr(args, "fresh_stage_zero_keep_q_slot", False)
    q_yaw_counts = tuple(sorted(set(getattr(args, "fresh_q_yaw_staged_counts", None) or ())))
    fresh_height = getattr(args, "fresh_stage_two_min_height_m", 0.055)
    fresh_feasibility = getattr(args, "fresh_stage_two_min_feasibility", 0.75)
    yaw_path = getattr(args, "explicit_yaw_checkpoint", None)
    if fresh and explicit_path is None:
        raise ValueError("Fresh stage two requires the explicit-slot checkpoint")
    if guard_plan and not fresh:
        raise ValueError("The fresh plan guard requires active --fresh-stage-two mode")
    if try_alternates and not guard_plan:
        raise ValueError("Trying alternate slots requires --fresh-plan-guard")
    if keep_stage_zero_q_slot and (not (fresh and guard_plan) or 0 not in staged_counts):
        raise ValueError("Keeping the first Q slot requires active guarded stage zero")
    if q_yaw_counts and fresh and set(q_yaw_counts) & set(staged_counts):
        raise ValueError("Q yaw and fresh explicit ACT must use disjoint staged counts")
    if q_yaw_counts and explicit_path is not None and not (fresh or shadow):
        raise ValueError("Q yaw can coexist with fresh explicit ACT on other staged counts")
    if requested_staged_counts is not None and not (fresh or shadow):
        raise ValueError("Fresh staged counts require fresh active or shadow mode")
    if stage_three_unique_empty and (not (fresh or shadow) or 3 not in staged_counts):
        raise ValueError("Unique-empty fallback requires fresh mode with three staged cubes")
    if audit_placement and (explicit_path is None or shadow):
        raise ValueError("Placement outcome audit requires an active explicit-slot actor")
    if yaw_path is not None and (explicit_path is None or shadow):
        raise ValueError("Explicit yaw requires an active explicit-slot actor")
    if not math.isfinite(fresh_height) or fresh_height < 0 or not 0 <= fresh_feasibility <= 1:
        raise ValueError("Expected a finite nonnegative height and a feasibility probability")
    explicit_actor = None
    if explicit_path is not None and not shadow:
        explicit_actor = _load_act(str(explicit_path), args.device)[:2]
        _check_policy(explicit_actor[0], EXPLICIT_CADENCE)
        if not getattr(explicit_actor[0].config, "use_desired_staging_slot", False):
            raise ValueError("Explicit-slot checkpoint must accept a desired staging slot")
    b1 = {
        "batch_size": 1,
        "objective": "assembly",
        "motions_per_query": 6,
        "staged_checkpoint": str(bundle / "compression"),
        "staged_motions_per_query": 3,
        "staged_yaw_tolerance_deg": 30,
        "staged_release_gate": "required",
        "recover_gripper": True,
        "recover_upward_line": True,
        "assembly_recovery_checkpoint": str(bundle / "recovery"),
        "assembly_recovery_motions_per_query": recovery_cadence or 3,
        "assembly_recovery_before_first_stage": True,
        "late_assembly_checkpoint": str(bundle / "final-correction"),
        "late_assembly_motions_per_query": 3,
    }
    if recovery_ticks is not None:
        b1["assembly_recovery_ticks"] = recovery_ticks
    offsets = {"grid": args.grid_offset, "continuous": args.continuous_offset}
    domains = PLACEMENT_DOMAINS if args.domain == "both" else (args.domain,)
    requests = {
        domain: seeds(args.split, offsets[domain], args.episodes_per_domain) for domain in domains
    }
    baselines = {}
    if args.baseline_dir is not None:
        baselines = {
            domain: _baseline_slice(
                args.baseline_dir / f"{domain}-baseline.json",
                args.split,
                domain,
                requested,
                primary,
                b1,
            )
            for domain, requested in requests.items()
        }
    factory, metadata = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=args.compensate_carried_center,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
        trace_staging=explicit_actor is not None and not fresh,
        stage_two_height_m=fresh_height if fresh or shadow else None,
        stage_two_feasibility=fresh_feasibility,
        inspect_staged_count=bool(q_yaw_counts),
    )
    yaw_estimator = None
    q_yaw_estimator = None
    if yaw_path is not None or q_yaw_counts:
        from held_carried_goal_yaw import load_estimator

        if q_yaw_counts:
            q_yaw_estimator = load_estimator(args.carried_yaw_checkpoint, args.device)
        if yaw_path is not None:
            if q_yaw_counts and yaw_path.resolve() == args.carried_yaw_checkpoint.resolve():
                yaw_estimator = q_yaw_estimator
            else:
                yaw_estimator = load_estimator(yaw_path, args.device)
    explicit_settings = {}
    if recovery_cadence is not None or recovery_ticks is not None:
        explicit_settings["assembly_recovery_scope"] = {
            "stall_scope": "before_first_rgb_staged_slot",
            "stall_ticks": ASSEMBLY_RECOVERY_STALL_TICKS,
            "rejection_scope": "until_compression_or_all_slots_estimated_staged",
            "consecutive_controller_rejections": ASSEMBLY_RECOVERY_REJECTIONS,
            "retry_delay_ticks": SPECIALIST_RETRY_DELAY,
            "tick_limit": recovery_ticks or ASSEMBLY_RECOVERY_TICK_LIMIT,
            "timeout_check": "each_servo_tick",
        }
    if fresh or shadow or q_yaw_counts:
        adjustment_factory = partial(
            FreshStageTwoReroute,
            factory,
            explicit_actor,
            shadow=shadow,
            refresh_after_redirect=refresh,
            yaw_estimator=yaw_estimator,
            staged_counts=staged_counts if fresh or shadow else (),
            stage_three_unique_empty=stage_three_unique_empty,
            audit_placement=audit_placement,
            guard_plan=guard_plan,
            try_alternates=try_alternates,
            keep_stage_zero_q_slot=keep_stage_zero_q_slot,
            q_yaw_counts=q_yaw_counts,
            q_yaw_estimator=q_yaw_estimator,
        )
        if fresh or shadow:
            explicit_settings.update(
                fresh_stage_two_mode="shadow" if shadow else "active",
                fresh_stage_two_min_height_m=fresh_height,
                fresh_stage_two_min_feasibility=fresh_feasibility,
                fresh_stage_two_min_empty_probability=0.75,
                fresh_stage_two_min_blue_up=0.70,
            )
        if requested_staged_counts is not None:
            explicit_settings["fresh_staged_counts"] = staged_counts
        if stage_three_unique_empty:
            explicit_settings["fresh_stage_three_unique_empty"] = True
        if guard_plan:
            explicit_settings["fresh_plan_guard"] = True
        if try_alternates:
            explicit_settings["fresh_plan_try_alternates"] = True
        if keep_stage_zero_q_slot:
            explicit_settings["fresh_stage_zero_keep_q_slot"] = True
        if q_yaw_counts:
            explicit_settings.update(
                fresh_q_yaw_staged_counts=q_yaw_counts,
                fresh_q_yaw_timeout_ticks=PlacementRouting.tick_limit,
                fresh_q_yaw_timeout_mode="no_new_correction_at_limit",
            )
    elif explicit_actor is not None:
        adjustment_factory = partial(
            ExplicitSlotReroute,
            factory,
            explicit_actor,
            min_staged=explicit_min_staged,
            refresh_after_redirect=refresh,
            yaw_estimator=yaw_estimator,
            audit_placement=audit_placement,
        )
        explicit_settings.update(explicit_min_staged=explicit_min_staged)
    else:
        adjustment_factory = partial(AssemblyReroute, factory, refresh_after_redirect=refresh)
    if explicit_actor is not None:
        explicit_settings.update(
            explicit_slot_checkpoint=str(explicit_path),
            explicit_staged_probability_min=STAGED_PROBABILITY_MIN,
            explicit_motions_per_query=EXPLICIT_CADENCE,
            explicit_timeout_ticks=PlacementRouting.tick_limit,
        )
    if yaw_path is not None:
        explicit_settings["explicit_yaw_checkpoint"] = str(yaw_path)
    if audit_placement:
        explicit_settings["audit_explicit_placement"] = "simulation_only"
    counts, reports = {}, {}
    for domain, requested in requests.items():
        baseline = baselines.get(domain)
        if baseline is None and not candidate_only:
            baseline = evaluate_macro(
                primary, args.device, "mixed", requested, 3600, domain=domain, **b1
            )
        candidate = evaluate_macro(
            primary,
            args.device,
            "mixed",
            requested,
            3600,
            domain=domain,
            primary_adjustment_factory=adjustment_factory,
            **b1,
        )
        if baseline is None:
            counts[domain] = _candidate_counts(candidate, domain, requested)
            reports[domain] = {"candidate": candidate}
        else:
            counts[domain] = paired_counts(baseline, candidate, domain, requested)
            reports[domain] = {"baseline": baseline, "candidate": candidate}
    overall = {key: sum(counts[domain][key] for domain in domains) for key in counts[domains[0]]}
    return {
        "objective": "assembly",
        "split": args.split,
        "seed_offsets": {domain: offsets[domain] for domain in domains},
        "settings": {
            "primary": primary,
            "group": "mixed",
            "max_steps": 3600,
            **b1,
            **({"candidate_only": True} if candidate_only else {}),
            "carried_yaw_checkpoint": str(args.carried_yaw_checkpoint),
            "compensate_carried_center": args.compensate_carried_center,
            "reroute_only": True,
            "refresh_after_redirect": refresh,
            "reroute_reset_jaw_rad": STAGED_RELEASE_MIN_JAW_RAD,
            **metadata,
            **explicit_settings,
        },
        "domains": counts,
        "overall": overall,
        "reports": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="directory containing the four fixed B1 actors")
    parser.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    parser.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--assembly-recovery-cadence",
        type=int,
        help="motions per query of the assembly-recovery actor (default: 3)",
    )
    parser.add_argument(
        "--assembly-recovery-ticks",
        type=int,
        help="maximum servo ticks per assembly-recovery intervention (default: 800)",
    )
    parser.add_argument(
        "--explicit-slot-checkpoint",
        type=Path,
        help="Replace a changed slot redirect with a goal-conditioned ACT carry",
    )
    parser.add_argument(
        "--explicit-min-staged",
        type=int,
        choices=range(CUBE_COUNT),
        default=0,
        help="Minimum RGB-confirmed staged cubes to replace the legacy redirect",
    )
    parser.add_argument(
        "--explicit-yaw-checkpoint",
        type=Path,
        help="Freeze one RGB carried heading at the start of each explicit ACT carry",
    )
    stage_two = parser.add_mutually_exclusive_group()
    stage_two.add_argument(
        "--fresh-stage-two",
        action="store_true",
        help="Select one ACT staging target on a fresh two-staged-cube hold",
    )
    stage_two.add_argument(
        "--fresh-stage-two-shadow",
        action="store_true",
        help="Log fresh stage-two eligibility without changing incumbent actions",
    )
    parser.add_argument(
        "--fresh-staged-counts",
        type=int,
        choices=range(CUBE_COUNT),
        nargs="+",
        help="Allow one fresh carry per specified number of staged cubes (default: 2)",
    )
    parser.add_argument(
        "--fresh-stage-three-unique-empty",
        action="store_true",
        help="Use the sole confidently empty slot at count three when feasibility abstains",
    )
    parser.add_argument(
        "--audit-explicit-placement",
        action="store_true",
        help="Log physical slot pose and prior staging retention at specialist clear",
    )
    parser.add_argument(
        "--fresh-plan-guard",
        action="store_true",
        help="Require the first two raw ACT commands to approach the goal upright and closed",
    )
    parser.add_argument(
        "--fresh-plan-try-alternates",
        action="store_true",
        help="Try another eligible slot if the original plan fails the fresh plan guard",
    )
    parser.add_argument(
        "--fresh-stage-zero-keep-q-slot",
        action="store_true",
        help="At guarded count zero, require the first ACT carry to keep Q's supported target",
    )
    parser.add_argument(
        "--fresh-q-yaw-staged-counts",
        type=int,
        nargs="+",
        choices=(0, 3),
        help="Apply frozen optical yaw to one native Q carry at each selected staged count",
    )
    parser.add_argument(
        "--fresh-stage-two-min-height-m",
        type=float,
        default=0.055,
        help="Minimum RGB-estimated carried-cube center height (metres)",
    )
    parser.add_argument(
        "--fresh-stage-two-min-feasibility",
        type=float,
        default=0.75,
        help="Minimum learned feasibility probability for a confidently empty slot",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--refresh-after-redirect",
        action="store_true",
        help="query fresh RGB and joints after a completed redirect while the same grasp is closed",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="evaluate only the candidate using validated existing domain baseline reports",
    )
    parser.add_argument("--domain", choices=("both", *PLACEMENT_DOMAINS), default="both")
    parser.add_argument("--candidate-only", action="store_true", help="Skip the stock B1 rollout")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--grid-offset", type=int, default=35000)
    parser.add_argument("--continuous-offset", type=int, default=36000)
    parser.add_argument("--episodes-per-domain", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--compensate-carried-center", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    if args.explicit_min_staged and args.explicit_slot_checkpoint is None:
        parser.error("--explicit-min-staged requires --explicit-slot-checkpoint")
    if args.explicit_min_staged and (args.fresh_stage_two or args.fresh_stage_two_shadow):
        parser.error("Fresh stage-two mode always requires exactly two staged cubes")
    for offset in (args.grid_offset, args.continuous_offset):
        try:
            seeds(args.split, offset, args.episodes_per_domain)
        except ValueError as error:
            parser.error(str(error))
    report = evaluate(args)
    write_json(args.report, report)
    print(json.dumps(report["overall"]), flush=True)


if __name__ == "__main__":
    main()
