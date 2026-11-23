"""Compare two raw ACT policies from the same exact, clear post-PLACE frames."""

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_midpoint import CADENCE
from native_held_release import _check_policy, write_json
from probe_held_query import (
    BLUE_UP_MIN,
    CONTROL_RECEIPT_ENCODING,
    HELD_PLACEMENT_LIMIT,
    HELD_SEARCH_LIMIT,
    ControlDigest,
    HeldCapture,
)
from probe_native_seating_repair import _cohort, _frames, _repair_context, _replay_frame

from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE, Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore, _staging_disturbed
from so101_diamond.joint_history import JOINT_HISTORY, JointHistory
from so101_diamond.learning import _load_act
from so101_diamond.macro_rollout import (
    LIFT_HOLD_STEPS,
    LIFT_Z_M,
    _MacroRollout,
    _predict_macros,
    _validate_staged_policy,
    decode_motion,
)
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import DESIRED_STAGING_SLOT, MOTION_HISTORY, MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import SPECIALIST_HOLD_RADIUS_M, STAGING_CENTERS
from so101_diamond.recovery import _integration, _loose_rejection, _restore, _snapshot
from so101_diamond.repair_pickup_cue import (
    PICKUP_CLOSED_JAW_RAD,
    REPAIR_PICKUP_CUE,
    load_pickup_observer,
    pickup_selected,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import ANGLE_TOLERANCE, HOLD_STEPS, DiamondSim

LIMIT = 320
NEXT_SLOT_LIMIT = 480
MAX_QUERIES_WITHOUT_TICKS = 32
STAGED_COUNTS = {"stage-one": 1, "stage-two": 2, "next-slot": 3}
SEAT_ORDINALS = {1: "first", 2: "second", 3: "third"}
AUDIT_QUERY_MACROS = 3
AUDIT_APPROACH_CUBE_Z_M = 0.045
AUDIT_APPROACH_TOOL_UP = 0.90


class _RepairRollout(_MacroRollout):
    step_observer = None

    def __init__(
        self, sim, row, config, cube, slot, staged, limit=LIMIT, target_name="released_cube"
    ):
        super().__init__(
            sim,
            row["seed"],
            row["group"],
            limit,
            config.use_joint_history,
            "raw-seating-repair",
            config.use_motion_history,
            spatial=True,
            recover_gripper=True,
            recover_upward_line=True,
            learned_query_boundaries=config.use_learned_query_boundaries,
        )
        self.target_cubes = cube if isinstance(cube, tuple) else (cube,)
        probe = Expert(sim)
        self.scores = tuple(_PlacementScore(probe, body, staged) for body in self.target_cubes)
        self.intended_slot = slot
        self.target_name = target_name
        self.first_lift_cubes = []
        self.target_lift_tick = None
        self.first_strict_hold_tick = self.repair_tick = self.disturb_tick = None
        self.first_measured_close_tick = None
        self.first_new_hold_tick = None
        self.first_new_seats = []

    def _step_success(self, assembly_succeeded):
        if self.first_measured_close_tick is None and self.sim.state[-1] <= PICKUP_CLOSED_JAW_RAD:
            self.first_measured_close_tick = self.steps
        first_lift = self.first_physics_lift_step is None
        super()._step_success(assembly_succeeded)
        if first_lift and self.first_physics_lift_step is not None:
            self.first_lift_cubes = np.flatnonzero(self.lift_score.lifted).tolist()
        if self.target_lift_tick is None and any(
            self.lift_score.lifted[c] for c in self.target_cubes
        ):
            self.target_lift_tick = self.steps
        held = [score for score in self.scores if score.observe()]
        if self.disturb_tick is None and any(score.disturbed for score in self.scores):
            self.disturb_tick = self.steps
        if held and self.first_new_hold_tick is None:
            self.first_new_hold_tick = self.steps
            self.first_new_seats = [{"body": score.cube, "slot": score.slot} for score in held]
        matches = [
            score
            for score in held
            if self.intended_slot is None or score.slot == self.intended_slot
        ]
        if matches:
            if self.first_strict_hold_tick is None:
                self.first_strict_hold_tick = self.steps
            if self.repair_tick is None and any(
                self.lift_score.lifted[score.cube] for score in matches
            ):
                self.repair_tick = self.steps
        if self.step_observer is not None:
            self.step_observer(self)
        # Physics is diagnostic. The actuator policy keeps its full fixed budget.
        return False

    def report(self, reason):
        first = self.first_lift_cubes
        identity = "ambiguous" if first else "none"
        if len(first) == 1:
            identity = self.target_name if first[0] in self.target_cubes else "other_cube"
        report = {
            "termination": reason,
            "ticks": self.steps,
            "queries": self.queries,
            "controller_failures": self.controller_failures,
            "gripper_recoveries": self.gripper_recoveries,
            "line_recovery_attempts": self.line_recovery_attempts,
            "first_two_pad_lift_tick": self.first_physics_lift_step,
            "first_measured_close_tick": self.first_measured_close_tick,
            "first_lift_cubes": first,
            "first_lift_identity": identity,
            f"{self.target_name}_lift_tick": self.target_lift_tick,
            "first_strict_intended_slot_hold_tick": self.first_strict_hold_tick,
            "same_cube_repair_tick": self.repair_tick,
            "prior_staging_disturbed_tick": self.disturb_tick,
            "prior_staging_retained_to_horizon": self.disturb_tick is None,
        }
        if len(self.target_cubes) > 1 or self.target_name == "held_cube":
            succeeds = any(
                self.intended_slot is None or seat["slot"] == self.intended_slot
                for seat in self.first_new_seats
            )
            report.update(
                first_new_slot_hold_tick=self.first_new_hold_tick,
                first_new_seats=self.first_new_seats,
                next_slot_succeeded=succeeds,
            )
        return report


def history_from(states):
    history = JointHistory()
    for state in states:
        history.advance(state)
    return history


def _first_held_query(rollout, commands):
    offset, _ = rollout.scores[0].probe._held_pose(rollout.target_cubes[0])
    jaw = float(rollout.last_command[-1])
    decoded, first_approach = [], None
    for index, values in enumerate(commands[:AUDIT_QUERY_MACROS]):
        try:
            motion = decode_motion(
                values[:MOTION_OUTPUT_SIZE], rollout.sim.limits, rollout.limit, spatial=True
            )
        except ValueError as error:
            decoded.append({"decode_error": str(error)})
            continue
        if isinstance(motion, PoseMove):
            jaw = motion.gripper
        center = motion.position + motion.frame @ offset
        distances = np.linalg.norm(STAGING_CENTERS - center[:2], axis=1)
        nearest = int(distances.argmin())
        decoded.append(
            {
                "motion_kind": type(motion).__name__,
                "pinch_xyz_m": motion.position.round(6).tolist(),
                "tool_frame": motion.frame.round(6).tolist(),
                "planned_jaw_rad": round(jaw, 6),
                "projected_cube_xyz_m": center.round(6).tolist(),
                "nearest_staging_slot": nearest,
                "nearest_staging_xy_mm": round(float(distances[nearest] * 1000), 3),
            }
        )
        if (
            first_approach is None
            and distances[nearest] <= SPECIALIST_HOLD_RADIUS_M
            and center[2] >= AUDIT_APPROACH_CUBE_Z_M
            and motion.frame[2, 2] >= AUDIT_APPROACH_TOOL_UP
            and jaw <= PICKUP_CLOSED_JAW_RAD
        ):
            first_approach = index
    return {
        "raw_shape": list(commands.shape),
        "raw_dtype": commands.dtype.str,
        "raw_sha256": sha256(commands.tobytes()).hexdigest(),
        "decoded_macros": decoded,
        "first_approach_macro": first_approach,
    }


def _goal_sensitivity(goals):
    first = {int(slot): trial["first_query"] for slot, trial in goals.items()}
    approach = {}
    xy = []
    for slot, query in first.items():
        macros = query["decoded_macros"]
        index = query["first_approach_macro"]
        approach[slot] = macros[index]["nearest_staging_slot"] if index is not None else None
        if macros and "projected_cube_xyz_m" in macros[0]:
            xy.append(macros[0]["projected_cube_xyz_m"][:2])
    span = None
    if len(xy) > 1:
        centers = np.asarray(xy)
        span = float(1000 * np.linalg.norm(centers[:, None] - centers[None, :], axis=2).max())
    return {
        "explicit_distinct_raw_chunks": len({query["raw_sha256"] for query in first.values()}),
        "explicit_first_macro_projected_xy_span_mm": span,
        "first_approach_nearest_slot_by_goal": approach,
        "first_approach_goal_matches": sum(goal == nearest for goal, nearest in approach.items()),
    }


def run_trial(
    sim,
    row,
    start,
    initial_rgb,
    cube,
    slot,
    staged,
    actor,
    cadence,
    *,
    explicit,
    observer=None,
    limit=LIMIT,
    target_name="released_cube",
    step_observer=None,
    stop_before_query=None,
    audit_first_query=False,
):
    import torch

    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise ValueError("Paired ACT failed exact pre-query restore")
    policy, preprocess = actor
    rollout = _RepairRollout(sim, row, policy.config, cube, slot, staged, limit, target_name)
    if step_observer is not None:
        rollout.step_observer = step_observer
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    rollout.history = history_from(start.joint_history)
    rollout.motion_history.records[:] = start.motion_prehistory
    first = dict(zip(CAMERA_KEYS, initial_rgb, strict=True)) | {
        STATE: sim.state,
        JOINT_HISTORY: rollout.history.observation(),
        MOTION_HISTORY: rollout.motion_history.observe(),
    }
    policy.reset()
    dry_queries = 0
    observation = first
    cue, presence = None, None
    if observer is not None:
        features, probability = observer(
            torch.from_numpy(initial_rgb).permute(0, 3, 1, 2)[None],
            torch.from_numpy(sim.state)[None],
            torch.tensor([slot]),
        )
        cue, presence = features[0].numpy(), float(probability[0])
    proposals = []

    def capture_pickup(_module, _inputs, output):
        if rollout.first_measured_close_tick is None:
            selected = int(pickup_selected(output[:, :cadence]).sum())
            proposals.append({"tick": rollout.steps, "selected": selected})

    cue_valid = cue is not None and cue[-1] == 1
    hook = (
        policy.model.action_head.pickup.register_forward_hook(capture_pickup)
        if cue_valid
        else nullcontext()
    )
    first_query = None
    with hook:
        while True:
            if stop_before_query is not None:
                reason = stop_before_query(rollout, observation)
                if reason is not None:
                    break
            if explicit:
                observation[DESIRED_STAGING_SLOT] = np.asarray(slot, dtype=np.int64)
            if cue_valid and rollout.first_measured_close_tick is None:
                observation[REPAIR_PICKUP_CUE] = cue
            commands = _predict_macros(policy, preprocess, [observation], cadence)[0]
            if audit_first_query and rollout.queries == 0:
                first_query = _first_held_query(rollout, commands)
            before = rollout.steps
            if rollout.run_predictions(commands) is not None:
                if rollout.steps != limit:
                    raise RuntimeError("Raw repair rollout ended before its scoring horizon")
                reason = "horizon"
                break
            dry_queries = 0 if rollout.steps > before else dry_queries + 1
            if dry_queries == MAX_QUERIES_WITHOUT_TICKS:
                reason = "zero_tick_query_stall"
                break
            observation = rollout.observe()
    result = rollout.report(reason)
    if first_query is not None:
        result["first_query"] = first_query
    if observer is not None:
        result["pickup_cue"] = {
            "world_xyz": cue[:3].tolist() if cue_valid else None,
            "presence": presence if np.isfinite(presence) else None,
            "selected_proposals": sum(row["selected"] for row in proposals),
            "proposals_by_pre_close_query": proposals,
        }
    return result


def _new_seat_refusal(sample, physical, *, staged_count):
    if not sample["clear"]:
        return "clearance_unconfirmed"
    if physical["status"] == "no_exact_tape":
        return "no_exact_tape"
    cube = physical["released_cube"]
    if cube is None:
        return "unknown_released_cube"
    if not physical["prior_staging_retained"]:
        return "prior_staging_lost"
    if physical["target_prior_cube"] is not None:
        return "target_preoccupied"
    if physical["status"] != "correct_slot":
        return f"{SEAT_ORDINALS[staged_count]}_seat_not_correct"
    if physical["target_staged_cube"] != cube or any(
        neighbor != cube for neighbor in physical["target_near_cubes"]
    ):
        return "target_occupied_or_ambiguous"
    return None


def _remaining_targets(sim, row, event, staged, count):
    before = {int(slot): cube for slot, cube in row["truth"]["staged_before_open"].items()}
    if staged != before | {event["intended_slot"]: event["released_cube"]}:
        return None
    universe = set(range(CUBE_COUNT))
    cubes, slots = universe.difference(staged.values()), universe - staged.keys()
    remaining = CUBE_COUNT - count
    if len(cubes) != remaining or len(slots) != remaining or _loose_rejection(sim) is not None:
        return None
    if _staging_disturbed(Expert(sim), staged, *_cube_contacts(sim)):
        return None
    return tuple(sorted(cubes)), tuple(sorted(slots))


def _native_held_pair(
    sim,
    row,
    start,
    rgb,
    staged,
    bodies,
    vacancies,
    actors,
    cadence,
    limit,
    *,
    audit_first_query=False,
):
    capture = HeldCapture(bodies, staged, native_partial=True)
    prefix = run_trial(
        sim,
        row,
        start,
        rgb,
        bodies,
        None,
        staged,
        actors["q"],
        cadence["q"],
        explicit=False,
        limit=limit,
        target_name="loose_cube",
        step_observer=capture.observe,
        stop_before_query=capture.before_query,
    )
    result = capture.report(prefix)
    if capture.frame is None:
        return result
    held, held_rgb = capture.frame

    def resume(role, vacancy):
        controls = ControlDigest()
        placed = run_trial(
            sim,
            row,
            held,
            held_rgb,
            capture.held_cube,
            vacancy,
            staged,
            actors[role],
            cadence[role],
            explicit=role == "explicit",
            limit=HELD_PLACEMENT_LIMIT,
            target_name="held_cube",
            step_observer=controls.observe,
            audit_first_query=audit_first_query,
        )
        return placed | controls.receipt(placed)

    result |= {
        "held_cube": capture.held_cube,
        "held_receipt": capture.receipt,
        "q": resume("q", None),
    }
    if "candidate" in actors:
        result["candidate"] = resume("candidate", None)
        result["goal_free_score"] = {
            role: _goal_free_score(result[role], capture.held_cube, vacancies)
            for role in ("q", "candidate")
        }
    else:
        result["explicit_goals"] = {
            str(vacancy): resume("explicit", vacancy) for vacancy in vacancies
        }
        if audit_first_query:
            result["first_query_goal_sensitivity"] = _goal_sensitivity(result["explicit_goals"])
    return result


def assay(
    sim,
    manifest,
    rows,
    actors,
    cadence,
    *,
    q_conditions=False,
    observer=None,
    staged_count=None,
    held_continuation=False,
    audit_first_query=False,
    limit=LIMIT,
):
    multiple_vacancies = staged_count in (1, 2)
    selected = set()
    frames = (
        _frames(
            rows,
            refuse=partial(_new_seat_refusal, staged_count=staged_count),
            unique_per_seed=False,
        )
        if staged_count is not None
        else _frames(rows)
    )
    for item, row, sample, physical in frames:
        if staged_count is not None and item["prior_staged_count"] != staged_count - 1:
            continue
        if "admission" in item:
            yield item
            continue
        if staged_count is not None and item["seed"] in selected:
            yield item | {"admission": "later_clear_same_seed"}
            continue
        features = (manifest.parent / sample["features"]).resolve()
        if not features.is_relative_to(manifest.parent):
            raise ValueError("Repair observation escapes its capture root")
        with np.load(features, allow_pickle=False) as data:
            if not {"joint_history", "motion_prehistory"} <= set(data.files):
                yield item | {"admission": "recorded_context_missing"}
                continue
            rgb = data["rgb"]
        staged, receipt = _replay_frame(sim, manifest, row, sample, physical)
        cube, slot = item["released_cube"], item["intended_slot"]
        if staged_count is not None:
            remaining = _remaining_targets(sim, row, item, staged, staged_count)
            if remaining is None:
                yield item | {"admission": "unsafe_or_wrong_native_stage"}
                continue
            bodies, vacancies = remaining
            release_key = f"{SEAT_ORDINALS[staged_count]}_release_slot"
            if multiple_vacancies:
                item = item | {
                    release_key: item["intended_slot"],
                    "intended_slot": None,
                    "loose_cubes": bodies,
                    "vacant_slots": vacancies,
                    "prior_staged_count": len(staged),
                }
            else:
                cube, slot = bodies[0], vacancies[0]
                item = item | {
                    release_key: item["intended_slot"],
                    "intended_slot": slot,
                    "remaining_cube": cube,
                    "prior_staged_count": len(staged),
                }
        elif cube in staged.values() or _staging_disturbed(
            Expert(sim), staged, *_cube_contacts(sim)
        ):
            yield item | {"admission": "prior_or_released_cube_not_free"}
            continue
        joints, motions = _repair_context(sim, manifest, sample)
        if rgb.shape != (len(CAMERA_KEYS), sim.image_size, sim.image_size, 3):
            raise ValueError("Recorded RGB dimensions differ from the native rollout cameras")
        if sha256(rgb.tobytes()).hexdigest() != receipt["frame_receipt"]["rgb_sha256"]:
            raise ValueError("Recorded RGB changed during frame validation")
        sim.layout = SimpleNamespace(
            **{name: row[name] for name in ("domain", "group", "arm_profile")}
        )
        start = _snapshot(
            sim,
            history_from(joints),
            sample["tick"],
            "native_next_slot" if staged_count is not None else "native_seating_repair",
            len(staged),
            occupied_slots=tuple(sorted(staged)),
            motion_prehistory=motions,
        )
        if staged_count is not None:
            selected.add(item["seed"])
        result = (
            item
            | receipt
            | {
                "admission": "eligible_native_clear" if held_continuation else "paired_trial",
                "protected_staged": staged,
                "joint_history_sha256": sha256(start.joint_history.tobytes()).hexdigest(),
                "motion_prehistory_sha256": sha256(motions.tobytes()).hexdigest(),
            }
        )
        if held_continuation:
            result["initial_integration_sha256"] = sha256(start.integration.tobytes()).hexdigest()
            yield result | _native_held_pair(
                sim,
                row,
                start,
                rgb,
                staged,
                bodies,
                vacancies,
                actors,
                cadence,
                limit,
                audit_first_query=audit_first_query,
            )
            continue
        if multiple_vacancies:
            result["q"] = run_trial(
                sim,
                row,
                start,
                rgb,
                bodies,
                None,
                staged,
                actors["q"],
                cadence["q"],
                explicit=False,
                limit=limit,
                target_name="loose_cube",
            )
            result["explicit_goals"] = {
                str(vacant): run_trial(
                    sim,
                    row,
                    start,
                    rgb,
                    bodies,
                    vacant,
                    staged,
                    actors["explicit"],
                    cadence["explicit"],
                    explicit=True,
                    limit=limit,
                    target_name="loose_cube",
                )
                for vacant in vacancies
            }
            yield result
            continue
        for role, actor in actors.items():
            result[role] = run_trial(
                sim,
                row,
                start,
                rgb,
                cube,
                slot,
                staged,
                actor,
                cadence[role],
                explicit=role == "explicit" or q_conditions,
                observer=observer if role == "explicit" else None,
                limit=limit,
                target_name="remaining_cube" if staged_count == 3 else "released_cube",
            )
        yield result


def _paired_counts(pairs, candidate_role="explicit"):
    return {
        "q": sum(a for a, _ in pairs),
        candidate_role: sum(b for _, b in pairs),
        "gains": sum(b and not a for a, b in pairs),
        "losses": sum(a and not b for a, b in pairs),
    }


def summarize(rows):
    def target_first(result):
        return result["first_lift_identity"] in ("released_cube", "remaining_cube")

    def compare(success):
        return _paired_counts([(success(row["q"]), success(row["explicit"])) for row in rows])

    return {
        "paired_trials": len(rows),
        "first_lift_identity": {
            role: dict(Counter(row[role]["first_lift_identity"] for row in rows))
            for role in ("q", "explicit")
        },
        "first_lift_same_cube": compare(target_first),
        "strict_intended_slot_hold": compare(
            lambda x: x["first_strict_intended_slot_hold_tick"] is not None
        ),
        "same_cube_repair_after_lift": compare(lambda x: x["same_cube_repair_tick"] is not None),
        "same_cube_first_lift_and_repair": compare(
            lambda x: target_first(x) and x["same_cube_repair_tick"] is not None
        ),
        "prior_staging_retained_to_horizon": compare(
            lambda x: x["prior_staging_retained_to_horizon"]
        ),
    }


def summarize_vacancies(rows, *, staged_count):
    all_goals = "all" if staged_count == 1 else "both"
    per_slot = {}
    scene_outcomes = []
    retained_outcomes = []
    for row in rows:
        q = row["q"]
        q_slots = {str(seat["slot"]) for seat in q["first_new_seats"]}
        success, retained_success = [], []
        for slot, goal in row["explicit_goals"].items():
            counts = per_slot.setdefault(slot, Counter())
            good = goal["next_slot_succeeded"]
            noticed = goal["first_new_slot_hold_tick"] is not None
            retained = goal["prior_staging_retained_to_horizon"]
            counts.update(
                {
                    "trials": 1,
                    "requested_goal_first": int(good),
                    "wrong_first_goal": int(noticed and not good),
                    "no_new_slot": int(not noticed),
                    "retained_to_horizon": int(retained),
                    "requested_goal_first_and_retained": int(good and retained),
                }
            )
            if staged_count == 1:
                counts.update(
                    q_requested_slot_first=int(slot in q_slots),
                    q_requested_slot_first_and_retained=int(
                        slot in q_slots and q["prior_staging_retained_to_horizon"]
                    ),
                )
            success.append(good)
            retained_success.append(good and retained)
        scene_outcomes.append((q["next_slot_succeeded"], any(success), all(success)))
        retained_outcomes.append(
            (
                q["next_slot_succeeded"] and q["prior_staging_retained_to_horizon"],
                any(retained_success),
                all(retained_success),
            )
        )
    return {
        "scenes": len(rows),
        "q_trials": len(rows),
        "q_retained_to_horizon": sum(row["q"]["prior_staging_retained_to_horizon"] for row in rows),
        "explicit_goal_trials": sum(count["trials"] for count in per_slot.values()),
        "explicit_goal_successes": sum(
            count["requested_goal_first"] for count in per_slot.values()
        ),
        "explicit_by_requested_slot": {
            slot: dict(count) for slot, count in sorted(per_slot.items())
        },
        "q_vs_explicit_either": _paired_counts([(q, either) for q, either, _ in scene_outcomes]),
        f"q_vs_explicit_{all_goals}": _paired_counts(
            [(q, every) for q, _, every in scene_outcomes]
        ),
        "q_vs_explicit_either_retained_to_horizon": _paired_counts(
            [(q, either) for q, either, _ in retained_outcomes]
        ),
        f"q_vs_explicit_{all_goals}_retained_to_horizon": _paired_counts(
            [(q, every) for q, _, every in retained_outcomes]
        ),
    }


def summarize_held_vacancies(rows, *, staged_count):
    admitted = [row for row in rows if row["held_admission"] == "admitted"]
    report = {
        "eligible_native_clear_starts": len(rows),
        "held_admission": dict(Counter(row["held_admission"] for row in rows)),
        "paired_continuation_scenes": len(admitted),
    } | summarize_vacancies(admitted, staged_count=staged_count)
    sweeps = [
        row["first_query_goal_sensitivity"]
        for row in admitted
        if "first_query_goal_sensitivity" in row
    ]
    if sweeps:
        report["first_query_goal_sweep"] = {
            "scenes": len(sweeps),
            "scenes_with_identical_explicit_chunks": sum(
                sweep["explicit_distinct_raw_chunks"] == 1 for sweep in sweeps
            ),
            "explicit_goals_with_an_approach": sum(
                nearest is not None
                for sweep in sweeps
                for nearest in sweep["first_approach_nearest_slot_by_goal"].values()
            ),
            "explicit_goals_with_a_matching_approach": sum(
                sweep["first_approach_goal_matches"] for sweep in sweeps
            ),
        }
    return report


def _goal_free_score(result, cube, vacancies):
    tick = result["first_new_slot_hold_tick"]
    disturbance = result["prior_staging_disturbed_tick"]
    seats = result["first_new_seats"]
    slot = seats[0]["slot"] if seats else None
    committed = tick is not None
    if (
        committed != bool(seats)
        or len(seats) > 1
        or any(seat["body"] != cube or seat["slot"] not in vacancies for seat in seats)
    ):
        raise ValueError("Held seat receipt differs from the tracked cube or initial vacancies")
    if (
        committed != result["next_slot_succeeded"]
        or tick != result["first_strict_intended_slot_hold_tick"]
        or (committed and not HOLD_STEPS <= tick <= result["ticks"])
    ):
        raise ValueError("Held seat receipt disagrees with the stable placement scorer")
    retained_at_commitment = committed and (disturbance is None or disturbance > tick)
    reached_horizon = result["termination"] == "horizon" and result["ticks"] == HELD_PLACEMENT_LIMIT
    retained_to_horizon = reached_horizon and disturbance is None
    return {
        "first_seat_tick": tick,
        "first_seat_slot": slot,
        "same_cube_strict_vacant_seat": committed,
        "same_cube_seat_retaining_prior_at_commitment": retained_at_commitment,
        "reached_horizon": reached_horizon,
        "prior_staging_retained_to_horizon": retained_to_horizon,
        "same_cube_seat_and_prior_retained_to_horizon": committed and retained_to_horizon,
    }


def summarize_goal_free_held(rows):
    scores = [row["goal_free_score"] for row in rows if row["held_admission"] == "admitted"]
    metrics = (
        "same_cube_strict_vacant_seat",
        "same_cube_seat_retaining_prior_at_commitment",
        "reached_horizon",
        "prior_staging_retained_to_horizon",
        "same_cube_seat_and_prior_retained_to_horizon",
    )
    return {
        "eligible_native_clear_starts": len(rows),
        "held_admission": dict(Counter(row["held_admission"] for row in rows)),
        "paired_continuation_scenes": len(scores),
        **{
            metric: _paired_counts(
                [(pair["q"][metric], pair["candidate"][metric]) for pair in scores],
                candidate_role="candidate",
            )
            for metric in metrics
        },
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CAPTURE", "SCORED"),
    )
    parser.add_argument("--q", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--explicit", type=Path)
    comparison.add_argument(
        "--goal-free-candidate",
        type=Path,
        help="Compare a raw ACT from the same held query without a desired vacancy input",
    )
    parser.add_argument("--task", choices=("repair", *STAGED_COUNTS), default="repair")
    parser.add_argument(
        "--held-continuation",
        action="store_true",
        help="Pair 200-tick placement trials from the first qualifying held query in stages 1–2",
    )
    parser.add_argument(
        "--first-query-goal-sweep",
        action="store_true",
        help="Record the first executed-policy query for held continuation trials",
    )
    parser.add_argument(
        "--max-steps", type=int, help="Servo cap (repair 320, advancement 480, held search 800)"
    )
    parser.add_argument("--q-cadence", type=int, default=CADENCE["primary"])
    parser.add_argument("--explicit-cadence", type=int, default=CADENCE["primary"])
    parser.add_argument(
        "--q-condition-slot", action="store_true", help="Use an explicit-slot baseline"
    )
    parser.add_argument(
        "--pickup-observer", type=Path, help="Enable the frozen pickup cue for explicit only"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    staged_count = STAGED_COUNTS.get(args.task)
    advancing = staged_count is not None
    if args.held_continuation and staged_count not in (1, 2):
        parser.error("Held continuation requires --task stage-one or stage-two")
    if args.first_query_goal_sweep and not args.held_continuation:
        parser.error("The goal sweep requires --held-continuation")
    goal_free = args.goal_free_candidate is not None
    if goal_free and (not args.held_continuation or args.first_query_goal_sweep):
        parser.error("A goal-free candidate requires held continuation and no explicit goal sweep")
    limit = NEXT_SLOT_LIMIT if advancing else LIMIT
    if args.held_continuation:
        limit = HELD_SEARCH_LIMIT
    if args.max_steps is not None:
        limit = args.max_steps
    if limit < 1:
        parser.error("The servo cap must be positive")
    if args.held_continuation and limit > HELD_SEARCH_LIMIT:
        parser.error(f"The held search servo cap must be at most {HELD_SEARCH_LIMIT}")
    if advancing and (args.q_condition_slot or args.pickup_observer is not None):
        parser.error("Advancement compares raw Q against ACT with a vacant slot as its only cue")
    candidate_role = "candidate" if goal_free else "explicit"
    cadence = {"q": args.q_cadence, candidate_role: args.explicit_cadence}
    if advancing and cadence["q"] != cadence[candidate_role]:
        parser.error("Advancement roles require matched cadence")
    if args.held_continuation and cadence["q"] != CADENCE["primary"]:
        parser.error("Held continuation requires the stock primary cadence")
    checkpoints = {"q": args.q, candidate_role: args.goal_free_candidate or args.explicit}
    actors = {role: _load_act(str(path), args.device)[:2] for role, path in checkpoints.items()}
    for role, (policy, _) in actors.items():
        try:
            _check_policy(policy, cadence[role])
        except ValueError as error:
            parser.error(f"{role}: {error}. Requested cadence {cadence[role]}")
        if getattr(policy.config, "use_desired_staging_slot", False) != (
            role == "explicit" or args.q_condition_slot
        ):
            parser.error(f"{role} checkpoint has incompatible desired-slot conditioning")
    _validate_staged_policy(actors["q"][0], actors[candidate_role][0], label=candidate_role)
    observer = None
    if args.pickup_observer is not None:
        if not getattr(actors["explicit"][0].config, "use_repair_pickup_cue", False):
            parser.error("The explicit checkpoint does not accept a pickup cue")
        observer = load_pickup_observer(args.pickup_observer, args.device)
    seeds, sources, rows = set(), [], []
    with DiamondSim() as sim, torch.inference_mode():
        for capture, score in args.cohort:
            manifest = capture.resolve() / "generation.json"
            rows.extend(
                assay(
                    sim,
                    manifest,
                    _cohort(manifest, score, seeds),
                    actors,
                    cadence,
                    q_conditions=args.q_condition_slot,
                    observer=observer,
                    staged_count=staged_count,
                    held_continuation=args.held_continuation,
                    audit_first_query=args.first_query_goal_sweep,
                    limit=limit,
                )
            )
            sources.append({"capture": str(manifest), "score": str(score.resolve())})
    eligible = "eligible_native_clear" if args.held_continuation else "paired_trial"
    evaluated = [row for row in rows if row["admission"] == eligible]
    summarize_trials = summarize
    if goal_free:
        summarize_trials = summarize_goal_free_held
    elif args.held_continuation:
        summarize_trials = partial(summarize_held_vacancies, staged_count=staged_count)
    elif staged_count in (1, 2):
        summarize_trials = partial(summarize_vacancies, staged_count=staged_count)
    objective, goal_source = {
        "repair": (
            "native_seating_repair_raw_act_pair",
            "recorded_issued_primary_staging_endpoint",
        ),
        "next-slot": ("native_next_slot_raw_act_pair", "unique_vacancy_from_exact_native_snapshot"),
        "stage-two": ("native_stage_two_raw_act_pair", "each_vacancy_from_exact_native_snapshot"),
        "stage-one": ("native_stage_one_raw_act_pair", "each_vacancy_from_exact_native_snapshot"),
    }[args.task]
    scope = {}
    if args.held_continuation:
        objective = f"native_{args.task.replace('-', '_')}_held_continuation_pair"
        scope = {
            "q_search_servo_cap": limit,
            "blue_up_normal_min": BLUE_UP_MIN,
            "control_receipt_encoding": CONTROL_RECEIPT_ENCODING,
        }
    if goal_free:
        objective = f"native_{args.task.replace('-', '_')}_goal_free_held_continuation_pair"
        goal_source = None
        scope["goal_free_held_scoring"] = {
            "candidate_continuations_per_capture": 1,
            "seat": "captured_cube_table_supported_untouched_stable_in_an_initial_vacancy",
            "prior_staging": "original_slots_undisturbed_continuously_from_held_query",
            "staging_xy_tolerance_m": STAGING_XY_TOLERANCE,
            "staging_z_tolerance_m": STAGING_Z_TOLERANCE,
            "staging_angle_tolerance_rad": float(1.5 * ANGLE_TOLERANCE),
            "horizon_requires_all_servo_ticks": True,
        }
    if args.first_query_goal_sweep:
        scope["first_query_goal_sweep"] = {
            "decoded_macros_per_query": AUDIT_QUERY_MACROS,
            "cube_center_projection": "rigid_offset_from_held_snapshot_diagnostic_only",
            "max_slot_distance_m": SPECIALIST_HOLD_RADIUS_M,
            "min_cube_z_m": AUDIT_APPROACH_CUBE_Z_M,
            "min_tool_up_dot": AUDIT_APPROACH_TOOL_UP,
            "max_planned_closed_jaw_rad": PICKUP_CLOSED_JAW_RAD,
        }
    write_json(
        args.report,
        {
            "objective": objective,
            "official_score_eligible": False,
            "split": "validation",
            "checkpoints": {role: str(path.resolve()) for role, path in checkpoints.items()},
            "cadence": cadence,
            "servo_ticks_per_role": HELD_PLACEMENT_LIMIT if args.held_continuation else limit,
            **scope,
            "zero_tick_query_limit": MAX_QUERIES_WITHOUT_TICKS,
            "required_two_pad_lift_ticks": LIFT_HOLD_STEPS,
            "required_lift_height_m": LIFT_Z_M,
            "required_strict_stable_ticks": HOLD_STEPS,
            "explicit_goal_source": goal_source,
            "q_conditions_on_slot": args.q_condition_slot,
            "pickup_observer": str(args.pickup_observer.resolve())
            if observer is not None
            else None,
            "requested_seeds": len(seeds),
            "sources": sources,
            "admissions": dict(Counter(row["admission"] for row in rows)),
            "overall": summarize_trials(evaluated),
            "by_initial_staged_count": {
                str(stage): summarize_trials(
                    [row for row in evaluated if row["prior_staged_count"] == stage]
                )
                for stage in sorted({row["prior_staged_count"] for row in evaluated})
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
