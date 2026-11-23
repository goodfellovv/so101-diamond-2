"""Observe executed Q openings and verify post-PLACE hypotheses from exact tapes."""

import argparse
import json
from collections import Counter, deque
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import collect_native_down_turn as native
import mujoco
import numpy as np
from audit_native_drop_gate import (
    CLOSED_JAW_MAX,
    EMPTY_MAX,
    HELD_MIN,
    STAGED_MIN,
    UNSTAGED_MAX,
    _observer,
    _target_region,
)
from collect_counterfactual_selector import _stock_window, _Window
from collect_native_causal_recovery import FAULT_MAX_AGE, WITNESS_STEPS
from native_held_release import _read_start, write_json

from so101_diamond import macro_rollout
from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE, Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.learning import seeds
from so101_diamond.macro_labels import _save
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import (
    STAGED_HEIGHT_TOLERANCE_M,
    STAGING_CENTERS,
    _blue_status,
    _centers,
)
from so101_diamond.recovery import _integration, _restore, _snapshot, _write_snapshot
from so101_diamond.scene import HALF_CUBE
from so101_diamond.sim import ANGLE_TOLERANCE, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.staged_slots import PRESENT_HEIGHT_M, PRESENT_XY_M

OBJECTIVE = "native_post_place_observation_audit"
CLEAR_HEIGHT_M = 0.055
NEAR_SLOT_M = 0.020
IDENTITY_MAX_ERROR_M = 0.015
IDENTITY_MIN_GAP_M = 0.005
EARLIER_TICKS = WITNESS_STEPS // 2
CHECKPOINT_STRIDE = max(HISTORY_AGES)
JAW_TOLERANCE_RAD = 1e-5
CONTACT_TICKS = macro_rollout.LIFT_HOLD_STEPS
SEATING_DELAY = 12
SEATING_PRESTATES = (
    "prior_supported",
    "prior_slots_uncertain",
    "outside_stage_one_two",
    "opening_target_already_staged",
)


def _slots(evidence):
    values = evidence["staged"]
    if values is None or any(UNSTAGED_MAX < score < STAGED_MIN for score in values):
        return None
    return [i for i, score in enumerate(values) if score >= STAGED_MIN]


def _before(evidence, slot, age):
    if slot is None:
        return "opening_outside_unique_staging_slot"
    if evidence is None or age > FAULT_MAX_AGE:
        return "no_recent_observation"
    if evidence["held"] is None or evidence["held"] < HELD_MIN or evidence["jaw"] > CLOSED_JAW_MAX:
        return "hold_unconfirmed"
    slots = _slots(evidence)
    if slots is None:
        return "prior_slots_uncertain"
    if len(slots) not in (1, 2):
        return "outside_stage_one_two"
    if slot in slots:
        return "opening_target_already_staged"
    return "prior_supported"


def _clear(evidence):
    return not (
        evidence["held"] is None
        or evidence["held"] > EMPTY_MAX
        or evidence["jaw"] < native.JAW_RELEASE_RAD
        or evidence["pinch_z"] < CLEAR_HEIGHT_M
    )


def _after(case, evidence, poses):
    slot = case["target"]["slot"]
    if slot is None or poses is None or not np.isfinite(poses).all():
        candidates = []
        identity = "no_pose_evidence"
    else:
        centers = _centers(poses)
        valid, blue = _blue_status(poses)
        resting = abs(centers[:, 2] - HALF_CUBE) <= STAGED_HEIGHT_TOLERANCE_M
        near = np.linalg.norm(centers[:, :2] - STAGING_CENTERS[slot], axis=1) <= NEAR_SLOT_M
        candidates = centers[valid & blue & resting & near].tolist()
        identity = (
            "none_near_slot"
            if not candidates
            else "unique_position_only"
            if len(candidates) == 1
            else "multiple_near_slot"
        )
    prior = _slots(case["before"]) if case["before"] is not None else None
    now = _slots(evidence)
    if case["before_status"] != "prior_supported":
        status = "prior_ineligible"
    elif not _clear(evidence):
        status = "clearance_unconfirmed"
    elif now is None:
        status = "post_slots_uncertain"
    elif now != prior:
        status = "staged_gain" if set(prior) < set(now) else "staging_membership_changed"
    elif len(candidates) != 1:
        status = identity
    else:
        status = "positional_nomination"
    return {"status": status, "identity_evidence": identity, "near_slot_poses_m": candidates}


class _Audit(macro_rollout._MacroRollout):
    earlier_contact = False
    seating_shadow = False
    record_repair_context = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cases, self.tapes = [], []
        self.latest = self.observation = self.observation_tick = None
        self.audit_fk = copy(self.controller)
        self.audit_fk.kinematics = mujoco.MjData(self.sim.model)
        if self.earlier_contact:
            self.earlier_controls = deque(maxlen=EARLIER_TICKS)
            self.earlier_checkpoints = deque(maxlen=EARLIER_TICKS // CHECKPOINT_STRIDE + 1)

    def observe(self, renderer=None):
        observation = super().observe(renderer)
        self.observation, self.observation_tick = observation, self.steps
        case = self.latest
        if case is not None and case["first_observation_tick"] is None:
            case["first_observation_tick"] = self.steps
        return observation

    def _window(self, band, inputs):
        if self.steps + WITNESS_STEPS > self.limit:
            return None
        start = _snapshot(
            self.sim,
            self.history,
            self.steps,
            band,
            0,
            motion_prehistory=self.motion_history.observe(),
        )
        window = _Window(start, band, inputs)
        self.tapes.append(window)
        return window

    def _pre_opening_tape(self):
        if not self.earlier_controls:
            return None
        oldest_tick = self.earlier_controls[0][0] - 1
        for start, jaw in self.earlier_checkpoints:
            if oldest_tick <= start.step < self.steps:
                actions = [command for tick, command in self.earlier_controls if tick > start.step]
                if len(actions) != self.steps - start.step:
                    raise RuntimeError("Earlier actuator tape is not contiguous")
                return start, jaw, np.stack(actions)
        return None

    def _evidence(self):
        return self.classify(self.observation) | {"jaw": float(self.observation[STATE][-1])}

    def _seating_sample(self, kind, observation, poses=None):
        features = {key: observation[key] for key in (*CAMERA_KEYS, STATE)}
        context = {}
        if self.record_repair_context:
            if self.history is None or self.motion_history is None:
                raise RuntimeError(
                    "Seating repair context requires Q's measured and executed history"
                )
            joints = self.history.samples()
            if not np.array_equal(joints[-1], observation[STATE]):
                raise RuntimeError("Seating repair joint history must end at the RGB observation")
            context = {
                "joint_history": joints,
                "motion_prehistory": self.motion_history.observe(),
            }
        self.latest["_seating"].append((kind, self.steps, features, poses, context))

    def audit_query(self, poses):
        case = self.latest
        if (
            case is None
            or case["next_issued_close_tick"] is not None
            or self.steps - case["opening_tick"] > FAULT_MAX_AGE
        ):
            return
        evidence = self._evidence()
        sample = _after(case, evidence, poses) | {"tick": self.steps, "evidence": evidence}
        case["post_observations"].append(sample)
        if (
            self.seating_shadow
            and case["before_status"] in SEATING_PRESTATES
            and not case["_seating"]
            and _clear(evidence)
            and case["opening_tick"] <= self.steps
        ):
            if self.observation_tick != self.steps:
                raise RuntimeError("Seating audit requires the current primary RGB frame")
            self._seating_sample(
                "primary", self.observation, None if poses is None else poses.copy()
            )
        if sample["status"] == "positional_nomination" and case["nomination_tick"] is None:
            case["nomination_tick"] = self.steps
            case["_nomination"] = self._window(
                "post_place_nomination",
                {
                    "rgb": np.stack([self.observation[key] for key in CAMERA_KEYS]),
                    "q": self.observation[STATE].copy(),
                    "q_poses": poses.copy(),
                },
            )

    def _send(self, command):
        if self.earlier_contact and self.steps % CHECKPOINT_STRIDE == 0:
            start = _snapshot(
                self.sim,
                self.history,
                self.steps,
                "pre_opening_contact_witness",
                0,
                motion_prehistory=self.motion_history.observe(),
            )
            self.earlier_checkpoints.append((start, float(self.last_command[-1])))
        old = self.last_command[-1]
        new = np.clip(command[-1], *self.sim.limits[-1])
        tick = self.steps + 1
        if new < native.JAW_RELEASE_RAD <= old and self.latest is not None:
            if self.latest["next_issued_close_tick"] is None:
                self.latest["next_issued_close_tick"] = tick
        if old < native.JAW_RELEASE_RAD <= new and self.adjust_primary:
            target = _target_region(self.audit_fk.forward_pose(command)[0])
            evidence = self._evidence() if self.observation is not None else None
            age = self.steps - self.observation_tick if self.observation_tick is not None else None
            self.latest = {
                "opening_tick": tick,
                "opening_measured_jaw": float(self.sim.state[-1]),
                "target": target,
                "before_observation_tick": self.observation_tick,
                "before": evidence,
                "before_status": _before(evidence, target["slot"], age),
                "first_observation_tick": None,
                "next_issued_close_tick": None,
                "next_measured_close_tick": None,
                "measured_open_tick": None,
                "nomination_tick": None,
                "post_observations": [],
                "_opening": self._window("executed_q_opening", {}),
                "_nomination": None,
            }
            if self.earlier_contact:
                self.latest["_earlier"] = self._pre_opening_tape()
            if self.seating_shadow:
                self.latest["_seating"] = []
            self.cases.append(self.latest)
        return super()._send(command)

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        if self.earlier_contact:
            self.earlier_controls.append((self.steps, self.last_command.copy()))
        case = self.latest
        if case is not None:
            jaw = self.sim.state[-1]
            if case["measured_open_tick"] is None and jaw >= native.JAW_RELEASE_RAD:
                case["measured_open_tick"] = self.steps
            if case["next_measured_close_tick"] is None and (
                case["measured_open_tick"] is not None
                and case["next_issued_close_tick"] is not None
                and jaw <= CLOSED_JAW_MAX
            ):
                case["next_measured_close_tick"] = self.steps
            if (
                self.seating_shadow
                and len(case["_seating"]) == 1
                and case["next_issued_close_tick"] is None
                and self.steps == case["_seating"][0][1] + SEATING_DELAY
            ):
                self._seating_sample("delayed", self.primary_observe())
        for window in self.tapes[:]:
            window.actions.append(self.last_command.copy())
            if success or len(window.actions) == WITNESS_STEPS:
                window.terminal = _integration(self.sim)
                window.goal_hold = self.sim._hold
                window.completed = success
                self.tapes.remove(window)
        return success

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            if self.tapes:
                raise RuntimeError("Post-PLACE tape failed to reach its recorded endpoint")
            self.candidates[self.seed] = self.cases
        return result


def _excluded_cohorts(requested, references):
    cohorts = []
    for reference in references:
        manifest = (reference / "generation.json" if reference.is_dir() else reference).resolve()
        old = json.loads(manifest.read_text())
        start, stop = old.get("seed_start"), old.get("seed_stop")
        if not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop:
            raise ValueError(f"Missing seed range in {manifest}")
        if max(requested.start, start) < min(requested.stop, stop):
            raise ValueError(f"Seating audit seeds overlap {manifest}")
        cohorts.append({"source": str(manifest), "seed_start": start, "seed_stop": stop})
    return cohorts


def _write_seating(root, index, case, primary, classify):
    import torch

    rows = []
    for kind, tick, observation, poses, context in case.pop("_seating"):
        close = case["next_issued_close_tick"]
        if close is not None and tick >= close:
            raise RuntimeError("Seating observation reached the next issued close")
        if kind == "delayed":
            policy, preprocess = primary
            with torch.inference_mode():
                inputs = macro_rollout._macro_inputs(preprocess, [observation])
                poses = macro_rollout._pose_estimates(policy._estimate_poses(inputs), 1)[0]
        evidence = classify(observation, with_distribution=True) | {
            "jaw": float(observation[STATE][-1])
        }
        features = f"seating/opening-{index:06d}-{kind}.npz"
        _save(
            root / features,
            {
                "rgb": np.stack([observation[key] for key in CAMERA_KEYS]),
                "q": observation[STATE],
                "q_poses": poses if poses is not None else np.empty((0, 0), dtype=np.float32),
                **context,
            },
        )
        rows.append(
            _after(case, evidence, poses)
            | {
                "kind": kind,
                "tick": tick,
                "features": features,
                "clear": _clear(evidence),
                "ticks_to_next_issued_close": None if close is None else close - tick,
                "evidence": evidence,
            }
        )
    return rows


def _collect(args, root):
    record_context = getattr(args, "record_repair_context", False)
    if record_context and (args.split not in ("train", "validation") or not args.seating_shadow):
        raise ValueError("Seating repair context requires seating shadow on train or validation")
    requested = seeds(args.split, args.seed_offset, args.seeds)
    exclusions = _excluded_cohorts(requested, args.exclude_seeds_from)
    original_load = native.load_adjustment
    original_primary = macro_rollout._primary_chunk
    classifier = primary_actor = None

    def load(*pos, **named):
        nonlocal classifier
        factory, metadata = original_load(*pos, **named)
        classifier = _observer(args, factory=factory)
        return factory, metadata

    class Watch(_Audit):
        earlier_contact = args.earlier_contact_witness
        seating_shadow = args.seating_shadow
        record_repair_context = record_context

        def classify(self, observation):
            return classifier(observation)

    def inspect(rollout, primary, commands, estimate, count, *, compressing=False):
        nonlocal primary_actor
        if not compressing:
            rollout.audit_query(estimate)
            primary_actor = primary
        return original_primary(
            rollout, primary, commands, estimate, count, compressing=compressing
        )

    args.audit_turn_follow_through = False
    args.witness_steps = WITNESS_STEPS
    args.min_pinch_height_mm = 55
    with (
        patch.object(native, "load_adjustment", load),
        patch.object(macro_rollout, "_primary_chunk", inspect),
    ):
        cases, trials = native._native_prefixes(args, requested, watch=Watch, group="mixed")
    root.mkdir()
    rows, index = [], 0
    with DiamondSim() as sim:
        for trial in trials:
            for case in cases.get(trial["seed"], ()):
                if args.earlier_contact_witness:
                    earlier = case.pop("_earlier")
                    case["earlier_contact_archive"] = None
                    if earlier is not None:
                        start, jaw, actions = earlier
                        witness = f"earlier/episode-{index:06d}.npz"
                        _save(
                            root / witness,
                            {"actions": actions, "start_issued_jaw": np.asarray(jaw)},
                        )
                        case["earlier_contact_archive"] = {
                            "snapshot": _write_snapshot(root, index, start),
                            "prefix_steps": start.step,
                            "staged_cubes": 0,
                            "occupied_slots": [],
                            "witness": witness,
                        }
                        index += 1
                for name in ("opening", "nomination"):
                    case[name + "_archive"] = None
                    window = case.pop("_" + name)
                    if window is None:
                        continue
                    evidence, executed = _stock_window(sim, window)
                    stem = f"episode-{index:06d}"
                    witness = f"witnesses/{stem}.npz"
                    _save(root / witness, evidence)
                    features = None
                    if window.inputs:
                        features = f"features/{stem}.npz"
                        _save(root / features, window.inputs)
                    case[name + "_archive"] = {
                        "snapshot": _write_snapshot(root, index, window.start),
                        "prefix_steps": window.start.step,
                        "staged_cubes": 0,
                        "occupied_slots": [],
                        "witness": witness,
                        "native_executed_ticks": executed,
                        "witness_steps": WITNESS_STEPS,
                        "features": features,
                    }
                    index += 1
                if args.seating_shadow:
                    case["seating_samples"] = _write_seating(
                        root, len(rows), case, primary_actor, classifier
                    )
                rows.append(
                    case | {key: trial[key] for key in ("seed", "domain", "group", "arm_profile")}
                )
    write_json(
        root / "generation.json",
        {
            "objective": OBJECTIVE,
            "official_score_eligible": False,
            "split": args.split,
            "domain": args.domain,
            "candidate_changes_actions": False,
            "seed_start": requested.start,
            "seed_stop": requested.stop,
            "bundle": str(args.bundle.resolve()),
            **(
                {
                    "seating_shadow": {
                        "delay_ticks": SEATING_DELAY,
                        "qualified_before_statuses": SEATING_PRESTATES,
                        "camera_keys": CAMERA_KEYS,
                        "excluded_cohorts": exclusions,
                        **(
                            {
                                "repair_context": {
                                    "split": args.split,
                                    "features": ("joint_history", "motion_prehistory"),
                                    "kinds": ("primary", "delayed"),
                                }
                            }
                            if record_context
                            else {}
                        ),
                    }
                }
                if args.seating_shadow
                else {}
            ),
            **(
                {
                    "earlier_contact_witness": {
                        "pre_ticks": EARLIER_TICKS,
                        "checkpoint_stride": CHECKPOINT_STRIDE,
                        "jaw_tolerance_rad": JAW_TOLERANCE_RAD,
                        "sustained_contact_ticks": CONTACT_TICKS,
                        "maximum_support_gap_ticks": CHECKPOINT_STRIDE,
                    }
                }
                if args.earlier_contact_witness
                else {}
            ),
            "observer_checkpoints": {
                key: str(getattr(args, key).resolve())
                for key in (
                    "carried_yaw_checkpoint",
                    "slot_feasibility_checkpoint",
                    "staged_slots_checkpoint",
                )
            },
            "criteria": {
                "held_min": HELD_MIN,
                "empty_max": EMPTY_MAX,
                "staged_min": STAGED_MIN,
                "unstaged_max": UNSTAGED_MAX,
                "clear_height_m": CLEAR_HEIGHT_M,
                "max_observation_age_ticks": FAULT_MAX_AGE,
                "near_slot_m": NEAR_SLOT_M,
                "commanded_open_close_transition_rad": native.JAW_RELEASE_RAD,
                "measured_closed_max_rad": CLOSED_JAW_MAX,
                "identity_max_error_m": IDENTITY_MAX_ERROR_M,
                "identity_min_gap_m": IDENTITY_MIN_GAP_M,
                "strict_hold_ticks": HOLD_STEPS,
                "identity_requires_offline_replay": True,
            },
            "cases": rows,
            "trials": trials,
        },
    )


def _identity(sim, sample, released_cube):
    candidates = sample["near_slot_poses_m"]
    if len(candidates) != 1 or released_cube is None:
        return "ambiguous_or_unobserved"
    distances = np.linalg.norm(sim.cube_positions - candidates[0], axis=1)
    order = np.argsort(distances)
    if distances[order[0]] > IDENTITY_MAX_ERROR_M or (
        distances[order[1]] - distances[order[0]] < IDENTITY_MIN_GAP_M
    ):
        return "ambiguous_physical_match"
    return "same_cube" if order[0] == released_cube else "different_cube"


def _ramp_start(jaw):
    """Index of first increase after a stable closed dwell in the final rising segment."""
    if not jaw[-2] < native.JAW_RELEASE_RAD <= jaw[-1]:
        raise ValueError("Earlier actuator tape does not terminate at the recorded opening")
    delta = np.diff(jaw)
    decreases = np.flatnonzero(delta < -JAW_TOLERANCE_RAD)
    start = int(decreases[-1] + 1) if len(decreases) else 0
    for end in range(start + CONTACT_TICKS - 1, len(jaw) - 1):
        dwell = jaw[end - CONTACT_TICKS + 1 : end + 1]
        if np.ptp(dwell) <= JAW_TOLERANCE_RAD and dwell.max() <= CLOSED_JAW_MAX:
            increases = np.flatnonzero(delta[end:] > JAW_TOLERANCE_RAD)
            if len(increases):
                return int(end + increases[0] + 1)
    return None


def _earlier_support(jaw, supports, start_tick):
    ramp = _ramp_start(jaw)
    unknown = {"cube": None, "status": "opening_ramp_unresolved", "ramp_start_tick": None}
    if ramp is None:
        return unknown
    unknown["ramp_start_tick"] = start_tick + ramp
    complete = supports == 3
    ids = np.where(complete.sum(1) == 1, complete.argmax(1), -1)
    older_opens = np.flatnonzero(jaw[:ramp] >= native.JAW_RELEASE_RAD)
    first = int(older_opens[-1] + 1) if len(older_opens) else 0
    for end in range(ramp - 1, first + CONTACT_TICKS - 2, -1):
        cube = ids[end]
        begin = end - CONTACT_TICKS + 1
        if cube < 0 or not np.all(ids[begin : end + 1] == cube):
            continue
        while begin > first and ids[begin - 1] == cube:
            begin -= 1
        result = unknown | {
            "first_contact_tick": start_tick + begin,
            "last_contact_tick": start_tick + end,
            "gap_to_ramp_ticks": ramp - end,
        }
        if np.any(np.delete(supports[begin:], cube, axis=1)):
            return result | {"status": "conflicting_pad_contact"}
        if ramp - end > CHECKPOINT_STRIDE:
            return result | {"status": "support_too_old"}
        return result | {"status": "supported", "cube": int(cube)}
    return unknown | {"status": "no_sustained_unique_support"}


def _score_earlier(sim, manifest, case, opening, opening_action):
    archive = case["earlier_contact_archive"]
    if archive is None:
        return {"status": "no_earlier_tape", "cube": None, "ramp_start_tick": None}
    start = _read_start(sim, manifest, archive)
    witness = (manifest.parent / archive["witness"]).resolve()
    if not witness.is_relative_to(manifest.parent):
        raise ValueError("Earlier contact tape escapes its fixture directory")
    with np.load(witness, allow_pickle=False) as file:
        actions = file["actions"]
        jaw = file["start_issued_jaw"].item()
    duration = opening.step - start.step
    if (
        not 1 <= duration <= EARLIER_TICKS
        or actions.shape != (duration, len(sim.actions))
        or not np.isfinite(actions).all()
        or not np.isfinite(jaw)
    ):
        raise ValueError("Earlier actuator timeline is incomplete")
    _restore(sim, start)
    lift = macro_rollout._LiftScore(sim)
    supports = [lift.pad_support(sim)]
    for action in actions:
        sim.step(action)
        supports.append(lift.pad_support(sim))
    if not np.array_equal(_integration(sim), opening.integration) or sim._hold != opening.goal_hold:
        raise ValueError("Earlier actuator tape failed exact replay to the opening snapshot")
    issued = np.r_[jaw, actions[:, -1], opening_action[-1]]
    return _earlier_support(issued, np.stack(supports), start.step)


def _resolve_identity(at_snapshot, earlier):
    if earlier is not None and at_snapshot is not None and earlier != at_snapshot:
        return None, "contradictory_identities"
    if at_snapshot is not None:
        return at_snapshot, "opening_snapshot"
    return (earlier, "earlier_contact") if earlier is not None else (None, "unknown")


def _score_seating(sim, manifest, sample, cube, slot, before, staged):
    path = (manifest.parent / sample["features"]).resolve()
    if not path.is_relative_to(manifest.parent):
        raise ValueError("Seating features escape their fixture directory")
    with np.load(path, allow_pickle=False) as file:
        if not np.array_equal(file["q"], sim.state):
            raise ValueError("Seating observation joints differ from exact replay")
    delta = sim.cube_positions - np.r_[STAGING_CENTERS[slot], HALF_CUBE]
    nearby = (np.linalg.norm(delta[:, :2], axis=1) <= PRESENT_XY_M) & (
        abs(delta[:, 2]) <= PRESENT_HEIGHT_M
    )
    row = {
        "tick": sample["tick"],
        "kind": sample["kind"],
        "prior_staging_retained": before.items() <= staged.items(),
        "q_pose_identity": _identity(sim, sample, cube),
        "released_cube": cube,
        "target_prior_cube": before.get(slot),
        "target_staged_cube": staged.get(slot),
        "target_near_cubes": np.flatnonzero(nearby).tolist(),
    }
    if cube is None:
        return row | {"status": "unknown_released_cube"}
    body = sim.cubes[cube]
    supported, touched = _cube_contacts(sim)
    rotation = sim.cube_rotations[cube]
    dof = int(sim.cube_joints[cube].dofadr[0])
    velocity = sim.data.qvel[dof : dof + 6]
    relative = sim.goal_rotations[slot].inv() * rotation
    frame = relative.as_matrix()
    xy = np.linalg.norm(delta[cube, :2])
    height = abs(delta[cube, 2])
    angle = relative.magnitude()
    blue_up = rotation.as_matrix()[2, 2]
    speed, angular_speed = np.linalg.norm(velocity[:3]), np.linalg.norm(velocity[3:])
    resting = (
        body in supported
        and body not in touched
        and height <= STAGED_HEIGHT_TOLERANCE_M
        and speed <= 0.01
        and angular_speed <= 0.25
    )
    status = (
        "prior_staging_lost"
        if not row["prior_staging_retained"]
        else "not_free_and_resting"
        if not resting
        else "correct_slot"
        if staged.get(slot) == cube
        else "off_slot"
        if xy > NEAR_SLOT_M
        else "near_slot_misseated"
    )
    return row | {
        "status": status,
        "table_supported": body in supported,
        "non_table_contact": body in touched,
        "free_and_resting": bool(resting),
        "matches_strict_slot": bool(resting and staged.get(slot) == cube),
        "delta_xyz_m": delta[cube].tolist(),
        "xy_error_m": float(xy),
        "height_error_m": float(height),
        "blue_up_dot": float(blue_up),
        "signed_yaw_error_deg": (
            float(np.rad2deg(np.arctan2(frame[1, 0], frame[0, 0])))
            if np.linalg.norm(frame[:2, 0]) > 1e-6
            else None
        ),
        "rotation_error_deg": float(np.rad2deg(angle)),
        "outside_staging_xy": bool(xy > STAGING_XY_TOLERANCE),
        "outside_staging_height": bool(height > STAGING_Z_TOLERANCE),
        "outside_staging_rotation": bool(angle > 1.5 * ANGLE_TOLERANCE),
        "linear_speed_m_s": float(speed),
        "angular_speed_rad_s": float(angular_speed),
    }


def _score_case(sim, manifest, case):
    archive = case["opening_archive"]
    seating = {sample["tick"]: sample for sample in case.get("seating_samples", ())}
    if archive is None:
        result = {"status": "no_exact_tape"}
        if "seating_samples" in case:
            result["seating_observations"] = [
                {"kind": row["kind"], "tick": tick, "status": "no_exact_tape"}
                for tick, row in seating.items()
            ]
        return result
    start = _read_start(sim, manifest, archive)
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration):
        raise ValueError("Post-PLACE snapshot failed exact restore")
    probe = Expert(sim)
    before = staged_assignments(probe)
    held = np.flatnonzero(macro_rollout._LiftScore(sim).pad_support(sim) == 3)
    at_snapshot = int(held[0]) if len(held) == 1 else None
    slot = case["target"]["slot"]
    witness = (manifest.parent / archive["witness"]).resolve()
    if not witness.is_relative_to(manifest.parent):
        raise ValueError("Post-PLACE witness escapes its fixture directory")
    with np.load(witness, allow_pickle=False) as file:
        actions, terminal = file["native_actions"], file["native_terminal"]
        hold = file["native_goal_hold"].item()
    if actions.shape != (WITNESS_STEPS, len(sim.actions)):
        raise ValueError("Post-PLACE witness must cover exactly 320 controls")
    earlier = None
    cube = at_snapshot
    if "earlier_contact_archive" in case:
        earlier = _score_earlier(sim, manifest, case, start, actions[0])
        cube, source = _resolve_identity(at_snapshot, earlier["cube"])
        _restore(sim, start)
    queries = {sample["tick"]: sample for sample in case["post_observations"]}
    samples, previous, same = [], None, 0
    seating_truth = []
    first_settled = None
    cube_dof = int(sim.cube_joints[cube].dofadr[0]) if cube is not None else None
    for i, action in enumerate(actions, start=1):
        sim.step(action)
        step = start.step + i
        before_next_grasp = i <= archive["native_executed_ticks"] and (
            case["next_issued_close_tick"] is None or step < case["next_issued_close_tick"]
        )
        if cube is not None and slot is not None and before_next_grasp and first_settled is None:
            supported, touched = _cube_contacts(sim)
            height = sim.cube_positions[cube, 2]
            velocity = sim.data.qvel[cube_dof : cube_dof + 6]
            resting = (
                sim.cubes[cube] in supported
                and sim.cubes[cube] not in touched
                and abs(height - HALF_CUBE) <= STAGED_HEIGHT_TOLERANCE_M
                and np.linalg.norm(velocity[:3]) <= 0.01
                and np.linalg.norm(velocity[3:]) <= 0.25
            )
            if resting:
                staged = staged_assignments(probe)
                assigned = next((cell for cell, item in staged.items() if item == cube), None)
                outcome = (
                    "prior_staging_lost"
                    if not before.items() <= staged.items()
                    else "correct_slot"
                    if assigned == slot
                    else "other_slot"
                    if assigned is not None
                    else "unstaged_release"
                )
                same = same + 1 if outcome == previous else 1
                previous = outcome
                if same >= HOLD_STEPS:
                    first_settled = {"status": outcome, "tick": step}
            else:
                previous, same = None, 0
        if step in queries or step in seating:
            staged = staged_assignments(probe)
        if step in queries:
            samples.append(
                {
                    "tick": step,
                    "identity_truth": _identity(sim, queries[step], cube),
                    "prior_staging_retained": before.items() <= staged.items(),
                    "released_cube_slot": next(
                        (cell for cell, item in staged.items() if item == cube), None
                    ),
                }
            )
        if step in seating:
            if not before_next_grasp or slot is None:
                raise ValueError("Seating sample is outside the executed pre-close tape")
            seating_truth.append(
                _score_seating(sim, manifest, seating[step], cube, slot, before, staged)
            )
    if not np.array_equal(_integration(sim), terminal) or sim._hold != hold:
        raise ValueError("Post-PLACE replay did not reproduce its terminal state")
    if len(seating_truth) != len(seating):
        raise ValueError("Seating sample does not have an exact witness tick")
    return {
        "status": "scored",
        "held_cube_before_open": at_snapshot,
        "staged_before_open": before,
        "first_settled_before_close": first_settled,
        "observations": samples,
        **({"seating_observations": seating_truth} if "seating_samples" in case else {}),
        **(
            {
                "earlier_contact": earlier,
                "held_cube_used_for_scoring": cube,
                "held_identity_source": source,
            }
            if earlier is not None
            else {}
        ),
    }


def _score(args):
    manifest = (args.source / "generation.json" if args.source.is_dir() else args.source).resolve()
    report = json.loads(manifest.read_text())
    if report.get("objective") != OBJECTIVE:
        raise ValueError("Expected post-PLACE opening audit fixtures")
    rows = []
    with DiamondSim() as sim:
        for case in report["cases"]:
            close, observed = case["next_issued_close_tick"], case["first_observation_tick"]
            rows.append(
                case
                | {
                    "ticks_from_first_observation_to_next_close": (
                        close - observed if close is not None and observed is not None else None
                    ),
                    "truth": _score_case(sim, manifest, case),
                }
            )
    nominated = [case for case in rows if case["nomination_tick"] is not None]
    stage12 = [case for case in rows if len(case["truth"].get("staged_before_open", {})) in (1, 2)]
    identity = {}
    if "earlier_contact_witness" in report:
        identity = {
            "earlier_contact_diagnostic": {
                "criteria": report["earlier_contact_witness"],
                "all": _earlier_totals(rows),
                "stage_one_two_near_slot": _earlier_totals(
                    [case for case in stage12 if case["target"]["slot"] is not None]
                ),
            }
        }
    seating = {}
    if "seating_shadow" in report:
        seating = {
            "seating_shadow_diagnostic": {
                "criteria": report["seating_shadow"],
                "domain": report["domain"],
                "seed_start": report["seed_start"],
                "seed_stop": report["seed_stop"],
                "all": _seating_totals(rows),
                "physical_stage_one_two": _seating_totals(stage12),
            }
        }
    write_json(
        args.report,
        {
            "objective": OBJECTIVE,
            "split": report["split"],
            "official_score_eligible": False,
            "source": str(manifest),
            **identity,
            **seating,
            "openings": len(rows),
            "before_status": dict(Counter(case["before_status"] for case in rows)),
            "post_status": dict(
                Counter(sample["status"] for case in rows for sample in case["post_observations"])
            ),
            "physical_stage_one_two_openings": len(stage12),
            "physical_stage_one_two_settled_outcomes": dict(
                Counter(
                    (case["truth"]["first_settled_before_close"] or {}).get("status", "unconfirmed")
                    for case in stage12
                )
            ),
            "observed_before_next_close": sum(
                case["first_observation_tick"] is not None
                and (
                    case["next_issued_close_tick"] is None
                    or case["first_observation_tick"] < case["next_issued_close_tick"]
                )
                for case in rows
            ),
            "nominated": len(nominated),
            "nominated_identity": dict(
                Counter(
                    next(
                        (
                            sample["identity_truth"]
                            for sample in case["truth"].get("observations", [])
                            if sample["tick"] == case["nomination_tick"]
                        ),
                        "unscored",
                    )
                    for case in nominated
                )
            ),
            "nominated_settled_outcomes": dict(
                Counter(
                    (case["truth"].get("first_settled_before_close") or {}).get(
                        "status", "unconfirmed"
                    )
                    for case in nominated
                )
            ),
            "cases": rows,
        },
    )


def _earlier_totals(cases):
    labels = [case["truth"] for case in cases]
    return {
        "openings": len(labels),
        "snapshot_id_count": sum(row.get("held_cube_before_open") is not None for row in labels),
        "earlier_id_count": sum(
            row.get("earlier_contact", {}).get("cube") is not None for row in labels
        ),
        "identity_source": dict(
            Counter(row.get("held_identity_source", "unscored") for row in labels)
        ),
        "earlier_contact_status": dict(
            Counter(row.get("earlier_contact", {}).get("status", "unscored") for row in labels)
        ),
    }


def _seating_totals(cases):
    return {
        "paired_openings": sum(len(case["seating_samples"]) == 2 for case in cases),
        "by_kind": {
            kind: dict(
                Counter(
                    sample["status"]
                    for case in cases
                    for sample in case["truth"]["seating_observations"]
                    if sample["kind"] == kind
                )
            )
            for kind in ("primary", "delayed")
        },
    }


def _verify_controls(original_root, rerun_root):
    a, b = (
        json.loads((directory / "generation.json").read_text())
        for directory in (original_root, rerun_root)
    )
    fields = ("objective", "criteria", "split", "domain", "seed_start", "seed_stop", "trials")
    if any(a[key] != b[key] for key in fields) or len(a["cases"]) != len(b["cases"]):
        raise ValueError("Baseline cohort, nomination criteria, or stock outcomes differ")
    windows = 0
    for first, second in zip(a["cases"], b["cases"], strict=True):
        archive_fields = ("opening_archive", "nomination_archive")
        if "earlier_contact_archive" in first and "earlier_contact_archive" in second:
            archive_fields += ("earlier_contact_archive",)
        added = {"earlier_contact_archive", "seating_samples", *archive_fields}
        if {k: v for k, v in first.items() if k not in added} != (
            {k: v for k, v in second.items() if k not in added}
        ):
            raise ValueError(f"Stock observations or opening timeline differ at {first['seed']}")
        for field in archive_fields:
            old, new = first[field], second[field]
            if (old is None) != (new is None):
                raise ValueError(f"Archive coverage differs at {first['seed']}")
            if old is None:
                continue
            for name in ("prefix_steps", "witness_steps", "native_executed_ticks"):
                if old.get(name) != new.get(name):
                    raise ValueError(f"Archive timing differs at {first['seed']}")
            for name in ("snapshot", "witness", "features"):
                if (old.get(name) is None) != (new.get(name) is None):
                    raise ValueError(f"Archive feature coverage differs at {first['seed']}")
                if old.get(name) is None:
                    continue
                with (
                    np.load(original_root / old[name], allow_pickle=False) as x,
                    np.load(rerun_root / new[name], allow_pickle=False) as y,
                ):
                    if set(x.files) != set(y.files) or any(
                        x[k].dtype != y[k].dtype or not np.array_equal(x[k], y[k]) for k in x.files
                    ):
                        raise ValueError(f"Native {name} arrays differ at {first['seed']}")
            windows += field != "earlier_contact_archive"
    print(f"Exact parity across {len(a['cases'])} openings and {windows} native windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collect = modes.add_parser("collect")
    collect.add_argument("root", type=Path)
    collect.add_argument("bundle", type=Path)
    collect.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    collect.add_argument("--split", choices=("train", "validation"), default="validation")
    collect.add_argument("--seed-offset", type=int, required=True)
    collect.add_argument("--seeds", type=int, default=4)
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--earlier-contact-witness", action="store_true")
    collect.add_argument("--seating-shadow", action="store_true")
    collect.add_argument("--record-repair-context", action="store_true")
    collect.add_argument("--exclude-seeds-from", type=Path, action="append", default=[])
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        collect.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    score = modes.add_parser("score")
    score.add_argument("source", type=Path)
    score.add_argument("--report", type=Path, required=True)
    verify = modes.add_parser("verify-controls")
    verify.add_argument("original", type=Path)
    verify.add_argument("rerun", type=Path)
    args = parser.parse_args()
    if args.mode == "verify-controls":
        _verify_controls(args.original, args.rerun)
    elif args.mode == "score":
        if args.report.exists():
            parser.error("Choose an unused report path")
        _score(args)
    else:
        if args.seating_shadow and not (args.earlier_contact_witness and args.exclude_seeds_from):
            parser.error(
                "--seating-shadow requires --earlier-contact-witness and --exclude-seeds-from"
            )
        target = args.root.absolute()
        if target.exists():
            parser.error("Choose an unused capture directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as scratch:
            root = Path(scratch) / "result"
            _collect(args, root)
            if target.exists():
                raise FileExistsError(target)
            root.rename(target)


if __name__ == "__main__":
    main()
