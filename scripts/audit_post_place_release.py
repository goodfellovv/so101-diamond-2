"""Observe executed Q openings and verify post-PLACE hypotheses from exact tapes."""

import argparse
import json
from collections import Counter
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
from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts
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
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

OBJECTIVE = "native_post_place_observation_audit"
CLEAR_HEIGHT_M = 0.055
NEAR_SLOT_M = 0.020
IDENTITY_MAX_ERROR_M = 0.015
IDENTITY_MIN_GAP_M = 0.005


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
    elif (
        evidence["held"] is None
        or evidence["held"] > EMPTY_MAX
        or (evidence["jaw"] < native.JAW_RELEASE_RAD or evidence["pinch_z"] < CLEAR_HEIGHT_M)
    ):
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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cases, self.tapes = [], []
        self.latest = self.observation = self.observation_tick = None
        self.audit_fk = copy(self.controller)
        self.audit_fk.kinematics = mujoco.MjData(self.sim.model)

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

    def _evidence(self):
        return self.classify(self.observation) | {"jaw": float(self.observation[STATE][-1])}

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
            self.cases.append(self.latest)
        return super()._send(command)

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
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


def _collect(args, root):
    requested = seeds(args.split, args.seed_offset, args.seeds)
    original_load = native.load_adjustment
    original_primary = macro_rollout._primary_chunk
    classifier = None

    def load(*pos, **named):
        nonlocal classifier
        factory, metadata = original_load(*pos, **named)
        classifier = _observer(args, factory=factory)
        return factory, metadata

    class Watch(_Audit):
        def classify(self, observation):
            return classifier(observation)

    def inspect(rollout, primary, commands, estimate, count, *, compressing=False):
        if not compressing:
            rollout.audit_query(estimate)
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


def _score_case(sim, manifest, case):
    archive = case["opening_archive"]
    if archive is None:
        return {"status": "no_exact_tape"}
    start = _read_start(sim, manifest, archive)
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration):
        raise ValueError("Post-PLACE snapshot failed exact restore")
    probe = Expert(sim)
    before = staged_assignments(probe)
    held = np.flatnonzero(macro_rollout._LiftScore(sim).pad_support(sim) == 3)
    cube = int(held[0]) if len(held) == 1 else None
    slot = case["target"]["slot"]
    witness = (manifest.parent / archive["witness"]).resolve()
    if not witness.is_relative_to(manifest.parent):
        raise ValueError("Post-PLACE witness escapes its fixture directory")
    with np.load(witness, allow_pickle=False) as file:
        actions, terminal = file["native_actions"], file["native_terminal"]
        hold = file["native_goal_hold"].item()
    if actions.shape != (WITNESS_STEPS, len(sim.actions)):
        raise ValueError("Post-PLACE witness must cover exactly 320 controls")
    queries = {sample["tick"]: sample for sample in case["post_observations"]}
    samples, previous, same = [], None, 0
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
        if step in queries:
            staged = staged_assignments(probe)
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
    if not np.array_equal(_integration(sim), terminal) or sim._hold != hold:
        raise ValueError("Post-PLACE replay did not reproduce its terminal state")
    return {
        "status": "scored",
        "held_cube_before_open": cube,
        "staged_before_open": before,
        "first_settled_before_close": first_settled,
        "observations": samples,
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
    write_json(
        args.report,
        {
            "objective": OBJECTIVE,
            "split": report["split"],
            "official_score_eligible": False,
            "source": str(manifest),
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
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        collect.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    score = modes.add_parser("score")
    score.add_argument("source", type=Path)
    score.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "score":
        if args.report.exists():
            parser.error("Choose an unused report path")
        _score(args)
    else:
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
