"""Pair a held-out native control tape with a learned ACT recovery on the same state."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_causal_recovery import VARIANT, WITNESS_STEPS, _FailureWatch
from native_held_release import _read_start, write_json

from so101_diamond.held_placement_eval import _staging_disturbed
from so101_diamond.learning import SPLIT_SIZE, SPLIT_START, _load_act
from so101_diamond.macro_rollout import _predict_macros
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import _integration, _loose_rejection, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim


class _ShortRollout(_FailureWatch):
    def __init__(self, *args, occupied, **kwargs):
        super().__init__(*args, **kwargs)
        self.occupied = occupied
        self.disturbed_at = None
        self.first_slot = self.first_clean_slot = None
        self.peak_added = 0

    def _capture(self):
        pass

    def _step_success(self, assembly_succeeded):
        super()._step_success(assembly_succeeded)
        # The endpoint is a fixed budget comparison even if a branch reaches a goal early.
        return False

    def _measure_staging(self, supported, touched):
        super()._measure_staging(supported, touched)
        if self.disturbed_at is None and _staging_disturbed(
            self.probe, self.occupied, supported, touched
        ):
            self.disturbed_at = self.steps
        added = sorted(
            (slot, cube)
            for slot, cube in self.stable
            if slot not in self.occupied and cube not in self.occupied.values()
        )
        self.peak_added = max(self.peak_added, len(added))
        if added and self.first_slot is None:
            slot, cube = added[0]
            self.first_slot = {
                "step": self.steps,
                "slot": slot,
                "cube": cube,
                **self._geometry(cube, slot),
            }
            if self.disturbed_at is None:
                self.first_clean_slot = self.first_slot

    def _geometry(self, cube, slot):
        sim = self.sim
        position = sim.cube_positions[cube]
        angular = (sim.goal_rotations[slot].inv() * sim.cube_rotations[cube]).magnitude()
        return dict(
            xy_error_mm=float(np.linalg.norm(position[:2] - STAGING_CENTERS[slot]) * 1e3),
            height_mm=float(position[2] * 1e3),
            rotation_error_deg=float(np.rad2deg(angular)),
        )

    def fault_geometry(self, event):
        cube = event.get("cube")
        vacant = [slot for slot in range(CUBE_COUNT) if slot not in self.occupied]
        return (
            {str(slot): self._geometry(cube, slot) for slot in vacant} if cube is not None else None
        )

    def score(self, event):
        return dict(
            steps=self.steps,
            first_new_stable_slot=self.first_slot,
            first_new_stable_slot_without_disturbance=self.first_clean_slot,
            original_staging_first_disturbed_at=self.disturbed_at,
            peak_new_stable_slots=self.peak_added,
            final_new_stable_slots=sorted(
                (slot, cube)
                for slot, cube in self.stable
                if slot not in self.occupied and cube not in self.occupied.values()
            ),
            success=self.first_clean_slot is not None and self.disturbed_at is None,
            fault_geometry_at_end=self.fault_geometry(event),
        )


def _restore_rollout(
    sim,
    start,
    episode,
    occupied,
    limit,
    config=None,
    *,
    require_loose=True,
    rollout_type=_ShortRollout,
):
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise ValueError("Saved integration state or current joint observation does not match")
    if require_loose and _loose_rejection(sim):
        raise ValueError("Saved snapshot does not contain only settled, loose cubes")
    rollout = rollout_type(
        sim,
        episode["seed"],
        episode["group"],
        limit,
        config is not None and config.use_joint_history,
        "assembly",
        config is not None and config.use_motion_history,
        spatial=True,
        recover_gripper=True,
        recover_upward_line=True,
        learned_query_boundaries=config is not None and config.use_learned_query_boundaries,
        occupied=occupied,
    )
    if staged_assignments(rollout.probe) != occupied:
        raise ValueError("Saved and measured cube-to-slot mappings disagree")
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history.reset(start.joint_history[0])
        for sample in start.joint_history[1:]:
            rollout.history.advance(sample)
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = start.motion_prehistory
    return rollout


def _native(sim, manifest, episode, limit, *, require_loose=True, rollout_type=_ShortRollout):
    path = (manifest.parent / episode["witness"]).resolve()
    if not path.is_relative_to(manifest.parent):
        raise ValueError("Witness archive escapes its fixture root")
    with np.load(path, allow_pickle=False) as evidence:
        actions = evidence["native_actions"]
        terminal = evidence["native_terminal"]
        goal_hold = evidence["native_goal_hold"].item()
    if (
        actions.shape != (limit, len(sim.actions))
        or not np.isfinite(actions).all()
        or episode["witness_steps"] != limit
    ):
        raise ValueError(f"Expected {limit} recorded control ticks")
    start = _read_start(sim, manifest, episode)
    sim.layout = SimpleNamespace(
        **{key: episode[key] for key in ("domain", "group", "arm_profile")}
    )
    occupied = {int(slot): cube for slot, cube in episode["occupied"].items()}
    if len(occupied) != start.staged_count or set(occupied) != set(start.occupied_slots):
        raise ValueError("Invalid original staging slots")
    event = episode["physical_fault"]
    native = _restore_rollout(
        sim,
        start,
        episode,
        occupied,
        limit,
        require_loose=require_loose,
        rollout_type=rollout_type,
    )
    initial_geometry = native.fault_geometry(event)
    for step, action in enumerate(actions, 1):
        native.steps, native.last_command = step, action
        native._step_success(sim.step(action))
    if not np.array_equal(_integration(sim), terminal) or sim._hold != goal_hold:
        raise ValueError("Archived native controls did not reproduce the exact endpoint")
    return start, occupied, initial_geometry, native.score(event)


def _candidate(
    sim,
    start,
    episode,
    occupied,
    primary,
    cadence,
    limit,
    *,
    require_loose=True,
    rollout_type=_ShortRollout,
):
    policy, preprocess = primary
    candidate = _restore_rollout(
        sim,
        start,
        episode,
        occupied,
        limit,
        policy.config,
        require_loose=require_loose,
        rollout_type=rollout_type,
    )
    policy.reset()
    while True:
        commands = _predict_macros(policy, preprocess, [candidate.observe()], cadence)
        result = candidate.run_predictions(commands[0])
        if result is not None:
            break
    if candidate.steps != limit:
        raise RuntimeError("The candidate did not execute the complete witness budget")
    return candidate.score(episode["physical_fault"]) | {
        "controller_failures": candidate.controller_failures,
        "queries": candidate.queries,
    }


def _manifest(path):
    path = (path / "generation.json" if path.is_dir() else path).resolve()
    report = json.loads(path.read_text())
    low, high = report["heldout_seed_start"], report["heldout_seed_stop"]
    train_stop = SPLIT_START["train"] + SPLIT_SIZE
    if (
        report["split"] != "validation"
        or report["variant"] != VARIANT
        or not report["fixtures_only"]
        or report["teacher_selection"] is not False
        or report["domain"] not in PLACEMENT_DOMAINS
        or report["training_seed_stop_exclusive"] != train_stop
        or not train_stop
        <= SPLIT_START["validation"]
        <= low
        < high
        <= SPLIT_START["validation"] + SPLIT_SIZE
        or report["gate"]["stage_settle_ticks"] != HOLD_STEPS
        or report["gate"]["witness_ticks"] != WITNESS_STEPS
        or not all(low <= row["seed"] < high for row in report["episodes"])
    ):
        raise ValueError(f"Expected independent native-causal validation fixtures in {path}")
    return path, report


def _counts(rows):
    paired = [row for row in rows if "candidate" in row]
    return dict(
        fixtures=len(rows),
        paired=len(paired),
        missing_or_invalid_evidence=len(rows) - len(paired),
        native_successes=sum(row["archived_native"]["success"] for row in paired),
        candidate_successes=sum(row["candidate"]["success"] for row in paired),
        gains=sum(
            row["candidate"]["success"] and not row["archived_native"]["success"] for row in paired
        ),
        losses=sum(
            row["archived_native"]["success"] and not row["candidate"]["success"] for row in paired
        ),
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--motions-per-query", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.motions_per_query < 1:
        parser.error("The motion cadence must be positive")
    policy, preprocess, _ = _load_act(args.candidate, args.device)
    if not policy.config.use_spatial_motions:
        parser.error("The candidate must be a spatial ACT checkpoint")
    rows, strata, inputs, seen = [], defaultdict(list), [], set()
    with DiamondSim() as sim, torch.inference_mode():
        for source in args.fixtures:
            manifest, report = _manifest(source)
            limit = report["gate"]["witness_ticks"]
            inputs.append(
                {
                    "manifest": str(manifest),
                    "native_q": report["checkpoint"],
                    "domain": report["domain"],
                    "trial_count": len(report["trials"]),
                    "heldout_seed_start": report["heldout_seed_start"],
                    "heldout_seed_stop": report["heldout_seed_stop"],
                    "witness_steps": limit,
                }
            )
            for episode in report["episodes"]:
                seed = episode["seed"]
                if seed in seen:
                    raise ValueError(f"Duplicate validation seed {seed}")
                seen.add(seed)
                row = dict(
                    fixture=episode,
                    attempt_steps=limit,
                    training_seed_overlap=False,
                )
                try:
                    start, occupied, initial, native = _native(sim, manifest, episode, limit)
                except (OSError, KeyError, ValueError) as error:
                    row["missing_or_invalid_evidence"] = str(error)
                else:
                    row.update(
                        geometry_at_start=initial,
                        archived_native=native,
                        candidate=_candidate(
                            sim,
                            start,
                            episode,
                            occupied,
                            (policy, preprocess),
                            args.motions_per_query,
                            limit,
                        ),
                    )
                rows.append(row)
                strata[f"{episode['domain']}/{episode['staged_cubes']}/{episode['event']}"].append(
                    row
                )
    write_json(
        args.report,
        dict(
            candidate=args.candidate,
            motions_per_query=args.motions_per_query,
            inputs=inputs,
            stable_ticks=HOLD_STEPS,
            overall=_counts(rows),
            strata={key: _counts(items) for key, items in strata.items()},
            episodes=rows,
        ),
    )


if __name__ == "__main__":
    main()
