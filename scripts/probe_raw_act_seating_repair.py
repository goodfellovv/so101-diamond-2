"""Compare two raw ACT policies from the same exact, clear post-PLACE frames."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_midpoint import CADENCE
from native_held_release import _check_policy, write_json
from probe_native_seating_repair import _cohort, _frames, _repair_context, _replay_frame

from so101_diamond.expert import Expert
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
)
from so101_diamond.motion_context import DESIRED_STAGING_SLOT, MOTION_HISTORY
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.repair_pickup_cue import (
    PICKUP_CLOSED_JAW_RAD,
    REPAIR_PICKUP_CUE,
    load_pickup_observer,
    pickup_selected,
)
from so101_diamond.sim import HOLD_STEPS, DiamondSim

LIMIT = 320
MAX_QUERIES_WITHOUT_TICKS = 32


class _RepairRollout(_MacroRollout):
    def __init__(self, sim, row, config, cube, slot, staged):
        super().__init__(
            sim,
            row["seed"],
            row["group"],
            LIMIT,
            config.use_joint_history,
            "raw-seating-repair",
            config.use_motion_history,
            spatial=True,
            recover_gripper=True,
            recover_upward_line=True,
            learned_query_boundaries=config.use_learned_query_boundaries,
        )
        self.score = _PlacementScore(Expert(sim), cube, staged)
        self.intended_slot = slot
        self.first_lift_cubes = []
        self.target_lift_tick = None
        self.first_strict_hold_tick = self.repair_tick = self.disturb_tick = None
        self.first_measured_close_tick = None

    def _step_success(self, assembly_succeeded):
        if self.first_measured_close_tick is None and self.sim.state[-1] <= PICKUP_CLOSED_JAW_RAD:
            self.first_measured_close_tick = self.steps
        first_lift = self.first_physics_lift_step is None
        super()._step_success(assembly_succeeded)
        if first_lift and self.first_physics_lift_step is not None:
            self.first_lift_cubes = np.flatnonzero(self.lift_score.lifted).tolist()
        if self.target_lift_tick is None and self.lift_score.lifted[self.score.cube]:
            self.target_lift_tick = self.steps
        held = self.score.observe()
        if self.disturb_tick is None and self.score.disturbed:
            self.disturb_tick = self.steps
        if held and self.score.slot == self.intended_slot:
            if self.first_strict_hold_tick is None:
                self.first_strict_hold_tick = self.steps
            if self.repair_tick is None and self.target_lift_tick is not None:
                self.repair_tick = self.steps
        # Physics is diagnostic. The actuator policy keeps its full fixed budget.
        return False

    def report(self, reason):
        first = self.first_lift_cubes
        identity = "ambiguous" if first else "none"
        if len(first) == 1:
            identity = "released_cube" if first[0] == self.score.cube else "other_cube"
        return {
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
            "released_cube_lift_tick": self.target_lift_tick,
            "first_strict_intended_slot_hold_tick": self.first_strict_hold_tick,
            "same_cube_repair_tick": self.repair_tick,
            "prior_staging_disturbed_tick": self.disturb_tick,
            "prior_staging_retained_to_horizon": self.disturb_tick is None,
        }


def history_from(states):
    history = JointHistory()
    for state in states:
        history.advance(state)
    return history


def run_trial(
    sim, row, start, initial_rgb, cube, slot, staged, actor, cadence, *, explicit, observer=None
):
    import torch

    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise ValueError("Paired ACT failed exact pre-query restore")
    policy, preprocess = actor
    rollout = _RepairRollout(sim, row, policy.config, cube, slot, staged)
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
    with hook:
        while True:
            if explicit:
                observation[DESIRED_STAGING_SLOT] = np.asarray(slot, dtype=np.int64)
            if cue_valid and rollout.first_measured_close_tick is None:
                observation[REPAIR_PICKUP_CUE] = cue
            commands = _predict_macros(policy, preprocess, [observation], cadence)[0]
            before = rollout.steps
            if rollout.run_predictions(commands) is not None:
                if rollout.steps != LIMIT:
                    raise RuntimeError("Raw repair rollout ended before its scoring horizon")
                reason = "horizon"
                break
            dry_queries = 0 if rollout.steps > before else dry_queries + 1
            if dry_queries == MAX_QUERIES_WITHOUT_TICKS:
                reason = "zero_tick_query_stall"
                break
            observation = rollout.observe()
    result = rollout.report(reason)
    if observer is not None:
        result["pickup_cue"] = {
            "world_xyz": cue[:3].tolist() if cue_valid else None,
            "presence": presence if np.isfinite(presence) else None,
            "selected_proposals": sum(row["selected"] for row in proposals),
            "proposals_by_pre_close_query": proposals,
        }
    return result


def assay(sim, manifest, rows, actors, cadence, *, q_conditions=False, observer=None):
    for item, row, sample, physical in _frames(rows):
        if "admission" in item:
            yield item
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
        if cube in staged.values() or _staging_disturbed(Expert(sim), staged, *_cube_contacts(sim)):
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
            "native_seating_repair",
            len(staged),
            occupied_slots=tuple(sorted(staged)),
            motion_prehistory=motions,
        )
        result = (
            item
            | receipt
            | {
                "admission": "paired_trial",
                "protected_staged": staged,
                "joint_history_sha256": sha256(start.joint_history.tobytes()).hexdigest(),
                "motion_prehistory_sha256": sha256(motions.tobytes()).hexdigest(),
            }
        )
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
            )
        yield result


def summarize(rows):
    def compare(success):
        pairs = [(success(row["q"]), success(row["explicit"])) for row in rows]
        return {
            "q": sum(a for a, _ in pairs),
            "explicit": sum(b for _, b in pairs),
            "gains": sum(b and not a for a, b in pairs),
            "losses": sum(a and not b for a, b in pairs),
        }

    return {
        "paired_trials": len(rows),
        "first_lift_identity": {
            role: dict(Counter(row[role]["first_lift_identity"] for row in rows))
            for role in ("q", "explicit")
        },
        "first_lift_same_cube": compare(lambda x: x["first_lift_identity"] == "released_cube"),
        "strict_intended_slot_hold": compare(
            lambda x: x["first_strict_intended_slot_hold_tick"] is not None
        ),
        "same_cube_repair_after_lift": compare(lambda x: x["same_cube_repair_tick"] is not None),
        "same_cube_first_lift_and_repair": compare(
            lambda x: (
                x["first_lift_identity"] == "released_cube"
                and x["same_cube_repair_tick"] is not None
            )
        ),
        "prior_staging_retained_to_horizon": compare(
            lambda x: x["prior_staging_retained_to_horizon"]
        ),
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
    parser.add_argument("--explicit", type=Path, required=True)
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
    cadence = {"q": args.q_cadence, "explicit": args.explicit_cadence}
    checkpoints = {"q": args.q, "explicit": args.explicit}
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
    _validate_staged_policy(actors["q"][0], actors["explicit"][0], label="explicit")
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
                )
            )
            sources.append({"capture": str(manifest), "score": str(score.resolve())})
    paired = [row for row in rows if row["admission"] == "paired_trial"]
    write_json(
        args.report,
        {
            "objective": "native_seating_repair_raw_act_pair",
            "official_score_eligible": False,
            "split": "validation",
            "checkpoints": {role: str(path.resolve()) for role, path in checkpoints.items()},
            "cadence": cadence,
            "servo_ticks_per_role": LIMIT,
            "zero_tick_query_limit": MAX_QUERIES_WITHOUT_TICKS,
            "required_two_pad_lift_ticks": LIFT_HOLD_STEPS,
            "required_lift_height_m": LIFT_Z_M,
            "required_strict_stable_ticks": HOLD_STEPS,
            "explicit_goal_source": "recorded_issued_primary_staging_endpoint",
            "q_conditions_on_slot": args.q_condition_slot,
            "pickup_observer": str(args.pickup_observer.resolve())
            if observer is not None
            else None,
            "requested_seeds": len(seeds),
            "sources": sources,
            "admissions": dict(Counter(row["admission"] for row in rows)),
            "overall": summarize(paired),
            "by_initial_staged_count": {
                str(stage): summarize([row for row in paired if row["prior_staged_count"] == stage])
                for stage in sorted({row["prior_staged_count"] for row in paired})
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
