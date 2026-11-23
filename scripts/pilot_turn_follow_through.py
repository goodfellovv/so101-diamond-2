"""Capture and pair exact post-regrasp TURN failures selected by a frozen RGB shadow."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from audit_native_drop_gate import (
    JAW_RELEASE_RAD,
    TURN_TRUTH_BLUE_UP_MIN,
    _audit_query_hook,
    _observer,
    _report_scalar,
    _score_turn_cases,
    _ShadowWatch,
)
from collect_counterfactual_selector import _stock_window, _Window
from collect_native_causal_recovery import PREFIX_STEPS, WITNESS_STEPS
from collect_native_down_turn import _native_prefixes, _teacher_plan
from native_held_release import _check_policy, _read_start, write_json
from probe_native_causal_recovery import _candidate, _native, _ShortRollout

from so101_diamond import macro_rollout
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.held_turn_demo import _released_at_turn, _verify_end
from so101_diamond.learning import SPLIT_SIZE, _create_dataset, _load_act, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    _integration,
    _restore,
    _snapshot,
    _write_recovery,
    _write_recovery_sidecars,
    _write_snapshot,
)
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

OBJECTIVE = "post_regrasp_turn_shadow"
EVENT = "reopened_still_side"
OFFSETS = {
    "train": {"grid": 951_000, "continuous": 952_000},
    "validation": {"grid": 261_000, "continuous": 271_000},
}


def _gate_case(cases, trace, step, last_open):
    if not trace or not trace[-1].get("turn_side_released"):
        return None
    case = next(
        (row for row in reversed(cases) if row["next_open"] == last_open and row["first_regrasp"]),
        None,
    )
    if case is None:
        return None
    # Only the executed-command boundaries and prefix sensor samples enter this test.
    sensed = _score_turn_cases([case.copy()], trace, step)[0]["rgb"]
    return (
        case
        if (
            sensed["outcome"] == "side_released_after_regrasp"
            and sensed["side_released_after_at"] == step
        )
        else None
    )


class _Capture(_ShadowWatch):
    audit_turn = True
    sample_every_ticks = 12

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = None
        self.gate = None

    def audit_query(self, observation, classify, q_phase=None, q_poses=None):
        super().audit_query(observation, classify, q_phase, q_poses)
        if (
            self.window is not None
            or self.hold_started_at is not None
            or self.steps + WITNESS_STEPS > self.limit
            or self.last_command[-1] < JAW_RELEASE_RAD
            or not (
                case := _gate_case(
                    self.turn_cases,
                    self.periodic_trace,
                    self.steps,
                    self.opened_at,
                )
            )
        ):
            return
        if self.history is None or self.motion_history is None:
            raise ValueError("The frozen Q must supply real joint and motion histories")
        start = _snapshot(
            self.sim,
            self.history,
            self.steps,
            EVENT,
            0,
            motion_prehistory=self.motion_history.observe(),
        )
        self.window = _Window(
            start,
            "turn",
            {
                "rgb": np.stack([observation[key] for key in CAMERA_KEYS]),
                "q": observation[STATE].copy(),
            },
        )
        self.gate = {
            "opening_step": case["opening_step"],
            "first_regrasp": case["first_regrasp"],
            "next_open": case["next_open"],
            "sensor": self.periodic_trace[-1].copy(),
            # Record physics behind the sensor decision. It never determines admission.
            "turn_cube": case["opening"]["physical_cube"],
            "prior_stable_pairs": sorted(self.stable),
        }

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        window = self.window
        if window is not None and window.terminal is None:
            window.actions.append(self.last_command.copy())
            if success or len(window.actions) == WITNESS_STEPS:
                window.terminal = _integration(self.sim)
                window.goal_hold = self.sim._hold
                window.completed = success
        return success

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            for key in (
                "turn_follow_through",
                "drop_audit",
                "periodic_drop_audit",
                "executed_openings",
            ):
                result.pop(key, None)
            if self.window is not None:
                if self.window.terminal is None:
                    raise RuntimeError("A selected native TURN window has no exact endpoint")
                self.candidates[self.seed] = self.window, self.gate
            result["turn_gate_step"] = self.window.start.step if self.window else None
        return result


def collect(args):
    offset = OFFSETS[args.split][args.domain] if args.seed_offset is None else args.seed_offset
    requested = seeds(args.split, offset, args.seeds)
    args.audit_turn_follow_through = True
    args.witness_steps, args.min_pinch_height_mm = WITNESS_STEPS, 55
    query = _audit_query_hook(macro_rollout._predict_assembly_handoff, _observer(args))
    with patch.object(macro_rollout, "_predict_assembly_handoff", query):
        windows, trials = _native_prefixes(args, requested, watch=_Capture, group="mixed")
    episodes = []
    with DiamondSim() as sim:
        for trial in trials:
            saved = windows.pop(trial["seed"], None)
            if saved is None:
                continue
            window, gate = saved
            _restore(sim, window.start)
            occupied = staged_assignments(Expert(sim))
            start = replace(
                window.start,
                staged_count=len(occupied),
                occupied_slots=tuple(sorted(occupied)),
            )
            tape, executed = _stock_window(sim, window)
            index = len(episodes)
            witness = f"witnesses/episode-{index:06d}.npz"
            inputs = f"observations/episode-{index:06d}.npz"
            _save(args.root / witness, tape)
            _save(args.root / inputs, window.inputs)
            episodes.append(
                {
                    **{key: trial[key] for key in ("seed", "domain", "group", "arm_profile")},
                    "event": EVENT,
                    "turn_cube": gate["turn_cube"],
                    "physical_fault": {"kind": EVENT, "cube": gate["turn_cube"]},
                    "gate": gate,
                    "prefix_steps": start.step,
                    "staged_cubes": start.staged_count,
                    "occupied_slots": start.occupied_slots,
                    "occupied": occupied,
                    "prior_staging_settled": occupied.items() <= set(gate["prior_stable_pairs"]),
                    "native_full_success": trial["success"],
                    "native_goal_at_tick": executed if window.completed else None,
                    "native_executed_ticks": executed,
                    "witness_steps": WITNESS_STEPS,
                    "snapshot": _write_snapshot(args.root, index, start),
                    "witness": witness,
                    "observations": inputs,
                }
            )
    write_json(
        args.root / "generation.json",
        {
            "objective": OBJECTIVE,
            "split": args.split,
            "domain": args.domain,
            "seed_start": requested.start,
            "seed_stop": requested.stop,
            "bundle": str(args.bundle.resolve()),
            "native_prefix_ticks": PREFIX_STEPS,
            "native_window_ticks": WITNESS_STEPS,
            "servo_sample_ticks": _Capture.sample_every_ticks,
            "gate": (
                "First fresh clear Q side-released frame after an executed station open, station "
                "regrasp and reopen, with no prior confident held-blue-up or earlier/concurrent "
                "blue-up release. At most one per seed. No physics or end-outcome admission filter."
            ),
            "observers": {
                name: str(getattr(args, name).resolve())
                for name in (
                    "carried_yaw_checkpoint",
                    "slot_feasibility_checkpoint",
                    "staged_slots_checkpoint",
                )
            },
            "trials": trials,
            "episodes": episodes,
        },
        default=_report_scalar,
    )


def _manifest(source, split):
    path = (source / "generation.json" if source.is_dir() else source).resolve()
    report = json.loads(path.read_text())
    allowed = seeds(split, 0, SPLIT_SIZE)
    low, high = report["seed_start"], report["seed_stop"]
    rows = report["episodes"]
    if (
        report["objective"] != OBJECTIVE
        or report["split"] != split
        or report["native_window_ticks"] != WITNESS_STEPS
        or not allowed.start <= low < high <= allowed.stop
        or len({row["seed"] for row in rows}) != len(rows)
        or not all(low <= row["seed"] < high and row["domain"] == report["domain"] for row in rows)
    ):
        raise ValueError(f"Expected disjoint {split} TURN gate fixtures in {path}")
    return path, report


class _TurnWindowRollout(_ShortRollout):
    def __init__(self, *args, turn_cube, **kwargs):
        super().__init__(*args, **kwargs)
        self.turn_cube = turn_cube
        self.first_regrasp = self.first_release = self.first_upright = self.first_goal = None
        self.upright_ticks = 0
        self.initial_turn_pose = None
        if turn_cube is not None:
            self.initial_turn_pose = {
                "released_at_turn": _released_at_turn(
                    self.sim, turn_cube, *_cube_contacts(self.sim)
                ),
                "blue_face_up_dot": float(self.sim.cube_rotations.as_matrix()[turn_cube, 2, 2]),
            }

    def _step_success(self, assembly_succeeded):
        if assembly_succeeded and self.first_goal is None:
            self.first_goal = self.steps
        return super()._step_success(assembly_succeeded)

    def _measure_staging(self, supported, touched):
        super()._measure_staging(supported, touched)
        cube = self.turn_cube
        if cube is None:
            return
        if (
            self.first_regrasp is None
            and self.lift_score.held[cube] >= macro_rollout.LIFT_HOLD_STEPS
        ):
            self.first_regrasp = self.steps
        released = _released_at_turn(self.sim, cube, supported, touched)
        if self.first_regrasp is not None and released and self.first_release is None:
            self.first_release = self.steps
        upright = (
            released and self.sim.cube_rotations.as_matrix()[cube, 2, 2] >= TURN_TRUTH_BLUE_UP_MIN
        )
        self.upright_ticks = self.upright_ticks + 1 if upright else 0
        if self.first_upright is None and self.upright_ticks >= HOLD_STEPS:
            self.first_upright = self.steps

    def score(self, event):
        return super().score(event) | {
            "initial_physical_turn_pose": self.initial_turn_pose,
            "physical_same_cube_regrasp_at": self.first_regrasp,
            "physical_same_cube_release_at": self.first_release,
            "physical_same_cube_upright_at_turn_at": self.first_upright,
            "first_strict_full_goal_at": self.first_goal,
        }


def probe(args):
    import torch

    actor = _load_act(str(args.candidate), args.device)[:2]
    _check_policy(actor[0], args.motions_per_query)
    paired, seen = [], set()
    with DiamondSim() as sim, torch.inference_mode():
        for source in args.fixtures:
            manifest, report = _manifest(source, "validation")
            for row in report["episodes"]:
                if row["seed"] in seen:
                    raise ValueError(f"Duplicate sensor-selected seed {row['seed']}")
                seen.add(row["seed"])
                rollout = partial(_TurnWindowRollout, turn_cube=row["turn_cube"])
                options = {"require_loose": False, "rollout_type": rollout}
                start, occupied, _, stock = _native(sim, manifest, row, WITNESS_STEPS, **options)
                candidate = _candidate(
                    sim,
                    start,
                    row,
                    occupied,
                    actor,
                    args.motions_per_query,
                    WITNESS_STEPS,
                    **options,
                )
                paired.append({"fixture": row, "archived_native": stock, "candidate": candidate})
    scores = {}
    for name in ("archived_native", "candidate"):
        branch = [row[name] for row in paired]
        scores[name] = {
            "same_cube_regrasp": sum(
                row["physical_same_cube_regrasp_at"] is not None for row in branch
            ),
            "same_cube_upright": sum(
                row["physical_same_cube_upright_at_turn_at"] is not None for row in branch
            ),
            "same_cube_upright_preserving_originals": sum(
                row["physical_same_cube_upright_at_turn_at"] is not None
                and row["original_staging_first_disturbed_at"] is None
                for row in branch
            ),
            "new_released_stable_slot": sum(
                row["first_new_stable_slot"] is not None for row in branch
            ),
            "new_slot_preserving_originals": sum(row["success"] for row in branch),
            "full_goal_within_window": sum(
                row["first_strict_full_goal_at"] is not None for row in branch
            ),
        }
    write_json(
        args.report,
        {
            "objective": OBJECTIVE,
            "candidate": str(args.candidate),
            "candidate_motions_per_query": args.motions_per_query,
            "window_ticks": WITNESS_STEPS,
            "pairs": len(paired),
            "known_same_cube": sum(row["fixture"]["turn_cube"] is not None for row in paired),
            "overall": scores,
            "episodes": paired,
        },
        default=_report_scalar,
    )


def render(args):
    path, report = _manifest(args.source, "train")
    notes, rows, plans, contexts, histories = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for row in report["episodes"]:
                cube = row["turn_cube"]
                note = {"seed": row["seed"], "admitted": False}
                notes.append(note)
                if cube is None or not row["prior_staging_settled"]:
                    note["reason"] = (
                        "no_same_cube_identity" if cube is None else "unsettled_prior_mapping"
                    )
                    continue
                start = replace(_read_start(sim, path, row), event=EVENT)
                occupied = {int(slot): cube for slot, cube in row["occupied"].items()}
                witness = SimpleNamespace(start=start, cube=cube, occupied=occupied)
                try:
                    plan = _teacher_plan(sim, witness)
                except ExpertFailure as error:
                    note["reason"] = str(error).split(":")[0]
                    continue
                if len(plan.actions) > WITNESS_STEPS:
                    note["reason"] = "teacher_exceeded_320_tick_window"
                    continue
                if dataset is None:
                    dataset = _create_dataset(
                        args.root,
                        f"local/diamond-turn-gate-{report['domain']}",
                        use_videos=True,
                    )
                snapshot, context = _write_recovery(
                    sim,
                    dataset,
                    args.root,
                    len(rows),
                    start,
                    plan,
                    verify=partial(_verify_end, cube=cube, occupied=occupied),
                    use_videos=True,
                )
                recorded = {
                    key: value
                    for key, value in row.items()
                    if key not in ("observations", "witness")
                }
                rows.append(recorded | {"snapshot": snapshot, "steps": len(plan.actions)})
                plans.append(plan)
                contexts.append(context)
                histories.append(start.motion_prehistory)
                note["admitted"] = True
        finally:
            if dataset is not None:
                dataset.finalize()
    if plans:
        _write_recovery_sidecars(args.root, rows, plans, contexts, histories)
    write_json(
        args.root / "generation.json",
        {
            "objective": OBJECTIVE,
            "split": "train",
            "domain": report["domain"],
            "outcome": "verified_post_regrasp_second_quarter",
            "source": str(path),
            "train_seed_start": report["seed_start"],
            "train_seed_stop": report["seed_stop"],
            "captured": len(notes),
            "rendered": len(rows),
            "admissions": notes,
            "episodes": rows,
        },
        default=_report_scalar,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect")
    capture.add_argument("bundle", type=Path)
    capture.add_argument("root", type=Path)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        capture.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    capture.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    capture.add_argument("--split", choices=OFFSETS, default="validation")
    capture.add_argument("--seed-offset", type=int)
    capture.add_argument("--seeds", type=int, default=16)
    capture.add_argument("--device", default="cuda")
    teacher = commands.add_parser("render")
    teacher.add_argument("source", type=Path)
    teacher.add_argument("root", type=Path)
    pair = commands.add_parser("probe")
    pair.add_argument("candidate", type=Path)
    pair.add_argument("fixtures", type=Path, nargs="+")
    pair.add_argument("--report", type=Path, required=True)
    pair.add_argument("--motions-per-query", type=int, default=3)
    pair.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "probe":
        if args.motions_per_query < 1:
            parser.error("Use a positive motion cadence")
        probe(args)
        return
    if args.command == "collect" and not 1 <= args.seeds <= 32:
        parser.error("Use at most 32 starts per launch")
    target = args.root.resolve()
    if target.exists():
        parser.error("Choose a new output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as scratch:
        args.root = Path(scratch) / "result"
        (collect if args.command == "collect" else render)(args)
        if target.exists():
            raise FileExistsError(target)
        args.root.rename(target)


if __name__ == "__main__":
    main()
