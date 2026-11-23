"""Pair one offline post-lift ACT requery with the native queued suffix."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import evaluate_seating_repair_pilot as b1
import numpy as np
from carried_yaw_pilot import load_adjustment
from native_held_release import write_json

from so101_diamond.expert import Expert
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore
from so101_diamond.motion_context import QUERY_BOUNDARY_INDEX
from so101_diamond.recovery import _integration
from so101_diamond.scene import CUBE_COUNT

WINDOW = 320
NO_BOUNDARY_LIMIT = 900
CONTROLS = {"grid": (1241014, 1241021), "continuous": (1251003, 1251004)}


def read_cohort(path, bundle, carried, scorer, staged):
    data = json.loads(path.read_text())
    domain = data["domain"]
    rollout = data["motion_rollout"]
    if (
        data["split"] != "validation"
        or not data["fixtures_only"]
        or Path(data["bundle"]).resolve() != bundle.resolve()
        or not rollout["reroute"]
        or not rollout["refresh_after_redirect"]
        or rollout["max_steps"] != 3600
        or any(
            Path(rollout[key]).resolve() != value.resolve()
            for key, value in (
                ("carried_checkpoint", carried),
                ("slot_feasibility_checkpoint", scorer),
                ("staged_slots_checkpoint", staged),
            )
        )
    ):
        raise ValueError("Expected the native B1 validation archive and identical checkpoints")
    rows = {}
    for case in data["episodes"]:
        fault = case["physical_fault"]
        if case["staged_cubes"] != 0 or fault["kind"] != "drop":
            continue
        snapshot = path.parent / case["snapshot"]
        archived_state = None
        if snapshot.is_file():
            with np.load(snapshot, allow_pickle=False) as payload:
                archived_state = b1._digest(payload["state"])
        rows[case["seed"]] = {
            "group": case["group"],
            "arm_profile": case["arm_profile"],
            "archived_drop": (fault["step"], fault["cube"]),
            "archived_query_tick": case["prefix_steps"],
            "archived_state": archived_state,
        }
    if len(rows) != 4:
        raise ValueError(f"Expected four archived drop cases in {domain}")
    control = {row["seed"]: row for row in data["trials"]}
    for seed in CONTROLS[domain]:
        case = control[seed]
        if not case["success"] or case["assembly_recovery_intervals"] or seed in rows:
            raise ValueError(f"Intact native control changed at seed {seed}")
        rows[seed] = {
            "group": case["group"],
            "arm_profile": case["arm_profile"],
            "archived_drop": None,
            "archived_query_tick": None,
            "archived_state": None,
        }
    return domain, rows


class LiftBoundary(b1._PilotRollout):
    cohort = None
    force_query = False

    def __init__(self, sim, seed, _group, *args, **kwargs):
        super().__init__(sim, seed, self.cohort[seed]["group"], *args, **kwargs)
        self.lift = self.boundary = self.first_release = None
        self.archive_query = None
        self.seat = None
        self.scores = None
        self.chunk_size = self.macro_index = 0

    def observe(self, renderer=None):
        if self.steps == self.cohort[self.seed]["archived_query_tick"]:
            self.archive_query = b1._digest(_integration(self.sim))
        return super().observe(renderer)

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        if self.lift is None and self.lift_score.lifted.any():
            lifted = np.flatnonzero(self.lift_score.lifted)
            self.lift = {
                "tick": self.steps,
                "cube": int(lifted[0]) if len(lifted) == 1 else None,
                "query": len(self.tape) - 1,
                "macro": self.macro_index,
                "actor": self.tape[-1]["selected"],
            }
        if self.lift and self.lift["cube"] is not None and self.first_release is None:
            _, touched = _cube_contacts(self.sim)
            if self.sim.cubes[self.lift["cube"]] not in touched:
                self.first_release = {
                    "tick": self.steps,
                    "commanded_open": bool(self.last_command[-1] >= b1.JAW_OPEN),
                }
        if self.scores is not None and self.seat is None:
            for score in self.scores:
                if score.observe():
                    self.seat = {"tick": self.steps, "cube": score.cube, "slot": score.slot}
                    break
        stop = self.boundary["tick"] + WINDOW if self.boundary else NO_BOUNDARY_LIMIT
        if self.steps >= stop:
            raise b1.macro._EpisodeDone(success)
        return success

    def run_motion(self, prediction):
        self.macro_index += 1
        start = self.steps
        faults = (
            self.controller_failures,
            self.gripper_recoveries,
            self.line_recovery_attempts,
            self.joint_target_recoveries,
        )
        result = super().run_motion(prediction)
        if self.lift is None or self.boundary is not None or self.lift["tick"] <= start:
            return result
        pending = self.chunk_size - self.macro_index
        cube = self.lift["cube"]
        if self.lift["actor"] != "q":
            status = "specialist_lift"
        elif result is not None or faults != (
            self.controller_failures,
            self.gripper_recoveries,
            self.line_recovery_attempts,
            self.joint_target_recoveries,
        ):
            status = "native_interrupt"
        elif cube is None or self.lift_score.pad_support(self.sim)[cube] != 3 or self.first_release:
            status = "contact_lost_before_boundary"
        elif not pending:
            status = "native_chunk_end"
        elif self.learned_query_boundaries and prediction[QUERY_BOUNDARY_INDEX] > 0:
            status = "native_learned_refresh"
        else:
            status = "awaiting_native_refresh"
        self.boundary = {
            "tick": self.steps,
            "query": len(self.tape) - 1,
            "macro": self.macro_index,
            "pending": pending,
            "status": status,
            "actuators_sha256": self.controls.hexdigest(),
            "integration_sha256": b1._digest(_integration(self.sim)),
            "joint_history_sha256": b1._digest(self.history.samples()),
            "motion_history_sha256": b1._digest(self.motion_history.observe()),
        }
        probe = Expert(self.sim)
        self.scores = [_PlacementScore(probe, body, {}) for body in range(CUBE_COUNT)]
        return result

    def run_predictions(self, predictions):
        self.chunk_size, self.macro_index = len(predictions), 0
        stock_refresh = self.primary_adjustment.refresh_after_motion

        def refresh(start, end, start_jaw, end_jaw, pending):
            native = stock_refresh(start, end, start_jaw, end_jaw, pending)
            mark = self.boundary
            if mark and mark["status"] == "awaiting_native_refresh" and mark["tick"] == end:
                mark["status"] = (
                    "native_redirect_refresh"
                    if native
                    else "forced_requery"
                    if self.force_query
                    else "continued_queue"
                )
                return native or self.force_query
            return native

        with patch.object(self.primary_adjustment, "refresh_after_motion", refresh):
            report = super().run_predictions(predictions)
        if self.boundary and self.boundary["status"] == "awaiting_native_refresh":
            self.boundary["status"] = "no_native_refresh_hook"
        if report is not None:
            report["first_lift_requery"] = {
                "lift": self.lift,
                "boundary": self.boundary,
                "first_release": self.first_release,
                "first_strict_seat": self.seat,
                "archive_query_sha256": self.archive_query,
            }
        return report


def run_arm(args, factory, rows, *, force):
    native_evaluate = b1.macro.evaluate_macro
    native_sim = b1.macro.DiamondSim

    class SelectedSim(native_sim):
        def reset(self, seed, _group, *, domain):
            return super().reset(seed, rows[seed]["group"], domain=domain)

    def evaluate(checkpoint, device, group, _seeds, *values, **options):
        return native_evaluate(checkpoint, device, group, tuple(rows), *values, **options)

    with (
        patch.object(b1, "_PilotRollout", LiftBoundary),
        patch.object(LiftBoundary, "cohort", rows),
        patch.object(LiftBoundary, "force_query", force),
        patch.object(b1.macro, "evaluate_macro", evaluate),
        patch.object(b1.macro, "DiamondSim", SelectedSim),
    ):
        return b1._run_b1(args, factory, None, None)["episodes"]


def verify(rows, native, refreshed):
    counts = Counter()
    details = []
    for before, after in zip(native, refreshed, strict=True):
        seed = before["seed"]
        expected = rows[seed]
        for key in ("group", "arm_profile", "domain", "seed"):
            if before[key] != after[key] or (key in expected and before[key] != expected[key]):
                raise ValueError(f"Different reset identities at seed {seed}")
        stock, trial = (row["first_lift_requery"] for row in (before, after))
        base_trace, test_trace = (row["repair_pilot"] for row in (before, after))
        a, b = stock["boundary"], trial["boundary"]
        if trial["lift"] != stock["lift"] or (a is None) != (b is None):
            raise ValueError(f"First lift changed before intervention at seed {seed}")
        active = b is not None and b["status"] == "forced_requery"
        if active:
            tick, query = b["tick"], b["query"]
            native_after = base_trace["queries"][query + 1 :]
            if (
                a != (b | {"status": "continued_queue"})
                or base_trace["queries"][: query + 1] != test_trace["queries"][: query + 1]
                or (native_after and native_after[0]["tick"] <= tick)
                or test_trace["queries"][query + 1]["tick"] != tick
                or test_trace["queries"][query + 1]["actuators_before"] != b["actuators_sha256"]
            ):
                raise ValueError(
                    f"Native queued-suffix prefix differs before requery at seed {seed}"
                )
        elif before != after:
            raise ValueError(f"Unintervened case changed at seed {seed}")
        physical = expected["archived_drop"]
        release = stock["first_release"]
        archived_match = physical is None or (
            release is not None
            and not release["commanded_open"]
            and stock["lift"] is not None
            and (release["tick"], stock["lift"]["cube"]) == physical
        )
        state_match = expected["archived_state"] is None or (
            stock["archive_query_sha256"] == expected["archived_state"]
        )
        counts.update(
            pairs=1,
            archive_drop_matches=physical is not None and archived_match,
            archive_drop_mismatches=physical is not None and not archived_match,
            archive_state_matches=expected["archived_state"] is not None and state_match,
            forced_requeries=active,
        )
        status = b["status"] if b else "no_completed_lift_boundary"
        counts[status] += 1
        if active and archived_match and state_match:
            qseat, eseat = (row["first_strict_seat"] is not None for row in (stock, trial))
            counts.update(
                eligible_pairs=1,
                native_seats=qseat,
                refreshed_seats=eseat,
                gains=eseat and not qseat,
                losses=qseat and not eseat,
            )
        details.append(
            {
                "seed": seed,
                "expected": expected,
                "archive_drop_matches": archived_match,
                "archive_state_matches": state_match,
                "native": before,
                "refreshed": after,
            }
        )
    return dict(counts), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    parser.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    args.task, args.mode = "repair", "off"
    args.compress_after_stage_three = False
    args.stock_compression = "off"
    args.split, args.seed_offset = "validation", 0
    args.domain, rows = read_cohort(
        args.fixtures,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    args.episodes = len(rows)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    native = run_arm(args, factory, rows, force=False)
    branch = run_arm(args, factory, rows, force=True)
    summary, details = verify(rows, native, branch)
    write_json(
        args.report,
        {
            "official_score_eligible": False,
            "domain": args.domain,
            "window_ticks": WINDOW,
            "no_boundary_limit": NO_BOUNDARY_LIMIT,
            "fixtures": str(args.fixtures.resolve()),
            "summary": summary,
            "pairs": details,
        },
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
