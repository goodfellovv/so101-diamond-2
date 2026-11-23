"""Passively find high, open zero-motion recovery PoseMoves on sealed B1 train failures."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from audit_native_controller_rejections import ROSTER as PRIOR_ROSTER
from audit_native_controller_rejections import _Trace, _observe_native
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_compensated_grasp_full import OFFSETS, REPORT_SHA, TERMINAL
from probe_native_teacher_pickup import _archive, _check_stock

from so101_diamond import macro_rollout as macro
from so101_diamond.motion import MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.recovery import STATE_SPEC, _integration
from so101_diamond.signed_grasp import sha256_file

MIN_HEIGHT_M = 0.09
MIN_JAW_RAD = 0.28
LONG_FAILURES = 1000
MAX_FAMILIES = 10
HORIZON = 3600
RECOVERY_ROLE = "assembly_recovery"
ROSTER = {domain: tuple(range(offset, offset + 48)) for domain, offset in OFFSETS.items()}


def _prior_counts(path, archive):
    counts = {
        seed: row["q"]["controller_failures"] for seed, row in archive.items()
        if "controller_failures" in row["q"]
    }
    if path is not None:
        report = json.loads(path.read_bytes())
        if report["split"] != "train":
            raise ValueError("The optional controller count receipt must be stock train data")
        for row in report["episodes"]:
            seed = row["seed"]
            _check_stock(row, archive[seed])
            count = row["controller_failures"]
            if not isinstance(count, int) or count < 0 or (seed in counts and counts[seed] != count):
                raise ValueError(f"Invalid or conflicting controller count at {seed}")
            counts[seed] = count
    return counts


def _rank(archive, counts, prior):
    ledger = {}
    for seed, row in sorted(archive.items()):
        q = row["q"]
        reason = (
            "previous_passive_audit" if seed in prior else "strict_success" if q["success"] else
            "shorter_than_stock_horizon" if q["steps"] != HORIZON else "outside_fixed_budget"
        )
        ledger[seed] = dict(
            seed=seed, group=row["group"], arm_profile=row["arm_profile"], stock_success=q["success"],
            stock_ticks=q["steps"], stock_controller_failures=counts.get(seed), completed_primary_q_spans=q["q_spans"],
            stock_peak_staged=q["peak_cubes_in_staging_tolerance"], status=reason,
        )

    def priority(row):
        count = row["stock_controller_failures"]
        count_band = 1 if count is None else 0 if count >= LONG_FAILURES else 2
        return (
            count_band, row["stock_peak_staged"] >= 4, row["completed_primary_q_spans"], row["seed"],
        )

    requested = sorted(
        (row for row in ledger.values() if row["status"] == "outside_fixed_budget"), key=priority,
    )[:MAX_FAMILIES]
    for rank, row in enumerate(requested, 1):
        row.update(status="requested", selection_rank=rank)
    return [row["seed"] for row in requested], list(ledger.values())


def _streaks(ticks):
    runs = [
        [tick for _, tick in span]
        for _, span in groupby(enumerate(ticks), key=lambda item: item[1] - item[0])
    ]
    return dict(
        count=len(ticks), first_contiguous_count=len(runs[0]) if runs else 0,
        longest_contiguous_count=max(map(len, runs), default=0),
    )


class _HighOpenTrace(_Trace):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.high_open_ticks = []
        self.rotation_ticks = []
        self.first_high_open = None
        self.first_rotation = None
        self._pending_high_open = None

    def observe(self, renderer=None):
        observation = super().observe(renderer)
        self._query_q = np.asarray(observation["observation.state"]).copy()
        return observation

    def _execute(self, prediction):
        tick = self.steps
        try:
            return super()._execute(prediction)
        except (ValueError, MotionFailure):
            if (
                self.steps == tick and self.kind == "PoseMove" and self.tape[-1]["selected"] == RECOVERY_ROLE
                and self.assembly_recovery_routing.started_at is not None
            ):
                self._pending_high_open = self._capture(prediction)
            raise

    def _capture(self, prediction):
        raw = np.asarray(prediction)
        requested = macro.decode_motion(
            raw[:MOTION_OUTPUT_SIZE], self.sim.limits, self.limit - self.steps, spatial=self.spatial,
        )
        if not isinstance(requested, PoseMove) or self.adjust_primary:
            raise RuntimeError("Audit requires the native unadjusted recovery PoseMove")
        q = self.sim.state.copy()
        pinch = self.sim.data.site("pinch")
        if min(pinch.xpos[2], requested.position[2]) < MIN_HEIGHT_M or min(
            q[-1], self.last_command[-1], requested.gripper,
        ) < MIN_JAW_RAD:
            return None
        detail = self.solve_fault
        fits = detail["fits"] if detail else []
        rotation_only = any(fit["position_pass"] and not fit["rotation_pass"] for fit in fits)
        rotation_only &= not any(fit["position_pass"] and fit["rotation_pass"] for fit in fits)
        if self.first_high_open is not None and (not rotation_only or self.first_rotation is not None):
            return rotation_only, None
        integration = _integration(self.sim)
        joints = self.history.samples()
        motion = self.motion_history.observe()
        snapshot = dict(
            tick=self.steps, macro_index=self.macros, query_index=len(self.tape) - 1, query=self.tape[-1],
            exact_macro_actuator_prefix_sha256=self.controls.hexdigest(),
            raw_act_row=raw.tolist(), raw_act_row_dtype=raw.dtype.str, raw_act_row_sha256=_digest(raw),
            query_measured_q_rad=self._query_q.tolist(), measured_q_rad=q.tolist(),
            commanded_q_rad=self.last_command.tolist(),
            measured_pinch_xyz_m=pinch.xpos.tolist(), measured_pinch_rotation=pinch.xmat.reshape(3, 3).tolist(),
            target_xyz_m=requested.position.tolist(), target_rotation=requested.frame.tolist(),
            target_jaw_rad=float(requested.gripper), target_steps=requested.steps, target_settle=requested.settle,
            native_error=self.failure, native_ik=detail, position_fit_rotation_rejected=rotation_only,
            integration=integration.tolist(), integration_sha256=_digest(integration), state_spec=int(STATE_SPEC),
            goal_hold=self.sim._hold, joint_history_rad=joints.tolist(), joint_history_sha256=_digest(joints),
            motion_history=motion.tolist(), motion_history_sha256=_digest(motion),
            peak_staged=self.peak_staging_cubes, unique_lifts=int(self.lift_score.lifted.sum()),
        )
        return rotation_only, snapshot

    def run_motion(self, prediction):
        self._pending_high_open = None
        try:
            return super().run_motion(prediction)
        finally:
            pending = self._pending_high_open
            if pending is not None and self.rejections[-1]["exact_hold"]:
                tick = self.rejections[-1]["start"]
                rotation_only, snapshot = pending
                self.high_open_ticks.append(tick)
                if self.first_high_open is None:
                    self.first_high_open = snapshot
                if rotation_only:
                    self.rotation_ticks.append(tick)
                    if self.first_rotation is None:
                        self.first_rotation = snapshot

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result["high_open_pose_audit"] = dict(
                all_high_open=_streaks(self.high_open_ticks),
                rotation_fit_rejections=_streaks(self.rotation_ticks),
                first_high_open=self.first_high_open, first_rotation_fit_rejection=self.first_rotation,
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "paired_report", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", choices=tuple(ROSTER), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stock-q-counts", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    vars(args).update(
        split="train", seed_offset=OFFSETS[args.domain], episodes=48, mode="off",
        task="repair", stock_compression="off", compress_after_stage_three=False,
        audit_staged_grasps=False, protect_staged_grasps=False, recover_after_staged_grasp=True,
    )
    archive = _archive(args, ROSTER)
    counts = _prior_counts(args.stock_q_counts, archive)
    requested, ledger = _rank(archive, counts, PRIOR_ROSTER[args.domain])
    selected = {seed: archive[seed] for seed in requested}
    cases = []
    if selected and not args.preflight_only:
        factory, _ = load_adjustment(
            args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
            feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
        )
        rows = _observe_native(args, selected, factory, rollout_class=_HighOpenTrace)["episodes"]
        if [row["seed"] for row in rows] != sorted(selected):
            raise RuntimeError("An archival family was not replayed exactly once")
        for row in rows:
            seed = row["seed"]
            _check_stock(row, selected[seed])
            if seed in counts and row["controller_failures"] != counts[seed]:
                raise RuntimeError(f"Baseline controller count differs at {seed}")
            audit = row["high_open_pose_audit"]
            cases.append(dict(
                seed=seed, group=row["group"], arm_profile=row["arm_profile"],
                status="found" if audit["first_high_open"] else "no_qualifying_high_open_rejection",
                terminal={key: row[key] for key in (*TERMINAL, "controller_failures")},
                reset_integration_sha256=row["reset_integration_sha256"],
                reset_observation_sha256=row["repair_pilot"]["queries"][0]["observation"],
                actuator_sha256=row["repair_pilot"]["actuator_sha256"],
                assembly_recovery_intervals=row["assembly_recovery_intervals"],
                native_rejection_reasons=row["rejection_audit"]["counts"], **audit,
            ))
    write_json(args.output, dict(
        split="train", domain=args.domain, official_score_eligible=False, passive_only=True,
        archive_sha256=REPORT_SHA[args.domain], preflight_only=args.preflight_only,
        stock_count_receipt_sha256=sha256_file(args.stock_q_counts) if args.stock_q_counts else None,
        selection_rule=(
            "exclude prior audit12 and require a strict stock failure at 3600 ticks; count bands >=1000, "
            "unknown, <1000; below peak stage 4 first, then fewest completed primary-Q spans, then seed"
        ),
        known_controller_counts=len(counts), high_open_min_height_m=MIN_HEIGHT_M, high_open_min_jaw_rad=MIN_JAW_RAD,
        requested_in_rank_order=requested, full_reset_actuator_terminal_parity=len(cases),
        no_qualifying_families=sum(row["status"] != "found" for row in cases),
        families=ledger, cases=cases,
    ))


if __name__ == "__main__":
    main()
