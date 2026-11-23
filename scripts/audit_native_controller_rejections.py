"""Trace actual B1 rejections on a fixed training roster, with sealed actuator parity."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from carried_yaw_pilot import load_adjustment
from native_held_release import write_json
from probe_compensated_grasp_full import OFFSETS, REPORT_SHA, TERMINAL, _FullProbe, _wave
from probe_native_teacher_pickup import _archive, _check_stock

from so101_diamond import macro_rollout as macro
from so101_diamond import motion
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

# A fixed contiguous block of the sealed train roster. Each domain gets all
# six face/arm combinations once. Outcome and rejection counts were not used.
ROSTER = {domain: tuple(range(offset + 36, offset + 42)) for domain, offset in OFFSETS.items()}
STALL_TICKS = 320
HOLD_RUN_TICKS = 32
NATIVE_POSITION_RESIDUAL = 0.28
POSITION_RESIDUAL_PER_METRE = 120
ROTATION_RESIDUAL_SCALE = 0.65


def _fit_summary(results, rotation_limit, initial):
    fits = []
    for result in results:
        p = float(np.linalg.norm(result.fun[:3]))
        r = float(np.linalg.norm(result.fun[3:]))
        fits.append(dict(
            position_mm=round(1000 * p / POSITION_RESIDUAL_PER_METRE, 4),
            rotation_deg=round(float(np.rad2deg(
                2 * np.arcsin(np.clip(r / (ROTATION_RESIDUAL_SCALE * np.sqrt(8)), 0, 1))
            )), 4),
            position_pass=p <= NATIVE_POSITION_RESIDUAL,
            rotation_pass=r <= rotation_limit,
            max_arm_delta_rad=round(float(np.max(np.abs(result.x - initial))), 5),
            evaluations=int(result.nfev),
            optimizer_status=int(result.status),
        ))
    return fits


def _timing(progress, rejections, end):
    ticks = sorted({0, *(event[0] for event in progress)})
    gaps = [(a, b) for a, b in zip(ticks, [*ticks[1:], end], strict=True) if b - a >= STALL_TICKS]
    first_hold = None
    hold_start = 0
    for i, event in enumerate(rejections):
        last = rejections[i - 1] if i else None
        contiguous = last and last["stop"] == event["start"] and last["role"] == event["role"]
        if not event["exact_hold"] or not contiguous or not last["exact_hold"]:
            hold_start = i
        if event["exact_hold"] and i - hold_start + 1 == HOLD_RUN_TICKS:
            first_hold = dict(
                start=rejections[hold_start]["start"], confirm=event["stop"], role=event["role"],
            )
            break
    first_stall = None
    if gaps:
        a, b = gaps[0]
        first_stall = dict(
            last_progress=a, confirmed=a + STALL_TICKS, next_progress=b if b in ticks else None,
        )
    return dict(
        last_progress=ticks[-1],
        first_stall=first_stall,
        first_exact_hold_run=first_hold,
        rejects_before_last_progress=sum(row["start"] < ticks[-1] for row in rejections),
        rejects_between_first_stall_confirmation_and_next_progress=sum(
            (first_stall["confirmed"] <= row["start"] < (first_stall["next_progress"] or end))
            for row in rejections
        ) if first_stall else 0,
    )


class _Trace(_FullProbe):
    active = None  # B1 policy/controller execution is serial. Rendering uses separate workers.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.progress = []
        self.rejections = []
        self.reasons = Counter()
        self.examples = {}
        self._solve = self.controller._solve_frame
        self.controller._solve_frame = self._observe_solve
        self._fits = None

    def _observe_solve(self, position, frame, initial, *, rotation_residual=motion.IK_ROTATION_RESIDUAL):
        self._fits = []
        try:
            return self._solve(position, frame, initial, rotation_residual=rotation_residual)
        except (ValueError, motion.MotionFailure) as error:
            self.solve_fault = dict(
                error=str(error), tick=self.steps, position_m=position.tolist(),
                rotation_limit=rotation_residual, fits=_fit_summary(self._fits, rotation_residual, initial),
            )
            raise
        finally:
            self._fits = None

    def _step_success(self, assembly_succeeded):
        before = int(self.lift_score.lifted.sum())
        result = super()._step_success(assembly_succeeded)
        after = int(self.lift_score.lifted.sum())
        if after > before:
            self.progress.append((self.steps, "new_unique_lift", after))
        return result

    def _sample_progress(self):
        before = self.peak_staging_cubes, self.peak_goal_cubes
        super()._sample_progress()
        for name, old, new in zip(
            ("new_peak_stage", "new_peak_goal"), before, (self.peak_staging_cubes, self.peak_goal_cubes), strict=True,
        ):
            if new > old:
                self.progress.append((self.steps, name, new))

    def _execute(self, prediction):
        if _Trace.active is not None:
            raise RuntimeError("The exact B1 observer requires serial macro execution")
        self.kind, self.failure, self.solve_fault = "undecoded", None, None
        _Trace.active = self
        try:
            return super()._execute(prediction)
        except (ValueError, motion.MotionFailure) as error:
            message = str(error)
            reason = "IK frame outside residual limits" if message.startswith("Unreachable pinch pose") else message
            self.failure = type(error).__name__, reason
            raise
        finally:
            _Trace.active = None

    def run_motion(self, prediction):
        start, count, before = self.steps, self.controller_failures, self.last_command.copy()
        try:
            return super().run_motion(prediction)
        finally:
            if self.controller_failures != count:
                query = self.tape[-1]
                if self.controller_failures != count + 1 or self.failure is None:
                    raise RuntimeError("A native controller failure lacks its rejected command")
                exception, reason = self.failure
                kind, role = self.kind, query["selected"]
                detail = self.solve_fault
                tests = detail["fits"] if detail else []
                fit_mask = tuple(sorted({
                    (fit["position_pass"], fit["rotation_pass"]) for fit in tests
                }))
                key = role, kind, exception, reason, fit_mask
                self.reasons[key] += 1
                if key not in self.examples:
                    self.examples[key] = len(self.examples), dict(
                        tick=start, query_tick=query["tick"], query_index=len(self.tape) - 1,
                        actuator_prefix=query["actuators_before"], observation_sha256=query["observation"],
                        chunk_sha256=query["chunk"], joint_target_channels=len(prediction) - MOTION_OUTPUT_SIZE,
                        peak_staged_at_fault=self.peak_staging_cubes,
                        solve=detail,
                    )
                self.rejections.append(dict(
                    start=start, stop=self.steps, role=role, query_index=len(self.tape) - 1,
                    reason_index=self.examples[key][0],
                    exact_hold=self.steps == start + 1 and np.array_equal(before, self.last_command),
                ))

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is None:
            return None
        if result["controller_failures"] != len(self.rejections):
            raise RuntimeError("A real controller rejection is missing")
        counts = []
        for key, count in self.reasons.items():
            role, kind, exception, reason, flags = key
            counts.append(dict(
                role=role, kind=kind, exception=exception, reason=reason, fit_pass_flags=flags,
                count=count, first=self.examples[key][1],
            ))
        result["rejection_audit"] = dict(
            rejections=self.rejections, counts=counts,
            progress=self.progress, timing=_timing(self.progress, self.rejections, self.steps),
        )
        return result


def _observe_native(args, original, factory, *, rollout_class=_Trace):
    solve = motion.least_squares
    decode = macro.decode_motion

    def watch_solve(*args, **kwargs):
        result = solve(*args, **kwargs)
        active = _Trace.active
        if active is not None and active._fits is not None:
            active._fits.append(result)
        return result

    def watch_decode(*args, **kwargs):
        result = decode(*args, **kwargs)
        if _Trace.active is not None:
            _Trace.active.kind = type(result).__name__
        return result

    with patch.object(motion, "least_squares", watch_solve), patch.object(macro, "decode_motion", watch_decode):
        return _wave(args, original, factory, rollout_class=rollout_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("paired_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=tuple(ROSTER), required=True)
    parser.add_argument("--device", default="cuda")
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
    original = _archive(args, ROSTER)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
    )
    rows = _observe_native(args, original, factory)["episodes"]
    if [row["seed"] for row in rows] != sorted(original):
        raise RuntimeError("The fixed family roster is incomplete")
    totals = Counter()
    cases = []
    for row in rows:
        seed = row["seed"]
        _check_stock(row, original[seed])
        query_trace = args.paired_report.parent / "q" / f"{seed}.json"
        query_parity = None
        if query_trace.is_file():
            old_queries = json.loads(query_trace.read_bytes())["queries"]
            if row["repair_pilot"]["queries"] != old_queries:
                raise RuntimeError(f"A native query receipt changed at {seed}")
            query_parity = True
        audit = row["rejection_audit"]
        for item in audit["counts"]:
            totals[item["role"]] += item["count"]
        cases.append(dict(
            seed=seed, group=row["group"], arm_profile=row["arm_profile"],
            terminal={key: row[key] for key in (*TERMINAL, "controller_failures")},
            actuator_sha256=row["repair_pilot"]["actuator_sha256"], archived_query_parity=query_parity,
            assembly_recovery_intervals=row["assembly_recovery_intervals"], **audit,
        ))
    write_json(args.output, dict(
        domain=args.domain, split="train", official_score_eligible=False, roster=ROSTER[args.domain],
        archived_report_sha256=REPORT_SHA[args.domain], full_actuator_parity=len(cases),
        rejections_by_role=dict(totals),
        stall_after_no_new_lifts_peak_stages_or_peak_goals=STALL_TICKS, exact_hold_run_ticks=HOLD_RUN_TICKS,
        exact_hold_definition="one native rejection tick with unchanged issued joint target",
        cases=cases,
    ))


if __name__ == "__main__":
    main()
