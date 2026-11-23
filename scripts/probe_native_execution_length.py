""""Compare one early Q requery against native B1 on sealed training starts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_paired_native_success import EPISODES, HORIZON, OFFSETS, _digest_file
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import (
    JAW_OPEN,
    _digest,
    _Gate,
    _known_slots,
    _PilotRollout,
    _run_b1,
)
from native_held_release import write_json
from probe_native_phase_next_stage import (
    CLEAR_HEIGHT_M,
    OPTICAL_HELD_MAX,
    REPORT_SHA,
    STAGING_SEEDS,
    WINDOW,
    Canary as PhaseCanary,
    _json_hash,
)

from so101_diamond import macro_rollout as macro
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.recovery import _integration
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS

LENGTHS = (2, 4, 6)
PER_DOMAIN = 6
DISTILL_SCHEMA = "so101_paired_native_q_queries_v1"


def _roster(rows, excluded):
    choices = sorted(rows, key=lambda row: row["seed"])
    selected = [row["seed"] for row in choices if row["seed"] not in excluded][:PER_DOMAIN]
    if len(selected) != PER_DOMAIN or len(set(selected)) != PER_DOMAIN:
        raise ValueError("Insufficient distinct, unused training families")
    return {seed: 2 + (index % 2) for index, seed in enumerate(selected)}


def _sources(args):
    report_sha = _digest_file(args.paired_report)
    if report_sha != REPORT_SHA[args.domain]:
        raise ValueError("Expected the sealed paired96 report for this domain")
    report = json.loads(args.paired_report.read_bytes())
    source_seeds = list(range(OFFSETS[args.domain], OFFSETS[args.domain] + EPISODES))
    if (
        report["split"] != "train"
        or report["source"] != "3d4f6f1"
        or report["domain"] != args.domain
        or report["horizon"] != HORIZON
        or [row["seed"] for row in report["rows"]] != source_seeds
        or not report["staged_grasp_recovery"]
    ):
        raise ValueError("Paired96 runtime identity or family coverage differs")
    distill = json.loads(args.distill_receipt.read_bytes())
    if (
        distill["schema"] != DISTILL_SCHEMA
        or distill["split"] != "train"
        or {domain: entry["sha256"] for domain, entry in distill["source_reports"].items()}
        != REPORT_SHA
    ):
        raise ValueError("Expected the exact native query-distillation source receipt")
    trajectories = distill["trajectories"]
    fit = {row["seed"] for row in trajectories if row["partition"] == "fit"}
    holdout = {row["seed"] for row in trajectories if row["partition"] == "q_holdout"}
    if (
        len(trajectories) != 26
        or len(fit) != 24
        or len(holdout) != 2
        or fit & holdout
        or set(distill["holdout_q_seeds"]) != holdout
    ):
        raise ValueError("Expected 24 fit and two independent internal holdout families")
    phase = {seed for domain in STAGING_SEEDS.values() for cases in domain.values() for seed in cases}
    roster = _roster(report["rows"], fit | holdout | phase)
    folders = {
        role: args.bundle / role for role in ("q", "compression", "recovery", "final-correction")
    }
    files = {
        "carried_yaw": args.carried_yaw_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
    }
    actors = {}
    for role, path in (folders | files).items():
        expected = report["actors"][role]["files"]
        actual = {
            name: _digest_file(path / name if role in folders else path) for name in expected
        }
        if actual != expected:
            raise ValueError(f"Native checkpoint changed for {role}")
        actors[role] = dict(path=str(path.resolve()), files=actual)
    return report["rows"], roster, dict(
        report_sha256=report_sha,
        distill_receipt_sha256=_digest_file(args.distill_receipt),
        distill_excluded=sorted(fit | holdout),
        phase_excluded=sorted(phase),
        native_actors=actors,
    )


class _EarlyRequery(macro._SpecialistRefresh):
    """End a complete native prefix before the next proposed macro starts."""


class _Rollout(_PilotRollout):
    wanted = None
    length = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_sha = _digest(_integration(self.sim))
        self.marker = self.capture = self.fresh = self.cut = None
        self.prefix = {}
        self.prior = frozenset()
        self.deadline = self.local_end = self.first_new_seat = self.first_loss = None
        self.last_seated = frozenset()
        self.absent = 0
        self.new_streaks = {}
        self.marker_attempts = 0

    def _receipt(self):
        return dict(
            tick=self.steps,
            actuator_sha256=self.controls.hexdigest(),
            integration_sha256=_digest(_integration(self.sim)),
            q_sha256=_digest(self.sim.state),
            last_command_sha256=_digest(self.last_command),
            joint_history_sha256=_digest(self.history.samples()),
            motion_history_sha256=_digest(self.motion_history.observe()),
            controller_failures=self.controller_failures,
        )

    def run_motion(self, prediction):
        if self.marker is not None and len(self.tape) == self.marker["query_index"] + 1:
            preceding = self.marker_attempts
            if preceding in LENGTHS[:2]:
                self.prefix[str(preceding)] = self._receipt() | {"next_macro_sha256": _digest(prediction)}
            if preceding == self.length:
                self.cut = self.prefix[str(preceding)]
                raise _EarlyRequery
            self.marker_attempts += 1
        return super().run_motion(prediction)

    def _send(self, command):
        before = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps != before and self.deadline is not None and self.local_end is None:
                self._observe_seating()
                if self.steps >= self.deadline:
                    self.local_end = (self.steps, "deadline")

    def _observe_seating(self):
        self.last_seated = frozenset(PhaseCanary._seated(self))
        retained = self.prior <= self.last_seated
        self.absent = 0 if retained else self.absent + 1
        if self.absent == HOLD_STEPS and self.first_loss is None:
            self.first_loss = self.steps - HOLD_STEPS + 1
        new = self.last_seated - self.prior if retained else ()
        self.new_streaks = {pair: self.new_streaks.get(pair, 0) + 1 for pair in new}
        if self.first_new_seat is None:
            stable = sorted(pair for pair, count in self.new_streaks.items() if count == HOLD_STEPS)
            if stable:
                self.first_new_seat = dict(tick=self.steps, assignments=stable)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is None:
            return None
        pilot = result["repair_pilot"]
        if self.marker is not None and self.local_end is None:
            self.local_end = (self.steps, "terminal")
        result["execution_probe"] = dict(
            reset_integration_sha256=self.reset_sha,
            reset_observation_sha256=self.tape[0]["observation"],
            actuator_sha256=pilot["actuator_sha256"],
            query_sha256=_json_hash(self.tape),
            query_count=len(self.tape),
            marker=self.marker,
            prefix=self.prefix,
            first_requery=self.fresh,
            cut=self.cut,
            marker_macros_attempted=self.marker_attempts,
            first_prior_loss_tick=self.first_loss,
            first_new_seat=self.first_new_seat,
            end=self.local_end,
            prior_at_end=self.prior <= self.last_seated if self.marker is not None else None,
            independent_physical_agreement=self.marker is not None and (
                sorted(slot for slot, _ in self.prior) == self.marker["observed_slots"]
            ),
        )
        return result

    def observe_query(self, observation, native, trace, observer):
        index = len(self.tape)
        if self.marker is not None:
            if self.fresh is None:
                self.fresh = trace | {"chunk": _digest(native), "receipt": self._receipt()}
            if trace["selected"] == "staged" and self.local_end is None:
                self.local_end = (self.steps, "native_compaction")
            return
        if trace["selected"] != "q" or native.shape[1] != LENGTHS[-1]:
            return
        jaw = float(observation[STATE][-1])
        if not np.isfinite(jaw) or jaw < JAW_OPEN or self.steps + WINDOW > self.limit:
            return
        held, height, kind, *_ = observer.read(observation)
        slots = _known_slots(kind)
        if (
            slots is None or len(slots) != self.wanted[self.seed]
            or not np.isfinite([held, height]).all()
            or held > OPTICAL_HELD_MAX or height < CLEAR_HEIGHT_M
        ):
            return
        self.prior = self.last_seated = frozenset(PhaseCanary._seated(self))
        self.deadline = self.steps + WINDOW
        self.marker = self._receipt() | dict(
            query_index=index,
            query_prefix_sha256=_json_hash([*self.tape, trace | {"chunk": _digest(native)}]),
            observation_sha256=trace["observation"],
            native_chunk_sha256=_digest(native),
            observed_slots=sorted(slots),
            physically_seated=sorted(self.prior),
            jaw_rad=jaw,
            pinch_height_m=height,
            held_probability=held,
            staged_probabilities=kind[:, 2].tolist(),
            rejection_streak=self.assembly_recovery_routing.rejection_streak,
        )
        if self.length == LENGTHS[-1]:
            self.capture = {key: value.copy() for key, value in observation.items()}
            self.capture["native_commands"] = native[0].copy()


def _wave(args, factory, observer, rows, roster, length, frames):
    class Wave(_Rollout):
        pass

    Wave.wanted, Wave.length = roster, length

    def hook(rollout, observations, chunk, trace, _predict):
        rollout.observe_query(observations[0], chunk, trace, observer)
        if rollout.capture is not None:
            frames[rollout.seed], rollout.capture = rollout.capture, None
        return chunk

    matches = {}
    for group in FACE_NAMES:
        selected = [row["seed"] for row in rows if row["seed"] in roster and row["group"] == group]
        if selected:
            result = _run_b1(
                args, factory, None, None, rollout_class=Wave, probe_seeds=selected, query_hook=hook
            )
            matches.update((row["seed"], row) for row in result["episodes"])
    if set(matches) != set(roster):
        raise RuntimeError("Incomplete execution-length wave")
    return matches


def _row(row):
    keys = (
        "seed", "domain", "group", "arm_profile", "success", "steps", "cubes_lifted",
        "peak_cubes_in_staging_tolerance", "peak_cubes_in_goal_tolerance", "staged_cadence_step",
        "controller_failures",
    )
    return {key: row[key] for key in keys} | row["execution_probe"]


def _safe(row):
    return bool(row["first_new_seat"] and row["prior_at_end"] and row["first_prior_loss_tick"] is None)


def _compare(stock, shorter, length):
    common = (
        "seed", "domain", "group", "arm_profile", "reset_integration_sha256",
        "reset_observation_sha256", "marker",
    )
    if any(stock[key] != shorter[key] for key in common):
        raise RuntimeError(f"Prefix provenance changed for seed {stock['seed']}")
    expected = stock["prefix"].get(str(length))
    if shorter["cut"] != expected:
        raise RuntimeError(f"Actuator/history prefix differed at length {length}, seed {stock['seed']}")
    if expected is None and stock != shorter:
        raise RuntimeError(f"A null intervention changed trajectory at seed {stock['seed']}")
    if expected is not None:
        fresh = shorter["first_requery"]
        if fresh is None or fresh["receipt"] != {
            key: value for key, value in expected.items() if key != "next_macro_sha256"
        }:
            raise RuntimeError(f"Missing same-state fresh requery at seed {stock['seed']}")
    eligible = expected is not None and stock["independent_physical_agreement"]
    prior_loss = "first_prior_loss_tick"
    return dict(
        observed_boundary=stock["marker"] is not None,
        executed_early_requery=expected is not None,
        optical_physical_agreement=stock["independent_physical_agreement"],
        safe_gain=eligible and _safe(shorter) and not _safe(stock),
        safe_loss=eligible and _safe(stock) and not _safe(shorter),
        prior_retention_gain=eligible and stock[prior_loss] is not None and shorter[prior_loss] is None,
        prior_retention_loss=eligible and stock[prior_loss] is None and shorter[prior_loss] is not None,
        strict_gain=shorter["success"] and not stock["success"],
        strict_loss=stock["success"] and not shorter["success"],
    )


def _run(args, output, source, roster, provenance):
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
    )
    observer = _Gate(factory, None, args.device)
    frames = {}
    base_wave = _wave(args, factory, observer, source, roster, LENGTHS[-1], frames)
    stock = {seed: _row(row) for seed, row in base_wave.items()}
    for archived in source:
        seed = archived["seed"]
        if seed not in stock:
            continue
        q = archived["q"]
        keys = (
            "actuator_sha256", "reset_observation_sha256", "reset_integration_sha256",
            "success", "steps", "cubes_lifted", "peak_cubes_in_staging_tolerance",
        )
        if any(stock[seed][key] != q[key] for key in keys) or any(
            stock[seed][key] != archived[key] for key in ("domain", "group", "arm_profile")
        ):
            raise RuntimeError(f"Native cadence-six parity failed at seed {seed}")
    pairs = {seed: {"6": row} for seed, row in sorted(stock.items())}
    for length in LENGTHS[:2]:
        for seed, row in _wave(args, factory, observer, source, roster, length, {}).items():
            shorter = _row(row)
            pairs[seed][str(length)] = shorter | {"paired": _compare(stock[seed], shorter, length)}
    counts = {}
    for length in map(str, LENGTHS[:2]):
        receipts = [pair[length]["paired"] for pair in pairs.values()]
        counts[length] = {field: sum(receipt[field] for receipt in receipts) for field in receipts[0]}
    for seed, observation in frames.items():
        np.savez(output / f"{seed}-marker.npz", **observation)
    write_json(output / "report.json", dict(
        split="train", official_score_eligible=False, domain=args.domain, smoke=args.smoke,
        horizon_ticks=HORIZON, window_ticks=WINDOW, lengths=LENGTHS, roster=roster,
        camera_keys=CAMERA_KEYS,
        provenance=provenance, totals=counts, pairs=pairs,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--paired-report", type=Path, required=True)
    parser.add_argument("--distill-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Run the earliest roster family only")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    vars(args).update(
        split="train", seed_offset=OFFSETS[args.domain], episodes=EPISODES, mode="off",
        task="repair", stock_compression="off", compress_after_stage_three=False,
        audit_staged_grasps=False, protect_staged_grasps=False, recover_after_staged_grasp=True,
    )
    rows, roster, provenance = _sources(args)
    if args.smoke:
        seed = min(roster)
        roster = {seed: roster[seed]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        _run(args, result, rows, roster, provenance)
        result.rename(args.output)


if __name__ == "__main__":
    main()
