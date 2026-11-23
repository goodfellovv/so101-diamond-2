"""Evaluate one learned fourth-cube PLACE macro in native full-task B1."""

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import numpy as np
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest, _Gate, _PilotRollout, _run_b1
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.learning import _load_act, seeds
from so101_diamond.motion_context import DESIRED_STAGING_SLOT
from so101_diamond.recovery import _integration

OFFSETS = {"grid": 984700, "continuous": 986700}
CADENCE = 6
FIT_SHA = "00a577a6bf600d5eddab5629ac6a4288df3864ace749a16c5e5ca10b286b1936"
PRIOR_SHA = "785a05997b5d801859abac0890d8b8127f445896181685855786ac7866eaf84f"
Q_WEIGHTS_SHA = "21c3c190a99fe017c077d6f44bb87fe4484e808336d11b5294c9a9461e998a57"
CANDIDATE_FILES = {
    "config.json": "93c72197901492b9904a675ba993d5825fc432fe94eae0fddbd1f5cab130de49",
    "model.safetensors": "655ed1d21e3b81359a2e6498f136472d139a4d5ec1e6dce0b52109cd882b1974",
    "policy_postprocessor.json": "419ae568e0ee5ffd305bbc19e0e9515ad5213dcb9a7530ecd630c16a66284625",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": (
        "a6b2d712a2942fd9cd354ef6e15fe716a62205da7da9531427e1bd13ca932b92"
    ),
    "policy_preprocessor.json": "5a4ecdf058f391f0f4975231578ef0d8887bc17af892c2158f6bc7b636ee0c74",
    "policy_preprocessor_step_3_normalizer_processor.safetensors": (
        "b516c0dee4a76cafe2bbb1623564d69193009bdadbe8f99dd966a843ce0fc682"
    ),
}
PREDICT = macro._predict_macro_outputs


def _sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _families(path, expected, size):
    if _sha(path) != expected:
        raise ValueError(f"Expected the sealed family manifest {path}")
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or any(type(seed) is not int for seed in rows):
        raise ValueError(f"Invalid physical family manifest {path}")
    families = {seed % 1_000_000 for seed in rows}
    if len(families) != size:
        raise ValueError(f"Unexpected family count in {path}")
    return families


def roster(fit, prior):
    fitted = _families(fit, FIT_SHA, 162)
    excluded = _families(prior, PRIOR_SHA, 2702)
    cohorts = {domain: list(seeds("validation", offset, 32)) for domain, offset in OFFSETS.items()}
    selected = {seed % 1_000_000 for rows in cohorts.values() for seed in rows}
    if len(selected) != 64 or selected & (fitted | excluded):
        raise ValueError("The predeclared full-task cohorts share fitting or excluded families")
    return dict(
        split="validation",
        diagnostic_only=True,
        official_score_eligible=False,
        primary={domain: rows[:16] for domain, rows in cohorts.items()},
        predeclared_extension={domain: rows[16:] for domain, rows in cohorts.items()},
        fit_family_sha256=FIT_SHA,
        fit_families=len(fitted),
        prior_exclusion_sha256=PRIOR_SHA,
        prior_exclusion_families=len(excluded),
        overlap=[],
    )


class FirstMacro(_PilotRollout):
    pilot_mode = "off"
    nomination = None
    nomination_observation = None
    receipt = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_integration = _digest(_integration(self.sim))

    def _complete(self, result):
        if result is not None:
            result.update(
                stage3_first_macro=self.receipt,
                reset_integration_sha256=self.reset_integration,
                final_integration_sha256=_digest(_integration(self.sim)),
            )
        return result

    def _consider_held(self, observation, phase_logits):
        super()._consider_held(observation, phase_logits)
        if self.nomination is not None and self.receipt is None:
            self.nomination_observation = observation

    def _activate(self, event, slot):
        if self.nomination is not None:
            raise RuntimeError("At most one learned gate opportunity is allowed")
        event.update(goal_slot=slot, status="nominated_one_place")
        self.nomination = event.copy()

    def _candidate(self, predictions):
        observation, query = self.nomination_observation, self.tape[-1]
        if (
            observation is None
            or DESIRED_STAGING_SLOT in observation
            or query["selected"] != "q"
            or query["tick"] != self.nomination["query_tick"]
            or query["observation"] != _digest(observation)
            or query["actuators_before"] != self.controls.hexdigest()
            or query["chunk"] != _digest(np.asarray(predictions)[None])
        ):
            raise RuntimeError("The nomination did not retain the complete native Q boundary")
        self.nomination_observation = None
        goal = np.asarray(self.nomination["goal_slot"], dtype=np.int64)
        actor, preprocess = self.actor
        actor.reset()
        commands, _, _ = PREDICT(
            actor, preprocess, [observation | {DESIRED_STAGING_SLOT: goal}], CADENCE
        )
        command = commands[0, :1]
        self.receipt = dict(
            boundary=dict(index=len(self.tape) - 1, query=query, gate=self.nomination),
            native_first_row_sha256=_digest(predictions[0]),
            learned_chunk_sha256=_digest(commands),
            learned_first_row_sha256=_digest(command[0]),
            eligible=bool(np.isfinite(command).all()),
        )
        return command

    def run_predictions(self, predictions):
        event = self.receipt
        if event is not None and "execution" in event and "fresh_native_query" not in event:
            query, prior = self.tape[-1], event["execution"]
            if (
                len(self.tape) != event["boundary"]["index"] + 2
                or query["tick"] != prior["end_tick"]
                or query["actuators_before"] != prior["actuator_sha256"]
            ):
                raise RuntimeError("No immediate fresh native query followed the learned row")
            event["fresh_native_query"] = query

        if self.nomination is not None and event is None:
            command = self._candidate(predictions)
            event = self.receipt
            if self.pilot_mode == "active" and event["eligible"]:
                start, rejected = self.steps, self.controller_failures
                flags = self.adjust_primary, self.staged_grasp_poses, self.learned_query_boundaries
                self.adjust_primary = False
                self.staged_grasp_poses = None
                self.learned_query_boundaries = self.actor[0].config.use_learned_query_boundaries
                try:
                    result = super().run_predictions(command)
                finally:
                    self.adjust_primary, self.staged_grasp_poses, self.learned_query_boundaries = (
                        flags
                    )
                failures = self.controller_failures - rejected
                if failures not in (0, 1):
                    raise RuntimeError("More than one learned macro was attempted")
                event["execution"] = dict(
                    attempted_rows=1,
                    end_tick=self.steps,
                    servo_ticks=self.steps - start,
                    controller_rejected=bool(failures),
                    terminal=result is not None,
                    actuator_sha256=self.controls.hexdigest(),
                )
                return self._complete(result)

        return self._complete(super().run_predictions(predictions))


def evaluate(args):
    if args.report.exists():
        raise ValueError("Choose a new report path")
    sealed = roster(args.fit_seeds, args.prior_seeds)
    if _sha(args.bundle / "q" / "model.safetensors") != Q_WEIGHTS_SHA:
        raise ValueError("Use the exact frozen incumbent Q checkpoint")
    inputs = {
        "carried_yaw": args.carried_yaw_checkpoint,
        "staged_slots": args.staged_slots_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
        "seating": args.seating_checkpoint,
    }
    input_hashes = {key: _sha(path) for key, path in inputs.items()}
    factory, _ = load_adjustment(
        inputs["carried_yaw"],
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=inputs["slot_feasibility"],
        staged_path=inputs["staged_slots"],
    )
    gate, candidate = None, None
    if args.pilot_mode != "off":
        if args.candidate is None or any(
            _sha(args.candidate / name) != pinned for name, pinned in CANDIDATE_FILES.items()
        ):
            raise ValueError("Use the exact preregistered step-003000 PLACE checkpoint")
        candidate = _load_act(str(args.candidate), args.device)[:2]
        config = candidate[0].config
        if not (
            config.use_desired_staging_slot
            and config.chunk_size >= CADENCE
            and config.use_joint_history
            and config.use_motion_history
        ):
            raise ValueError("The learned PLACE checkpoint has an incompatible input schema")
        gate = _Gate(factory, inputs["seating"], args.device)

    class Watch(FirstMacro):
        pilot_mode = args.pilot_mode

    args.split, args.seed_offset = "validation", OFFSETS[args.domain]
    args.mode, args.task = "off", "stage-three-held"
    args.stage_three_held_ticks = 160
    args.stock_compression = "off"
    args.audit_staged_grasps = args.protect_staged_grasps = False
    args.compress_after_stage_three = False
    args.recover_after_staged_grasp = True
    report = _run_b1(args, factory, gate, candidate, rollout_class=Watch)
    expected = sealed["primary"][args.domain] + sealed["predeclared_extension"][args.domain]
    if [row["seed"] for row in report["episodes"]] != expected[: args.episodes]:
        raise RuntimeError("The native evaluator did not retain the sealed ordered roster")
    report.update(
        roster=sealed,
        source_sha256=_sha(Path(__file__)),
        candidate_files=CANDIDATE_FILES,
        q_weights_sha256=Q_WEIGHTS_SHA,
        observation_checkpoint_sha256=input_hashes,
        pilot_mode=args.pilot_mode,
        recover_after_staged_grasp=True,
    )
    write_json(args.report, report)


def _raw_equal(a, b):
    extras = {"repair_pilot", "stage3_first_macro"}
    return {k: v for k, v in a.items() if k not in extras} == {
        k: v for k, v in b.items() if k not in extras
    } and all(
        a["repair_pilot"][key] == b["repair_pilot"][key] for key in ("queries", "actuator_sha256")
    )


def verify(paths, output):
    if output.exists():
        raise ValueError("Choose a new verification path")
    off, shadow, active = (json.loads(path.read_bytes()) for path in paths)
    if [report["pilot_mode"] for report in (off, shadow, active)] != [
        "off",
        "shadow",
        "active",
    ] or not all(
        off[key] == shadow[key] == active[key]
        for key in (
            "domain",
            "max_steps",
            "checkpoint",
            "staged_checkpoint",
            "late_assembly_checkpoint",
            "assembly_recovery_checkpoint",
            "roster",
            "candidate_files",
            "q_weights_sha256",
            "source_sha256",
            "observation_checkpoint_sha256",
            "recover_after_staged_grasp",
        )
    ):
        raise ValueError("The physical comparisons used different pinned runtime inputs")
    counts, coverage = Counter(), {}
    for a, b, c in zip(off["episodes"], shadow["episodes"], active["episodes"], strict=True):
        seed = a["seed"]
        if (
            any(
                a[key] != b[key] or a[key] != c[key]
                for key in ("seed", "domain", "group", "arm_profile", "reset_integration_sha256")
            )
            or a["stage3_first_macro"] is not None
            or not _raw_equal(a, b)
        ):
            raise RuntimeError(f"Disabled and shadow diverged at {seed}")
        counts["off_shadow_raw_parity"] += 1
        candidate, applied = b["stage3_first_macro"], c["stage3_first_macro"]
        if candidate != (
            {
                key: value
                for key, value in applied.items()
                if key not in ("execution", "fresh_native_query")
            }
            if applied is not None
            else None
        ):
            raise RuntimeError(f"The learned shadow and active gate contexts differ at {seed}")
        stratum = (
            "stock_strict"
            if a["success"]
            else "stock_failed_peak3"
            if a["peak_cubes_in_staging_tolerance"] == 3
            else "stock_failed_other"
        )
        family = coverage.setdefault((a["group"], stratum), Counter())
        family["episodes"] += 1
        family["nominated"] += candidate is not None
        if applied is not None and applied["eligible"]:
            boundary, execution = applied["boundary"], applied["execution"]
            index = boundary["index"]
            native = a["repair_pilot"]["queries"]
            branched = c["repair_pilot"]["queries"]
            if (
                boundary["query"] != native[index]
                or native[: index + 1] != branched[: index + 1]
                or execution["attempted_rows"] != 1
                or (
                    not execution["terminal"]
                    and applied.get("fresh_native_query") != branched[index + 1]
                )
            ):
                raise RuntimeError(
                    f"The active attempt lost exact native prefix or fresh requery at {seed}"
                )
            counts["attempted"] += 1
            counts["controller_rejected"] += execution["controller_rejected"]
            counts["fresh_native_resume"] += not execution["terminal"]
            family["attempted"] += 1
        elif not _raw_equal(a, c):
            raise RuntimeError(f"A non-applied branch changed native behavior at {seed}")
        counts.update(
            stock_strict=int(a["success"]),
            active_strict=int(c["success"]),
            strict_gains=int(c["success"] and not a["success"]),
            strict_losses=int(a["success"] and not c["success"]),
            stock_peak_four=int(a["peak_cubes_in_staging_tolerance"] == 4),
            active_peak_four=int(c["peak_cubes_in_staging_tolerance"] == 4),
        )
        family["strict_gains"] += c["success"] and not a["success"]
        family["strict_losses"] += a["success"] and not c["success"]
    write_json(
        output,
        dict(
            domain=off["domain"],
            split="validation",
            diagnostic_only=True,
            official_score_eligible=False,
            counts=dict(counts),
            coverage={
                f"{face}/{stratum}": dict(values) for (face, stratum), values in coverage.items()
            },
            report_sha256={
                mode: _sha(path)
                for mode, path in zip(("off", "shadow", "active"), paths, strict=True)
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight")
    run = commands.add_parser("evaluate")
    checker = commands.add_parser("verify")
    for sub in (preflight, run):
        sub.add_argument("--fit-seeds", type=Path, required=True)
        sub.add_argument("--prior-seeds", type=Path, required=True)
    run.add_argument("bundle", type=Path)
    run.add_argument("report", type=Path)
    run.add_argument("--pilot-mode", required=True, choices=("off", "shadow", "active"))
    run.add_argument("--domain", required=True, choices=tuple(OFFSETS))
    run.add_argument("--episodes", choices=(16, 32), type=int, default=16)
    run.add_argument("--device", default="cuda")
    run.add_argument("--candidate", type=Path)
    for name in ("carried-yaw", "staged-slots", "slot-feasibility", "seating"):
        run.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    for name in ("off", "shadow", "active", "output"):
        checker.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(roster(args.fit_seeds, args.prior_seeds), indent=2))
    elif args.command == "evaluate":
        evaluate(args)
    else:
        verify((args.off, args.shadow, args.active), args.output)


if __name__ == "__main__":
    main()
