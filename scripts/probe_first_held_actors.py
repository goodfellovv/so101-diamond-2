"""Compare one broad ACT chunk on the already scheduled first-held native query."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import probe_first_lift_requery as pair
from carried_yaw_pilot import load_adjustment
from native_held_release import write_json

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.scene import CUBE_COUNT

b1 = pair.b1
_raw_predict = b1.macro._predict_macro_outputs
NATURAL_BOUNDARIES = ("native_chunk_end", "native_learned_refresh", "native_redirect_refresh")


def capture_targets(policy, predict, *args, **kwargs):
    logits = []

    def record(_module, _inputs, output):
        values = output[0].detach().float()
        logits.append(
            (
                values[: CUBE_COUNT + 1].softmax(0).cpu().tolist(),
                values[CUBE_COUNT + 1 :].softmax(0).cpu().tolist(),
            )
        )

    with policy.active_target.register_forward_hook(record):
        output = predict(policy, *args, **kwargs)
    if len(logits) != 1 or output[1] is None:
        raise RuntimeError("Expected one learned target and pose estimate from the held query")
    return output, logits[0]


class HeldProbe(pair.LiftBoundary):
    current = None
    candidate = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held_query = self.native_targets = self.same_cube_seat = self.lost_seat_at = None
        self.held_score = None

    def observe(self, renderer=None):
        self.current[0] = self
        self.frame = super().observe(renderer)
        return self.frame

    def at_held_query(self):
        return (
            self.held_query is None
            and self.boundary is not None
            and self.boundary["status"] in NATURAL_BOUNDARIES
            and self.boundary["tick"] == self.steps
        )

    def _evidence(self, targets, poses, commands):
        cube, phase = targets
        actual = self.sim.cube_positions[self.lift["cube"]]
        centers = POSITION_ORIGIN_M + POSITION_SCALE_M * poses[:, :3]
        errors = np.linalg.norm(centers - actual, axis=1) * 1000
        motions = []
        for command in commands:
            try:
                decoded = b1.macro.decode_motion(
                    command[:MOTION_OUTPUT_SIZE],
                    self.sim.limits,
                    self.limit - self.steps,
                    spatial=True,
                )
            except ValueError as error:
                motions.append({"decode_error": str(error)})
                continue
            motions.append(
                {
                    "kind": type(decoded).__name__,
                    "position_m": decoded.position.tolist(),
                    "frame": decoded.frame.tolist(),
                    "jaw_rad": decoded.gripper if isinstance(decoded, PoseMove) else None,
                }
            )
        return {
            "active_cube_probabilities": cube,
            "phase_probabilities": phase,
            "active_query": int(np.argmax(cube)),
            "closest_pose_query_to_held_body": int(np.argmin(errors))
            if np.isfinite(errors).all()
            else None,
            "pose_error_to_held_body_mm": errors.tolist() if np.isfinite(errors).all() else None,
            "motions": motions,
        }

    def _step_success(self, assembly_succeeded):
        try:
            return super()._step_success(assembly_succeeded)
        finally:
            if self.held_score is not None:
                seated = self.held_score.observe()
                if self.same_cube_seat is None and seated:
                    self.same_cube_seat = {"tick": self.steps, "slot": self.held_score.slot}
                elif (
                    self.same_cube_seat
                    and self.lost_seat_at is None
                    and (not seated or self.held_score.slot != self.same_cube_seat["slot"])
                ):
                    self.lost_seat_at = self.steps

    def run_predictions(self, predictions):
        trace = self.tape[-1]
        if self.at_held_query() and trace["selected"] == "q":
            if self.native_targets is None or b1._digest(self.frame) != trace["observation"]:
                raise RuntimeError("The held query has no matching native RGB/q receipt")
            pose, targets = self.native_targets
            marker = self.held_query = {
                "tick": self.steps,
                "query_index": len(self.tape) - 1,
                "observation": trace["observation"],
                "native_chunk": trace["chunk"],
                "native_target": self._evidence(targets, pose, predictions),
            }
            self.held_score = pair._PlacementScore(pair.Expert(self.sim), self.lift["cube"], {})
            if self.candidate is not None:
                output, targets = capture_targets(
                    self.candidate[0],
                    _raw_predict,
                    self.candidate[1],
                    [self.frame],
                    len(predictions),
                    with_poses=True,
                )
                commands, poses, _ = output
                predictions = commands[0]
                marker["candidate_target"] = self._evidence(targets, poses[0], predictions)
                trace["calls"].append(
                    {
                        "actor": "held_candidate",
                        "input": trace["observation"],
                        "outputs": [b1._digest(value) for value in output],
                    }
                )
                trace.update(selected="held_candidate", chunk=b1._digest(commands))
        result = super().run_predictions(predictions)
        if result is not None:
            result["first_held_actor"] = {
                "query": self.held_query,
                "same_cube_first_seat": self.same_cube_seat,
                "same_cube_lost_seat_at": self.lost_seat_at,
                "same_cube_retained": self.same_cube_seat is not None and self.lost_seat_at is None,
            }
        return result


def run(args, factory, cases, candidate=None):
    native_evaluate = b1.macro.evaluate_macro
    current = [None]

    def evaluate(*values, **options):
        native_predict = b1.macro._predict_macro_outputs

        def observe_q(policy, *inputs, **kwargs):
            row = current[0]
            if row is not None and row.at_held_query() and kwargs.get("with_poses"):
                if candidate is not None:
                    b1.macro._validate_staged_policy(policy, candidate[0], label="first-held broad")
                    if any(
                        getattr(policy.config, key, False)
                        != getattr(candidate[0].config, key, False)
                        for key in ("use_joint_target_head", "use_learned_query_boundaries")
                    ):
                        raise ValueError("First-held candidate changed the native motion schema")
                output, targets = capture_targets(policy, native_predict, *inputs, **kwargs)
                row.native_targets = output[1][0], targets
                return output
            return native_predict(policy, *inputs, **kwargs)

        with patch.object(b1.macro, "_predict_macro_outputs", observe_q):
            return native_evaluate(*values, **options)

    with (
        patch.object(pair, "LiftBoundary", HeldProbe),
        patch.object(HeldProbe, "current", current),
        patch.object(HeldProbe, "candidate", candidate),
        patch.object(b1.macro, "evaluate_macro", evaluate),
    ):
        return pair.run_arm(args, factory, cases, force=False)


def verify(native, trial, prior, *, compare_candidate):
    scores = Counter()
    for stock, test in zip(native, trial, strict=True):
        seed = stock["seed"]
        old = prior[seed]
        if {k: v for k, v in stock.items() if k != "first_held_actor"} != old:
            raise ValueError(f"Archived native first-lift report changed at seed {seed}")
        a, b = (row["first_held_actor"]["query"] for row in (stock, test))
        trace_a, trace_b = (row["repair_pilot"]["queries"] for row in (stock, test))
        if a is None or b is None or a != {k: v for k, v in b.items() if k != "candidate_target"}:
            raise ValueError(f"Missing exact first-held query at seed {seed}")
        index = a["query_index"]
        first_a, first_b = trace_a[index], trace_b[index]
        if (
            test["seed"] != seed
            or stock["first_lift_requery"]["boundary"] != test["first_lift_requery"]["boundary"]
            or stock["first_lift_requery"]["lift"] != test["first_lift_requery"]["lift"]
            or trace_a[:index] != trace_b[:index]
            or any(first_a[k] != first_b[k] for k in ("tick", "observation", "actuators_before"))
        ):
            raise ValueError(f"First-held ACT prefix diverged at seed {seed}")
        if compare_candidate and (
            first_b["selected"] != "held_candidate"
            or first_a["calls"] != first_b["calls"][:-1]
            or first_b["calls"][-1]["actor"] != "held_candidate"
            or first_b["calls"][-1]["input"] != first_a["observation"]
        ):
            raise ValueError(f"First-held alternate did not reuse the native input at seed {seed}")
        for role, behavior in (("q", stock), ("tested", test)):
            outcome = behavior["first_held_actor"]
            released = behavior["first_lift_requery"]["first_release"]
            scores.update(
                {
                    f"{role}_commanded_release": released is not None
                    and released["commanded_open"],
                    f"{role}_uncommanded_loss": released is not None
                    and not released["commanded_open"],
                    f"{role}_same_cube_seat": outcome["same_cube_first_seat"] is not None,
                    f"{role}_same_cube_retained": outcome["same_cube_retained"],
                }
            )
        kept_stock, kept_trial = (
            row["first_held_actor"]["same_cube_retained"] for row in (stock, test)
        )
        scores.update(
            pairs=1,
            retained_gains=kept_trial and not kept_stock,
            retained_losses=kept_stock and not kept_trial,
        )
    return dict(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    for name in (
        "fixtures",
        "prior-report",
        "carried-yaw-checkpoint",
        "slot-feasibility-checkpoint",
        "staged-slots-checkpoint",
        "report",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--broad9", type=Path, required=True)
    parser.add_argument("--broad18", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    args.task, args.mode = "repair", "off"
    args.compress_after_stage_three = False
    args.stock_compression = "off"
    args.split, args.seed_offset = "validation", 0
    args.domain, all_cases = pair.read_cohort(
        args.fixtures,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.slot_feasibility_checkpoint,
        args.staged_slots_checkpoint,
    )
    prior = {
        row["seed"]: row["native"]
        for row in json.loads(args.prior_report.read_text())["pairs"]
        if row["archive_drop_matches"] and row["archive_state_matches"]
    }
    cases = {seed: row for seed, row in all_cases.items() if seed in prior}
    if set(prior) != set(cases) or len(cases) != (6 if args.domain == "grid" else 5):
        raise ValueError("Expected the seven exact archived drops and four intact controls")
    args.episodes = len(cases)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    native = run(args, factory, cases)
    verify(native, native, prior, compare_candidate=False)
    outputs = {"q": native}
    summaries = {}
    for role, checkpoint in (("broad9", args.broad9), ("broad18", args.broad18)):
        actor = b1._load_act(str(checkpoint), args.device)[:2]
        if (
            actor[0].config.chunk_size < b1.REPAIR_CADENCE
            or actor[0].config.use_desired_staging_slot
        ):
            raise ValueError("Expected compatible broad ACT with no explicit goal input")
        outputs[role] = run(args, factory, cases, actor)
        summaries[role] = verify(native, outputs[role], prior, compare_candidate=True)
        del actor
    write_json(
        args.report,
        {
            "official_score_eligible": False,
            "window_ticks": pair.WINDOW,
            "domain": args.domain,
            "prior_report": str(args.prior_report.resolve()),
            "checkpoints": {
                "broad9": str(args.broad9.resolve()),
                "broad18": str(args.broad18.resolve()),
            },
            "summary": summaries,
            "rows": outputs,
        },
    )
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
