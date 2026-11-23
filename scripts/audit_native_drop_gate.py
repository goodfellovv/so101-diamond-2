"""Compare a shadow RGB drop detector with physical labels on unchanged B1 rollouts."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
from carried_yaw_pilot import load_adjustment
from collect_native_causal_recovery import FAULT_MAX_AGE, VARIANT, _FailureWatch
from collect_native_down_turn import JAW_RELEASE_RAD, _native_prefixes
from native_held_release import write_json

from so101_diamond import macro_rollout
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import seeds
from so101_diamond.motion import JointMove, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.sim import PLACEMENT_DOMAINS

OFFSETS = {"grid": 945_000, "continuous": 946_000}
HELD_MIN = 0.90
EMPTY_MAX = 0.20
STAGED_MIN = 0.75
UNSTAGED_MAX = 0.25
CLOSED_JAW_MAX = 0.25


@dataclass
class DropGate:
    min_pinch_m: float
    armed_at: int | None = None
    lost_at: int | None = None
    clear: tuple[int, tuple[int, ...]] | None = None

    def sample(self, row):
        step = row["step"]
        if row["actor"] != "q" or (
            self.armed_at is not None and step - self.armed_at > FAULT_MAX_AGE
        ):
            self.armed_at = self.lost_at = self.clear = None
        if row["actor"] != "q" or row["held"] is None:
            return "unobserved", None
        issued_closed = row["issued_jaw"] < JAW_RELEASE_RAD
        if row["held"] >= HELD_MIN and issued_closed and row["jaw"] <= CLOSED_JAW_MAX:
            self.armed_at, self.lost_at, self.clear = step, None, None
            return "held_closed", None
        if self.armed_at is None:
            return "no_closed_hold", None
        until = max(row["last_open_intent"], row["last_issued_open"])
        if self.lost_at is None:
            if until >= self.armed_at:
                self.armed_at = None
                return "opening_before_loss", None
            if row["held"] <= EMPTY_MAX and issued_closed:
                self.lost_at = step
                return "loss_while_closed", None
            return "awaiting_loss", None
        scores = row["staged"]
        slots = tuple(i for i, score in enumerate(scores or ()) if score >= STAGED_MIN)
        clear = (
            row["held"] <= EMPTY_MAX
            and row["jaw"] >= JAW_RELEASE_RAD
            and row["pinch_z"] >= self.min_pinch_m
            and scores is not None
            and len(slots) <= 2
            and all(score <= UNSTAGED_MAX or score >= STAGED_MIN for score in scores)
        )
        if not clear:
            self.clear = None
            return "awaiting_release_clearance", None
        previous, self.clear = self.clear, (step, slots)
        if previous is None or previous[0] >= step or previous[1] != slots:
            return "release_pending_confirmation", None
        event = dict(step=step, held_at=self.armed_at, lost_at=self.lost_at, slots=slots)
        self.armed_at = self.lost_at = self.clear = None
        return "activation", event


class _ShadowWatch(_FailureWatch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detector = DropGate(self.min_pinch_m)
        self.actor = None
        self.last_issued_open = self.last_open_intent = -1
        self.trace, self.activations, self.drops = [], [], []

    def _capture(self):
        pass

    def _step_success(self, succeeded):
        success = super()._step_success(succeeded)
        if self.last_command[-1] >= JAW_RELEASE_RAD:
            self.last_issued_open = self.steps
        if self.fault and self.fault["kind"] == "drop" and self.fault["step"] == self.steps:
            self.drops.append(
                {**self.fault, "actor": self.actor, "physical_staged": len(self.stable)}
            )
        return success

    def run_motion(self, prediction):
        if self.actor == "q" and self.last_command[-1] < JAW_RELEASE_RAD:
            try:
                motion = macro_rollout.decode_motion(
                    prediction[:MOTION_OUTPUT_SIZE],
                    self.sim.limits,
                    self.limit - self.steps,
                    spatial=self.spatial,
                )
            except ValueError:
                pass
            else:
                if isinstance(motion, JointMove):
                    jaw = motion.target[-1]
                elif isinstance(motion, PoseMove):
                    jaw = motion.gripper
                else:
                    jaw = self.last_command[-1]
                if jaw >= JAW_RELEASE_RAD:
                    self.last_open_intent = self.steps
        return super().run_motion(prediction)

    def audit_query(self, observation, classify):
        if self.adjust_primary:
            self.actor = "q"
        elif self.staged_cadence_step is not None:
            self.actor = "compression"
        elif self.late_assembly_routing.started_at is not None:
            self.actor = "late"
        elif self.assembly_recovery_routing.started_at is not None:
            self.actor = "early"
        else:
            self.actor = "other"
        evidence = classify(observation) if self.actor == "q" else {"held": None}
        row = dict(
            step=self.steps,
            actor=self.actor,
            jaw=float(observation[STATE][-1]),
            issued_jaw=float(self.last_command[-1]),
            last_open_intent=self.last_open_intent,
            last_issued_open=self.last_issued_open,
            **evidence,
        )
        row["status"], event = self.detector.sample(row)
        self.trace.append(row)
        if event is not None:
            self.activations.append(event)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result.pop("causal_recovery")
            result["drop_audit"] = _score(self.drops, self.activations, self.trace)
        return result


def _score(drops, activations, trace):
    unmatched = {i for i, drop in enumerate(drops) if drop["actor"] == "q"}
    for event in activations:
        match = next(
            (
                i
                for i in sorted(unmatched, reverse=True)
                if event["held_at"] <= drops[i]["step"] <= event["lost_at"]
            ),
            None,
        )
        event["true_drop_step"] = None if match is None else drops[match]["step"]
        if match is not None:
            unmatched.remove(match)
    for index, drop in enumerate(drops):
        if drop["actor"] != "q":
            drop["detector_status"] = "specialist_drop"
        elif index not in unmatched:
            drop["detector_status"] = "activated"
        else:
            step = drop["step"]
            queries = [row for row in trace if row["actor"] == "q"]
            earlier = [row for row in queries if step - FAULT_MAX_AGE <= row["step"] < step]
            later = [row for row in queries if step <= row["step"] <= step + FAULT_MAX_AGE]
            if not earlier:
                status = "no_recent_q_query_before_drop"
            elif not later:
                status = "no_recent_q_query_after_drop"
            elif not any(row["status"] == "held_closed" for row in earlier):
                status = "no_recent_rgb_closed_hold"
            elif not any(row["status"] == "loss_while_closed" for row in later):
                status = "no_rgb_closed_loss"
            else:
                status = "no_confirmed_release"
            drop["detector_status"] = status
    return {"physical_drops": drops, "activations": activations, "queries": trace}


def _observer(args):
    import torch

    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )
    carried, _, _, _, staged = factory.args

    @torch.inference_mode()
    def classify(observation):
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(args.device)
        joints = torch.from_numpy(observation[STATE])[None].to(args.device)
        pinch, _ = carried.pinch(joints)
        held, _, _ = carried.heads(carried.crop(rgb, pinch), joints)
        scores = staged(rgb, joints).softmax(-1)[0, :, 2].cpu().numpy()
        probability = held[0].sigmoid().item()
        return {
            "held": probability if np.isfinite(probability) else None,
            "staged": scores.tolist() if np.isfinite(scores).all() else None,
            "pinch_z": float(pinch[0, 2]),
        }

    return classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    for name in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--repeat-fixture-manifest", type=Path)
    parser.add_argument("--min-pinch-height-mm", type=float, default=55)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(witness_steps=0)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 32 or not 40 <= args.min_pinch_height_mm <= 80:
        parser.error("Use 1–32 episodes and pinch clearance in 40–80 mm")
    original_trials = {}
    if args.repeat_fixture_manifest:
        if args.seed_offset is not None:
            parser.error("Choose a seed offset or a repeated fixture manifest")
        manifest = json.loads(args.repeat_fixture_manifest.read_text())
        if (
            manifest["variant"] != VARIANT
            or manifest["domain"] != args.domain
            or manifest["split"] != "train"
        ):
            parser.error("Use a native causal training manifest for this domain")
        original_trials = {row["seed"]: row for row in manifest["trials"]}
        accepted = [row["seed"] for row in manifest["episodes"]]
        ordered = dict.fromkeys([*accepted, *original_trials])
        candidates = list(ordered)[: args.episodes]
        if not candidates or any(seed not in original_trials for seed in candidates):
            parser.error("The manifest has no matching native trial records")
    else:
        offset = OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
        candidates = seeds("train", offset, args.episodes)
    classify = _observer(args)
    original = macro_rollout._predict_assembly_handoff

    def audit_query(rollout, observations, *args, **kwargs):
        predictions = original(rollout, observations, *args, **kwargs)
        rollout.audit_query(observations[0], classify)
        return predictions

    with patch.object(macro_rollout, "_predict_assembly_handoff", audit_query):
        _, trials = _native_prefixes(args, candidates, watch=_ShadowWatch, group="mixed")
    if original_trials:
        for trial in trials:
            prior = original_trials[trial["seed"]]
            trial["repeated_native"] = {
                "same_result_and_step_count": all(
                    trial[key] == prior[key] for key in ("success", "steps")
                ),
                "original_fault": prior["causal_recovery"].get("physical_fault"),
            }
    audits = [trial["drop_audit"] for trial in trials]
    events = [event for audit in audits for event in audit["activations"]]
    write_json(
        args.report,
        {
            "domain": args.domain,
            "split": "train",
            "seeds": list(candidates),
            "repeat_fixture_manifest": str(args.repeat_fixture_manifest or ""),
            "bundle": str(args.bundle.resolve()),
            "carried_yaw_checkpoint": str(args.carried_yaw_checkpoint.resolve()),
            "slot_feasibility_checkpoint": str(args.slot_feasibility_checkpoint.resolve()),
            "staged_slots_checkpoint": str(args.staged_slots_checkpoint.resolve()),
            "thresholds": dict(
                held_min=HELD_MIN,
                empty_max=EMPTY_MAX,
                staged_min=STAGED_MIN,
                unstaged_max=UNSTAGED_MAX,
                min_pinch_height_mm=args.min_pinch_height_mm,
                fault_max_age_ticks=FAULT_MAX_AGE,
            ),
            "episodes": trials,
            "counts": dict(
                completed=sum(trial["success"] for trial in trials),
                drop_status=Counter(
                    drop["detector_status"] for audit in audits for drop in audit["physical_drops"]
                ),
                true_activations=sum(event["true_drop_step"] is not None for event in events),
                false_activations=sum(event["true_drop_step"] is None for event in events),
                latency_ticks=[
                    event["step"] - event["true_drop_step"]
                    for event in events
                    if event["true_drop_step"] is not None
                ],
            ),
        },
    )


if __name__ == "__main__":
    main()
