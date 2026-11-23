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
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS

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
    sample_every_ticks = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.detector = DropGate(self.min_pinch_m)
        self.periodic_detector = DropGate(self.min_pinch_m) if self.sample_every_ticks else None
        self.actor = None
        self.last_issued_open = self.last_open_intent = -1
        self.trace, self.activations, self.drops = [], [], []
        self.periodic_trace, self.periodic_activations = [], []
        self.classify = None
        self.last_closed_at = -FAULT_MAX_AGE

    def _capture(self):
        pass

    def _step_success(self, succeeded):
        success = super()._step_success(succeeded)
        if self.last_command[-1] >= JAW_RELEASE_RAD:
            self.last_issued_open = self.steps
        if self.periodic_detector is not None:
            self._audit_servo()
        if self.fault and self.fault["kind"] == "drop" and self.fault["step"] == self.steps:
            self.drops.append(
                {**self.fault, "actor": self.actor, "physical_staged": len(self.stable)}
            )
        return success

    def _audit_servo(self):
        jaw = float(self.sim.state[-1])
        if jaw < JAW_RELEASE_RAD or self.last_command[-1] < JAW_RELEASE_RAD:
            self.last_closed_at = self.steps
        if (
            self.steps % self.sample_every_ticks == 0
            and self.steps - self.last_closed_at <= FAULT_MAX_AGE
            and self.classify is not None
        ):
            observation = self.primary_observe()
            self._sample(
                self.periodic_detector,
                self.periodic_trace,
                self.periodic_activations,
                observation,
                self.classify(observation, with_slots=jaw >= JAW_RELEASE_RAD),
                "servo",
            )

    def run_motion(self, prediction):
        if (self.actor == "q" or self.periodic_detector is not None) and self.last_command[
            -1
        ] < JAW_RELEASE_RAD:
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
        self.classify = classify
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
        self._sample(self.detector, self.trace, self.activations, observation, evidence, "query")
        if self.periodic_detector is not None:
            self._sample(
                self.periodic_detector,
                self.periodic_trace,
                self.periodic_activations,
                observation,
                evidence,
                "query",
            )

    def _sample(self, detector, trace, activations, observation, evidence, source):
        row = dict(
            step=self.steps,
            actor=self.actor,
            jaw=float(observation[STATE][-1]),
            issued_jaw=float(self.last_command[-1]),
            last_open_intent=self.last_open_intent,
            last_issued_open=self.last_issued_open,
            source=source,
            **evidence,
        )
        row["status"], event = detector.sample(row)
        trace.append(row)
        if event is not None:
            activations.append({**event, "source": source})

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            result.pop("causal_recovery")
            result["drop_audit"] = _score(
                [drop.copy() for drop in self.drops], self.activations, self.trace
            )
            if self.periodic_detector is not None:
                dense = _score(self.drops, self.periodic_activations, self.periodic_trace)
                result["periodic_drop_audit"] = dense
                _compare_coverage(result["drop_audit"], dense)
        return result


def _score(drops, activations, trace):
    unmatched = {i for i, drop in enumerate(drops) if drop["actor"] == "q"}
    matched = set()
    for event in activations:
        nearby = {
            i
            for i in unmatched | matched
            if event["held_at"] <= drops[i]["step"] <= event["lost_at"]
        }
        match = next(
            (i for i in sorted(nearby & unmatched, reverse=True)),
            None,
        )
        event["true_drop_step"] = None if match is None else drops[match]["step"]
        if match is None and nearby & matched:
            event["duplicate_drop_step"] = drops[max(nearby & matched)]["step"]
        if match is not None:
            unmatched.remove(match)
            matched.add(match)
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


def _drop_evidence(drop, trace):
    step = drop["step"]
    role = [
        row
        for row in trace
        if row["actor"] == drop["actor"]
        and row["held"] is not None
        and row["issued_jaw"] < JAW_RELEASE_RAD
        and abs(step - row["step"]) <= FAULT_MAX_AGE
    ]
    earlier = [row for row in role if row["step"] < step and row["jaw"] <= CLOSED_JAW_MAX]
    later = [row for row in role if row["step"] >= step]
    high = max(earlier, key=lambda row: row["held"], default=None)
    low = min(later, key=lambda row: row["held"], default=None)
    high_candidates = [row for row in earlier if row["held"] >= HELD_MIN]
    last_high = max(high_candidates, key=lambda row: row["step"], default=None)
    transition = last_high is not None and any(
        row["held"] <= EMPTY_MAX
        and row["step"] - last_high["step"] <= FAULT_MAX_AGE
        and max(row["last_issued_open"], row["last_open_intent"]) < last_high["step"]
        for row in later
    )
    return {
        "max_held_before": high["held"] if high else None,
        "max_held_before_step": high["step"] if high else None,
        "min_held_after": low["held"] if low else None,
        "min_held_after_step": low["step"] if low else None,
        "closed_transition": transition,
    }


def _compare_coverage(queries, periodic):
    for query, dense in zip(queries["physical_drops"], periodic["physical_drops"], strict=True):
        query["held_evidence"] = _drop_evidence(query, queries["queries"])
        dense["held_evidence"] = _drop_evidence(dense, periodic["queries"])
        dense["new_closed_transition"] = (
            dense["held_evidence"]["closed_transition"]
            and not query["held_evidence"]["closed_transition"]
        )
        dense["new_activation"] = (
            dense["detector_status"] == "activated" and query["detector_status"] != "activated"
        )


def _counts(audits):
    events = [event for audit in audits for event in audit["activations"]]
    return dict(
        drop_status=Counter(
            drop["detector_status"] for audit in audits for drop in audit["physical_drops"]
        ),
        true_activations=sum(event["true_drop_step"] is not None for event in events),
        false_activations=sum(
            event["true_drop_step"] is None and "duplicate_drop_step" not in event
            for event in events
        ),
        duplicate_activations=sum("duplicate_drop_step" in event for event in events),
        latency_ticks=[
            event["step"] - event["true_drop_step"]
            for event in events
            if event["true_drop_step"] is not None
        ],
    )


def _marginal(trials):
    roles = {}
    for trial in trials:
        query, dense = trial["drop_audit"], trial["periodic_drop_audit"]
        for before, after in zip(query["physical_drops"], dense["physical_drops"], strict=True):
            counts = roles.setdefault(after["actor"], Counter())
            counts["physical_drops"] += 1
            for name, evidence in (("query", before), ("with_servo", after)):
                counts[f"{name}_closed_transition"] += evidence["held_evidence"][
                    "closed_transition"
                ]
                counts[f"{name}_activation"] += evidence["detector_status"] == "activated"
            counts["new_closed_transitions"] += after["new_closed_transition"]
            counts["new_activations"] += after["new_activation"]
    return roles


def _replay_matches(trial, reference):
    def physical(row):
        return [
            (event["step"], event["cube"], event["actor"], event["physical_staged"])
            for event in row["drop_audit"]["physical_drops"]
        ]

    return dict(
        same_native_result=all(
            trial[key] == reference[key]
            for key in (
                "group",
                "success",
                "steps",
                "macros",
                "controller_failures",
                "slot_reroute",
            )
        ),
        same_drop_events=physical(trial) == physical(reference),
    )


def _repeat_requests(original, accepted, count):
    selected = set(list(dict.fromkeys([*accepted, *original]))[:count])
    if not selected or not selected <= original.keys():
        raise ValueError("The manifest has no matching native trial records")
    groups = {}
    ordered = [seed for seed in original if seed in selected]
    for seed in ordered:
        group = original[seed]["group"]
        if group not in FACE_NAMES:
            raise ValueError(f"Invalid source face group for seed {seed}: {group!r}")
        groups.setdefault(group, []).append(seed)
    return ordered, groups


def _repeated_native(trial, prior, accepted):
    fields = ("group", "arm_profile", "success", "steps")
    different = {key: (prior[key], trial[key]) for key in fields if prior[key] != trial[key]}
    if different:
        raise RuntimeError(f"Native replay changed for seed {trial['seed']}: {different}")
    fault = prior["causal_recovery"].get("physical_fault")
    drop = None
    if fault is not None and fault["kind"] == "drop":
        drop = {}
        for key in ("drop_audit", "periodic_drop_audit"):
            if key in trial:
                event = next(
                    (
                        row
                        for row in trial[key]["physical_drops"]
                        if row["step"] == fault["step"] and row["cube"] == fault["cube"]
                    ),
                    None,
                )
                drop[key] = event
    return {
        "same_result_and_step_count": True,
        "same_recorded_group": True,
        "accepted_fixture": accepted,
        "original_fault": fault,
        "original_drop_exact_matches": drop,
    }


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
    def classify(observation, *, with_slots=True):
        views = np.stack([observation[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(args.device)
        joints = torch.from_numpy(observation[STATE])[None].to(args.device)
        pinch, _ = carried.pinch(joints)
        held, _, _ = carried.heads(carried.crop(rgb, pinch), joints)
        scores = staged(rgb, joints).softmax(-1)[0, :, 2].cpu().numpy() if with_slots else None
        probability = held[0].sigmoid().item()
        return {
            "held": probability if np.isfinite(probability) else None,
            "staged": scores.tolist() if scores is not None and np.isfinite(scores).all() else None,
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
    parser.add_argument("--reference-audit", type=Path)
    parser.add_argument(
        "--sample-every-ticks",
        type=int,
        default=0,
        help="sample RGB every N servo ticks during closure and the open tail (0: ACT queries)",
    )
    parser.add_argument("--min-pinch-height-mm", type=float, default=55)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(witness_steps=0)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 32 or not 40 <= args.min_pinch_height_mm <= 80:
        parser.error("Use 1–32 episodes and pinch clearance in 40–80 mm")
    if not 0 <= args.sample_every_ticks <= FAULT_MAX_AGE // 2:
        parser.error("Use 0–60 ticks between samples")
    original_trials, accepted, groups = {}, [], {}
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
        try:
            candidates, groups = _repeat_requests(original_trials, accepted, args.episodes)
        except ValueError as error:
            parser.error(str(error))
    else:
        offset = OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
        candidates = seeds("train", offset, args.episodes)
    reference_trials = {}
    if args.reference_audit is not None:
        reference = json.loads(args.reference_audit.read_text())
        reference_trials = {row["seed"]: row for row in reference["episodes"]}
        if groups and reference.get("repeat_groups") != "recorded":
            parser.error("Repeat comparison requires a reference replayed with recorded groups")
        if reference["domain"] != args.domain or any(
            seed not in reference_trials for seed in candidates
        ):
            parser.error("The reference audit must cover the same domain and all selected seeds")
        if groups and any(
            reference_trials[seed]["group"] != original_trials[seed]["group"] for seed in candidates
        ):
            parser.error("The reference uses different native fixture groups")
    classify = _observer(args)
    original = macro_rollout._predict_assembly_handoff

    class Watch(_ShadowWatch):
        sample_every_ticks = args.sample_every_ticks

    def audit_query(rollout, observations, *args, **kwargs):
        predictions = original(rollout, observations, *args, **kwargs)
        rollout.audit_query(observations[0], classify)
        return predictions

    with patch.object(macro_rollout, "_predict_assembly_handoff", audit_query):
        by_seed = {}
        for group, group_seeds in (groups or {"mixed": candidates}).items():
            _, results = _native_prefixes(args, group_seeds, watch=Watch, group=group)
            by_seed.update((trial["seed"], trial) for trial in results)
        trials = [by_seed[seed] for seed in candidates]
    if original_trials:
        for trial in trials:
            seed = trial["seed"]
            trial["repeated_native"] = _repeated_native(
                trial, original_trials[seed], seed in accepted
            )
    if reference_trials:
        for trial in trials:
            trial["reference_audit_match"] = _replay_matches(trial, reference_trials[trial["seed"]])
    audits = [trial["drop_audit"] for trial in trials]
    periodic = {}
    if args.sample_every_ticks:
        periodic = dict(
            periodic_counts=_counts([trial["periodic_drop_audit"] for trial in trials]),
            marginal_by_actor=_marginal(trials),
        )
    write_json(
        args.report,
        {
            "domain": args.domain,
            "split": "train",
            "seeds": list(candidates),
            "repeat_fixture_manifest": str(args.repeat_fixture_manifest or ""),
            "repeat_groups": "recorded" if groups else None,
            "reference_audit": str(args.reference_audit or ""),
            "sample_every_ticks": args.sample_every_ticks,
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
                **_counts(audits),
            ),
            **periodic,
        },
    )


if __name__ == "__main__":
    main()
