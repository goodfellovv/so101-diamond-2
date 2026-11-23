"""Test whether the traced expert can repair a preserved native misseating offline."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_post_place_release import (
    OBJECTIVE,
    WITNESS_STEPS,
    _resolve_identity,
    _score_earlier,
    _score_seating,
)
from native_held_release import _read_start, write_json

from so101_diamond.expert import ExpertFailure
from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore, _staging_disturbed
from so101_diamond.macro_rollout import _LiftScore
from so101_diamond.motion_trace import TracedExpert
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim


class _TrialStop(RuntimeError):
    pass


class _RepairExpert(TracedExpert):
    def __init__(self, sim, cube, slot, occupied):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.score = _PlacementScore(self, cube, occupied)
        self.slot = slot

    def _step(self, action):
        if len(self.action_log) >= WITNESS_STEPS:
            raise _TrialStop("servo_tick_limit")
        super()._step(action)
        self.score.observe()
        if self.score.disturbed:
            raise _TrialStop("prior_staging_disturbed")

    def repair(self):
        placement_ticks = None
        detail = None
        try:
            self._stage(self.score.cube, self.slot)
            placement_ticks = len(self.action_log)
            while self.score.slot != self.slot or self.score.hold < HOLD_STEPS:
                self._step(self.target)
            outcome = "repaired"
        except _TrialStop as stop:
            outcome = str(stop)
        except ExpertFailure as failure:
            outcome, detail = "expert_failure", str(failure)
        return {
            "outcome": outcome,
            "detail": detail,
            "servo_ticks": len(self.action_log),
            "stage_servo_ticks": placement_ticks,
            "traced_spans": len(self.spans),
            "terminal_slot": self.score.slot,
            "stable_ticks": self.score.hold,
            "prior_staging_retained": not self.score.disturbed,
        }


def _refusal(sample, physical):
    if not sample["clear"]:
        return "clearance_unconfirmed"
    if physical["status"] == "no_exact_tape":
        return "no_exact_tape"
    cube = physical["released_cube"]
    if cube is None:
        return "unknown_released_cube"
    if not physical["prior_staging_retained"]:
        return "prior_staging_lost"
    if physical["target_prior_cube"] is not None:
        return "target_preoccupied"
    if physical["status"] != "near_slot_misseated":
        return "not_near_slot_misseated"
    if physical["target_staged_cube"] is not None or any(
        neighbor != cube for neighbor in physical["target_near_cubes"]
    ):
        return "target_occupied_or_ambiguous"
    return None


def _replay_frame(sim, manifest, row, sample, physical):
    archive = row["opening_archive"]
    opening = _read_start(sim, manifest, archive)
    _restore(sim, opening)
    if not np.array_equal(_integration(sim), opening.integration):
        raise ValueError("Opening snapshot failed exact restoration")
    probe = TracedExpert(sim)
    before = staged_assignments(probe)
    truth = row["truth"]
    if before != {int(slot): cube for slot, cube in truth["staged_before_open"].items()}:
        raise ValueError("Opening staged identities differ from scored evidence")
    held = np.flatnonzero(_LiftScore(sim).pad_support(sim) == 3)
    snapshot_cube = int(held[0]) if len(held) == 1 else None
    tape = (manifest.parent / archive["witness"]).resolve()
    if not tape.is_relative_to(manifest.parent):
        raise ValueError("Opening tape escapes the native capture")
    with np.load(tape, allow_pickle=False) as data:
        actions = data["native_actions"]
    prefix = sample["tick"] - opening.step
    executed = archive["native_executed_ticks"]
    close = row["next_issued_close_tick"]
    if (
        actions.shape != (WITNESS_STEPS, len(sim.actions))
        or not 1 <= prefix <= executed <= len(actions)
        or opening.step + 1 != row["opening_tick"]
        or (close is not None and sample["tick"] >= close)
    ):
        raise ValueError("Invalid pre-close native timeline")
    earlier = _score_earlier(sim, manifest, row, opening, actions[0])
    cube, identity_source = _resolve_identity(snapshot_cube, earlier["cube"])
    if (
        cube != physical["released_cube"]
        or earlier != truth["earlier_contact"]
        or identity_source != truth["held_identity_source"]
    ):
        raise ValueError("Released-body contact evidence differs from score")
    _restore(sim, opening)
    for action in actions[:prefix]:
        sim.step(action)
    slot = row["target"]["slot"]
    staged = staged_assignments(probe)
    if _score_seating(sim, manifest, sample, cube, slot, before, staged) != physical:
        raise ValueError("Exact native replay differs at the captured frame")
    with np.load(manifest.parent / sample["features"], allow_pickle=False) as features:
        rgb, q = features["rgb"], features["q"]
    if (
        rgb.ndim != 4
        or rgb.shape[0] != len(CAMERA_KEYS)
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected the recorded two-view uint8 RGB sample")
    return staged, {
        "frame_receipt": {"rgb_sha256": sha256(rgb.tobytes()).hexdigest(), "q_rad": q.tolist()},
        "native_prefix_ticks": prefix,
        "native_remaining_executed_ticks": executed - prefix,
        "native_first_settled_before_close": truth["first_settled_before_close"],
        "held_identity_source": identity_source,
    }


def _cohort(manifest, report_path, previous):
    capture, report = [json.loads(path.read_text()) for path in (manifest, report_path)]
    if any(
        r.get("objective") != OBJECTIVE or r.get("split") != "validation" for r in (capture, report)
    ):
        raise ValueError("Expected exact native seating validation capture and score")
    meta = report["seating_shadow_diagnostic"]
    if meta["criteria"] != capture["seating_shadow"] or any(
        meta[key] != capture[key] for key in ("domain", "seed_start", "seed_stop")
    ):
        raise ValueError("Native seating report does not match the capture")
    seed_ids = {trial["seed"] for trial in capture["trials"]}
    if seed_ids != set(range(meta["seed_start"], meta["seed_stop"])) or previous & seed_ids:
        raise ValueError("Invalid or overlapping native seed coverage")
    previous.update(seed_ids)
    for raw, row in zip(capture["cases"], report["cases"], strict=True):
        if raw["seed"] not in seed_ids or any(row[key] != value for key, value in raw.items()):
            raise ValueError("Native release cases differ across capture and score")
    return sorted(report["cases"], key=lambda row: (row["seed"], row["opening_tick"]))


def _assay(sim, manifest, rows):
    chosen = set()
    for row in rows:
        seed, slot = row["seed"], row["target"]["slot"]
        truth = row["truth"]
        observations = truth["seating_observations"]
        paired = list(zip(row["seating_samples"], observations, strict=True))
        event = {
            "seed": seed,
            "domain": row["domain"],
            "arm_profile": row["arm_profile"],
            "opening_tick": row["opening_tick"],
            "intended_slot": slot,
            "prior_staged_count": (
                len(truth["staged_before_open"]) if "staged_before_open" in truth else None
            ),
        }
        if not paired:
            yield event | {"admission": "no_seating_sample"}
        for sample, physical in paired:
            if (sample["kind"], sample["tick"]) != (physical["kind"], physical["tick"]):
                raise ValueError("Reading a physical label from the wrong seating frame")
            item = event | {
                "kind": sample["kind"],
                "tick": sample["tick"],
                "physical_status": physical["status"],
                "released_cube": physical.get("released_cube"),
            }
            refusal = "not_primary" if sample["kind"] != "primary" else _refusal(sample, physical)
            if refusal is None and seed in chosen:
                refusal = "later_eligible_same_seed"
            if refusal is not None:
                yield item | {"admission": refusal}
                continue
            if slot not in range(CUBE_COUNT):
                raise ValueError("Eligible repair needs a known intended staging slot")
            chosen.add(seed)
            cube = physical["released_cube"]
            staged, receipt = _replay_frame(sim, manifest, row, sample, physical)
            teacher = _RepairExpert(sim, cube, slot, staged)
            item |= receipt | {"protected_staged": staged}
            if cube in staged.values() or _staging_disturbed(teacher, staged, *_cube_contacts(sim)):
                yield item | {"admission": "prior_or_released_cube_not_free"}
            else:
                yield item | {"admission": "teacher_trial", **teacher.repair()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CAPTURE", "SCORED"),
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    seed_ids = set()
    sources, rows = [], []
    with DiamondSim() as sim:
        for root, score in args.cohort:
            manifest = root.resolve() / "generation.json"
            entries = _cohort(manifest, score, seed_ids)
            rows.extend(_assay(sim, manifest, entries))
            sources.append({"capture": str(manifest), "score": str(score.resolve())})
    write_json(
        args.report,
        {
            "objective": "native_same_cube_same_slot_expert_feasibility",
            "scope": "teacher_only_physical_existence",
            "official_score_eligible": False,
            "teacher": "Expert._stage",
            "servo_tick_limit_from_frame": WITNESS_STEPS,
            "required_strict_stable_ticks": HOLD_STEPS,
            "requested_seeds": len(seed_ids),
            "sources": sources,
            "admissions": dict(Counter(row["admission"] for row in rows)),
            "teacher_outcomes": dict(Counter(row["outcome"] for row in rows if "outcome" in row)),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
