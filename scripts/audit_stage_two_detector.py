"""Label the frozen stage-two RGB gate on fresh primary queries from B1 train starts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from collect_native_midpoint import BLUE_UP_DOT, CADENCE, PREFIX_STEPS

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import seeds
from so101_diamond.macro_rollout import evaluate_macro
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.scene import JOINTS
from so101_diamond.sim import FACE_NAMES, IMAGE_SIZE, PLACEMENT_DOMAINS
from so101_diamond.stage_two import BLUE_UP_POSTERIOR_MIN, load_stage_two_gate

TRAIN_OFFSETS = {"grid": 947_000, "continuous": 948_000}


class DetectorAudit:
    def __init__(self, gate, max_rows, *, save_samples=False):
        self.gate = gate
        self.max_rows = max_rows
        self.save_samples = save_samples
        self.rows = []
        self.sample_rows = []
        self.images, self.joints = [], []
        self.primary_queries = self.scanned_queries = 0
        self.probe = None

    def __call__(self, rollout, observation):
        self.primary_queries += 1
        if len(self.rows) >= self.max_rows:
            return
        self.scanned_queries += 1
        evidence = self.gate(observation)
        if evidence is None:
            return

        sim = rollout.sim
        if not np.array_equal(observation[STATE], sim.state):
            raise ValueError(
                f"Query joints differ from state on seed {rollout.seed}, {rollout.steps}"
            )
        if self.probe is None or self.probe.sim is not sim:
            self.probe = Expert(sim)
        staged = sorted(staged_assignments(self.probe))
        two_pad = np.flatnonzero(rollout.lift_score.pad_support(sim) == 3).tolist()
        cube = two_pad[0] if len(two_pad) == 1 else None
        up = float(sim.cube_rotations[cube].as_matrix()[2, 2]) if cube is not None else None
        row = {
            "seed": rollout.seed,
            "group": rollout.group,
            "step": rollout.steps,
            **evidence,
            "physically_staged_slots": staged,
            "two_pad_cubes": two_pad,
            "physical_blue_up_dot": up,
            "physical_blue_up": None if up is None else up >= BLUE_UP_DOT,
            "held_center_height_m": None if cube is None else float(sim.cube_positions[cube, 2]),
            "consecutive_lift_ticks": None if cube is None else int(rollout.lift_score.held[cube]),
        }
        if self.save_samples and cube is not None and len(staged) == 2:
            self.sample_rows.append(len(self.rows))
            self.images.append(
                np.stack([observation[key] for key in CAMERA_KEYS]).transpose(0, 3, 1, 2)
            )
            self.joints.append(observation[STATE].copy())
        self.rows.append(row)

    def write_samples(self, path: Path):
        selected = [self.rows[index] for index in self.sample_rows]
        images = np.asarray(self.images, dtype=np.uint8).reshape(
            -1, len(CAMERA_KEYS), 3, IMAGE_SIZE, IMAGE_SIZE
        )
        joints = np.asarray(self.joints, dtype=np.float32).reshape(-1, len(JOINTS))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            np.savez_compressed(
                target,
                images=images,
                joints=joints,
                camera_keys=CAMERA_KEYS,
                row_index=np.asarray(self.sample_rows, dtype=np.int32),
                blue_up=np.asarray([row["physical_blue_up"] for row in selected], dtype=bool),
                seed=np.asarray([row["seed"] for row in selected], dtype=np.int32),
                step=np.asarray([row["step"] for row in selected], dtype=np.int32),
            )

    def summary(self):
        labeled = [
            row
            for row in self.rows
            if len(row["physically_staged_slots"]) == 2 and row["physical_blue_up"] is not None
        ]
        scored = [row for row in labeled if row["blue_up_posterior"] is not None]
        thresholds = {}
        for threshold in (0.4, 0.5, 0.6, BLUE_UP_POSTERIOR_MIN, 0.8, 0.9):
            outcomes = Counter(
                (row["physical_blue_up"], row["blue_up_posterior"] >= threshold) for row in scored
            )
            thresholds[str(threshold)] = {
                "tp": outcomes[True, True],
                "fp": outcomes[False, True],
                "tn": outcomes[False, False],
                "fn": outcomes[True, False],
            }
        return {
            "primary_queries": self.primary_queries,
            "scanned_primary_queries": self.scanned_queries,
            "accepted_queries": len(self.rows),
            "accepted_without_unique_two_pad_hold": sum(
                len(row["two_pad_cubes"]) != 1 for row in self.rows
            ),
            "physical_slot_counts": dict(
                Counter(len(row["physically_staged_slots"]) for row in self.rows)
            ),
            "exact_physical_slot_masks": sum(
                row["predicted_staged_slots"] == row["physically_staged_slots"] for row in self.rows
            ),
            "true_stage_two_labeled": len(labeled),
            "true_stage_two_scored": len(scored),
            "true_stage_two_blue_up": sum(row["physical_blue_up"] for row in labeled),
            "true_stage_two_non_up": sum(not row["physical_blue_up"] for row in labeled),
            "true_stage_two_distinct_seeds": {
                name: len({row["seed"] for row in labeled if row["physical_blue_up"] is up})
                for name, up in (("blue_up", True), ("non_up", False))
            },
            "true_stage_two_thresholds": thresholds,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("slots", type=Path)
    parser.add_argument("carried", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=(*FACE_NAMES, "mixed"), default="blue_down")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--seed-offset", type=int)
    parser.add_argument("--max-steps", type=int, default=PREFIX_STEPS)
    parser.add_argument("--max-rows", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save-samples", type=Path, help="Optional uint8 RGB/q and labels NPZ")
    args = parser.parse_args()
    if not 0 < args.max_steps <= PREFIX_STEPS or args.max_rows < 1:
        parser.error("Require a positive row limit and a valid B1 step limit")
    paths = [path.resolve() for path in (args.report, args.save_samples) if path is not None]
    if len(set(paths)) != len(paths) or any(path.exists() for path in paths):
        parser.error("Report and sample paths must be distinct and new")
    offset = TRAIN_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    candidates = seeds("train", offset, args.episodes)
    gate = load_stage_two_gate(
        str(args.slots), str(args.carried), args.device, require_geometry=True
    )
    audit = DetectorAudit(gate, args.max_rows, save_samples=args.save_samples is not None)
    bundle = args.bundle.resolve()
    baseline = evaluate_macro(
        str(bundle / "q"),
        args.device,
        args.group,
        candidates,
        args.max_steps,
        domain=args.domain,
        motions_per_query=CADENCE["primary"],
        staged_checkpoint=str(bundle / "compression"),
        staged_motions_per_query=CADENCE["staged"],
        staged_yaw_tolerance_deg=30,
        staged_release_gate="required",
        assembly_recovery_checkpoint=str(bundle / "recovery"),
        assembly_recovery_motions_per_query=CADENCE["early"],
        assembly_recovery_before_first_stage=True,
        late_assembly_checkpoint=str(bundle / "final-correction"),
        late_assembly_motions_per_query=CADENCE["late"],
        recover_gripper=True,
        recover_upward_line=True,
        primary_query_observer=audit,
    )
    if args.save_samples is not None:
        audit.write_samples(args.save_samples)
    report = {
        "diagnostic": "frozen_b1_stage_two_detector",
        "official_score_eligible": False,
        "split": "train",
        "domain": args.domain,
        "group": args.group,
        "baseline_bundle": str(bundle),
        "staged_slots_checkpoint": str(args.slots.resolve()),
        "carried_checkpoint": str(args.carried.resolve()),
        "seed_offset": offset,
        "episodes": len(candidates),
        "max_steps": args.max_steps,
        "max_rows": args.max_rows,
        "physical_blue_up_dot_min": BLUE_UP_DOT,
        "baseline_result": baseline["overall"],
        **audit.summary(),
        "sample_archive": str(args.save_samples.resolve()) if args.save_samples else None,
        "saved_samples": len(audit.sample_rows),
        "rows": audit.rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
