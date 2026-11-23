"""Pair fitted-family risk examples with exactly their recorded local retreat certificates."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_native_clearance_retreat import FIXED, RetreatProbe, _compare, _wave
from audit_native_release_yaw import REPORT_SHA, _native_factory, _understaged
from audit_paired_native_success import EPISODES, OFFSETS, _digest_file, _read_gate_reports
from collect_native_low_clearance_risk import _fit
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.motion import MotionFailure

MAX_FAMILIES = 6
COLLECTOR_SHA = {
    "under-staged": "c3a153683b29363f99b79c54c44db4a274912dcc705c5a5af4f3ca4003ed6745",
    "remaining": "24b47c98a7cdba808a4ae89353bd84d7cee9e8e8e73386d56d523dc04ee26c52",
}
ISSUE_FIELDS = (
    "role",
    "query_index",
    "query_tick",
    "macro_index",
    "query_observation_sha256",
    "raw_chunk_sha256",
    "prediction_sha256",
)


def _source(path, sha, domain, native):
    receipt = json.loads(path.read_bytes())
    scope = receipt["scope"]
    if (
        _digest_file(path) != sha
        or receipt["split"] != "train"
        or receipt["official_score_eligible"]
        or receipt["domain"] != domain
        or receipt["schema"] != "native-low-clearance-risk-v1"
        or receipt["paired_cohort_sha256"] != REPORT_SHA[domain]
        or receipt["source_sha256"] != COLLECTOR_SHA.get(scope)
    ):
        raise ValueError("Collector provenance or receipt SHA differs")
    verified = {
        str(seed): row["q"]["actuator_sha256"]
        for seed, row in native.items()
        if _understaged(row) == (scope == "under-staged")
    }
    if receipt["verified_actuator_hashes"] != verified:
        raise ValueError("Collector source differs from the original native trial partition")
    for name in ("features.npz", "rows.json"):
        if _digest_file(path.parent / name) != receipt["output_sha256"][name]:
            raise ValueError(f"Collector data hash differs for {name}")
    rows = json.loads((path.parent / "rows.json").read_bytes())
    with np.load(path.parent / "features.npz", allow_pickle=False) as inputs:
        a = {
            name: inputs[name]
            for name in (
                "seed",
                "fit",
                "risk",
                "teacher_valid",
                "teacher_source",
                "rgb",
                "q",
                "joint_history",
                "motion_history",
                "proposal",
                "proposal_width",
                "teacher_position_m",
                "teacher_frame",
                "teacher_speed_m_s",
                "teacher_settle_ticks",
            )
        }
    shapes = {
        "rgb": (2, 144, 144, 3),
        "q": (6,),
        "joint_history": (3, 6),
        "motion_history": (2, 21),
    }
    if (
        len(rows) != receipt["rows"]
        or any(len(data) != len(rows) for data in a.values())
        or any(a[key].shape[1:] != shape for key, shape in shapes.items())
        or a["rgb"].dtype != np.uint8
        or a["q"].dtype != np.float32
    ):
        raise ValueError("Collector observation shape differs from the receipt")
    eligible, counts = [], Counter()
    for i, row in enumerate(rows):
        seed, tick = row["seed"], row["tick"]
        if (
            str(seed) not in verified
            or row["domain"] != domain
            or row["seed_family"] != a["seed"][i]
            or row["fit"] != _fit(row["seed_family"])
            or row["fit"] != a["fit"][i]
            or row["risk"] != a["risk"][i]
        ):
            raise ValueError("Unexpected archive family, split or label")
        if row["risk"] != 1 or not a["teacher_valid"][i] or a["teacher_source"][i] != 1:
            continue
        if not row["fit"]:
            counts["internal_validation_excluded"] += 1
            continue
        if seed in FIXED[domain]:
            counts["already_paired_family_excluded"] += 1
            continue
        motion = row["teacher_motion_receipt"]
        raw = a["proposal"][i, : a["proposal_width"][i]]
        if (
            row["teacher_source"] != "local_clone_only"
            or any(
                _digest(obs) != row[key]
                for obs, key in (
                    (a["q"][i], "q_sha256"),
                    (a["rgb"][i], "rgb_sha256"),
                    (raw, "prediction_sha256"),
                )
            )
            or not all(
                (
                    np.array_equal(
                        a["teacher_position_m"][i], np.asarray(motion["target_xyz_m"], np.float32)
                    ),
                    np.array_equal(
                        a["teacher_frame"][i], np.asarray(motion["wrist_frame"], np.float32)
                    ),
                    a["teacher_speed_m_s"][i] == np.float32(motion["speed_m_s"]),
                    a["teacher_settle_ticks"][i] == motion["settle_ticks"],
                )
            )
        ):
            raise ValueError(f"Archive frame/prediction or retreat label differs at {seed}:{tick}")
        protected = row["protected_for_label"]
        linked = set(row["linked_loss_cubes"])
        contact = min(row["contact_ticks"][str(c)] for c in linked)
        expected_losses = {
            f"{s}:{c}": row["loss_ticks"][str(c)] for s, c in protected.items() if c in linked
        }
        if not expected_losses or contact <= tick:
            raise ValueError("Local certificate lacks an after-macro same-cube loss")
        eligible.append(
            dict(
                source=dict(receipt_sha256=sha, scope=scope, frame_index=i, seed=seed, tick=tick),
                issue={key: row[key] for key in ISSUE_FIELDS} | dict(macro_start_tick=tick),
                event=dict(
                    protected=protected,
                    cube=row["released_cube"],
                    issued_slot=row["intended_slot"],
                    settling=dict(
                        actual_slot=row["intended_slot"] if row["intended_already_seated"] else None
                    ),
                    prior_contact_tick=contact,
                    prior_loss=dict(
                        assignments=[[int(s), c] for s, c in protected.items() if c in linked]
                    ),
                ),
                boundary_actuator_sha256=row["actuator_prefix_at_macro_sha256"],
                physics_sha256=row["integration_sha256"],
                rgb_sha256=row["rgb_sha256"],
                q_sha256=row["q_sha256"],
                joints_sha256=_digest(a["joint_history"][i]),
                motion_history_sha256=_digest(a["motion_history"][i]),
                motion=motion,
                expected_losses=expected_losses,
            )
        )
    return eligible, counts, scope


class CollectorRetreat(RetreatProbe):
    def _matches_source(self, boundary):
        expected = self.target
        if any(boundary["issue"][key] != value for key, value in expected["issue"].items()) or any(
            (
                boundary["actuator_sha256"] != expected["boundary_actuator_sha256"],
                boundary["integration_sha256"] != expected["physics_sha256"],
                _digest(self.history.observation()) != expected["joints_sha256"],
                boundary["motions_sha256"] != expected["motion_history_sha256"],
            )
        ):
            return False
        observed = self.primary_observe()
        rgb = np.stack([observed[key] for key in CAMERA_KEYS])
        boundary["source_rgb_sha256"] = _digest(rgb)
        boundary["source_q_sha256"] = _digest(observed[STATE])
        return all(
            (
                boundary["source_rgb_sha256"] == expected["rgb_sha256"],
                boundary["source_q_sha256"] == expected["q_sha256"],
            )
        )

    def _teacher_plan(self):
        motion, plans, terminal, hold, end = super()._teacher_plan()
        old = self.target["motion"]
        if any(
            (
                motion.position.tolist() != old["target_xyz_m"],
                motion.frame.tolist() != old["wrist_frame"],
                motion.speed != old["speed_m_s"],
                motion.settle != old["settle_ticks"],
                _digest(np.asarray(plans)) != old["certified_actuator_sha256"],
                _digest(terminal) != old["certified_terminal_sha256"],
            )
        ):
            raise MotionFailure("retreat_does_not_reproduce_frozen_collector_certificate")
        return motion, plans, terminal, hold, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument(
        "--corpus", metavar=("RECEIPT_JSON", "SHA256"), action="append", nargs=2, required=True
    )
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--device", default="cuda")
    for role in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{role}-checkpoint", type=Path)
    args = parser.parse_args()
    dirs = {d: args.cohort / d for d in OFFSETS}
    if any(_digest_file(p / "report.json") != REPORT_SHA[d] for d, p in dirs.items()):
        parser.error("Expected original paired96 train-only source")
    source = _read_gate_reports(list(dirs.values()))[args.domain]
    rows = {r["seed"]: r for r in source["rows"]}
    candidates, counts, scopes = [], Counter(), set()
    for path, sha in args.corpus:
        eligible, labels, scope = _source(Path(path), sha, args.domain, rows)
        if scope in scopes:
            parser.error("Duplicate collector scope")
        scopes.add(scope)
        candidates.extend(eligible)
        counts.update(labels)
    selected = {}
    for item in sorted(candidates, key=lambda x: (x["source"]["seed"], x["source"]["tick"])):
        selected.setdefault(item["source"]["seed"], item)
    selected = dict(list(selected.items())[:MAX_FAMILIES])
    meta = dict(
        split="train",
        fit_partition_only=True,
        official_score_eligible=False,
        domain=args.domain,
        objective="same_native_boundary_retreat_full_strict_gain",
        paired_cohort_sha256=REPORT_SHA[args.domain],
        observer_sha256=_digest_file(Path(__file__)),
        candidates=len(candidates),
        selection=[item["source"] for item in selected.values()],
        excluded=dict(counts),
        maximum_families=MAX_FAMILIES,
    )
    if args.preflight:
        print(json.dumps(meta, indent=2))
        return
    required = (
        args.output,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.staged_slots_checkpoint,
        args.slot_feasibility_checkpoint,
    )
    if not all(required) or args.output.exists() or not selected:
        parser.error(
            "Supply exact frozen actors, an unused output folder and at least one eligible family"
        )
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=EPISODES,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        protect_staged_grasps=False,
        audit_staged_grasps=False,
        recover_after_staged_grasp=True,
    )
    factory = _native_factory(args, source["actors"])
    requested = [rows[s] for s in selected]
    stock = _wave(args, requested, factory, selected, rollout_class=CollectorRetreat)
    control = args.output / "control.json"
    write_json(control, meta | dict(cases=list(stock.values())))
    for seed, row in stock.items():
        if any(
            row["monitor"]["loss_ticks"].get(key) != tick
            for key, tick in selected[seed]["expected_losses"].items()
        ):
            raise ValueError(f"Stock no longer reproduces the collector loss label at {seed}")
    branch = _wave(args, requested, factory, selected, stock, rollout_class=CollectorRetreat)
    write_json(
        args.output / "paired.json",
        meta
        | dict(
            control_sha256=_digest_file(control),
            cases=list(branch.values()),
            comparison=_compare(stock, branch),
        ),
    )


if __name__ == "__main__":
    main()
