"""Write strict one-slot training clips from exact clean states before a native Q fault."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from collect_native_next_slot import _finish
from collect_native_seating_repairs import _LabeledRepair
from native_held_release import _read_start, write_json
from persistent_seat_loss_source import OUTCOME as PERSISTENT_OUTCOME
from persistent_seat_loss_source import read_receipts, restore_receipt

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import SPLIT_SIZE, _create_dataset
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    RecoveryPlan,
    _integration,
    _loose_rejection,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, _write_labels, traced_labels

AUDIT_OUTCOME = "native_next_slot_prior_disturbance_audit"
OUTCOME = "native_predisturbance_next_slot"
MAX_STEPS = 520
EXPECTED_CLEARANCE = {"jaw_rad": 0.28, "pinch_z_m": 0.055}


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _read_report(path):
    payload = path.read_bytes()
    audit = json.loads(payload)
    if audit.get("outcome") == PERSISTENT_OUTCOME:
        return audit, sha256(payload).hexdigest(), read_receipts(audit, path.parent)
    if (
        audit["outcome"] != AUDIT_OUTCOME
        or audit["split"] != "train"
        or audit["official_score_eligible"] is not False
        or audit["audit_only"] is not True
        or audit["query_clearance"] != EXPECTED_CLEARANCE
        or audit["cadence"] != 6
        or audit["max_steps"] != 800
        or audit["control_receipt_encoding"] != "row_major_little_endian_float64_actuator_targets"
    ):
        raise ValueError(f"Expected exact native pre-disturbance train audit in {path}")
    rows = [row for row in audit["rows"] if row["has_genuine_later_predisturbance_query"]]
    seeds = [row["seed"] for row in rows]
    sources = {item["manifest"] for item in audit["sources"]}
    if (
        len(rows) != audit["candidate_snapshots"]
        or len(set(seeds)) != len(seeds)
        or not all(type(seed) is int and 0 <= seed < SPLIT_SIZE for seed in seeds)
        or any(row["source_manifest"] not in sources or not row["archived"] for row in rows)
    ):
        raise ValueError("Need all exact archived candidates, from unique training scene families")
    return audit, sha256(payload).hexdigest(), rows


def _load_candidate(sim, root, row):
    query, event, archive = (
        row["last_clean_regular_query"],
        row["first_prior_violation"],
        row["archived"],
    )
    occupied = {int(slot): cube for slot, cube in row["protected_staged"].items()}
    slot = row["desired_slot"]
    witness = row["witness"]
    if (
        row["domain"] not in PLACEMENT_DOMAINS
        or len(occupied) != row["staged_cubes"]
        or len(occupied) not in (1, 2, 3)
        or len(set(occupied.values())) != len(occupied)
        or slot not in set(range(CUBE_COUNT)) - occupied.keys()
        or query["query"] < 2
        or not 0 < query["tick"] < event["tick"]
        or query["absolute_native_tick"] != row["prefix_steps"] + query["tick"]
        or event["before_first_new_seat"] is not True
        or witness["start_tick"] != query["tick"]
        or witness["violation_tick"] != event["tick"]
        or witness["ticks"] != event["tick"] - query["tick"]
    ):
        raise ValueError(f"Invalid clean-query timeline or requested goal for seed {row['seed']}")

    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    saved = row | dict(
        snapshot=archive["snapshot"],
        prefix_steps=query["absolute_native_tick"],
        occupied_slots=sorted(occupied),
    )
    start = replace(_read_start(sim, root / "candidate-index.json", saved), event=OUTCOME)
    _restore(sim, start)
    probe = Expert(sim)
    if (
        _loose_rejection(sim) is not None
        or staged_assignments(probe) != occupied
        or _staging_disturbed(probe, occupied, *_cube_contacts(sim))
        or sim.state[-1] < EXPECTED_CLEARANCE["jaw_rad"]
        or sim.data.site("pinch").xpos[2] < EXPECTED_CLEARANCE["pinch_z_m"]
        or not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(sim.state, start.joint_history[-1])
        or sim.data.ctrl[sim.actions].tolist() != query["issued_target"]
        or sim.state.tolist() != query["q_rad"]
        or _digest(sim.state) != query["q_sha256"]
        or _digest(start.integration) != query["integration_sha256"]
        or _digest(start.joint_history) != query["joint_history_sha256"]
        or _digest(start.motion_prehistory) != query["motion_prehistory_sha256"]
    ):
        raise ValueError(
            f"Restored frame is no longer exact, open and loose for seed {row['seed']}"
        )
    _verify_witness(sim, root, archive, query, event, witness, probe, occupied)
    return start, occupied


def _verify_witness(sim, root, archive, query, event, witness, probe, occupied):
    path = (root / archive["witness"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Witness escapes audit candidate directory: {path}")
    with np.load(path, allow_pickle=False) as evidence:
        actions, rgb, terminal = (evidence[key] for key in ("actions", "rgb", "terminal"))
        goal_hold = evidence["terminal_goal_hold"].item()
    observation = sim.observe()
    rendered = np.stack([observation[key] for key in CAMERA_KEYS])
    if (
        not np.array_equal(rendered, rgb)
        or _digest(rgb) != query["rgb_sha256"]
        or not np.array_equal(observation[STATE], sim.state)
        or actions.shape != (witness["ticks"], len(sim.actions))
        or actions.dtype != np.dtype("<f8")
        or not np.isfinite(actions).all()
        or _digest(actions) != witness["servo_targets_sha256"]
        or _digest(terminal) != event["integration_sha256"]
        or actions[-1].tolist() != event["issued_target"]
    ):
        raise ValueError(f"Audit RGB or Q control receipt differs in {path}")
    for index, action in enumerate(actions, start=1):
        sim.step(action)
        disturbed = _staging_disturbed(probe, occupied, *_cube_contacts(sim))
        if disturbed != (index == len(actions)):
            raise RuntimeError(f"Recorded Q tape did not reproduce the first disturbance in {path}")
    if not np.array_equal(_integration(sim), terminal) or sim._hold != goal_hold:
        raise RuntimeError(f"Recorded Q tape diverges at disturbance in {path}")


def _choose(sim, start, occupied, slot):
    candidates = sorted(set(range(CUBE_COUNT)).difference(occupied.values()))
    attempts, plans = [], []
    for cube in candidates:
        _restore(sim, start)
        teacher = _LabeledRepair(sim, cube, slot, occupied)
        teacher.tick_limit = MAX_STEPS
        blue_z = sim.cube_rotations.as_matrix()[cube, 2, 2]
        face = "blue_up" if blue_z >= 0.96 else "blue_down" if blue_z <= -0.96 else "blue_side"
        report = teacher.repair() | dict(target_cube=cube, target_face=face, desired_slot=slot)
        attempts.append(report)
        if report["outcome"] != "repaired":
            continue
        verify = partial(
            _finish, teacher=teacher, cube=cube, slot=slot, occupied=occupied, hold=sim._hold
        )
        if not verify(sim):
            report["outcome"] = "wrong_terminal_mapping"
            continue
        actions, labels = traced_labels(teacher, include_phases=True)
        phases = labels[:, -1].astype(np.int8)
        if (
            not np.all(labels[:, -2] == cube)
            or not {TaskPhase.PICK, TaskPhase.PLACE}.issubset(phases)
            or (face != "blue_up" and TaskPhase.TURN not in phases)
            or TaskPhase.COMPRESS in phases
        ):
            raise RuntimeError("Pre-disturbance teacher lost its selected cube or action phases")
        plan = RecoveryPlan(
            actions, labels, _integration(sim), "PreDisturbanceNextSlot", teacher.spans
        )
        plans.append((plan, verify, report))
    chosen = min(plans, default=None, key=lambda row: (len(row[0].actions), row[2]["target_cube"]))
    return chosen, attempts


def collect(output, audit_path, candidate_root, limit):
    audit, audit_hash, rows = _read_report(audit_path)
    persistent = audit["outcome"] == PERSISTENT_OUTCOME
    default_root = audit_path.parent if persistent else Path(audit["candidate_root"])
    root = (candidate_root or default_root).resolve()
    rows = rows[:limit]
    if not rows:
        raise ValueError("No genuine archived clean candidates to label")
    episodes, trials, plans, joint_contexts, motion_contexts = [], [], [], [], []
    seen = set()
    dataset = None
    with DiamondSim() as sim:
        try:
            for row in rows:
                if persistent:
                    start, occupied, refusal = restore_receipt(sim, root, row, EXPECTED_CLEARANCE)
                    if refusal is not None:
                        trials.append(row | dict(admission=refusal, teacher_attempts=[]))
                        continue
                else:
                    start, occupied = _load_candidate(sim, root, row)
                key = (_digest(start.integration), row["desired_slot"])
                if key in seen:
                    raise ValueError(
                        f"Duplicate clean observation and desired slot for {row['seed']}"
                    )
                seen.add(key)
                result, attempts = _choose(sim, start, occupied, row["desired_slot"])
                trial = row | dict(teacher_attempts=attempts, admission="no_clean_teacher_branch")
                trials.append(trial)
                if result is None:
                    continue
                plan, verify, selected = result
                if dataset is None:
                    dataset = _create_dataset(
                        output, "local/diamond-predisturbance-next-slot", use_videos=True
                    )
                number = len(episodes)
                snapshot, history = _write_recovery(
                    sim,
                    dataset,
                    output,
                    number,
                    start,
                    plan,
                    use_videos=True,
                    verify=verify,
                )
                trial.update(admission="accepted", episode_index=number)
                source_fields = (
                    dict(
                        source_integration_sha256=row["source_integration_sha256"],
                        source_target_face=row["source_target_face"],
                    )
                    if persistent
                    else dict(
                        native_opening_tick=row["native_opening_tick"],
                        native_frame_tick=row["native_frame_tick"],
                    )
                )
                episodes.append(
                    dict(
                        **{
                            key: row[key]
                            for key in (
                                "seed",
                                "domain",
                                "group",
                                "arm_profile",
                                "staged_cubes",
                                "desired_slot",
                                "source_manifest",
                                "source_episode_index",
                                "source_snapshot",
                            )
                        },
                        **source_fields,
                        event=OUTCOME,
                        episode_index=number,
                        source_seed=row["seed"],
                        snapshot=snapshot,
                        prefix_steps=start.step,
                        occupied_slots=sorted(occupied),
                        target_cube=selected["target_cube"],
                        target_face=selected["target_face"],
                        steps=len(plan.actions),
                        macro_ticks=[span.stop - span.start for span in plan.spans],
                        audit_snapshot=row["snapshot"]
                        if persistent
                        else row["archived"]["snapshot"],
                        clean_query_receipt=(
                            row["query_receipt"] if persistent else row["last_clean_regular_query"]
                        ),
                        native_violation=(
                            row["physical_label"] if persistent else row["first_prior_violation"]
                        ),
                        native_witness=row["witness"],
                        prior_staging_retained=selected["prior_staging_retained"],
                        stable_ticks=selected["stable_ticks"],
                    )
                )
                plans.append(plan)
                joint_contexts.append(history)
                motion_contexts.append(start.motion_prehistory)
        finally:
            if dataset is not None:
                dataset.finalize()

    if episodes:
        _write_recovery_sidecars(output, episodes, plans, joint_contexts, motion_contexts)
        slots = np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8)
        _write_labels(
            output / "desired-slot.npy", np.repeat(slots, [row["steps"] for row in episodes])
        )
    write_json(
        output / "generation.json",
        dict(
            outcome=OUTCOME,
            split="train",
            official_score_eligible=False,
            use_videos=True,
            desired_slot_sidecar="desired-slot.npy" if episodes else None,
            q_checkpoint=audit["q_checkpoint"],
            audit_report=str(audit_path),
            **({"audit_outcome": PERSISTENT_OUTCOME} if persistent else {}),
            audit_report_sha256=audit_hash,
            audit_candidates=str(root),
            sources=audit["sources"],
            goal_source="the original training input's desired staging slot",
            requested_episodes=len(rows),
            accepted_episodes=len(episodes),
            max_steps=MAX_STEPS,
            required_stable_ticks=HOLD_STEPS,
            training_seeds=[row["seed"] for row in episodes],
            admissions=dict(Counter(row["admission"] for row in trials)),
            trials=trials,
            episodes=episodes,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("audit_report", type=Path)
    parser.add_argument(
        "--candidate-root", type=Path, help="override if the audit archive was moved"
    )
    parser.add_argument("--limit", type=int, help="maximum number of archived candidates to replay")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Use a new output directory and a positive optional limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".native-predisturbance-video-", dir=output.parent) as tmp:
        raw = Path(tmp) / "raw"
        collect(raw, args.audit_report.resolve(), args.candidate_root, args.limit)
        raw.rename(output)


if __name__ == "__main__":
    main()
