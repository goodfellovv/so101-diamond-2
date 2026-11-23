"""Teach one strict additional slot from exact native clear frames after one to three seats."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from augment_native_seating_repairs import _parent_order, _refusal, _settle_pose
from collect_native_seating_repairs import (
    _LabeledRepair,
    _prefix,
    _sha,
    _train_inputs,
    _verify_terminal,
)
from native_held_release import write_json
from probe_native_seating_repair import _frames, _replay_frame
from scipy.spatial.transform import Rotation

from so101_diamond.expert import PICK_ORDER_DIRECTION, Expert
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import _create_dataset
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    RecoveryPlan,
    RecoveryStart,
    _integration,
    _loose_rejection,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_ROTATIONS, HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, _write_labels, traced_labels

OUTCOME = "native_next_slot"


@dataclass(frozen=True)
class Parent:
    context: RecoveryStart
    occupied: dict[int, int]
    origin: dict


def _new_seat(sample, physical):
    return _refusal(sample, physical) or (
        None if physical["status"] == "correct_slot" else "new_seat_not_correct"
    )


def _parents(sim, sources, refusals, *, include_stage_one=False):
    prior_counts = (0, 1, 2) if include_stage_one else (1, 2)
    admitted = {}
    for cohort, (manifest, _, rows) in enumerate(sources):
        frames = list(_frames(rows, refuse=_new_seat, unique_per_seed=False))
        for event, row, sample, physical in reversed(frames):
            stage = event["prior_staged_count"]
            if stage not in prior_counts:
                continue
            if refusal := event.get("admission"):
                refusals[refusal] += 1
                continue
            key = event["seed"], stage + 1
            if key in admitted:
                refusals["older_clear_same_seed_and_stage"] += 1
                continue
            before = {int(slot): cube for slot, cube in row["truth"]["staged_before_open"].items()}
            newest = {event["intended_slot"]: event["released_cube"]}
            occupied, receipt = _replay_frame(sim, manifest, row, sample, physical)
            if (
                occupied != before | newest
                or len(set(occupied.values())) != len(occupied)
                or _loose_rejection(sim) is not None
                or _staging_disturbed(Expert(sim), occupied, *_cube_contacts(sim))
            ):
                refusals["unsafe_or_wrong_native_stage"] += 1
                continue
            start = replace(_prefix(sim, manifest, sample, receipt, occupied), event=OUTCOME)
            origin = event | receipt | {"group": row["group"], "source_cohort": cohort}
            admitted[key] = Parent(start, occupied, origin)
    return admitted


def _ordered_parents(parents, args):
    seeds = sorted({seed for seed, _ in parents})
    order = _parent_order(len(seeds), args.seed, args.parent_shard_index, args.parent_shard_count)
    return [
        parents[seeds[index], stage]
        for index in order
        for stage in sorted(args.staged_count, reverse=True)
        if (seeds[index], stage) in parents
    ]


def _choices(sim, occupied, variant_index, seed=0):
    vacant = [slot for slot in range(CUBE_COUNT) if slot not in occupied]
    loose = sorted(set(range(CUBE_COUNT)).difference(occupied.values()))
    if len(vacant) == 1:
        return [(loose[0], vacant[0])]
    # Start in the original expert's pick order and cover the other vacant goal on alternate passes.
    cube_order = sorted(loose, key=lambda cube: sim.cube_positions[cube, :2] @ PICK_ORDER_DIRECTION)
    if len(vacant) == 3:
        first = (seed + variant_index) % len(vacant)
        vacant = vacant[first:] + vacant[:first]
    elif variant_index % 2:
        vacant.reverse()
    return [(cube, slot) for slot in vacant for cube in cube_order]


def _variant(sim, parent, cube, slot, index, args):
    origin = parent.origin
    entropy = [args.seed, origin["seed"], origin["opening_tick"], origin["tick"], index]
    rng = np.random.default_rng(entropy)
    norm = rng.uniform(0.004, args.max_offset_mm / 1000)
    angle = rng.uniform(-np.pi, np.pi)
    offset = norm * np.array([np.cos(angle), np.sin(angle)])
    yaw = float(rng.uniform(-90, 90))
    face = (index + origin["seed"]) % 6 if args.mix_faces and index % 3 == 0 else None
    initial = sim.cube_rotations[cube] if face is None else FACE_ROTATIONS[face]
    rotation = Rotation.from_rotvec([0, 0, np.deg2rad(yaw)]) * initial
    xy = sim.cube_positions[cube, :2] + offset
    return (
        xy,
        rotation,
        dict(
            index=index,
            rng_seed=entropy,
            delta_xy_m=offset.tolist(),
            yaw_delta_deg=yaw,
            face=face,
            target_cube=cube,
            desired_slot=slot,
        ),
    )


def _finish(sim, teacher, cube, slot, occupied, hold):
    return _verify_terminal(teacher, cube, slot, occupied, hold, sim) and staged_assignments(
        teacher
    ) == occupied | {slot: cube}


def _plan(sim, parent, index, args, rejected):
    original, occupied = parent.context, parent.occupied
    _restore(sim, original)
    seed = parent.origin["seed"] if len(occupied) == 1 else 0
    choices = _choices(sim, occupied, index, seed)
    notes = []
    for cube, slot in choices:
        _restore(sim, original)
        start, variant, actual = original, None, None
        item = {"target_cube": cube, "desired_slot": slot}
        notes.append(item)
        if index:
            xy, rotation, variant = _variant(sim, parent, cube, slot, index, args)
            start, refusal, ticks = _settle_pose(sim, original, occupied, cube, xy, rotation)
            if refusal:
                rejected[refusal] += 1
                item["admission"] = refusal
                continue
            actual = dict(
                settle_ticks=ticks,
                pose_xyz_m=sim.cube_positions[cube].tolist(),
                pose_quat_xyzw=sim.cube_rotations[cube].as_quat().tolist(),
            )
        up = sim.cube_rotations[cube].as_matrix()[2, 2]
        item["active_face"] = (
            "blue_up" if up >= 0.96 else "blue_down" if up <= -0.96 else "blue_side"
        )
        teacher = _LabeledRepair(sim, cube, slot, occupied)
        teacher.tick_limit = args.max_steps
        result = teacher.repair()
        item.update(result)
        if result["outcome"] != "repaired":
            rejected[result["outcome"]] += 1
            item["admission"] = "teacher_rejected"
            continue
        verify = partial(
            _finish, teacher=teacher, cube=cube, slot=slot, occupied=occupied, hold=sim._hold
        )
        if not verify(sim):
            rejected["wrong_terminal_mapping"] += 1
            item["admission"] = "wrong_terminal_mapping"
            continue
        actions, labels = traced_labels(teacher, include_phases=True)
        phases = labels[:, -1].astype(np.int8)
        if (
            not np.all(labels[:, -2] == cube)
            or TaskPhase.PICK not in phases
            or TaskPhase.PLACE not in phases
            or (item["active_face"] != "blue_up" and TaskPhase.TURN not in phases)
            or (phases == TaskPhase.COMPRESS).any()
        ):
            raise RuntimeError("Next-slot teacher lost the target, pick, turn or placement labels")
        item["admission"] = "accepted"
        item["variant"] = variant
        item["actual_variant"] = actual
        plan = RecoveryPlan(actions, labels, _integration(sim), "NextSlot", teacher.spans)
        return (start, plan, item, verify), notes
    return None, notes


def collect(root, args):
    sources, seeds = _train_inputs(args.cohort)
    receipts = [
        dict(
            capture=str(path), capture_sha256=_sha(path), score=str(score), score_sha256=_sha(score)
        )
        for path, score, _ in sources
    ]
    episodes, plans, histories, prehistories, trials = [], [], [], [], []
    refusals, rejected = Counter(), Counter()
    dataset = None
    with DiamondSim() as sim:
        parents = _parents(sim, sources, refusals, include_stage_one=1 in args.staged_count)
        chosen = _ordered_parents(parents, args)
        try:
            for index in range(args.variants_per_origin + 1):
                if len(episodes) >= args.episodes:
                    break
                for parent in chosen:
                    if len(episodes) >= args.episodes:
                        break
                    origin, occupied = parent.origin, parent.occupied
                    staged, notes = _plan(sim, parent, index, args, rejected)
                    trials.append(
                        origin
                        | {
                            "staged_cubes": len(occupied),
                            "variant_index": index,
                            "protected_staged": occupied,
                            "attempts": notes,
                        }
                    )
                    if staged is None:
                        continue
                    start, plan, label, verify = staged
                    if dataset is None:
                        dataset = _create_dataset(
                            root, "local/diamond-native-next-slot", use_videos=True
                        )
                    number = len(episodes)
                    snapshot, history = _write_recovery(
                        sim,
                        dataset,
                        root,
                        number,
                        start,
                        plan,
                        use_videos=True,
                        verify=verify,
                    )
                    label["episode_index"] = number
                    episodes.append(
                        {
                            "episode_index": number,
                            **{
                                k: origin[k]
                                for k in (
                                    "seed",
                                    "domain",
                                    "group",
                                    "arm_profile",
                                    "source_cohort",
                                    "released_cube",
                                )
                            },
                            "source_seed": origin["seed"],
                            "event": OUTCOME,
                            "native_opening_tick": origin["opening_tick"],
                            "native_frame_tick": origin["tick"],
                            "prefix_steps": start.step,
                            "staged_cubes": len(occupied),
                            "occupied_slots": sorted(occupied),
                            "target_cube": label["target_cube"],
                            "desired_slot": label["desired_slot"],
                            "target_face": label["active_face"],
                            "steps": len(plan.actions),
                            "macro_ticks": [span.stop - span.start for span in plan.spans],
                            "snapshot": snapshot,
                            "variant": label["variant"],
                            "actual_variant": label["actual_variant"],
                        }
                    )
                    plans.append(plan)
                    histories.append(history)
                    prehistories.append(start.motion_prehistory)
        finally:
            if dataset is not None:
                dataset.finalize()

    if episodes:
        _write_recovery_sidecars(root, episodes, plans, histories, prehistories)
        slots = np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8)
        _write_labels(
            root / "desired-slot.npy", np.repeat(slots, [row["steps"] for row in episodes])
        )
    write_json(
        root / "generation.json",
        {
            "outcome": OUTCOME,
            "split": "train",
            "official_score_eligible": False,
            "use_videos": True,
            "desired_slot_sidecar": "desired-slot.npy" if episodes else None,
            "requested_episodes": args.episodes,
            "accepted_episodes": len(episodes),
            "shortfall": args.episodes - len(episodes),
            "requested_seeds": len(seeds),
            "training_seeds": sorted({row["source_seed"] for row in episodes}),
            "sources": receipts,
            "eligible_global_by_stage": dict(Counter(stage for _, stage in parents)),
            "eligible_parents_by_stage": dict(Counter(len(parent.occupied) for parent in chosen)),
            "accepted_by_stage_face": dict(
                Counter(f"{row['staged_cubes']}/{row['target_face']}" for row in episodes)
            ),
            "parent_shard": {
                "count": args.parent_shard_count,
                "index": args.parent_shard_index,
                "order_seed": args.seed,
                "selected_parent_seeds": sorted({parent.origin["seed"] for parent in chosen}),
            },
            "attempt_ceiling": len(chosen) * (args.variants_per_origin + 1),
            "max_steps": args.max_steps,
            "settle_ticks": HOLD_STEPS,
            "parent_refusals": dict(refusals),
            "rejected_targets": dict(rejected),
            "trials": trials,
            "episodes": episodes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("TRAIN_CAPTURE_ROOT", "SCORED_JSON"),
    )
    parser.add_argument("--staged-count", type=int, nargs="+", choices=(1, 2, 3), default=(3, 2))
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--variants-per-origin", type=int, default=16)
    parser.add_argument("--parent-shard-count", type=int, default=1)
    parser.add_argument("--parent-shard-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-offset-mm", type=float, default=18.0)
    parser.add_argument("--mix-faces", action="store_true")
    parser.add_argument("--max-steps", type=int, default=520)
    args = parser.parse_args()
    if (
        args.episodes < 1
        or args.variants_per_origin < 0
        or args.seed < 0
        or not 0 <= args.parent_shard_index < args.parent_shard_count
        or not 4 < args.max_offset_mm <= 30
        or not HOLD_STEPS < args.max_steps <= 800
    ):
        parser.error("Choose a positive quota and valid limits for variants, sharding and steps")
    args.staged_count = set(args.staged_count)
    root = args.root.absolute()
    if root.exists():
        parser.error("Output must be a new directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".next-slot-", dir=root.parent) as temporary:
        target = Path(temporary) / "raw"
        collect(target, args)
        target.rename(root)


if __name__ == "__main__":
    main()
