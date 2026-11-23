"""Render protected seating repairs from train-only procedural edits to exact native frames."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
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

from so101_diamond.expert import Expert
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.joint_history import JointHistory
from so101_diamond.learning import _create_dataset
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import (
    RecoveryPlan,
    _integration,
    _loose_rejection,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
)
from so101_diamond.scene import CUBE_COUNT, GOAL_YAW, HALF_CUBE
from so101_diamond.sim import FACE_ROTATIONS, HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, _write_labels, traced_labels

OUTCOME = "procedural_native_seating_repair"
SETTLE_LIMIT = HOLD_STEPS + 8
WINDOW_TICKS = 320
NEAR_RADIUS_M = 0.018
NON_TARGET_DRIFT_M = 0.001
NON_TARGET_DRIFT_RAD = np.deg2rad(2)
STRATA = ("yaw_boundary", "wrong_quadrant", "xy_boundary", "mixed")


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
    if physical["status"] not in ("near_slot_misseated", "correct_slot"):
        return "not_free_near_target"
    if physical["target_staged_cube"] not in (None, cube) or any(
        other != cube for other in physical["target_near_cubes"]
    ):
        return "competing_cube_at_target"
    return None


def _origins(sim, inputs, refusals):
    origins, receipts, chosen = [], set(), set()
    for source, (manifest, _, rows) in enumerate(inputs):
        for item, row, sample, physical in _frames(rows, refuse=_refusal, unique_per_seed=False):
            if refusal := item.get("admission"):
                refusals[refusal] += 1
                continue
            if item["seed"] in chosen:
                refusals["later_safe_parent_same_seed"] += 1
                continue
            cube, slot = item["released_cube"], item["intended_slot"]
            staged, receipt = _replay_frame(sim, manifest, row, sample, physical)
            protected = {cell: body for cell, body in staged.items() if body != cube}
            if (
                slot in protected
                or _loose_rejection(sim) is not None
                or _staging_disturbed(Expert(sim), protected, *_cube_contacts(sim))
            ):
                refusals["unsafe_native_parent"] += 1
                continue
            frame = receipt["frame_receipt"]
            key = (frame["rgb_sha256"], tuple(frame["q_rad"]))
            if key in receipts:
                raise ValueError("Duplicate native parent observation")
            receipts.add(key)
            start = _prefix(sim, manifest, sample, receipt, protected)
            chosen.add(item["seed"])
            origins.append(
                (
                    start,
                    protected,
                    item
                    | receipt
                    | {
                        "source_cohort": source,
                        "native_features": sample["features"],
                        "group": row["group"],
                    },
                )
            )
    return origins


def _variant(origin, index, seed, side_down):
    entropy = [seed, origin["seed"], origin["opening_tick"], origin["tick"], index]
    rng = np.random.default_rng(entropy)
    bucket = (origin["seed"] + index) % 12
    stratum = STRATA[(origin["seed"] + index) % len(STRATA)]
    face = 0
    if side_down and bucket in (10, 11):
        stratum, face = ("side", int(rng.integers(2, 6))) if bucket == 10 else ("down", 1)
    distance = rng.uniform(0.001, 0.004)
    yaw = rng.uniform(13, 34) * rng.choice((-1, 1))
    if stratum == "wrong_quadrant":
        yaw = rng.choice((-90, 90, 180)) + rng.uniform(-10, 10)
    elif stratum == "xy_boundary":
        distance, yaw = rng.uniform(0.0075, 0.0135), rng.uniform(-6, 6)
    elif stratum == "mixed":
        distance = rng.uniform(0.0075, 0.0135)
    elif face:
        yaw = rng.uniform(-180, 180)
    bearing = rng.uniform(-np.pi, np.pi)
    dx, dy = (distance * np.array([np.cos(bearing), np.sin(bearing)])).tolist()
    return dict(
        index=index,
        rng_seed=entropy,
        stratum=stratum,
        delta_xy_m=[dx, dy],
        yaw_relative_deg=float(yaw),
        face=face,
    )


def _parent_order(size, seed, shard_index, shard_count):
    return np.random.default_rng(seed).permutation(size)[shard_index::shard_count]


def _settle_pose(sim, parent, occupied, cube, xy, rotation):
    _restore(sim, parent)
    if not np.array_equal(_integration(sim), parent.integration) or not np.array_equal(
        sim.state, parent.joint_history[-1]
    ):
        raise RuntimeError("Procedural parent failed exact restoration")
    fixed = [body for body in range(CUBE_COUNT) if body != cube]
    fixed_xyz = sim.cube_positions[fixed].copy()
    fixed_rotation = sim.cube_rotations[fixed]
    command = sim.data.ctrl[sim.actions].copy()
    history = JointHistory()
    for q in parent.joint_history:
        history.advance(q)

    joint = sim.cube_joints[cube]
    pos, vel = int(joint.qposadr[0]), int(joint.dofadr[0])
    sim.data.qpos[pos : pos + 3] = np.r_[xy, HALF_CUBE + 0.0005]
    sim.data.qpos[pos + 3 : pos + 7] = rotation.as_quat(scalar_first=True)
    sim.data.qvel[vel : vel + 6] = 0
    sim.data.qacc_warmstart[vel : vel + 6] = 0
    mujoco.mj_forward(sim.model, sim.data)
    if not np.array_equal(sim.state, parent.joint_history[-1]):
        raise RuntimeError("Moving one cube changed the native robot joints")

    probe, settled = Expert(sim), 0
    for ticks in range(SETTLE_LIMIT + 1):
        supported, touched = _cube_contacts(sim)
        if touched.intersection(sim.cubes) or sim._arm_in_contact():
            return None, "collision_during_settle", None
        if (
            _staging_disturbed(probe, occupied, supported, touched)
            or (
                np.linalg.norm(sim.cube_positions[fixed] - fixed_xyz, axis=1) > NON_TARGET_DRIFT_M
            ).any()
            or (
                (fixed_rotation.inv() * sim.cube_rotations[fixed]).magnitude()
                > NON_TARGET_DRIFT_RAD
            ).any()
        ):
            return None, "non_target_disturbed", None
        if ticks:
            settled = settled + 1 if _loose_rejection(sim) is None else 0
        if settled >= HOLD_STEPS:
            break
        if ticks < SETTLE_LIMIT:
            sim.step(command)
            history.advance(sim.state)
    else:
        return None, "settle_limit", None
    if staged_assignments(probe) != occupied:
        return None, "staged_mapping_changed_or_variant_already_correct", None
    if sim.state[-1] < 0.28 or sim.data.site("pinch").xpos[2] < 0.055:
        return None, "servo_not_clear_after_settle", None
    start = replace(
        parent,
        integration=_integration(sim),
        goal_hold=sim._hold,
        joint_history=history.samples(),
        step=parent.step + ticks,
    )
    return start, None, ticks


def _settle(sim, parent, occupied, cube, slot, variant):
    rotation = (
        Rotation.from_rotvec([0, 0, GOAL_YAW[slot] + np.deg2rad(variant["yaw_relative_deg"])])
        * FACE_ROTATIONS[variant["face"]]
    )
    start, refusal, ticks = _settle_pose(
        sim, parent, occupied, cube, STAGING_CENTERS[slot] + variant["delta_xy_m"], rotation
    )
    if refusal is not None:
        return None, refusal, None
    delta = sim.cube_positions - np.r_[STAGING_CENTERS[slot], HALF_CUBE]
    near = np.flatnonzero(np.linalg.norm(delta[:, :2], axis=1) <= NEAR_RADIUS_M).tolist()
    if near != [cube]:
        return None, "ambiguous_or_outside_slot", None
    actual = {
        "settle_ticks": ticks,
        "delta_xyz_m": delta[cube].tolist(),
        "rotation_error_deg": float(
            np.rad2deg((sim.goal_rotations[slot].inv() * sim.cube_rotations[cube]).magnitude())
        ),
    }
    return replace(start, event=OUTCOME), None, actual


def collect(root, args):
    inputs, seeds = _train_inputs(args.cohort)
    sources = [
        dict(
            capture=str(path), capture_sha256=_sha(path), score=str(score), score_sha256=_sha(score)
        )
        for path, score, _ in inputs
    ]
    parent_refusals, variants = Counter(), Counter()
    episodes, plans, contexts, prefixes, trials = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        origins = _origins(sim, inputs, parent_refusals)
        order = _parent_order(
            len(origins),
            args.seed,
            args.parent_shard_index,
            args.parent_shard_count,
        )
        try:
            for index in range(args.variant_offset, args.variant_offset + args.variants_per_origin):
                # A complete pass gives every native parent a chance before its next variant.
                for position in order:
                    if len(episodes) >= args.episodes:
                        break
                    parent, protected, origin = origins[int(position)]
                    cube, slot = origin["released_cube"], origin["intended_slot"]
                    variant = _variant(origin, index, args.seed, args.side_down)
                    item = origin | {"variant": variant}
                    trials.append(item)
                    start, refusal, actual = _settle(sim, parent, protected, cube, slot, variant)
                    if refusal is not None:
                        item["admission"] = refusal
                        continue
                    item["actual_variant"] = actual
                    teacher = _LabeledRepair(sim, cube, slot, protected)
                    result = teacher.repair()
                    item.update(result)
                    if (
                        result["outcome"] != "repaired"
                        or result["servo_ticks"] > WINDOW_TICKS
                        or result["stable_ticks"] < HOLD_STEPS
                    ):
                        item["admission"] = "teacher_rejected"
                        continue
                    actions, labels = traced_labels(teacher, include_phases=True)
                    phases = labels[:, -1].astype(np.int8)
                    if (
                        not np.all(labels[:, -2] == cube)
                        or TaskPhase.PICK not in phases
                        or TaskPhase.PLACE not in phases
                    ):
                        raise RuntimeError("Procedural repair lost target identity or phase labels")
                    plan = RecoveryPlan(
                        actions,
                        labels,
                        _integration(sim),
                        type(teacher).__name__,
                        teacher.spans,
                    )
                    hold = sim._hold
                    if dataset is None:
                        dataset = _create_dataset(
                            root,
                            "local/diamond-procedural-native-repair",
                            use_videos=True,
                        )
                    number = len(episodes)
                    snapshot, joint = _write_recovery(
                        sim,
                        dataset,
                        root,
                        number,
                        start,
                        plan,
                        use_videos=True,
                        verify=partial(_verify_terminal, teacher, cube, slot, protected, hold),
                    )
                    item.update(admission="accepted", episode_index=number)
                    variants[variant["stratum"]] += 1
                    episodes.append(
                        {
                            "episode_index": number,
                            "seed": origin["seed"],
                            "source_seed": origin["seed"],
                            **{
                                key: origin[key]
                                for key in (
                                    "domain",
                                    "group",
                                    "arm_profile",
                                    "source_cohort",
                                    "released_cube",
                                )
                            },
                            "desired_slot": slot,
                            "event": OUTCOME,
                            "prefix_steps": start.step,
                            "native_opening_tick": origin["opening_tick"],
                            "native_frame_tick": parent.step,
                            "staged_cubes": start.staged_count,
                            "occupied_slots": start.occupied_slots,
                            "steps": len(actions),
                            "snapshot": snapshot,
                            "variant": variant,
                            "actual_variant": actual,
                        }
                    )
                    plans.append(plan)
                    contexts.append(joint)
                    prefixes.append(start.motion_prehistory)
                if len(episodes) >= args.episodes:
                    break
        finally:
            if dataset is not None:
                dataset.finalize()
    if episodes:
        _write_recovery_sidecars(root, episodes, plans, contexts, prefixes)
        _write_labels(
            root / "desired-slot.npy",
            np.repeat(
                np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8),
                [row["steps"] for row in episodes],
            ),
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
            "eligible_unique_parents": len(order),
            "parent_shard": {
                "index": args.parent_shard_index,
                "count": args.parent_shard_count,
                "order_seed": args.seed,
                "global_eligible_parents": len(origins),
                "selected_parent_seeds": [origins[int(index)][2]["seed"] for index in order],
            },
            "max_variants_per_parent": args.variants_per_origin,
            "attempt_ceiling": len(order) * args.variants_per_origin,
            "attempts": len(trials),
            "training_seeds": sorted({row["source_seed"] for row in episodes}),
            "sources": sources,
            "parent_refusals": dict(parent_refusals),
            "accepted_strata": dict(variants),
            "admissions": dict(Counter(row["admission"] for row in trials)),
            "teacher_outcomes": dict(Counter(row["outcome"] for row in trials if "outcome" in row)),
            "settling": {
                "servo_target": "captured_native_ctrl",
                "motion_prehistory": "unchanged_native_buffer",
                "stable_ticks": HOLD_STEPS,
                "tick_limit": SETTLE_LIMIT,
                "non_target_drift_m": NON_TARGET_DRIFT_M,
                "non_target_drift_deg": 2,
            },
            "trials": trials,
            "episodes": episodes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cohort",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CAPTURE", "SCORED"),
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--variants-per-origin", type=int, default=12)
    parser.add_argument("--variant-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--side-down", action="store_true")
    parser.add_argument("--parent-shard-count", type=int, default=1)
    parser.add_argument("--parent-shard-index", type=int, default=0)
    args = parser.parse_args()
    if min(args.episodes, args.variants_per_origin) < 1 or min(args.seed, args.variant_offset) < 0:
        parser.error("Choose positive quotas and nonnegative variant seed parameters")
    if not 0 <= args.parent_shard_index < args.parent_shard_count:
        parser.error("The zero-based parent shard index must be below the positive shard count")
    output = args.output.absolute()
    if output.exists():
        parser.error("Choose an unused dataset output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        root = Path(scratch) / "dataset"
        collect(root, args)
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)


if __name__ == "__main__":
    main()
