"""Choose and verify a fixed B1 primary from the incumbent's initial RGB pose estimate."""

from collections import Counter
from pathlib import Path

import numpy as np

from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.scene import CUBE_COUNT

DOWN_DOT = -0.80
ALL_UP_DOT = 0.80


def choose_initial_primary(poses, *, all_up_enabled=False):
    finite = poses is not None and poses.shape == (CUBE_COUNT, POSE_SIZE)
    finite = finite and np.isfinite(poses).all()
    dots = None
    if finite:
        normals = np.cross(poses[:, 3:6], poses[:, 6:9])
        lengths = np.linalg.norm(normals, axis=1)
        if np.isfinite(lengths).all() and np.all(lengths > 1e-6):
            dots = np.clip(normals[:, 2] / lengths, -1, 1).astype(float).tolist()
    minimum = min(dots) if dots is not None else None
    down = minimum <= DOWN_DOT if minimum is not None else None
    up = minimum >= ALL_UP_DOT if minimum is not None else None
    role = "q"
    if down is False:
        role = "all_up" if all_up_enabled and up else "broad"
    selection = {
        "actor": role,
        "predicted_blue_down": down,
        "blue_normal_z": dots,
        "q_pose_rows": poses.tolist() if finite else None,
    }
    if all_up_enabled:
        selection["predicted_all_up"] = up
    return selection


def choose_initial_side(poses):
    selection = choose_initial_primary(poses, all_up_enabled=True)
    return selection | {"actor": "pooled" if selection["actor"] == "broad" else "q"}


def _pooled_trajectory(row):
    result = dict(row)
    if result.pop("staged_grasps")["vetoes"]:
        raise ValueError("Pooled episode unexpectedly issued a staged-grasp veto")
    result.pop("first_staged_grasp_candidate_step", None)
    pilot = dict(result["repair_pilot"])
    if "staged_grasp_recovery_query" in pilot:
        raise ValueError("Pooled episode unexpectedly used post-veto recovery")
    pilot.pop("first_staged_grasp", None)
    pilot["queries"] = [
        query | {
            "calls": [
                call | {"actor": "q"} if call["actor"] == "pooled" else call
                for call in query["calls"][1 if index == 0 else 0 :]
            ]
        }
        for index, query in enumerate(pilot["queries"])
    ]
    result["repair_pilot"] = pilot
    return result


def verify_side(q, pooled, routed, *, digest):
    routing = routed["initial_side_routing"]
    shared = (
        "incumbent",
        "split",
        "seed_offset",
        "domain",
        "mode",
        "objective",
        "max_steps",
        "motions_per_query",
        "staged_motions_per_query",
        "assembly_recovery_motions_per_query",
        "late_assembly_motions_per_query",
        "staged_release_gate",
        "staged_yaw_tolerance_deg",
        "carried_observer",
        "reroute",
        "recover_gripper",
        "recover_upward_line",
    )
    specialists = ("staged_checkpoint", "assembly_recovery_checkpoint", "late_assembly_checkpoint")
    if (
        q["mode"] != "off"
        or q["checkpoint"] != routed["checkpoint"]
        or Path(pooled["checkpoint"]).resolve() != Path(routing["pooled_checkpoint"]).resolve()
        or not q.get("recover_after_staged_grasp")
        or not routed.get("recover_after_staged_grasp")
        or pooled.get("recover_after_staged_grasp", False)
        or any(report[key] != q[key] for report in (pooled, routed) for key in shared)
        or any(
            len({Path(r[key]).resolve() for r in (q, pooled, routed)}) != 1 for key in specialists
        )
        or (routing["down_dot"], routing["all_up_dot"]) != (DOWN_DOT, ALL_UP_DOT)
    ):
        raise ValueError("Expected matched Q-recovery, stock Pooled and live side-only B1 reports")
    counts = Counter()
    for stock, alternate, trial in zip(
        q["episodes"], pooled["episodes"], routed["episodes"], strict=True
    ):
        seed = stock["seed"]
        for name in ("seed", "domain", "group", "arm_profile"):
            if stock[name] != alternate[name] or stock[name] != trial[name]:
                raise ValueError(f"Different reset identity at seed {seed}")
        choice = trial["initial_side_selection"]
        stored = choice["q_pose_rows"]
        poses = np.asarray(stored, dtype=np.float32) if stored is not None else None
        first, native, other = (
            role["repair_pilot"]["queries"][0] for role in (trial, stock, alternate)
        )
        if (
            choice != choose_initial_side(poses)
            or first["tick"] != 0
            or any(first[k] != native[k] or first[k] != other[k]
                   for k in ("tick", "observation", "actuators_before"))
            or first["calls"][0] != native["calls"][0]
            or (poses is not None and first["calls"][0]["outputs"][1] != digest(poses[None]))
        ):
            raise ValueError(f"The first RGB/Q selector receipt differs at seed {seed}")
        selected = choice["actor"] == "pooled"
        actual = {k: v for k, v in trial.items() if k != "initial_side_selection"}
        if selected:
            actual = _pooled_trajectory(actual)
        expected = alternate if selected else stock
        if actual != expected:
            raise ValueError(f"Live actuator, input, or outcome parity failed at seed {seed}")
        counts.update(
            pairs=1,
            selected_pooled=selected,
            incumbent_successes=stock["success"],
            routed_successes=trial["success"],
            gains=trial["success"] and not stock["success"],
            losses=stock["success"] and not trial["success"],
        )
    return dict(counts)
