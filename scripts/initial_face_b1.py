"""Choose and verify a fixed B1 primary from the incumbent's initial RGB pose estimate."""

from collections import Counter
from pathlib import Path

import numpy as np

from so101_diamond.cube_labels import POSE_SIZE
from so101_diamond.scene import CUBE_COUNT

DOWN_DOT = -0.80
ALL_UP_DOT = 0.80
RECOVERY_HOLD_LIMIT = 32
RECOVERY_Q_QUERIES = 4
RECOVERY_Q_ACTOR = "recovery_q"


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


def verify_recovery_holds(reference, candidate):
    """Check exact shadow parity or the first Q substitution against matched shadow."""
    mode = candidate.get("recovery_holds")
    if mode not in ("shadow", "active") or reference.get("recovery_holds", "off") != {
        "shadow": "off",
        "active": "shadow",
    }[mode]:
        raise ValueError("Compare shadow against off, or active against shadow")

    def settings(report):
        totals = {
            "episodes", "overall", "groups", "arm_profiles", "seed_offset", "recovery_holds",
            "probe_seed",
        }
        result = {key: value for key, value in report.items() if key not in totals}
        result["initial_side_routing"] = {
            key: value for key, value in result["initial_side_routing"].items() if key != "counts"
        }
        result["staged_grasps"] = {
            key: result["staged_grasps"][key] for key in ("audit", "protection")
        }
        return result

    if settings(reference) != settings(candidate):
        raise ValueError("Recovery hold probe settings differ")
    if not candidate["episodes"]:
        raise ValueError("Recovery hold probe has no evaluated episodes")
    if "probe_seed" in candidate and [row["seed"] for row in candidate["episodes"]] != [
        candidate["probe_seed"]
    ]:
        raise ValueError("Recovery hold probe report differs from its requested seed")
    controls = {row["seed"]: row for row in reference["episodes"]}
    counts = Counter()
    for branch in candidate["episodes"]:
        seed = branch["seed"]
        original = controls.pop(seed)
        probe = branch["repair_pilot"]["recovery_holds"]
        threshold, substitutions = probe["threshold"], probe["substitutions"]
        stock, tested = (row["repair_pilot"]["queries"] for row in (original, branch))
        stock_probe = original["repair_pilot"].get("recovery_holds", {})
        if (
            branch["initial_side_selection"] != original["initial_side_selection"]
            or any(branch[key] != original[key] for key in ("domain", "group", "arm_profile"))
            or (mode == "active" and threshold != stock_probe["threshold"])
        ):
            raise ValueError(f"Initial routing or threshold receipt differs at seed {seed}")
        if threshold is not None:
            first = threshold["query_index"] + 1
            tick = threshold["tick"]
            block = stock[max(0, first - RECOVERY_HOLD_LIMIT) : first]
            window = next((
                route for route in original["assembly_recovery_intervals"]
                if route["start_step"] == threshold["route_start"]
            ), None)
            first_rejection = tick - RECOVERY_HOLD_LIMIT
            # The first rejected macro may follow successful macros in the same query.
            if (
                original["initial_side_selection"]["actor"] != "pooled"
                or len(block) != RECOVERY_HOLD_LIMIT
                or any(q["selected"] != "assembly_recovery" for q in block)
                or block[0]["tick"] > first_rejection
                or [q["tick"] for q in block[1:]] != list(range(first_rejection + 1, tick))
                or window is None
                or not window["start_step"] <= block[0]["tick"] < tick <= window["end_step"]
            ):
                raise ValueError(f"Invalid recovery hold threshold at seed {seed}")
            marker = stock[first] if first < len(stock) else {
                "tick": original["steps"],
                "actuators_before": original["repair_pilot"]["actuator_sha256"],
            }
            if any(marker[key] != threshold[key] for key in ("tick", "actuators_before")):
                raise ValueError(f"Recovery hold actuator prefix differs at seed {seed}")
            expected = (
                mode == "active"
                and first < len(stock)
                and tick < window["end_step"]
                and marker["selected"] == "assembly_recovery"
            )
            if expected != bool(substitutions):
                raise ValueError(f"Recovery probe did not follow native dispatch at seed {seed}")
        seen = [i for i, q in enumerate(tested) if q["selected"] == RECOVERY_Q_ACTOR]
        if substitutions != seen or (seen and (mode == "shadow" or threshold is None)):
            raise ValueError(f"Unexpected recovery substitution at seed {seed}")
        if seen:
            if first >= len(stock) or first >= len(tested):
                raise ValueError(f"Recovery substitution has no matched query at seed {seed}")
            baseline, replacement = stock[first], tested[first]
            if (
                len(seen) > RECOVERY_Q_QUERIES
                or seen != list(range(first, first + len(seen)))
                or stock[:first] != tested[:first]
                or any(baseline[key] != replacement[key] for key in (
                    "tick", "actuators_before", "observation"
                ))
                or baseline["selected"] != "assembly_recovery"
                or baseline["calls"][:-1] != replacement["calls"][:-1]
                or any(
                    tested[i]["calls"][-1]["actor"] != "q"
                    or tested[i]["calls"][-1]["input"] != tested[i]["observation"]
                    for i in seen
                )
            ):
                raise ValueError(f"Recovery replacement changed the native prefix at seed {seed}")
        else:
            def stock_row(row):
                pilot = row["repair_pilot"].copy()
                pilot.pop("recovery_holds", None)
                return row | {"repair_pilot": pilot}

            if stock_row(branch) != stock_row(original):
                raise ValueError(f"Recovery hold observation changed the rollout at seed {seed}")
        counts.update(
            pairs=1,
            thresholds=threshold is not None,
            substitutions=len(seen),
            switched=bool(seen),
            baseline_successes=original["success"],
            candidate_successes=branch["success"],
            gains=branch["success"] and not original["success"],
            losses=original["success"] and not branch["success"],
        )
    return dict(counts)
