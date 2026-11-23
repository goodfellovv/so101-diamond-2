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


def summarize_initial(episodes, *, all_up_enabled=False):
    strata = {}
    for row in episodes:
        choice = row["initial_face_selection"]
        counts = strata.setdefault(row["group"], Counter())
        counts.update(
            episodes=1,
            q=choice["actor"] == "q",
            broad=choice["actor"] == "broad",
            predicted_down=choice["predicted_blue_down"] is True,
            unknown=choice["predicted_blue_down"] is None,
            successes=row["success"],
        )
        if all_up_enabled:
            counts.update(
                all_up=choice["actor"] == "all_up",
                predicted_all_up=choice["predicted_all_up"] is True,
            )
    return {key: dict(counts) for key, counts in strata.items()}


def _canonical_query(query, index, selected):
    if selected == "q":
        return query
    calls = query["calls"][1 if index == 0 else 0 :]
    return query | {
        "selected": "q" if query["selected"] == selected else query["selected"],
        "calls": [call | {"actor": "q"} if call["actor"] == selected else call for call in calls],
    }


def verify_initial(q, broad, routed, *, digest, all_up=None):
    routing = routed["initial_face_routing"]
    all_up_enabled = all_up is not None
    if all_up_enabled != ("all_up_checkpoint" in routing):
        raise ValueError("Supply the all-up standalone report only for three-way routing")
    standalone = {"q": q, "broad": broad}
    if all_up_enabled:
        if (
            routing["predicted_all_up_dot"] != ALL_UP_DOT
            or Path(all_up["checkpoint"]).resolve() != Path(routing["all_up_checkpoint"]).resolve()
        ):
            raise ValueError("Expected the matched all-up checkpoint and face threshold")
        standalone["all_up"] = all_up
    reports = (*standalone.values(), routed)
    identity = ("seed", "domain", "group", "arm_profile")
    shared_checkpoints = (
        "staged_checkpoint",
        "late_assembly_checkpoint",
        "assembly_recovery_checkpoint",
    )
    settings = (
        "incumbent",
        "split",
        "seed_offset",
        "domain",
        "carried_observer",
        "reroute",
        "max_steps",
        "motions_per_query",
        "staged_motions_per_query",
        "late_assembly_motions_per_query",
        "assembly_recovery_motions_per_query",
        "staged_release_gate",
        "staged_yaw_tolerance_deg",
    )
    if (
        routing["predicted_down_dot"] != DOWN_DOT
        or q["checkpoint"] != routed["checkpoint"]
        or Path(broad["checkpoint"]).resolve() != Path(routing["alternate_checkpoint"]).resolve()
        or any(report["mode"] != "off" for report in reports)
        or any(report[key] != q[key] for report in reports[1:] for key in settings)
        or any(
            len({Path(report[key]).resolve() for report in reports}) != 1
            for key in shared_checkpoints
        )
    ):
        raise ValueError("Expected the exact matched stock B1 settings and checkpoints")
    counts = Counter()
    diagnostics = {"repair_pilot", "initial_face_selection"}
    for *standalone_rows, row in zip(*(report["episodes"] for report in reports), strict=True):
        reference_rows = dict(zip(standalone, standalone_rows, strict=True))
        q_row, broad_row = reference_rows["q"], reference_rows["broad"]
        seed = row["seed"]
        if any(other[key] != row[key] for other in standalone_rows for key in identity):
            raise ValueError(f"Initial face routing reset differs at seed {seed}")
        choice, tested = row["initial_face_selection"], row["repair_pilot"]
        poses = choice["q_pose_rows"]
        poses = np.asarray(poses, dtype=np.float32) if poses is not None else None
        first = tested["queries"][0]
        q_first = q_row["repair_pilot"]["queries"][0]
        if (
            choice != choose_initial_primary(poses, all_up_enabled=all_up_enabled)
            or first["tick"] != 0
            or any(
                first[key] != q_first[key] for key in ("tick", "actuators_before", "observation")
            )
            or first["calls"][0] != q_first["calls"][0]
            or (poses is not None and first["calls"][0]["outputs"][1] != digest(poses[None]))
        ):
            raise ValueError(f"Initial Q observer receipt differs at seed {seed}")
        actor = choice["actor"]
        expected = reference_rows[actor]
        reference = expected["repair_pilot"]
        if (
            reference["actuator_sha256"] != tested["actuator_sha256"]
            or len(reference["queries"]) != len(tested["queries"])
            or any(
                _canonical_query(actual, index, actor) != wanted
                for index, (actual, wanted) in enumerate(
                    zip(tested["queries"], reference["queries"], strict=True)
                )
            )
            or {k: v for k, v in expected.items() if k not in diagnostics}
            != {k: v for k, v in row.items() if k not in diagnostics}
        ):
            raise ValueError(f"Episode differs from selected standalone {actor} at seed {seed}")
        counts.update(
            paired=1,
            q_successes=q_row["success"],
            broad_successes=broad_row["success"],
            routed_successes=row["success"],
            gains_vs_q=row["success"] and not q_row["success"],
            losses_vs_q=q_row["success"] and not row["success"],
        )
        if all_up_enabled:
            counts["all_up_successes"] += reference_rows["all_up"]["success"]
    by_face = summarize_initial(routed["episodes"], all_up_enabled=all_up_enabled)
    if routing["by_initial_face"] != by_face:
        raise ValueError("Initial face routing summary disagrees with the episode receipts")
    return dict(counts) | {"by_initial_face": by_face}
