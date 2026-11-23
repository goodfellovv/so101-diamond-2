"""Exact two-case B1 diagnostic for a single learned rotation-only proposal."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from carried_yaw_pilot import load_adjustment
from fit_reachable_wrist_projection import (
    ANGLE_STEPS,
    FEATURES,
    HELD_SEEDS,
    MAX_TRAIN_BRANCH_RAD,
    OPEN_JAW,
    PROFILE,
    SCHEMA,
    TRAIN_SEEDS,
    WORKSPACE_X,
    WORKSPACE_Y_ABS,
    WORKSPACE_Z,
    axis6,
    in_workspace,
    load_head,
    robot_model,
)
from native_held_release import write_json
from probe_native_rotation_only_line import (
    MAX_ROTATION_DEG,
    OFFSETS,
    OPEN_POSE_DURATION_SCALES,
    ROSTER,
    _archive,
    _marker,
    _run,
    sha256_file,
)

from so101_diamond.motion import PoseMove

CASES = {"grid": (886039, 4), "continuous": (887041, 195)}
PASSIVE_SHA = {
    "grid": "fb24f1a453eb3a886ec3071f3cbce85c6fff3b8d0571c4e5855140f1a789f723",
    "continuous": "63f78742a02d86ea107843520b493348c33ac43090fc0644b946ed77292b0ba2",
}
FIT_SOURCE_SHA = "cf1beb13c3376860c48dfa484de7a1b8012e9ee03aa82e21e487f1a690f58046"
SYNTHETIC_SCOPE = dict(
    workspace_x_m=list(WORKSPACE_X),
    maximum_abs_y_m=WORKSPACE_Y_ABS,
    workspace_z_m=list(WORKSPACE_Z),
    minimum_jaw_rad=OPEN_JAW,
    maximum_sample_branch_rad=MAX_TRAIN_BRANCH_RAD,
    maximum_travel_m=dict(pose=0.19, line=0.10),
    direction_perturbations_deg=list(ANGLE_STEPS),
)


def passive_case(path, domain):
    if sha256_file(path) != PASSIVE_SHA[domain]:
        raise ValueError("Expected the original exact native rejection audit")
    report = json.loads(path.read_bytes())
    cases = report["cases"]
    if (
        report["split"] != "train"
        or report["domain"] != domain
        or report["official_score_eligible"]
        or report["full_actuator_parity"] != len(cases)
        or tuple(row["seed"] for row in cases) != ROSTER[domain]
    ):
        raise ValueError("Expected a verified native training roster")
    seed, tick = CASES[domain]
    case = next(row for row in cases if row["seed"] == seed)
    marker = _marker(case, "PoseMove")
    if marker["status"] != "archived" or marker["tick"] != tick:
        raise ValueError("The exact high PoseMove trigger differs")
    return case, marker


def artifact(directory, receipt_sha):
    if sha256_file(Path(__file__).with_name("fit_reachable_wrist_projection.py")) != FIT_SOURCE_SHA:
        raise ValueError("The V2 fitter source differs from the pinned frame-only implementation")
    path = directory / "receipt.json"
    if sha256_file(path) != receipt_sha:
        raise ValueError("Expected the checksum-pinned synthetic training receipt")
    receipt = json.loads(path.read_bytes())
    if (
        receipt["schema"] != SCHEMA
        or receipt["projection_profile"] != PROFILE
        or receipt["synthetic_scope"] != SYNTHETIC_SCOPE
        or receipt["features"] != FEATURES
        or receipt["training_data"] != "synthetic_fk_only"
        or receipt["kinematic_only"] is not True
        or receipt["official_score_eligible"] is not False
        or tuple(receipt["train_seeds"]) != TRAIN_SEEDS
        or tuple(receipt["held_seeds"]) != HELD_SEEDS
        or receipt["steps"] < 1
    ):
        raise ValueError("Kinematic head did not use the sealed synthetic-only schema")
    if sha256_file(directory / "train-loss.csv") != receipt["train_loss_sha256"]:
        raise ValueError("Raw kinematic fit loss log does not match the training receipt")
    head = load_head(
        directory / "wrist-frame.safetensors", robot_model(), receipt["weights_sha256"]
    )
    if head.geometry_sha256() != receipt["geometry_sha256"]:
        raise ValueError("Loaded robot geometry differs from the training receipt")
    return head, receipt


def propose(head, live, requested, controller):
    if not isinstance(requested, PoseMove):
        return [], dict(status="unsupported_motion_kind")
    q = np.asarray(live.sim.state, dtype=np.float32)
    xyz = np.asarray(requested.position, dtype=np.float32)
    reference = torch.tensor(requested.frame, dtype=torch.float32)
    measured = torch.from_numpy(q)
    with torch.inference_mode():
        predicted = head(measured, torch.from_numpy(xyz), axis6(reference))
        if predicted.shape != (3, 3):
            raise ValueError("The V2 head must return one wrist frame")
        fk_xyz, fk_frame = head.fk(measured[:5])
    native_xyz, native_frame, _ = controller.forward_pose(q)
    if not np.allclose(fk_xyz.numpy(), native_xyz, rtol=0, atol=2e-6) or not np.allclose(
        fk_frame.numpy(), native_frame, rtol=0, atol=1e-5
    ):
        raise RuntimeError("Learned and native pinch frames disagree on the exact measured joints")
    frame = predicted.numpy().astype(np.float64)
    if not np.isfinite(frame).all():
        return [], dict(status="nonfinite_learned_orientation")
    if not np.allclose(frame.T @ frame, np.eye(3), rtol=0, atol=2e-5) or np.linalg.det(frame) <= 0:
        return [], dict(status="invalid_learned_wrist_basis")
    relative = frame @ requested.frame.T
    axial = relative[[2, 0, 1], [1, 2, 0]] - relative[[1, 2, 0], [2, 0, 1]]
    edit = float(np.degrees(np.arctan2(np.linalg.norm(axial), np.trace(relative) - 1)))
    detail = dict(
        representation=PROFILE,
        learned_frame=frame.tolist(),
        requested_frame=requested.frame.tolist(),
        edit_deg=edit,
        native_target_xyz_m=requested.position.tolist(),
        native_jaw_rad=requested.gripper,
        measured_q_rad=q.tolist(),
        requested_xyz_in_synthetic_workspace=bool(in_workspace(torch.from_numpy(xyz[None]))[0]),
    )
    if not 0.01 <= edit <= MAX_ROTATION_DEG:
        return [], dict(status="learned_orientation_outside_fixed_edit_bound", **detail)
    return [(edit, frame)], dict(status="one_unmodified_learned_orientation", **detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "paired_report", "passive_audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--domain", choices=tuple(CASES), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--head-dir", type=Path)
    parser.add_argument("--head-receipt-sha256")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--retime-open-pose", action="store_true")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output JSON")
    if not args.preflight_only and not all((args.head_dir, args.head_receipt_sha256)):
        parser.error("Need the trained head directory and exact receipt SHA-256")
    if bool(args.head_dir) != bool(args.head_receipt_sha256):
        parser.error("Head directory and receipt SHA-256 must be specified together")
    vars(args).update(
        split="train",
        seed_offset=OFFSETS[args.domain],
        episodes=48,
        mode="off",
        task="repair",
        stock_compression="off",
        compress_after_stage_three=False,
        audit_staged_grasps=False,
        protect_staged_grasps=False,
        recover_after_staged_grasp=True,
        motion_kind="PoseMove",
    )
    case, marker = passive_case(args.passive_audit, args.domain)
    seed, _ = CASES[args.domain]
    original = _archive(args, {args.domain: (seed,)})
    if case["actuator_sha256"] != original[seed]["q"]["actuator_sha256"]:
        raise ValueError("Passive and native actuator archives disagree")
    metadata = dict(
        split="train",
        official_score_eligible=False,
        selected_mechanism_diagnostic=True,
        source_definition="one learned orientation with the original physical PoseMove certificate",
        scope="same-native detached full strict outcome",
        domain=args.domain,
        family=seed,
        marker=marker,
        passive_audit_sha256=PASSIVE_SHA[args.domain],
        no_analytical_fallback=True,
        max_learned_proposals=1,
        retime_open_pose=args.retime_open_pose,
        declared_pose_move_duration_multipliers=OPEN_POSE_DURATION_SCALES
        if args.retime_open_pose
        else [1.0],
        preflight_only=args.preflight_only,
    )
    if args.head_dir:
        head, receipt = artifact(args.head_dir, args.head_receipt_sha256)
        metadata.update(
            head_receipt_sha256=args.head_receipt_sha256,
            head_weights_sha256=receipt["weights_sha256"],
            geometry_sha256=receipt["geometry_sha256"],
            head_schema=receipt["schema"],
            projection_profile=receipt["projection_profile"],
            head_fit_source_sha256=FIT_SOURCE_SHA,
            head_training_steps=receipt["steps"],
            head_train_loss_sha256=receipt["train_loss_sha256"],
            head_train_seeds=receipt["train_seeds"],
            head_held_seeds=receipt["held_seeds"],
            head_synthetic_scope=receipt["synthetic_scope"],
        )
    if args.preflight_only:
        write_json(args.output, metadata)
        return
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
    )
    torch.set_num_threads(1)
    comparison = _run(
        args,
        original,
        factory,
        {seed: marker},
        {seed: case},
        frame_proposal=lambda live, motion, controller: propose(head, live, motion, controller),
        retime_open_pose=args.retime_open_pose,
    )[seed]
    applied = comparison["candidate"] is not None
    effective = comparison["candidate"] if applied else comparison["stock"]
    write_json(
        args.output,
        metadata
        | dict(
            intervention_applied=applied,
            abstention_reuses_verified_stock_outcome=not applied,
            strict_result=effective["success"],
            strict_gain=effective["success"] and not comparison["stock"]["success"],
            strict_loss=comparison["stock"]["success"] and not effective["success"],
            comparison=comparison,
        ),
    )


if __name__ == "__main__":
    main()
