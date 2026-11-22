"""Replay native held starts to label the outcomes of ACT slot decisions."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from audit_first_held_command import fixture_rows
from carried_yaw_pilot import _load_carried, _new_adjustment
from collect_native_midpoint import CADENCE
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import MAX_STEPS, _run_case
from so101_diamond.joint_history import JointHistory
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.sim import IMAGE_SIZE, DiamondSim


def _run_branch(sim, fixture, probe, row, args, policy, preprocess, carried, forced_slot):
    start = fixture.start
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration):
        raise RuntimeError(f"Inexact branch restore at seed {row['seed']}")
    history = JointHistory()
    for state in start.joint_history:
        history.advance(state)
    prefix = SimpleNamespace(
        sim=sim,
        history=history,
        motion_prehistory=lambda _: start.motion_prehistory,
        _staged=probe._staged,
    )
    gate = {}

    def choose(q_slot, observation, prediction, remaining):
        if gate:
            return None
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        q = observation[STATE]
        if (
            rgb.shape != (len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3)
            or rgb.dtype != np.uint8
            or q.shape != (len(JOINTS),)
            or q.dtype != np.float32
        ):
            raise RuntimeError("Native gate observation has unexpected RGB or joint format")
        gate.update(
            q_slot=q_slot,
            step=args.max_steps - remaining,
            rgb=rgb,
            q=q.copy(),
            prediction=prediction.copy(),
            integration=_integration(sim),
        )
        # The forced choice is exogenous. Integration is retained only for parity checking.
        return forced_slot

    adjustment = _new_adjustment(
        carried,
        args.device,
        args.compensate_carried_center,
        None,
        None,
        reroute_only=True,
        slot_branch=choose,
    )
    started = perf_counter()
    result = _run_case(
        policy,
        preprocess,
        prefix,
        fixture.cube,
        fixture.occupied,
        row["seed"],
        row["group"],
        args,
        command_adjustment=adjustment,
    )
    trace = result.pop("carried_yaw")
    rerouted = sum(
        observation.get("rerouted", False) for observation in trace["scored_observations"]
    )
    verified = result["success"]
    directed = verified and (
        forced_slot is None or (rerouted and result["released_slot"] == forced_slot)
    )
    return gate, {
        **result,
        "forced_slot": forced_slot,
        "verified_release": verified,
        "wrong_slot": verified
        and forced_slot is not None
        and result["released_slot"] != forced_slot,
        "directed_success": bool(directed),
        "activated": bool(rerouted),
        "rerouted_motions": rerouted,
        "adjustment_decisions": trace["decisions"],
        "seconds": perf_counter() - started,
    }


def _matched_gate(baseline, alternative):
    return bool(alternative) and all(
        np.array_equal(baseline[key], alternative[key], equal_nan=True)
        for key in ("q_slot", "step", "rgb", "q", "prediction", "integration")
    )


def _collect(cases, args, policy, preprocess, carried):
    reports, records = [], []
    with DiamondSim() as sim:
        for manifest, row in cases:
            fixture, probe = _restore_fixture(sim, manifest, row)
            gate, keep = _run_branch(
                sim, fixture, probe, row, args, policy, preprocess, carried, None
            )
            report = {
                "manifest": str(manifest),
                "fixture": row,
                "keep_q": keep,
                "eligible": bool(gate),
            }
            reports.append(report)
            if not gate:
                report["outcome"] = "no_eligible_gate"
                print(f"{row['domain']} {row['seed']} no eligible gate", flush=True)
                continue
            q_slot = gate["q_slot"]
            outcomes = []
            statuses = np.empty(CUBE_COUNT, dtype=np.int8)
            for slot in range(CUBE_COUNT):
                if slot == q_slot:
                    result = keep
                else:
                    alternate, result = _run_branch(
                        sim, fixture, probe, row, args, policy, preprocess, carried, slot
                    )
                    if not _matched_gate(gate, alternate):
                        raise RuntimeError(
                            f"Decision boundary diverged at seed {row['seed']}, slot {slot}"
                        )
                statuses[slot] = -1 if slot in fixture.occupied else int(result["directed_success"])
                outcomes.append({**result, "slot": slot, "slot_status": int(statuses[slot])})
            report.update(
                outcome="scored",
                q_slot=q_slot,
                gate_step=gate["step"],
                gate_prediction=gate["prediction"][:MOTION_OUTPUT_SIZE].tolist(),
                slots=outcomes,
            )
            print(f"{row['domain']} {row['seed']} Q slot {q_slot} {statuses.tolist()}", flush=True)
            records.append((row["seed"], gate, statuses, keep["verified_release"]))
    return records, reports


def _features(records, split):
    return {
        "rgb": np.asarray([gate["rgb"] for _, gate, _, _ in records], dtype=np.uint8).reshape(
            -1, len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3
        ),
        "q": np.asarray([gate["q"] for _, gate, _, _ in records], dtype=np.float32).reshape(
            -1, len(JOINTS)
        ),
        "seed": np.asarray([seed for seed, _, _, _ in records], dtype=np.int64),
        "q_slot": np.asarray([gate["q_slot"] for _, gate, _, _ in records], dtype=np.int8),
        "slot_status": np.asarray([status for _, _, status, _ in records], dtype=np.int8).reshape(
            -1, CUBE_COUNT
        ),
        "keep_q_verified": np.asarray([keep for _, _, _, keep in records], dtype=bool),
        "split": np.asarray(split),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="frozen primary Q checkpoint")
    parser.add_argument("carried", type=Path, help="native-resolution RGB carried-pose checkpoint")
    parser.add_argument("output", type=Path, help="new NPZ with a paired JSON report")
    parser.add_argument("fixtures", nargs="+", type=Path)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--limit", type=int, help="cap fixtures for a timing smoke test")
    parser.add_argument("--motions-per-query", type=int, default=CADENCE["primary"])
    parser.add_argument("--refresh-after-redirect", action="store_true")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument(
        "--compensate-carried-center", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(
        max_steps=MAX_STEPS,
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    args = parser.parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.suffix != ".npz" or args.output.exists() or report_path.exists():
        parser.error("Choose a new NPZ and report path")
    if args.limit is not None and args.limit < 1:
        parser.error("Require a positive fixture limit")
    if args.motions_per_query < 1:
        parser.error("Require a positive motion count")
    cases = list(
        fixture_rows(
            args.fixtures,
            EVENT,
            seeds(args.split, 0, SPLIT_SIZE),
            args.allow_incomplete_fixtures,
            split=args.split,
        )
    )[: args.limit]
    if not cases:
        raise ValueError("No admitted first-held fixtures")

    import torch

    policy, preprocess, _ = _load_act(args.checkpoint, args.device)
    _check_policy(policy, args.motions_per_query)
    carried, geometry = _load_carried(args.carried, args.device)
    if not geometry:
        parser.error("Use the geometric carried head from the native rigid reroute")
    started = perf_counter()
    with torch.inference_mode():
        records, reports = _collect(cases, args, policy, preprocess, carried)
    _save(args.output, _features(records, args.split))
    write_json(
        report_path,
        {
            "objective": "held_slot_act_counterfactuals",
            "official_score_eligible": False,
            "split": args.split,
            "checkpoint": args.checkpoint,
            "carried_checkpoint": str(args.carried),
            "compensate_carried_center": args.compensate_carried_center,
            "motions_per_query": args.motions_per_query,
            "refresh_after_redirect": args.refresh_after_redirect,
            "redirect_refreshes": sum(
                branch.get("redirect_refreshes", 0)
                for row in reports
                for branch in row.get("slots", [row["keep_q"]])
            ),
            "max_steps": args.max_steps,
            "labels": {"-1": "initially_occupied", "0": "failed_or_unapplied", "1": "verified"},
            "fixtures": dict(Counter(row["outcome"] for row in reports)),
            "seconds": perf_counter() - started,
            "episodes": reports,
        },
    )


if __name__ == "__main__":
    main()
