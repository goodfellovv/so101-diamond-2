"""Compare ACT checkpoint pairs from exact saved mid-assembly recovery snapshots."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from so101_diamond.expert import Expert
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.learning import _load_act, _summary
from so101_diamond.macro_rollout import _MacroRollout, _predict_handoff, _validate_staged_policy
from so101_diamond.motion_context import HISTORY_COUNT, HISTORY_WIDTH
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import STATE_SPEC, RecoveryStart, _integration, _restore
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim


def _fixtures(path):
    manifest = path / "generation.json" if path.is_dir() else path
    report = json.loads(manifest.read_text())
    for episode in report["episodes"]:
        yield manifest, report.get("checkpoint"), episode


def _load_start(sim, manifest, episode, *, staged_counts=(1, 2), held_cube=None):
    source = manifest.parent / episode["snapshot"]
    with np.load(source, allow_pickle=False) as data:
        state, joints, motions = (
            data[key] for key in ("state", "joint_history", "motion_prehistory")
        )
        spec, hold = data["state_spec"], data["goal_hold"]
    if (
        spec.ndim
        or spec.dtype.kind not in "iu"
        or spec.item() != int(STATE_SPEC)
        or hold.ndim
        or hold.dtype.kind not in "iu"
        or hold.item() < 0
        or state.shape != (mujoco.mj_stateSize(sim.model, STATE_SPEC),)
        or state.dtype != np.float64
        or joints.ndim != 2
        or joints.shape[1] != len(sim.joint_addresses)
        or not 1 <= len(joints) <= max(HISTORY_AGES) + 1
        or joints.dtype != np.float32
        or motions.shape != (HISTORY_COUNT, HISTORY_WIDTH)
        or motions.dtype != np.float32
        or any(not np.isfinite(x).all() for x in (state, joints, motions))
    ):
        raise ValueError(f"Invalid integration snapshot or histories in {source}")
    count = episode["staged_cubes"]
    domain, group = episode["domain"], episode["group"]
    if count not in staged_counts or domain not in PLACEMENT_DOMAINS or group not in FACE_NAMES:
        raise ValueError(f"Unexpected staged count, domain or face group in {source}")
    slots = tuple(episode["occupied_slots"])
    start = RecoveryStart(
        state,
        int(hold.item()),
        joints,
        episode["prefix_steps"],
        episode["event"],
        count,
        slots,
        motions,
    )
    # The saved integration state includes the arm. Layout metadata is for the native report.
    sim.layout = SimpleNamespace(domain=domain, group=group, arm_profile=episode["arm_profile"])
    _restore(sim, start)
    if not np.array_equal(_integration(sim), state) or not np.array_equal(sim.state, joints[-1]):
        raise ValueError(f"Restored integration or last joint observation differs in {source}")
    occupied = tuple(
        sorted(slot for slot, cube in staged_assignments(Expert(sim)).items() if cube != held_cube)
    )
    if occupied != tuple(sorted(slots)) or len(occupied) != count:
        raise ValueError(f"Saved and measured staging slots disagree in {source}")
    return start


def _run(sim, start, episode, primary, staged, cadence, args):
    policy, _ = primary
    config = policy.config
    _restore(sim, start)
    rollout = _MacroRollout(
        sim,
        episode["seed"],
        episode["group"],
        args.max_steps,
        config.use_joint_history,
        "assembly",
        config.use_motion_history,
        spatial=True,
        recover_gripper=args.recover_gripper,
        learned_query_boundaries=config.use_learned_query_boundaries,
        recover_upward_line=args.recover_upward_line,
        staged_yaw_tolerance_deg=args.staged_yaw_tolerance_deg,
        protect_staged_grasps=args.protect_staged_grasps,
        staged_release_gate="required",
    )
    rollout.last_command = sim.data.ctrl[sim.actions].copy()
    rollout.controller.target = rollout.last_command.copy()
    if rollout.history is not None:
        rollout.history.reset(start.joint_history[0])
        for sample in start.joint_history[1:]:
            rollout.history.advance(sample)
    if rollout.motion_history is not None:
        rollout.motion_history.records[:] = start.motion_prehistory
    rollout._sample_progress()
    policy.reset()
    staged[0].reset()

    while True:
        commands = _predict_handoff(
            rollout, [rollout.observe()], primary, staged, cadence, args.staged_motions_per_query
        )
        if (result := rollout.run_predictions(commands[0])) is not None:
            return result | dict(
                staged_cadence_step=rollout.staged_cadence_step,
                staged_handoff=rollout.staged_handoff,
                final_physical_staged_cubes=len(staged_assignments(Expert(sim))),
            )


def _scores(episodes):
    scores = {}
    for actor in ("baseline", "candidate"):
        successes = sum(ep[actor]["success"] for ep in episodes)
        peaks = [ep[actor]["peak_cubes_in_staging_tolerance"] for ep in episodes]
        initial = [ep["fixture"]["staged_cubes"] for ep in episodes]
        scores[actor] = _summary(successes, len(episodes)) | dict(
            progressed=sum(peak > start for peak, start in zip(peaks, initial, strict=True)),
            reached_four_staging_poses=sum(peak == 4 for peak in peaks),
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument(
        "fixtures", type=Path, nargs="+", help="dataset roots or generation.json files"
    )
    parser.add_argument("--staged-checkpoint", required=True)
    parser.add_argument("--baseline-motions-per-query", type=int, default=3)
    parser.add_argument("--candidate-motions-per-query", type=int, default=3)
    parser.add_argument("--staged-motions-per-query", type=int, default=3)
    parser.add_argument("--staged-yaw-tolerance-deg", type=float, default=30)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--recover-gripper", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recover-upward-line", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--protect-staged-grasps", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.max_steps < 1 or not 0 <= args.staged_yaw_tolerance_deg <= 180:
        parser.error("Require positive max steps and staged yaw tolerance in [0, 180]")

    import torch

    checkpoints = dict(
        baseline=args.baseline, candidate=args.candidate, staged=args.staged_checkpoint
    )
    policies = {name: _load_act(path, args.device)[:2] for name, path in checkpoints.items()}
    staged = policies["staged"]
    for name, (policy, _) in policies.items():
        cadence = getattr(args, f"{name}_motions_per_query")
        if not policy.config.use_spatial_motions or policy.config.use_pose_memory:
            parser.error(f"{name} must be a spatial motion checkpoint without fixed-cadence memory")
        if not 0 < cadence <= policy.config.chunk_size:
            parser.error(f"{name} cadence must fit its motion chunk")
        if name != "staged":
            _validate_staged_policy(policy, staged[0])

    episodes, strata = [], defaultdict(list)
    with DiamondSim() as sim, torch.inference_mode():
        for path in args.fixtures:
            for manifest, source_checkpoint, episode in _fixtures(path):
                start = _load_start(sim, manifest, episode)
                row = dict(
                    manifest=str(manifest), source_checkpoint=source_checkpoint, fixture=episode
                )
                for name in ("baseline", "candidate"):
                    cadence = getattr(args, f"{name}_motions_per_query")
                    row[name] = _run(sim, start, episode, policies[name], staged, cadence, args)
                episodes.append(row)
                strata[f"{episode['domain']}/{start.staged_count}"].append(row)
                print(
                    episode["seed"],
                    row["baseline"]["success"],
                    row["candidate"]["success"],
                    flush=True,
                )

    if not episodes:
        raise ValueError("No saved mid-stage snapshots were supplied")
    options = {k: v for k, v in vars(args).items() if k not in ("report", "fixtures")}
    report = dict(
        checkpoints=checkpoints,
        options=options,
        staged_release_gate="required",
        overall=_scores(episodes),
        strata={key: _scores(rows) for key, rows in strata.items()},
        episodes=episodes,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
