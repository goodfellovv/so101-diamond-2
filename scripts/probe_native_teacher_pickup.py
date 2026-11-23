"""Teacher-only pickup counterfactual followed by the unchanged native B1 policy."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json
from probe_compensated_grasp_full import OFFSETS, REPORT_SHA, TERMINAL, _FullProbe, _wave
from signed_grasp_pilot import LOW_PICK_M, MAX_CLOSED_RAD, Pick, _goal_hint, _motions

from so101_diamond import macro_rollout as macro
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore, _staging_disturbed
from so101_diamond.motion import JointMove, PoseMove
from so101_diamond.motion_context import QUERY_BOUNDARY_INDEX
from so101_diamond.motion_trace import TracedExpert
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _snapshot
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.signed_grasp import associate, sha256_file
from so101_diamond.sim import DiamondSim

# First unused natural families sorted by seed after the prior fit, release, phase,
# cadence, contact and signed-grasp cohorts were excluded. No outcome filter.
ROSTER = {
    "grid": (886017, 886026, 886028, 886031, 886036, 886038, 886039),
    "continuous": (887013, 887027, 887030, 887034, 887035, 887037, 887040, 887046),
}
WINDOW = 320
TEACHER_CAP = 160
HIGH_CUBE_M = 0.060


def _held(sim, lift, cube):
    return bool(
        lift.held[cube] >= macro.LIFT_HOLD_STEPS and sim.cube_positions[cube, 2] >= HIGH_CUBE_M
        and np.array_equal(np.flatnonzero(lift.pad_support(sim) == 3), [cube])
    )


class _PickupTeacher(TracedExpert):
    def __init__(self, sim, cube, protected):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.cube, self.protected = cube, protected
        self.lift = macro._LiftScore(sim)
        self.first_high = None

    def _step(self, action):
        if len(self.action_log) >= TEACHER_CAP:
            raise ExpertFailure("teacher_pickup_tick_limit")
        super()._step(action)
        if _staging_disturbed(self, self.protected, *_cube_contacts(self.sim)):
            raise ExpertFailure("teacher_pickup_disturbed_prior")
        self.lift.observe(self.sim)
        if self.first_high is None and _held(self.sim, self.lift, self.cube):
            self.first_high = len(self.action_log)


def _certify(live, snapshot, cube, slot, protected):
    with DiamondSim(model=live.model) as sim:
        sim.layout = live.layout
        _restore(sim, snapshot)
        teacher = _PickupTeacher(sim, cube, protected)
        position, frame = teacher._pick_frame(cube, slot)
        teacher._pick(cube, position, frame)
        if teacher.first_high is None or not _held(sim, teacher.lift, cube):
            raise ExpertFailure("teacher_no_stable_high_same_cube")
        stop = 0
        for span in teacher.spans:
            if span.start != stop or span.stop - span.start != span.steps + span.motion.settle:
                raise ExpertFailure("incomplete_pickup_motion")
            stop = span.stop
        if stop != len(teacher.action_log):
            raise ExpertFailure("incomplete_pickup_tape")
        return teacher.action_log, teacher.spans, _integration(sim), teacher.first_high


class _Picker(_FullProbe):
    def run_predictions(self, predictions):
        pending = getattr(self, "teacher_pending", None)
        if pending is not None:
            self.teacher_pending = None
            snapshot, cube, slot, occupied = pending
            try:
                actions, spans, terminal, first_high = _certify(self.sim, snapshot, cube, slot, occupied)
            except ExpertFailure as error:
                self.teacher_receipt = dict(status="rejected", reason=str(error))
            else:
                self.queries += 1
                for span in spans:
                    for command in actions[span.start:span.stop]:
                        self._send(command)
                    motion = span.motion
                    if isinstance(motion, JointMove):
                        motion = PoseMove(*self.controller.forward_pose(self.last_command), span.steps, motion.settle)
                    self.motion_history.append(motion)
                    self.macros += 1
                    self._sample_progress()
                if not np.array_equal(_integration(self.sim), terminal) or not _held(
                    self.sim, self.lift_score, cube
                ):
                    raise RuntimeError(f"Live teacher actuator tape failed its exact receipt at {self.seed}")
                self.controller.target = self.last_command.astype(float)
                self.teacher_receipt = dict(
                    status="certified", ticks=len(actions), first_high_tick=snapshot.step + first_high,
                    end_tick=self.steps, post_actuators_sha256=self.controls.hexdigest(),
                    post_joint_history_sha256=_digest(self.history.samples()),
                    post_motion_history_sha256=_digest(self.motion_history.observe()),
                )
                return None
        return super().run_predictions(predictions)

    def _send(self, command):
        before = self.steps
        try:
            return super()._send(command)
        finally:
            watch = getattr(self, "pickup_watch", None)
            if watch is not None and self.steps != before and watch["ended"] is None:
                score = watch["score"]
                if score.observe() and score.slot == watch["slot"] and watch["new_seat"] is None:
                    watch["new_seat"] = self.steps
                if _held(self.sim, self.lift_score, score.cube) and watch["first_high"] is None:
                    watch["first_high"] = self.steps
                if self.steps >= watch["deadline"]:
                    watch["ended"] = self.steps


class _Observer:
    profile = "offline_teacher_pickup"

    def __init__(self, staged, device, expected=None):
        self.staged, self.device = staged, device
        self.expected = expected

    def apply(self, rollout, observation, chunk, tail, estimate, trace):
        if getattr(rollout, "pickup_marker", None) is not None:
            return chunk
        expected = None if self.expected is None else self.expected[rollout.seed]
        if self.expected is not None and (expected is None or rollout.steps < expected["tick"]):
            return chunk
        counts = vars(rollout).setdefault("pickup_counts", Counter())
        marker = self._capture(rollout, observation, chunk, tail, estimate, trace, counts)
        if self.expected is not None and marker != expected:
            raise RuntimeError(f"Teacher pickup marker differs for {rollout.seed}")
        return chunk

    @torch.inference_mode()
    def _capture(self, r, obs, chunk, tail, estimate, trace, counts):
        if min(r.last_command[-1], obs[STATE][-1]) < macro.STAGED_RELEASE_MIN_JAW_RAD:
            counts["not_open"] += 1
            return None
        if r.steps + WINDOW >= r.limit or r._read_pinch()[2] < 0.055:
            counts["no_high_clear_window"] += 1
            return None
        probe = Expert(r.sim)
        occupied = staged_assignments(probe)
        supported, touched = _cube_contacts(r.sim)
        if len(occupied) not in (2, 3) or _staging_disturbed(probe, occupied, supported, touched):
            counts["unconfirmed_prior"] += 1
            return None
        motions = _motions(tail[0], r.sim.limits, r.limit - r.steps)
        close = next((i for i, m in enumerate(motions[:chunk.shape[1]])
                      if isinstance(m, PoseMove) and m.gripper < macro.STAGED_RELEASE_MIN_JAW_RAD), None)
        if (
            close is None or motions[close].gripper > MAX_CLOSED_RAD or motions[close].position[2] > LOW_PICK_M
            or r.learned_query_boundaries and np.any(chunk[0, :close, QUERY_BOUNDARY_INDEX] > 0)
        ):
            counts["no_native_low_pick_before_refresh"] += 1
            return None
        endpoint = motions[close].position[:2]
        distance = np.linalg.norm(r.sim.cube_positions[:, :2] - endpoint, axis=1)
        first, second = np.argsort(distance)[:2]
        cube = int(first)
        body = r.sim.cubes[cube]
        if (
            distance[first] > 0.018 or distance[second] - distance[first] < 0.008
            or cube in occupied.values() or body not in supported or body in touched
            or r.sim.cube_rotations[cube].as_matrix()[2, 2] < 0.96
        ):
            counts["no_unique_supported_blue_up_native_body"] += 1
            return None
        vacant = set(range(CUBE_COUNT)) - set(occupied)
        hint, hinted = _goal_hint(motions, Pick(0, close, 0))
        slot = next(iter(vacant)) if len(vacant) == 1 and hinted <= vacant else hint
        if slot not in vacant:
            counts["native_goal_ambiguous"] += 1
            return None
        snapshot = _snapshot(
            r.sim, r.history, r.steps, "teacher_pickup_only", len(occupied),
            occupied_slots=tuple(sorted(occupied)), motion_prehistory=r.motion_history.observe(),
        )
        views = np.stack([obs[key] for key in CAMERA_KEYS])
        rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(self.device)
        joints = torch.from_numpy(obs[STATE])[None].to(self.device)
        probabilities = self.staged(rgb, joints).softmax(-1)[0].cpu().numpy()
        optical_occupied = np.flatnonzero(probabilities[:, 2] >= 0.75).tolist()
        optical_vacant = np.flatnonzero(probabilities[:, 0] >= 0.75).tolist()
        marker = dict(
            tick=r.steps, query_index=len(r.tape), observation_sha256=trace["observation"],
            actuators_before_sha256=trace["actuators_before"], native_chunk_sha256=_digest(chunk),
            integration_sha256=_digest(snapshot.integration),
            joint_history_sha256=_digest(snapshot.joint_history),
            motion_history_sha256=_digest(snapshot.motion_prehistory),
            q_rgb_target_unique=associate(estimate, endpoint) is not None,
            optical_occupied=optical_occupied, optical_vacant=optical_vacant,
            optical_stage_matches=optical_occupied == sorted(occupied) and optical_vacant == sorted(vacant),
            offline_cube=cube, offline_slot=slot, protected={str(k): v for k, v in occupied.items()},
        )
        r.pickup_marker = marker
        r.pickup_watch = dict(
            score=_PlacementScore(probe, cube, occupied), slot=slot,
            deadline=r.steps + WINDOW, ended=None, new_seat=None, first_high=None,
        )
        counts["anchored"] += 1
        if self.expected is not None:
            r.teacher_pending = snapshot, cube, slot, occupied
        return marker

    def record_query(self, r, trace):
        watch = getattr(r, "pickup_watch", None)
        if watch is not None and watch["ended"] is None and trace["selected"] == "staged":
            watch["ended"] = r.steps
        receipt = getattr(r, "teacher_receipt", None)
        if receipt is not None and receipt["status"] == "certified" and "first_native_query" not in receipt:
            if r.steps != receipt["end_tick"] or trace["actuators_before"] != receipt["post_actuators_sha256"]:
                raise RuntimeError(f"First native query after teacher differs at seed {r.seed}")
            receipt["first_native_query"] = {key: trace[key] for key in ("tick", "selected", "observation")}

    def report(self, r):
        watch = getattr(r, "pickup_watch", None)
        local = None if watch is None else dict(
            first_high_tick=watch["first_high"], first_strict_new_seat=watch["new_seat"],
            prior_retained=not watch["score"].disturbed, stopped_at=watch["ended"] or r.steps,
        )
        return dict(marker=getattr(r, "pickup_marker", None), local=local,
                    teacher=getattr(r, "teacher_receipt", None), counts=vars(r).get("pickup_counts", {}))


def _archive(args, roster=ROSTER):
    if sha256_file(args.paired_report) != REPORT_SHA[args.domain]:
        raise ValueError("Expected the sealed native training report")
    report = json.loads(args.paired_report.read_bytes())
    native = ("q", "compression", "recovery", "final-correction")
    prefix = {role: args.bundle / role for role in native} | {
        "carried_yaw": args.carried_yaw_checkpoint, "staged_slots": args.staged_slots_checkpoint,
        "slot_feasibility": args.slot_feasibility_checkpoint,
    }
    for role, path in prefix.items():
        expected = report["actors"][role]["files"]
        if {name: sha256_file(path / name if role in native else path) for name in expected} != expected:
            raise ValueError(f"Frozen native actor differs for {role}")
    selected = {row["seed"]: row for row in report["rows"] if row["seed"] in roster[args.domain]}
    if set(selected) != set(roster[args.domain]) or report["split"] != "train":
        raise ValueError("Incomplete sealed training roster")
    return selected


def _check_stock(row, original):
    q, tape = original["q"], row["repair_pilot"]
    if (
        any(row[key] != original[key] for key in ("seed", "domain", "group", "arm_profile"))
        or any(row[key] != q[key] for key in ("reset_integration_sha256", *TERMINAL))
        or tape["queries"][0]["observation"] != q["reset_observation_sha256"]
        or tape["actuator_sha256"] != q["actuator_sha256"]
    ):
        raise RuntimeError(f"Stock B1 full receipt differs at {row['seed']}")


def _verify_pair(q, branch):
    a, b = (row["signed_grasp"] for row in (q, branch))
    if a["marker"] != b["marker"]:
        raise RuntimeError(f"Fixed marker coverage differs at {q['seed']}")
    applied = b["teacher"] is not None and b["teacher"]["status"] == "certified"
    if not applied:
        if {k: v for k, v in q.items() if k != "signed_grasp"} != {
            k: v for k, v in branch.items() if k != "signed_grasp"
        }:
            raise RuntimeError(f"An abstention/rejection changed B1 at {q['seed']}")
    else:
        prefix = a["marker"]["query_index"] + 1
        if (
            any(q[k] != branch[k] for k in ("seed", "domain", "group", "arm_profile", "reset_integration_sha256"))
            or q["repair_pilot"]["queries"][:prefix] != branch["repair_pilot"]["queries"][:prefix]
            or "first_native_query" not in b["teacher"]
        ):
            raise RuntimeError(f"Native prefix or full B1 return differs at {q['seed']}")
    return applied


def _run(args, root):
    original = _archive(args)
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
    )
    staged = factory.args[-1]
    stock = _wave(args, original, factory, _Observer(staged, args.device), rollout_class=_Picker)
    for row in stock["episodes"]:
        _check_stock(row, original[row["seed"]])
    expected = {row["seed"]: row["signed_grasp"]["marker"] for row in stock["episodes"]}
    anchored = {seed: original[seed] for seed, marker in expected.items() if marker is not None}
    executed = {}
    if anchored:
        tested = _wave(args, anchored, factory, _Observer(staged, args.device, expected), rollout_class=_Picker)
        executed = {row["seed"]: row for row in tested["episodes"]}
        if executed.keys() != anchored.keys():
            raise RuntimeError("An anchored candidate was not actually rerun")
    tested = stock | dict(episodes=[executed.get(row["seed"], row) for row in stock["episodes"]])
    rows, totals = [], Counter()
    for a, b in zip(stock["episodes"], tested["episodes"], strict=True):
        applied = _verify_pair(a, b)
        local_a, local_b = (r["signed_grasp"]["local"] for r in (a, b))
        safe_a, safe_b = (
            bool(local and local["first_strict_new_seat"] is not None and local["prior_retained"])
            for local in (local_a, local_b)
        )
        marker = expected[a["seed"]]
        totals.update(dict(
            stock_runs=1, paired_reruns=a["seed"] in executed,
            anchors=marker is not None, certified=applied,
            optical_anchor=bool(marker and marker["optical_stage_matches"]),
            rejected_teacher=marker is not None and not applied,
            local_gains=safe_b and not safe_a, local_losses=safe_a and not safe_b,
            whole_gains=b["success"] and not a["success"], whole_losses=a["success"] and not b["success"],
        ))
        rows.append(dict(
            seed=a["seed"], candidate_rerun=a["seed"] in executed,
            q={**{key: a[key] for key in TERMINAL}, **a["signed_grasp"]},
            teacher={**{key: b[key] for key in TERMINAL}, **b["signed_grasp"]},
        ))
    write_json(root / "q.json", stock)
    write_json(root / "teacher.json", tested)
    write_json(root / "report.json", dict(
        split="train", official_score_eligible=False, privileged_offline_teacher=True,
        original_archive_sha256=REPORT_SHA[args.domain], roster=ROSTER[args.domain],
        domain=args.domain, teacher_cap=TEACHER_CAP, local_window_ticks=WINDOW,
        counts=dict(totals), cases=rows,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("paired_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=tuple(ROSTER), required=True)
    parser.add_argument("--device", default="cuda")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result directory")
    vars(args).update(
        split="train", seed_offset=OFFSETS[args.domain], episodes=48, mode="off",
        task="repair", stock_compression="off", compress_after_stage_three=False,
        audit_staged_grasps=False, protect_staged_grasps=False, recover_after_staged_grasp=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "result"
        root.mkdir()
        _run(args, root)
        root.rename(args.output)


if __name__ == "__main__":
    main()
