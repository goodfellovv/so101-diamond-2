"""Replay bounded native Q pickup controls from five sealed training anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import _digest
from evaluate_slot_reroute import AssemblyReroute
from native_held_release import write_json
from probe_native_signed_grasp import _read, _start
from signed_grasp_pilot import HIGH_PICK_M, MAX_CLOSED_RAD, PICK_RADIUS_M, SignedGraspPilot
from signed_grasp_pilot import _motions, _pick, _rotated_prefix

from so101_diamond.cube_labels import POSITION_SCALE_M
from so101_diamond.expert import PICK_OFFSET, Expert
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore
from so101_diamond.learning import _load_act
from so101_diamond.macro_rollout import (
    LIFT_HOLD_STEPS, STAGED_RELEASE_MIN_JAW_RAD, _MacroRollout, _SpecialistRefresh,
    _predict_macro_outputs,
)
from so101_diamond.motion import MotionController, MotionFailure, PoseMove
from so101_diamond.motion_context import QUERY_BOUNDARY_INDEX
from so101_diamond.recovery import STATE_SPEC, _integration, _restore
from so101_diamond.signed_grasp import load_head, sha256_file
from so101_diamond.sim import FPS, HOLD_STEPS, HOME, DiamondSim

SEEDS = {886000, 886009, 886020, 887003, 887024}
WINDOW = 320
NATIVE_WIDTH = 6


class _Replay(_MacroRollout):
    def __init__(self, sim, start, row, factory, boundaries):
        super().__init__(
            sim, row["seed"], row["group"], 3600, True, "assembly", True, spatial=True,
            recover_gripper=True, recover_upward_line=True, protect_staged_grasps=True,
            learned_query_boundaries=boundaries,
        )
        self.steps = start.step
        self.deadline = min(self.steps + WINDOW, self.limit)
        self.last_command = sim.data.ctrl[sim.actions].copy()
        self.history.reset(start.joint_history[0])
        for joints in start.joint_history[1:]:
            self.history.advance(joints)
        self.motion_history.records[:] = start.motion_prehistory
        self.primary_adjustment = AssemblyReroute(factory, refresh_after_redirect=True)
        self.primary_observe = sim.observe
        self.adjust_primary = True
        self.score = _PlacementScore(Expert(sim), row["cube"], {int(k): v for k, v in row["protected"].items()})
        self.requested_slot = row["slot"]
        self.closing, self.lift, self.seated, self.first_requery = None, None, None, None
        self.first_prior_loss = self.first_new_seat = None
        self.new_seat_ticks = 0
        self.stop_reason = None
        self.commands, self.spans, self.tape = [], [], []

    def _seat_defects(self, slot, cube, supported, touched):
        body = self.sim.cubes[cube]
        return [
            reason for reason, failed in (
                ("no_table_support", body not in supported),
                ("non_table_contact", body in touched),
                ("pose_or_velocity", not self.score.probe._staged(cube, slot)),
            )
            if failed
        ]

    def _observe_seats(self):
        supported, touched = _cube_contacts(self.sim)
        if self.first_prior_loss is None:
            faults = [
                dict(slot=slot, cube=cube, reasons=reasons)
                for slot, cube in sorted(self.score.occupied.items())
                if (reasons := self._seat_defects(slot, cube, supported, touched))
            ]
            if faults:
                self.first_prior_loss = dict(tick=self.steps, faults=faults)
        if self.first_new_seat is None:
            if self._seat_defects(self.requested_slot, self.score.cube, supported, touched):
                self.new_seat_ticks = 0
            else:
                self.new_seat_ticks += 1
                if self.new_seat_ticks == HOLD_STEPS:
                    self.first_new_seat = dict(
                        first_tick=self.steps - HOLD_STEPS + 1, confirmed_tick=self.steps
                    )

    def _held(self):
        cube = self.score.cube
        return bool(
            self.lift_score.held[cube] >= LIFT_HOLD_STEPS
            and np.array_equal(np.flatnonzero(self.lift_score.pad_support(self.sim) == 3), [cube])
        )

    def _send(self, command):
        if self.steps >= self.deadline:
            raise _SpecialistRefresh
        before, jaw = self.steps, self.last_command[-1]
        try:
            super()._send(command)
        finally:
            if self.steps > before:
                self.commands.append(self.last_command.copy())
                if self.closing is None and self.last_command[-1] < STAGED_RELEASE_MIN_JAW_RAD <= jaw:
                    self.closing = self.steps
                if self.lift is None and self._held():
                    self.lift = self.steps
                self._observe_seats()
                if self.score.observe() and self.score.slot == self.requested_slot and self.seated is None:
                    self.seated = self.steps

    def run_motion(self, prediction):
        before, first, failures = self.steps, len(self.commands), self.controller_failures
        try:
            return super().run_motion(prediction)
        finally:
            span = np.asarray(self.commands[first:])
            self.spans.append(dict(
                start=before, stop=self.steps, failed=self.controller_failures != failures,
                last_q=self.sim.state.tolist(), held_at_end=self._held(),
                closed_throughout=bool(len(span) and np.all(span[:, -1] < STAGED_RELEASE_MIN_JAW_RAD)),
            ))

    def receipt(self):
        return dict(
            issued_close_tick=self.closing, same_cube_lift_tick=self.lift, strict_seat_tick=self.seated,
            first_prior_loss=self.first_prior_loss, first_new_seat=self.first_new_seat,
            prior_retained=not self.score.disturbed, strict_and_retained=self.seated is not None
            and self.score.hold >= HOLD_STEPS and self.score.slot == self.requested_slot
            and not self.score.disturbed, first_requery=self.first_requery,
            failures=self.controller_failures, gripper_recoveries=self.gripper_recoveries,
            pose_recoveries=self.line_recovery_attempts, actuator_sha256=_digest(np.asarray(self.commands)),
            observed_until_tick=self.steps, stop_reason=self.stop_reason,
        )


def _kinematic(sim, initial, measured, motions):
    issued = [initial]
    high_pose_table_guard = []

    def record(control):
        if len(issued) > WINDOW:
            raise _SpecialistRefresh
        issued.append(control)

    controller = MotionController(
        sim.model, initial=initial, nominal=HOME, frequency=FPS,
        read_pinch=lambda: controller.forward_pose(measured if len(issued) == 1 else issued[-1])[0],
        send=record,
    )
    status = "nominal_complete"
    try:
        for motion in motions:
            previous = issued[-1]
            controller.execute(motion)
            if isinstance(motion, PoseMove) and motion.position[2] >= HIGH_PICK_M:
                final = controller.target
                controller.target = previous
                high_pose_table_guard.append(controller.joint_path_above_table(final, previous))
                controller.target = final
    except _SpecialistRefresh:
        status = "nominal_tick_cap"
    except MotionFailure as error:
        status = str(error)
    controls = np.stack(issued)
    wrist = controls[:, 4]
    return dict(
        status=status, servo_ticks=len(issued) - 1,
        min_wrist_margin_rad=float(min((wrist - sim.limits[4, 0]).min(), (sim.limits[4, 1] - wrist).min())),
        max_arm_step_rad=float(np.max(np.abs(np.diff(controls[:, :5], axis=0)))) if len(issued) > 1 else 0.0,
        high_pose_table_guard=high_pose_table_guard,
    )


@torch.inference_mode()
def _predict(actor, observations, width):
    commands, poses, _ = _predict_macro_outputs(*actor, observations, width, with_poses=True)
    return commands[0], poses[0]


def _new(sim, start, row, factory, actor):
    _restore(sim, start)
    return _Replay(sim, start, row, factory, actor[0].config.use_learned_query_boundaries)


def _segment(sim, start, row, factory, actor, chunk, estimate):
    replay = _new(sim, start, row, factory, actor)
    replay.staged_grasp_poses = estimate
    replay.run_predictions(chunk)
    replay.first_requery = dict(
        tick=replay.steps, held=replay._held(), q=sim.state.tolist(), initial_spans=replay.spans.copy(),
        close_tick=replay.closing, lift_tick=replay.lift,
    )
    return replay


def _continue(replay, actor):
    # Q-only continuation probes local placement; the original routing state is not in the anchor.
    while replay.steps < replay.deadline:
        before = replay.steps
        commands, estimate = _predict(actor, [replay.observe()], NATIVE_WIDTH)
        replay.staged_grasp_poses = estimate
        if replay.run_predictions(commands) is not None:
            replay.stop_reason = "local_driver_episode_end"
            break
        if replay.steps <= before:
            replay.stop_reason = "no_servo_progress"
            break
    if replay.stop_reason is None:
        replay.stop_reason = "fixed_tick_cap"
    return replay.receipt()


def _planned(motions, commands):
    return [
        dict(
            index=i, type=type(motion).__name__, position_m=motion.position.tolist(),
            jaw_x=motion.frame[:, 0].tolist(), gripper=getattr(motion, "gripper", None),
            predicted_steps=getattr(motion, "steps", None), settle=motion.settle,
            predicted_boundary=bool(commands[i, QUERY_BOUNDARY_INDEX] > 0),
        )
        for i, motion in enumerate(motions[:len(commands)])
    ]


def _compensate_pick_offset(signed, native_motions, pick, proven_lift, limits, remaining):
    """Retain the signed high approach and translate only the low pick and proven lift."""
    edited_motions = _motions(signed, limits, remaining)
    if len(edited_motions) != len(signed) or not proven_lift == pick.close + 1 == len(signed) - 1:
        raise ValueError("Offset compensation requires one complete signed pickup and verified lift")
    lower = [
        i for i in range(pick.approach + 1, pick.close + 1)
        if native_motions[i].position[2] < HIGH_PICK_M
    ]
    if pick.descent not in lower or pick.close not in lower:
        raise ValueError("Offset compensation requires a low descent and close")
    commands = signed.copy()
    offsets = []
    for index in [*lower, proven_lift]:
        old_x = native_motions[index].frame[:2, 0]
        new_x = edited_motions[index].frame[:2, 0]
        commands[index, 8:10] -= (PICK_OFFSET / POSITION_SCALE_M) * (new_x - old_x)
        delta = POSITION_SCALE_M * (commands[index, 8:10] - signed[index, 8:10])
        offsets.append(dict(index=index, delta_xy_m=delta.tolist()))
    return commands, offsets


def _case(sim, row, factory, actor, pilot):
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    if sim.layout.arm_profile != row["arm_profile"]:
        raise ValueError("Anchor reset arm profile differs")
    start = _start(sim, row, {int(k): v for k, v in row["protected"].items()})
    if row["state_spec"] != int(STATE_SPEC) or _digest(_integration(sim)) != row["integration_sha256"]:
        raise ValueError("Anchor integration receipt differs")
    entry = _new(sim, start, row, factory, actor)
    observation = entry.observe()
    output = dict(seed=row["seed"], domain=row["domain"], offline_target=dict(cube=row["cube"], slot=row["slot"]))
    if _digest(observation) != row["native_observation_sha256"]:
        return output | dict(status="unobservable_observation_sha_mismatch", actual_sha=_digest(observation))
    tail, estimate = _predict(actor, [observation], min(10, actor[0].config.chunk_size))
    native = tail[:NATIVE_WIDTH]
    if _digest(native[None]) != row["native_chunk_sha256"]:
        return output | dict(status="unobservable_chunk_sha_mismatch", actual_sha=_digest(native[None]))
    motions = _motions(tail, sim.limits, 3600 - start.step)
    pick = _pick(motions, NATIVE_WIDTH)
    trace = dict(actuators_before=row["native_actuators_before_sha256"],
                 observation=row["native_observation_sha256"], calls=[])
    edited = pilot.apply(entry, observation, native[None], tail[None], estimate, trace)
    admission = pilot.report(entry)
    initial = entry.last_command.copy()
    output.update(
        observation_exact=True, six_native_commands_exact=True, runtime_evidence=admission,
        initial_native_macros=_planned(motions, native),
    )
    stock = _segment(sim, start, row, factory, actor, native, estimate)
    stock_first = stock.first_requery
    if stock.closing != row["issued_close_tick"]:
        return output | dict(status="unobservable_native_closing_time_mismatch", stock=stock.receipt())
    if pilot.mode == "shadow":
        return output | dict(status="verified_passive_prefix", stock=stock.receipt())
    output["branches"] = {"stock": _continue(stock, actor)}
    event = admission["event"]
    if pick is None or event is None:
        return output | dict(status="runtime_abstained")
    if event["slot"] != row["slot"]:
        return output | dict(status="runtime_goal_differs_from_offline_goal")
    lift = pick.close + 1
    stock_spans = stock_first["initial_spans"]
    true_lift = (
        lift < NATIVE_WIDTH and lift < len(motions) and lift < len(stock_spans)
        and motions[lift].position[2] >= HIGH_PICK_M
        and np.linalg.norm(motions[lift].position[:2] - motions[pick.close].position[:2]) <= PICK_RADIUS_M
        and not stock_spans[lift]["failed"]
        and stock_spans[lift]["held_at_end"] and stock_spans[lift]["closed_throughout"]
        and stock_first["lift_tick"] is not None
        and stock_spans[lift]["start"] < stock_first["lift_tick"] <= stock_spans[lift]["stop"]
        and (not isinstance(motions[lift], PoseMove) or motions[lift].gripper <= MAX_CLOSED_RAD)
    )
    new_motion = _motions(edited[0], sim.limits, 3600 - start.step)
    old_xy = motions[pick.close].frame[:2, 0]
    new_xy = new_motion[pick.close].frame[:2, 0]
    output["teacher_reference_offset_change_mm"] = float(1000 * PICK_OFFSET * np.linalg.norm(new_xy - old_xy))
    variants = {"short_native_frame": native[:lift], "short_signed_frame": edited[0]}
    if true_lift:
        longer = type(pick)(pick.approach, lift, pick.descent)
        rotated = _rotated_prefix(native, motions, longer, new_xy / np.linalg.norm(new_xy))
        if rotated is not None:
            variants["signed_through_native_lift"] = rotated
            compensated, offsets = _compensate_pick_offset(
                rotated, motions, pick, lift, sim.limits, 3600 - start.step
            )
            variants["signed_through_native_lift_offset"] = compensated
            output["compensated_macro_offsets"] = offsets
    output["native_next_macro_verified_same_cube_lift"] = true_lift
    output["kinematic_nominal"] = {}
    for name, commands in {"stock": native, **variants}.items():
        output["kinematic_nominal"][name] = _kinematic(
            sim, initial, observation["observation.state"], _motions(commands, sim.limits, 3600 - start.step)
        )
        if name != "stock":
            replay = _segment(sim, start, row, factory, actor, commands, estimate)
            output["branches"][name] = _continue(replay, actor)
    return output | dict(status="paired_local")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-only", action="store_true", help="Verify anchors and raw commands without counterfactuals")
    for name in ("carried-yaw", "staged-slots", "slot-feasibility"):
        parser.add_argument(f"--{name}-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    rows, skipped, source = _read(args.anchors, 4)
    if skipped or {row["seed"] for row in rows} != SEEDS:
        parser.error("Expected the five sealed train-only anchors")
    actor = _load_act(str(args.bundle / "q"), args.device)[:2]
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint, args.device, compensate=True, reroute_only=True,
        feasibility_path=args.slot_feasibility_checkpoint, staged_path=args.staged_slots_checkpoint,
    )
    head = load_head(args.head, args.bundle / "q", args.device)
    pilot = SignedGraspPilot("shadow" if args.audit_only else "active", head, factory.args[-1], args.device)
    with DiamondSim() as sim:
        cases = [_case(sim, row, factory, actor, pilot) for row in rows]
    write_json(args.report, dict(
        split="train", official_score_eligible=False, source_anchor_sha256=source,
        head_sha256=sha256_file(args.head), local_window_ticks=WINDOW, cases=cases,
        pick_offset_m=PICK_OFFSET,
        first_prior_loss_definition="first issued tick that fails native strict prior placement",
        first_new_seat_definition="target cube and requested slot held strictly for 15 ticks, regardless of prior losses",
        continuation=dict(
            type="bounded Q-only from restored native primary query",
            assumptions="fresh native assembly reroute, specialist lifecycle unavailable, no specialist dispatch",
            comparison="same frozen Q, learned query boundaries, controller and absolute tick cap in all branches",
        ),
    ))


if __name__ == "__main__":
    main()
