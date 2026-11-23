"""Measure actual native Q orientation, center and staging before issued low releases."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_paired_native_success import EPISODES, HORIZON, OFFSETS, _digest_file, _read_gate_reports
from carried_yaw_pilot import intended_slot, load_adjustment
from evaluate_seating_repair_pilot import JAW_OPEN, _digest, _PilotRollout, _run_b1
from export_paired_native_queries import Source, _query_history, _read_controls
from native_held_release import write_json

from so101_diamond import macro_rollout as macro
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.joint_history import JointHistory
from so101_diamond.motion import MotionController, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import STATE_SPEC, _integration, _restore
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE, TURN_XY
from so101_diamond.sim import FACE_NAMES, FPS, HOLD_STEPS, HOME, DiamondSim
from so101_diamond.staged_slots import PRESENT_HEIGHT_M, PRESENT_XY_M

HIGH_CARRY_M = 0.055
LOW_COMMAND_M = 0.035
LOW_MEASURED_M = 0.050
MIN_BLUE_Z = 0.96
STAGING_XY_M = 0.007
STAGING_YAW_DEG = 12.0
ORIENTATION_ANCHOR_DEG = 45.0
LOSS_TICKS = 5
SETTLE_WINDOW = 100
SOURCE = "55b2617a4cc800e1b21f928921612eac74d3ea37"
REPORT_SHA = {
    "grid": "f3728211da68629ba2b653e63d99e66a095eb7eba014c6e46f7ba2045cd66f2a",
    "continuous": "f99f37f31b9827bce838b5f2bb0813789c39548ac119c877e9cfc7604af26e73",
}
LEGACY_GRID_SHA = "db76fbac2c78ec7c4166c236faaf8d6d311b9b134b414c27b46b079f7146af9a"


def _identity(row):
    return {key: row[key] for key in ("seed", "domain", "group", "arm_profile")}


def _understaged(row):
    q = row["q"]
    return (
        not q["success"]
        and q["cubes_lifted"] == CUBE_COUNT
        and q["peak_cubes_in_staging_tolerance"] in (2, 3)
    )


def _angle(rot, target):
    blue_z = float(rot[2, 2])
    corner = (rot @ np.array([1.0, 1.0, 0.0]))[:2]
    goal = (target @ np.array([1.0, 1.0, 0.0]))[:2]
    yaw = np.degrees(np.arctan2(corner[1] * goal[0] - corner[0] * goal[1], corner @ goal))
    return dict(
        corner_yaw_deg=float(yaw),
        blue_up_dot=blue_z,
        blue_axis_tilt_deg=float(np.degrees(np.arccos(np.clip(blue_z, -1, 1)))),
    )


def _pose(position, frame, slot, goals):
    result = _angle(frame, goals[slot])
    delta = position[:2] - STAGING_CENTERS[slot]
    return result | dict(
        center_m=position.tolist(),
        xy_error_mm=float(1000 * np.linalg.norm(delta)),
        xy_delta_mm=(1000 * delta).tolist(),
    )


class ReleaseAudit:
    def __init__(self, sim, row):
        self.sim = sim
        self.identity = _identity(row)
        self.site = sim.model.site("pinch").id
        self.pad_sensor = macro._LiftScore(sim)
        self.fk = MotionController(
            sim.model,
            initial=sim.state,
            nominal=HOME,
            frequency=FPS,
            read_pinch=lambda: sim.data.site_xpos[self.site],
            send=lambda _: None,
        )
        self.grip = self.opening = self.pending = self.pick = self.context = None
        self.counters = Counter()
        self.stable = Counter()
        self.events, self.anchors = [], []
        self.goals = sim.goal_rotations.as_matrix()
        self.after(0)

    def _geometry(self):
        sim = self.sim
        self.positions = sim.cube_positions.copy()
        self.rotations = sim.cube_rotations.as_matrix()
        self.wrist = sim.data.site_xpos[self.site].copy()
        self.wrist_frame = sim.data.site_xmat[self.site].reshape(3, 3).copy()
        self.supported, self.touched = _cube_contacts(sim)
        available = macro._MacroRollout._physical_staging(self, self.positions)
        self.pose_supported = {
            (int(slot), int(cube))
            for cube, slot in zip(*np.nonzero(available), strict=True)
            if sim.cubes[cube] in self.supported
        }
        for cube, joint in enumerate(sim.cube_joints):
            dof = int(joint.dofadr[0])
            velocity = sim.data.qvel[dof : dof + 6]
            body = sim.cubes[cube]
            if (
                body not in self.supported
                or body in self.touched
                or np.linalg.norm(velocity[:3]) > 0.01
                or np.linalg.norm(velocity[3:]) > 0.25
            ):
                available[cube] = False
        self.current = {
            int(slot): int(cube)
            for cube, slot in zip(*np.nonzero(available), strict=True)
            if available[:, slot].sum() == 1
        }
        self.stable = Counter(
            {(slot, cube): self.stable[slot, cube] + 1 for slot, cube in self.current.items()}
        )
        self.protected = {
            slot: cube for (slot, cube), ticks in self.stable.items() if ticks >= HOLD_STEPS
        }

    def query(self, tick, receipt, history, motion_history):
        integration = _integration(self.sim)
        self.context = dict(
            self.identity,
            step=tick,
            integration=integration.tolist(),
            integration_sha256=_digest(integration),
            state_spec=int(STATE_SPEC),
            measured_jaw_rad=float(self.sim.state[-1]),
            goal_hold=self.sim._hold,
            joint_history=history.tolist(),
            motion_prehistory=motion_history.tolist(),
            protected=self.protected.copy(),
            supported_cubes=[idx for idx, b in enumerate(self.sim.cubes) if b in self.supported],
            touched_cubes=[idx for idx, b in enumerate(self.sim.cubes) if b in self.touched],
            native_actuators_before_sha256=receipt["actuators_before"],
            native_observation_sha256=receipt["observation"],
            native_chunk_sha256=receipt["chunk"],
            native_query_receipt_sha256=sha256(
                json.dumps(receipt, sort_keys=True).encode()
            ).hexdigest(),
        )

    def before(self, tick, previous, command, q_prediction):
        old, new = previous[-1], command[-1]
        if new < JAW_OPEN <= old:
            self._finish("next_close")
            self.opening = None
            self.pick = (
                None
                if q_prediction is None or self.context is None
                else (self.context | dict(issued_close_tick=tick + 1))
            )
        if old >= JAW_OPEN or new <= old:
            if new < old:
                self.opening = None
            return
        if self.opening is None and self.grip is not None and self.grip["two_pad_ticks"] >= 3:
            self.opening = dict(
                tick=tick + 1,
                grip=self.grip.copy(),
                protected=self.protected.copy(),
                positions=self.positions.copy(),
                rotations=self.rotations.copy(),
                wrist=self.wrist.copy(),
                frame=self.wrist_frame.copy(),
            )
        if old < JAW_OPEN <= new and q_prediction is not None:
            self._open(tick + 1, command, q_prediction)
            self.opening = None

    def _open(self, tick, command, prediction):
        self.counters["all_q_jaw_crossings"] += 1
        requested = None
        try:
            motion = macro.decode_motion(
                prediction[:MOTION_OUTPUT_SIZE], self.sim.limits, HORIZON - tick + 1, spatial=True
            )
            if isinstance(motion, PoseMove) and motion.gripper >= JAW_OPEN:
                requested = intended_slot(motion.position)
        except ValueError:
            pass
        position, frame, _ = self.fk.forward_pose(command)
        slot = intended_slot(position)
        if slot is None or np.linalg.norm(position[:2] - TURN_XY) <= 0.020:
            self.counters["not_staging_geometry"] += 1
            return
        if position[2] > LOW_COMMAND_M or self.wrist[2] > LOW_MEASURED_M:
            self.counters["not_low_release"] += 1
            return
        self.counters["low_staging_crossings"] += 1
        if self.opening is None:
            self.counters["missing_sustained_same_cube_grip"] += 1
            return
        start = self.opening
        grip = start["grip"]
        cube = grip["cube"]
        relative = start["frame"].T @ (start["positions"][cube] - start["wrist"])
        projected = position + frame @ relative
        rotated = frame @ start["frame"].T @ start["rotations"][cube]
        blocking = [
            other
            for other, body in enumerate(self.sim.cubes)
            if other != cube
            and body in self.supported
            and np.linalg.norm(self.positions[other, :2] - STAGING_CENTERS[slot]) <= PRESENT_XY_M
            and abs(self.positions[other, 2] - HALF_CUBE) <= PRESENT_HEIGHT_M
        ]
        same_contact = bool(
            self.grip
            and self.grip["cube"] == cube
            and self.grip["first_pad_tick"] == grip["first_pad_tick"]
        )
        event = dict(
            issued_open_tick=tick,
            opening_rise_tick=start["tick"],
            cube=cube,
            raw_intended_slot=requested,
            issued_slot=slot,
            protected=start["protected"],
            slot_physically_occupied=bool(blocking),
            blocking_cubes=blocking,
            same_cube_contact_through_release=same_contact,
            native_grasp_x_world=grip["native_grasp_x_world"],
            before_open=_pose(start["positions"][cube], start["rotations"][cube], slot, self.goals),
            rigid_projected=_pose(projected, rotated, slot, self.goals),
            high=None,
            settling=None,
            prior_contact_tick=None,
            prior_loss=None,
        )
        if grip["high"] is not None:
            high = grip["high"]
            event["high"] = dict(
                tick=high["tick"],
                pinch_z_m=high["pinch_z_m"],
                protected=high["protected"],
                lost_assignments_before_release=sorted(
                    set(high["protected"].items()) - set(start["protected"].items())
                ),
                **_pose(np.asarray(high["center"]), np.asarray(high["frame"]), slot, self.goals),
            )
        hold = event["rigid_projected"]
        if event["slot_physically_occupied"]:
            label = "occupied_issued_slot"
        elif requested != slot:
            label = "raw_intent_unconfirmed"
        elif (
            event["before_open"]["blue_up_dot"] < MIN_BLUE_Z
            or hold["blue_up_dot"] < MIN_BLUE_Z
            or hold["blue_axis_tilt_deg"] > STAGING_YAW_DEG
        ):
            label = "blue_axis_error"
        elif hold["xy_error_mm"] > 1000 * STAGING_XY_M:
            label = (
                "xy_with_yaw_error"
                if abs(hold["corner_yaw_deg"]) > STAGING_YAW_DEG
                else "xy_only_error"
            )
        elif abs(hold["corner_yaw_deg"]) > STAGING_YAW_DEG:
            label = "corner_yaw_only_error"
        else:
            label = "projected_seatable"
        event["projected_class"] = label
        self.counters[label] += 1
        if event["high"] is None:
            self.counters["missing_high_carry_for_low_release"] += 1
        self._finish("following_release")
        self.events.append(event)
        self.pending = dict(event=event, stable=0, last_slot=None, absent=0)
        pick = grip["pick"]
        if (
            not self.anchors
            and label == "corner_yaw_only_error"
            and pick is not None
            and event["high"] is not None
            and same_contact
            and len(event["protected"]) in (2, 3)
            and abs(hold["corner_yaw_deg"]) >= ORIENTATION_ANCHOR_DEG
            and slot not in pick["protected"]
            and cube in pick["supported_cubes"]
            and cube not in pick["touched_cubes"]
            and pick["measured_jaw_rad"] >= JAW_OPEN
            and pick["protected"] == event["protected"]
        ):
            self.anchors.append(
                pick
                | dict(
                    cube=cube,
                    slot=slot,
                    issued_open_tick=tick,
                    native_wrong_yaw_deg=hold["corner_yaw_deg"],
                    same_cube_contact_through_release=True,
                    native_grasp_x_world=grip["native_grasp_x_world"],
                    exact_high_carry_tick=event["high"]["tick"],
                    release_geometry=hold,
                )
            )

    def _finish(self, reason):
        if self.pending is None:
            return
        event = self.pending["event"]
        event["followup_finished"] = reason
        if event["settling"] is None:
            self.counters["settling_unconfirmed"] += 1
        self.pending = None

    def after(self, tick):
        self._geometry()
        pads = self.pad_sensor.pad_support(self.sim)
        both = np.flatnonzero(pads == 3)
        if self.grip is not None and (
            pads[self.grip["cube"]] == 0 or (len(both) == 1 and both[0] != self.grip["cube"])
        ):
            self.grip = None
            self.pick = None
        if len(both) == 1:
            cube = int(both[0])
            if self.grip is None:
                self.grip = dict(
                    cube=cube,
                    first_pad_tick=tick,
                    two_pad_ticks=0,
                    high=None,
                    pick=self.pick,
                    native_grasp_x_world=self.wrist_frame[:, 0].tolist(),
                )
            self.grip["two_pad_ticks"] += 1
            if (
                self.grip["two_pad_ticks"] >= 3
                and self.grip["high"] is None
                and self.positions[cube, 2] >= HIGH_CARRY_M
                and self.wrist[2] >= HIGH_CARRY_M
            ):
                self.grip["high"] = dict(
                    tick=tick,
                    pinch_z_m=float(self.wrist[2]),
                    protected=self.protected.copy(),
                    center=self.positions[cube].tolist(),
                    frame=self.rotations[cube].tolist(),
                )
        elif self.grip is not None:
            self.grip["two_pad_ticks"] = 0
        if self.pending is not None:
            self._settle(tick)

    def _settle(self, tick):
        pending = self.pending
        event = pending["event"]
        cube = event["cube"]
        slot = event["issued_slot"]
        if tick - event["issued_open_tick"] >= SETTLE_WINDOW:
            self._finish("horizon")
            return
        prior = event["protected"]
        old_bodies = {self.sim.cubes[idx] for idx in prior.values()}
        if event["prior_contact_tick"] is None and old_bodies & self.touched:
            event["prior_contact_tick"] = tick
        lost = [(s, c) for s, c in prior.items() if (s, c) not in self.pose_supported]
        pending["absent"] = pending["absent"] + 1 if lost else 0
        if pending["absent"] == LOSS_TICKS and event["prior_loss"] is None:
            event["prior_loss"] = dict(tick=tick - LOSS_TICKS + 1, assignments=lost)
            self.counters["protected_stage_lost"] += 1
        if event["settling"] is not None:
            return
        body = self.sim.cubes[cube]
        joint = self.sim.cube_joints[cube]
        dof = int(joint.dofadr[0])
        velocity = self.sim.data.qvel[dof : dof + 6]
        mapped = next((s for s, c in self.current.items() if c == cube), None)
        settled = (
            self.sim.state[-1] >= JAW_OPEN
            and body in self.supported
            and body not in self.touched
            and np.linalg.norm(velocity[:3]) <= 0.04
            and np.linalg.norm(velocity[3:]) <= 0.5
        )
        pending["stable"] = (
            (pending["stable"] + 1 if mapped == pending["last_slot"] else 1) if settled else 0
        )
        pending["last_slot"] = mapped
        if pending["stable"] == HOLD_STEPS:
            event["settling"] = dict(
                tick=tick,
                actual_slot=mapped,
                **_pose(self.positions[cube], self.rotations[cube], slot, self.goals),
            )
            self.counters[
                "settled_intended_slot" if mapped == slot else "settled_outside_intent"
            ] += 1

    def report(self):
        self._finish("episode_end")
        return dict(counts=dict(self.counters), events=self.events, pre_pick_anchors=self.anchors)


class AuditedQ(_PilotRollout):
    corpus = None
    audit_type = ReleaseAudit

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.release_audit = self.audit_type(self.sim, self.corpus[self.seed])
        self.audit_prediction = None
        self.reset_sha = _digest(_integration(self.sim))

    def run_predictions(self, predictions):
        receipt = self.tape[-1]
        if receipt["selected"] == "q":
            self.release_audit.query(
                self.steps, receipt, self.history.samples(), self.motion_history.observe()
            )
        result = super().run_predictions(predictions)
        if result is not None:
            result["release_yaw"] = self.release_audit.report()
            result["release_yaw"]["reset_sha256"] = self.reset_sha
        return result

    def run_motion(self, prediction):
        self.audit_prediction = prediction if self.tape[-1]["selected"] == "q" else None
        try:
            return super().run_motion(prediction)
        finally:
            self.audit_prediction = None

    def _send(self, command):
        tick = self.steps
        self.release_audit.before(
            tick, self.last_command, np.clip(command, *self.sim.limits.T), self.audit_prediction
        )
        try:
            return super()._send(command)
        finally:
            if self.steps != tick:
                self.release_audit.after(self.steps)


def _replay(sim, folder, row):
    source = Source(folder, row, 0, "audit")
    arrays = _read_controls(source)
    actions = arrays["controls"]
    tape = json.loads(source.stem.with_suffix(".json").read_text())
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    if sim.layout.arm_profile != row["arm_profile"] or not np.array_equal(
        _integration(sim), arrays["initial"]
    ):
        raise ValueError(f"Native reset integration mismatch at {row['seed']}")
    _restore(
        sim, SimpleNamespace(integration=arrays["initial"], goal_hold=arrays["initial_hold"].item())
    )
    audit = ReleaseAudit(sim, row)
    history = JointHistory()
    history.reset(sim.state)
    states = defaultdict(list)
    for state in tape["q_query_states"]:
        states[state["tick"]].append(state)
    commands = {}
    for span in tape["q_command_spans"]:
        raw = span["prediction"]
        if raw is not None:
            proposal = np.asarray(raw, dtype=np.float32)
            for step in range(span["start"], span["stop"]):
                commands[step] = proposal
    previous = sim.state
    for tick, action in enumerate(actions):
        for state in states.get(tick, ()):
            _, motion = _query_history(sim, history, state)
            audit.query(tick, tape["queries"][state["query_index"]], history.samples(), motion)
        audit.before(tick, previous, action, commands.get(tick))
        strict = sim.step(action)
        history.advance(sim.state)
        audit.after(tick + 1)
        previous = action
        if strict != (tick + 1 == len(actions)):
            raise ValueError(f"Strict success tick differs at seed {row['seed']}")
    if (
        not np.array_equal(_integration(sim), arrays["terminal"])
        or sim._hold != arrays["terminal_hold"].item()
    ):
        raise ValueError(f"Native terminal integration differs at {row['seed']}")
    return audit.report()


def _native_factory(args, actor_receipts):
    native = {
        role: args.bundle / role for role in ("q", "compression", "recovery", "final-correction")
    }
    native.update(
        carried_yaw=args.carried_yaw_checkpoint,
        staged_slots=args.staged_slots_checkpoint,
        slot_feasibility=args.slot_feasibility_checkpoint,
    )
    for role, path in native.items():
        for file, digest in actor_receipts[role]["files"].items():
            if _digest_file(path / file if path.is_dir() else path) != digest:
                raise ValueError(f"Native actor bytes changed: {role}/{file}")
    factory, _ = load_adjustment(
        args.carried_yaw_checkpoint,
        args.device,
        compensate=True,
        feasibility_path=args.slot_feasibility_checkpoint,
        staged_path=args.staged_slots_checkpoint,
        reroute_only=True,
    )
    return factory


def _native_wave(args, rows, factory, rollout_class):
    cohort = {row["seed"]: row for row in rows}

    class Watch(rollout_class):
        corpus = cohort

    for group in FACE_NAMES:
        families = tuple(row["seed"] for row in rows if row["group"] == group)
        if not families:
            continue
        report = _run_b1(args, factory, None, None, rollout_class=Watch, probe_seeds=families)
        for actual in report["episodes"]:
            yield cohort[actual["seed"]], actual


NATIVE_METRICS = (
    "success", "steps", "cubes_lifted", "peak_cubes_in_staging_tolerance",
    "peak_cubes_in_goal_tolerance", "cubes_within_pose_tolerance", "staged_cadence_step",
)


def _verify_native(row, actual, reset_sha, *, exact_terminal=True):
    expected = row["q"]
    pilot = actual["repair_pilot"]
    if (
        _identity(row) != _identity(actual)
        or reset_sha != expected["reset_integration_sha256"]
        or pilot["queries"][0]["observation"] != expected["reset_observation_sha256"]
        or (exact_terminal and (
            pilot["actuator_sha256"] != expected["actuator_sha256"]
            or any(actual.get(key) != expected[key] for key in NATIVE_METRICS)
        ))
    ):
        raise ValueError(f"Exact stock-Q receipt differs for {row['seed']}")
    return pilot


def _rerun(args, rows, actor_receipts, *, rollout_class=AuditedQ):
    factory = _native_factory(args, actor_receipts)
    for row, actual in _native_wave(args, rows, factory, rollout_class):
        audit = actual["release_yaw"]
        pilot = _verify_native(row, actual, audit["reset_sha256"])
        audit["actuator_sha256"] = pilot["actuator_sha256"]
        audit["reset_observation_sha256"] = pilot["queries"][0]["observation"]
        yield row, audit


def _write(args, scored, source_report):
    records, anchors = [], []
    counts = Counter()
    stages = defaultdict(Counter)
    for row, audit in scored:
        counts.update(audit["counts"])
        anchors.extend(audit["pre_pick_anchors"])
        for event in audit["events"]:
            stage = stages[str(len(event["protected"]))]
            stage["measured_releases"] += 1
            stage[event["projected_class"]] += 1
            stage["high_carry_verified"] += event["high"] is not None
            stage["same_cube_contact_through_release"] += event["same_cube_contact_through_release"]
            stage["prior_contact"] += event["prior_contact_tick"] is not None
            stage["prior_loss"] += event["prior_loss"] is not None
            stage["settling_verified"] += event["settling"] is not None
        records.append(
            _identity(row)
            | dict(q_success=row["q"]["success"], counts=audit["counts"], events=audit["events"])
        )
    write_json(
        args.report,
        dict(
            split="train",
            official_score_eligible=False,
            diagnostic=True,
            domain=args.domain,
            mode=args.mode,
            source_revision=SOURCE,
            source_sha256=REPORT_SHA[args.domain],
            requested_success_tapes=sum(row["q_preservation"] for row in source_report["rows"]),
            requested_understaged_q_failures=sum(
                _understaged(row) for row in source_report["rows"]
            ),
            compared_count=len(records),
            counts=dict(counts),
            counts_by_protected_stage={key: dict(count) for key, count in stages.items()},
            pre_pick_anchors=anchors,
            cases=records,
        ),
    )


def _legacy_four(root, output):
    folder = root / "grid"
    report = folder / "report.json"
    if _digest_file(report) != LEGACY_GRID_SHA:
        raise ValueError("Expected the sealed original four-case release report")
    rows = []
    with DiamondSim() as sim:
        audit = None
        for row in json.loads(report.read_text())["cases"]:
            if "boundary" not in row:
                continue
            boundary = row["boundary"]
            path = folder / f"{row['seed']}.npz"
            if _digest_file(path) != row["witness"]["sha256"]:
                raise ValueError(f"Legacy witness mismatch: {row['seed']}")
            with np.load(path, allow_pickle=False) as file:
                tape = dict(file)
            _restore(
                sim,
                SimpleNamespace(
                    integration=tape["integration"], goal_hold=tape["goal_hold"].item()
                ),
            )
            if audit is None:
                audit = ReleaseAudit(sim, row | {"domain": "grid"})
            motion = macro.decode_motion(
                tape["frozen_prediction"][:MOTION_OUTPUT_SIZE],
                sim.limits,
                HORIZON - boundary["tick"],
                spatial=True,
            )
            cube, slot = boundary["cube"], boundary["slot"]
            center = sim.cube_positions[cube]
            frame = sim.cube_rotations[cube].as_matrix()
            wrist = sim.data.site_xpos[audit.site]
            wrist_frame = sim.data.site_xmat[audit.site].reshape(3, 3)
            relative_frame = wrist_frame.T @ frame
            relative_center = wrist_frame.T @ (center - wrist)
            joints = tape["joint_history"]
            high = max(range(len(joints)), key=lambda idx: audit.fk.forward_pose(joints[idx])[0][2])
            high_pos, high_frame, _ = audit.fk.forward_pose(joints[high])
            miss = np.asarray(row["native_discovery"]["native_miss"]["cube_center_m"])
            rows.append(
                dict(
                    seed=row["seed"],
                    cube=cube,
                    slot=slot,
                    source_tape_sha256=row["witness"]["sha256"],
                    actual_preopen=_pose(center, frame, slot, audit.goals),
                    projected_at_requested_pose=_pose(
                        motion.position + motion.frame @ relative_center,
                        motion.frame @ relative_frame,
                        slot,
                        audit.goals,
                    ),
                    inferred_high_no_slip=dict(
                        pinched_height_m=float(high_pos[2]),
                        ticks_before_open=len(joints) - 1 - high,
                        **_angle(high_frame @ relative_frame, audit.goals[slot]),
                    ),
                    measured_jaw_range_rad=[float(joints[:, -1].min()), float(joints[:, -1].max())],
                    actual_settled_xy_error_mm=float(
                        1000 * np.linalg.norm(miss[:2] - STAGING_CENTERS[slot])
                    ),
                )
            )
    if len(rows) != 4:
        raise ValueError("The sealed legacy report does not contain four detailed witnesses")
    write_json(
        output,
        dict(
            split="train",
            official_score_eligible=False,
            mode="legacy-four",
            source_report_sha256=LEGACY_GRID_SHA,
            yaw_convention="signed XY angle from target [1,1,0] corner to measured corner",
            high_carry_note=(
                "Conditional rigid-grasp back-projection from measured past arm joints. "
                "Earlier cube poses and pad contacts are unavailable."
            ),
            rows=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay-successes", "rerun-understaged", "legacy-four"))
    parser.add_argument("cohort", type=Path, help="Sealed paired96 cohort directory")
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--device", default="cuda")
    for role in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{role}-checkpoint", type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    if args.mode == "legacy-four":
        if args.domain != "grid":
            parser.error("The four sealed legacy witnesses are in grid")
        return _legacy_four(args.cohort, args.report)
    inputs = {d: args.cohort / d for d in OFFSETS}
    if any(_digest_file(p / "report.json") != REPORT_SHA[d] for d, p in inputs.items()):
        parser.error("Expected the original sealed paired96 train manifests")
    report = _read_gate_reports(list(inputs.values()))[args.domain]
    if args.mode == "replay-successes":
        with DiamondSim() as sim:
            _write(
                args,
                (
                    (row, _replay(sim, inputs[args.domain], row))
                    for row in report["rows"]
                    if row["q_preservation"]
                ),
                report,
            )
    else:
        if not all(
            (
                args.bundle,
                args.carried_yaw_checkpoint,
                args.slot_feasibility_checkpoint,
                args.staged_slots_checkpoint,
            )
        ):
            parser.error("Exact native actor paths are required for a stock-Q rerun")
        vars(args).update(
            split="train",
            seed_offset=OFFSETS[args.domain],
            episodes=EPISODES,
            mode="off",
            task="repair",
            stock_compression="off",
            compress_after_stage_three=False,
            protect_staged_grasps=False,
            audit_staged_grasps=False,
            recover_after_staged_grasp=True,
        )
        _write(
            args,
            _rerun(args, [row for row in report["rows"] if _understaged(row)], report["actors"]),
            report,
        )


if __name__ == "__main__":
    main()
