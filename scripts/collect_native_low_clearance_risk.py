"""Export passive train-only open-jaw contacts at actual native ACT macro boundaries."""

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_native_clearance_retreat import _certify
from audit_native_release_yaw import (
    LOSS_TICKS,
    REPORT_SHA,
    SETTLE_WINDOW,
    AuditedQ,
    _native_factory,
    _native_wave,
    _understaged,
    _verify_native,
)
from audit_paired_native_success import EPISODES, OFFSETS, _digest_file, _read_gate_reports
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.macro_rollout import decode_motion
from so101_diamond.motion import CartesianLine, MotionFailure, PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.recovery import _integration, _restore
from so101_diamond.sim import IMAGE_SIZE, DiamondSim

MIN_JAW = 0.28
MAX_HEIGHT = 0.055
WINDOW = 40
ROLE = {"q": 0, "late_assembly": 1}
MAX_ROWS = 160
UNDER_STAGED_FAMILIES = {"grid": 18, "continuous": 15}
TEACHER_SHA = {
    "grid": "6eed1e7454a8d642c9efdf85e3b8b51b7037fb1471eccab5693287ff5579628b",
    "continuous": "7d11bb5e0adc2f0c0753495821fdeea4a8d665db47549c6fb719cadb9d7f339d",
}


def _yaw(frame):
    return float(np.rad2deg(np.arctan2(frame[1, 0], frame[0, 0])))


@dataclass(eq=False)
class Sample:
    meta: dict
    rgb: np.ndarray
    q: np.ndarray
    joint_history: np.ndarray
    motion_history: np.ndarray
    proposal: np.ndarray
    required: dict
    geometry: SimpleNamespace
    command: np.ndarray
    local_teacher: dict | None = None
    streak: Counter = field(default_factory=Counter)
    loss_ticks: dict = field(default_factory=dict)
    own_contacts: dict = field(default_factory=dict)
    contact_pose: dict = field(default_factory=dict)
    pad_elsewhere: bool = False
    other_contact: bool = False
    macro_stop: int | None = None

    def label(self, stop, reason):
        own = sorted(self.own_contacts)
        linked = [
            c for c in own if c in self.loss_ticks and self.own_contacts[c] <= self.loss_ticks[c]
        ]
        full = stop - self.meta["tick"] == WINDOW
        clean = (
            full
            and not own
            and not self.loss_ticks
            and not self.pad_elsewhere
            and not self.other_contact
        )
        if self.macro_stop == self.meta["tick"]:
            status, risk = "zero_tick_macro", -1
        elif linked:
            status, risk = "own_open_pad_and_same_cube_loss", 1
        elif clean:
            status, risk = "clean_full_window", 0
        elif own:
            status, risk = "own_open_pad_without_linked_loss", -1
        elif self.loss_ticks or self.pad_elsewhere or self.other_contact:
            status, risk = "different_macro_or_other_contact_or_loss", -1
        else:
            status, risk = "censored_without_damage", -1
        self.meta.update(
            label=status,
            risk=risk,
            observation_ticks=stop - self.meta["tick"],
            end_reason=reason,
            contact_ticks=self.own_contacts,
            contact_wrist_jaw=self.contact_pose,
            loss_ticks=self.loss_ticks,
            linked_loss_cubes=linked,
            pad_contact=bool(own),
            persistent_loss=bool(self.loss_ticks),
            other_contact=self.other_contact,
            later_or_closed_pad_contact=self.pad_elsewhere,
            macro_stop_tick=self.macro_stop,
        )


class Collector(AuditedQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_risk = []
        self.positives, self.clean, self.touch = [], [], []
        self.risk_counts = Counter()
        self.last_risk_tick = None

    def _sample(self, prediction):
        audit, query = self.release_audit, self.tape[-1]
        if (
            query["selected"] not in ROLE
            or audit.pending is None
            or self.steps == self.last_risk_tick
        ):
            return None
        event = audit.pending["event"]
        seat = event["settling"]
        required = event["protected"]
        if (
            seat is None
            or len(required) not in (2, 3)
            or query["tick"] < seat["tick"]
            or self.steps - event["issued_open_tick"] >= SETTLE_WINDOW
            or not set(required.items()) <= audit.pose_supported
            or audit.wrist[2] >= MAX_HEIGHT
            or min(self.sim.state[-1], self.last_command[-1]) < MIN_JAW
            or self.lift_score.pad_support(self.sim).any()
            or any(self.sim.cubes[c] in audit.touched for c in required.values())
        ):
            return None
        values = np.asarray(prediction)
        if (
            values.dtype != np.float32
            or values.shape not in ((20,), (25,))
            or not np.isfinite(values).all()
        ):
            return None
        try:
            motion = decode_motion(
                values[:MOTION_OUTPUT_SIZE],
                self.sim.limits,
                self.limit - self.steps,
                spatial=True,
            )
        except ValueError:
            return None
        if not isinstance(motion, (CartesianLine, PoseMove)) or (
            isinstance(motion, PoseMove) and motion.gripper < MIN_JAW
        ):
            return None
        geometry = SimpleNamespace(integration=_integration(self.sim), goal_hold=self.sim._hold)
        initial = _digest(geometry.integration)
        observation = self.primary_observe()
        q = observation[STATE]
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        if (
            q.dtype != np.float32
            or q.shape != (6,)
            or rgb.dtype != np.uint8
            or rgb.shape != (2, IMAGE_SIZE, IMAGE_SIZE, 3)
            or initial != _digest(_integration(self.sim))
        ):
            raise ValueError("Native pre-command recording changed physics or image/q layout")
        meta = dict(
            seed=self.seed,
            domain=self.corpus[self.seed]["domain"],
            group=self.group,
            arm_profile=self.corpus[self.seed]["arm_profile"],
            tick=self.steps,
            stage=len(required),
            role=query["selected"],
            macro_index=self.macros,
            query_index=len(self.tape) - 1,
            query_tick=query["tick"],
            query_observation_sha256=query["observation"],
            raw_chunk_sha256=query["chunk"],
            prediction_sha256=_digest(values),
            actuator_prefix_at_macro_sha256=self.controls.hexdigest(),
            integration_sha256=initial,
            q_sha256=_digest(q),
            rgb_sha256=_digest(rgb),
            measured_pinch_z_m=float(audit.wrist[2]),
            last_issued_open_tick=event["issued_open_tick"],
            issued_open_age_ticks=self.steps - event["issued_open_tick"],
            measured_jaw_rad=float(q[-1]),
            issued_jaw_rad=float(self.last_command[-1]),
            measured_wrist_yaw_deg=_yaw(audit.wrist_frame),
            proposed_wrist_yaw_deg=_yaw(motion.frame),
            proposed_jaw_rad=float(motion.gripper)
            if isinstance(motion, PoseMove)
            else float(self.last_command[-1]),
            seated_tick=seat["tick"],
            protected_for_label=required,
            released_cube=event["cube"],
            intended_slot=event["issued_slot"],
            intended_already_seated=seat["actual_slot"] == event["issued_slot"],
            proposal_width=len(values),
        )
        self.last_risk_tick = self.steps
        self.risk_counts["eligible"] += 1
        return Sample(
            meta,
            rgb,
            q.copy(),
            self.history.observation(),
            self.motion_history.observe(),
            values.copy(),
            required,
            geometry,
            self.last_command.copy(),
        )

    def _execute(self, prediction):
        if self.tape[-1]["selected"] == "staged":
            self._finish_pending(self.steps, "native_compaction")
        sample = self._sample(prediction)
        if sample is not None:
            self.pending_risk.append(sample)
        try:
            return super()._execute(prediction)
        finally:
            if sample is not None:
                sample.macro_stop = self.steps
                if self.steps == sample.meta["tick"]:
                    self.pending_risk.remove(sample)
                    self.last_risk_tick = None
                    self._finish(sample, self.steps, "no_issued_control")

    def _certify_positive(self, sample):
        witness = DiamondSim(model=self.sim.model)
        _restore(witness, sample.geometry)
        meta = sample.meta
        protected = set(sample.required.items())
        if meta["intended_already_seated"]:
            protected.add((meta["intended_slot"], meta["released_cube"]))
        supported, _ = _cube_contacts(witness)
        if self.sim.cubes[meta["released_cube"]] not in supported or witness._arm_in_contact():
            meta["local_teacher_refusal"] = "precontact_release_or_geometry_refused"
            return
        try:
            motion, controls, terminal, _, end = _certify(witness, sample.command, protected)
        except MotionFailure as error:
            meta["local_teacher_refusal"] = str(error)
            return
        sample.local_teacher = dict(
            target_xyz_m=motion.position.tolist(),
            wrist_frame=motion.frame.tolist(),
            speed_m_s=motion.speed,
            settle_ticks=motion.settle,
            certified_actuator_sha256=_digest(np.asarray(controls)),
            certified_terminal_sha256=_digest(terminal),
            certified_measured_end_xyz_m=end,
        )

    def _finish(self, sample, stop, reason):
        sample.label(stop, reason)
        m = sample.meta
        self.risk_counts[m["label"]] += 1
        if m["risk"] == 1:
            if not any(
                p.meta["last_issued_open_tick"] == m["last_issued_open_tick"]
                for p in self.positives
            ):
                self._certify_positive(sample)
                self.positives.append(sample)
        elif m["risk"] == 0 and len(self.clean) < 36:
            self.clean.append(sample)
        elif m["pad_contact"] and m["label"] != "zero_tick_macro" and len(self.touch) < 3:
            self.touch.append(sample)

    def _finish_pending(self, tick, reason):
        for sample in self.pending_risk:
            self._finish(sample, tick, reason)
        self.pending_risk.clear()

    def _send(self, command):
        tick = self.steps
        try:
            return super()._send(command)
        finally:
            if self.steps != tick and self.pending_risk:
                self._label_tick()

    def _label_tick(self):
        audit = self.release_audit
        pads = self.lift_score.pad_support(self.sim)
        opened = min(self.sim.state[-1], self.last_command[-1]) >= MIN_JAW
        live = []
        for item in self.pending_risk:
            for slot, cube in item.required.items():
                if pads[cube]:
                    if opened and item.meta["macro_index"] == self.macros:
                        if cube not in item.own_contacts:
                            item.own_contacts[cube] = self.steps
                            item.contact_pose[cube] = dict(
                                measured_jaw_rad=float(self.sim.state[-1]),
                                issued_jaw_rad=float(self.last_command[-1]),
                                measured_wrist_yaw_deg=_yaw(audit.wrist_frame),
                            )
                    else:
                        item.pad_elsewhere = True
                elif self.sim.cubes[cube] in audit.touched:
                    item.other_contact = True
                item.streak[cube] = (
                    0 if (slot, cube) in audit.pose_supported else item.streak[cube] + 1
                )
                if item.streak[cube] == LOSS_TICKS:
                    item.loss_ticks.setdefault(cube, self.steps - LOSS_TICKS + 1)
            if self.steps - item.meta["tick"] == WINDOW:
                self._finish(item, self.steps, "fixed_window")
            else:
                live.append(item)
        self.pending_risk = live

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            self._finish_pending(self.steps, "episode_end")
            result["low_clearance_risk"] = (
                self.positives,
                self.clean,
                self.touch,
                self.risk_counts,
            )
        return result


def _teacher(root, domain):
    if root is None:
        return {}
    path = root / domain / "paired.json"
    if _digest_file(path) != TEACHER_SHA[domain]:
        raise ValueError("Expected verified original clearance-retreat reports")
    rows = json.loads(path.read_bytes())["cases"]
    return {r["seed"]: r for r in rows if r["intervention"]["status"] == "verified_fresh_resume"}


def _join_teacher(sample, teachers):
    meta = sample.meta
    row = teachers.get(meta["seed"])
    if row is None:
        return None
    before = row["boundary"]
    if before["issue"]["macro_start_tick"] != meta["tick"]:
        return None
    if (
        before["integration_sha256"] != meta["integration_sha256"]
        or before["actuator_sha256"] != meta["actuator_prefix_at_macro_sha256"]
        or before["issue"]["prediction_sha256"] != meta["prediction_sha256"]
        or before["issue"]["query_observation_sha256"] != meta["query_observation_sha256"]
        or not np.array_equal(np.asarray(before["measured_q_rad"], dtype=np.float32), sample.q)
    ):
        raise ValueError("Certified retreat motion does not match exact raw observation boundary")
    if meta["risk"] != 1:
        meta["paired_teacher_filtered_by_risk"] = True
        return None
    motion = row["intervention"]
    meta["teacher_strict_success"] = row["success"]
    return motion


def _match(rows):
    positive, controls, auxiliary = [], [], []
    for key in sorted(rows):
        pos, clean, touch, _ = rows[key]
        positive.extend(pos)
        auxiliary.extend(touch)
        for item in pos:
            m = item.meta
            close = sorted(
                (n for n in clean if n.meta["role"] == m["role"] and n.meta["stage"] == m["stage"]),
                key=lambda n: abs(n.meta["measured_pinch_z_m"] - m["measured_pinch_z_m"]),
            )
            for sample in close[:2]:
                clean.remove(sample)
                controls.append(sample)
        if not pos:
            for role in ROLE:
                sample = next((n for n in clean if n.meta["role"] == role), None)
                if sample is not None:
                    controls.append(sample)
    if len(positive) > MAX_ROWS:
        raise ValueError("Positive observations alone exceed the predeclared output cap")
    return (positive + controls + auxiliary)[:MAX_ROWS]


def _fit(family):
    return (
        int.from_bytes(sha256(f"clearance-risk-v1:{family}".encode()).digest()[:4], "big") % 5 != 0
    )


def _export(output, selected, teachers, receipt):
    rows, values, labels = [], [], []
    for item in selected:
        m = item.meta
        family = m["seed"] % 1_000_000
        m.update(seed_family=family, fit=_fit(family))
        paired = _join_teacher(item, teachers)
        local = item.local_teacher if m["risk"] == 1 else None
        teacher = paired if paired is not None else local
        m["teacher_source"] = (
            "paired_full_rollout" if paired else "local_clone_only" if teacher else "none"
        )
        if teacher is not None:
            m["teacher_motion_receipt"] = teacher
        labels.append(teacher)
        rows.append(m)
        values.append(np.pad(item.proposal, (0, 25 - len(item.proposal))))
    if not rows:
        raise ValueError("No eligible train-only macro observations")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        path = Path(temp)
        np.savez(
            path / "features.npz",
            rgb=np.stack([s.rgb for s in selected]),
            q=np.stack([s.q for s in selected]),
            joint_history=np.stack([s.joint_history for s in selected]),
            motion_history=np.stack([s.motion_history for s in selected]),
            proposal=np.stack(values),
            seed=np.asarray([m["seed_family"] for m in rows], np.int64),
            domain=np.asarray([list(OFFSETS).index(m["domain"]) for m in rows], np.int8),
            role=np.asarray([ROLE[m["role"]] for m in rows], np.int8),
            stage=np.asarray([m["stage"] for m in rows], np.uint8),
            proposal_width=np.asarray([m["proposal_width"] for m in rows], np.int8),
            fit=np.asarray([m["fit"] for m in rows], bool),
            risk=np.asarray([m["risk"] for m in rows], np.int8),
            pad_contact=np.asarray([m["pad_contact"] for m in rows], bool),
            persistent_loss=np.asarray([m["persistent_loss"] for m in rows], bool),
            teacher_valid=np.asarray([t is not None for t in labels], bool),
            teacher_source=np.asarray(
                [
                    ("none", "local_clone_only", "paired_full_rollout").index(m["teacher_source"])
                    for m in rows
                ],
                np.int8,
            ),
            teacher_full_success=np.asarray(
                [int(m.get("teacher_strict_success", -1)) for m in rows], np.int8
            ),
            teacher_position_m=np.asarray(
                [t["target_xyz_m"] if t else [0.0] * 3 for t in labels], np.float32
            ),
            teacher_frame=np.asarray(
                [t["wrist_frame"] if t else np.zeros((3, 3)) for t in labels], np.float32
            ),
            teacher_speed_m_s=np.asarray(
                [t["speed_m_s"] if t else 0.0 for t in labels], np.float32
            ),
            teacher_settle_ticks=np.asarray(
                [t["settle_ticks"] if t else 0 for t in labels], np.int16
            ),
        )
        write_json(path / "rows.json", rows)
        receipt.update(
            rows=len(rows),
            teacher_rows=sum(t is not None for t in labels),
            movement_labels=dict(
                required_risk=1,
                positive_rows=sum(m["risk"] == 1 for m in rows),
                valid_by_source=dict(
                    Counter(m["teacher_source"] for m in rows if m["teacher_source"] != "none")
                ),
                known_full_rollout_filtered_by_risk=sum(
                    m.get("paired_teacher_filtered_by_risk", False) for m in rows
                ),
                clone_refusals=dict(
                    Counter(
                        m["local_teacher_refusal"] for m in rows if "local_teacher_refusal" in m
                    )
                ),
            ),
            label_counts=dict(Counter(m["label"] for m in rows)),
            counts_by_role_group=dict(Counter(f"{m['role']}/{m['fit']}/{m['risk']}" for m in rows)),
            output_sha256={
                name: _digest_file(path / name) for name in ("features.npz", "rows.json")
            },
        )
        write_json(path / "receipt.json", receipt)
        (path / "SHA256SUMS").write_text(
            "".join(
                f"{_digest_file(path / n)}  {n}\n"
                for n in ("features.npz", "rows.json", "receipt.json")
            )
        )
        path.rename(output)


def _select(rows, domain, scope):
    original = [r for r in rows if _understaged(r)]
    remaining = [r for r in rows if not _understaged(r)]
    families = {r["seed"] % 1_000_000 for r in rows}
    prior = {r["seed"] % 1_000_000 for r in original}
    complement = {r["seed"] % 1_000_000 for r in remaining}
    if (
        len(families) != len(rows)
        or len(rows) != EPISODES
        or len(prior) != UNDER_STAGED_FAMILIES[domain]
        or prior & complement
        or prior | complement != families
    ):
        raise ValueError("Frozen complement has duplicate, overlapping or missing seed families")
    selected = {"under-staged": original, "remaining": remaining, "all": rows}[scope]
    return selected, sorted(r["seed"] % 1_000_000 for r in selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--domain", choices=tuple(OFFSETS), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--scope", choices=("under-staged", "remaining", "all"), default="under-staged"
    )
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--device", default="cuda")
    for role in ("carried-yaw", "slot-feasibility", "staged-slots"):
        parser.add_argument(f"--{role}-checkpoint", type=Path)
    args = parser.parse_args()
    paths = {d: args.cohort / d for d in OFFSETS}
    if any(_digest_file(path / "report.json") != REPORT_SHA[d] for d, path in paths.items()):
        parser.error("Expected the sealed train paired96 sources")
    stock = _read_gate_reports(list(paths.values()))[args.domain]
    rows, families = _select(stock["rows"], args.domain, args.scope)
    teacher = _teacher(args.teacher, args.domain)
    receipt = dict(
        schema="native-low-clearance-risk-v1",
        split="train",
        official_score_eligible=False,
        domain=args.domain,
        scope=args.scope,
        source_sha256=_digest_file(Path(__file__)),
        paired_cohort_sha256=REPORT_SHA[args.domain],
        eligible_families=len(rows),
        eligible_family_seeds=families,
        fit_families=sum(_fit(seed) for seed in families),
        validation_families=sum(not _fit(seed) for seed in families),
        maximum_exported_rows=MAX_ROWS,
        teacher_report_sha256=TEACHER_SHA[args.domain] if args.teacher else None,
        horizon_ticks=WINDOW,
        valid_observation_open_age_ticks=[0, SETTLE_WINDOW - 1],
        minimum_open_jaw_rad=MIN_JAW,
        maximum_pinch_height_m=MAX_HEIGHT,
        camera_keys=CAMERA_KEYS,
        joint_history_ages_ticks=HISTORY_AGES,
        role_encoding=ROLE,
    )
    if args.preflight:
        print(json.dumps(receipt, indent=2))
        return
    required = (
        args.output,
        args.bundle,
        args.carried_yaw_checkpoint,
        args.staged_slots_checkpoint,
        args.slot_feasibility_checkpoint,
    )
    if not all(required) or args.output.exists():
        parser.error("Supply exact frozen actor files and an unused output path")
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
    factory = _native_factory(args, stock["actors"])
    data, counts, checked = {}, Counter(), {}
    for row, actual in _native_wave(args, rows, factory, Collector):
        pilot = _verify_native(row, actual, actual["release_yaw"]["reset_sha256"])
        seed = row["seed"]
        data[seed] = actual["low_clearance_risk"]
        counts.update(data[seed][-1])
        checked[seed] = pilot["actuator_sha256"]
    if set(checked) != {r["seed"] for r in rows}:
        raise ValueError("Missing verified source family")
    _export(
        args.output,
        _match(data),
        teacher,
        receipt | dict(raw_labels=dict(counts), verified_actuator_hashes=checked),
    )


if __name__ == "__main__":
    main()
