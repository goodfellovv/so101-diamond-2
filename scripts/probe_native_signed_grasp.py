"""Replay train-only pre_pick_anchors with four signs of the same teacher grip.

The recorded native sign and the teacher's selected sign run identical teacher
logic from the immutable snapshot. This measures conditional reachability.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from evaluate_seating_repair_pilot import _digest
from native_held_release import write_json

from so101_diamond.expert import GRASP_HEIGHT, Expert, ExpertFailure, gripper_frame
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementScore, _staging_disturbed
from so101_diamond.joint_history import HISTORY_AGES
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, STAGED_RELEASE_MIN_JAW_RAD, _LiftScore
from so101_diamond.motion_context import HISTORY_COUNT, HISTORY_WIDTH
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import STATE_SPEC, RecoveryStart, _integration, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

WINDOW = 320
NAMES = ("+x", "-x", "+y", "-y")
AXIS_MATCH = float(np.cos(np.deg2rad(20)))
MIN_UP = 0.96
HIGH_CUBE_M = 0.060


class _Stop(RuntimeError):
    pass


class _Teacher(Expert):
    def __init__(self, sim, cube, slot, protected):
        super().__init__(sim)
        self.target = sim.data.ctrl[sim.actions].copy()
        self.cube, self.slot = cube, slot
        self.placement = _PlacementScore(self, cube, protected)
        self.lift = _LiftScore(sim)
        self.phase = "pick"
        self.pick, self.carry, self.release = None, None, None
        self.missing_pad_ticks = 0

    def _step(self, action):
        if len(self.action_log) >= WINDOW:
            raise _Stop("servo_tick_limit")
        super()._step(action)
        self.lift.observe(self.sim)
        if self.phase == "place" and self.release is None:
            self.missing_pad_ticks += int(self.lift.pad_support(self.sim)[self.cube] != 3)
        self.placement.observe()
        if self.placement.disturbed:
            raise _Stop("prior_staging_disturbed")

    def _evidence(self):
        support = self.lift.pad_support(self.sim)
        cube_position = self.sim.cube_positions[self.cube]
        error = self.sim.goal_rotations[self.slot].inv() * self.sim.cube_rotations[self.cube]
        relative = error.as_matrix()
        return dict(
            tick=len(self.action_log),
            cube_z_m=float(cube_position[2]),
            unique_two_pad=bool(np.array_equal(np.flatnonzero(support == 3), [self.cube])),
            sustained_lift_ticks=int(self.lift.held[self.cube]),
            goal_rotation_error_deg=float(np.rad2deg(error.magnitude())),
            projected_corner_yaw_deg=float(np.rad2deg(np.arctan2(relative[1, 0], relative[0, 0]))),
        )

    def _pose(self, position, rotation, settle=2):
        super()._pose(position, rotation, settle=settle)
        if self.phase == "place" and self.carry is None:
            self.carry = self._evidence()
            if (not self.carry["unique_two_pad"]
                    or self.carry["sustained_lift_ticks"] < LIFT_HOLD_STEPS
                    or self.carry["cube_z_m"] < HIGH_CUBE_M):
                raise _Stop("high_carry_without_sustained_same_cube_hold")

    def _gripper(self, value, settle=3):
        if self.phase == "place" and self.target[-1] < STAGED_RELEASE_MIN_JAW_RAD <= value:
            self.release = self._evidence()
            if not self.release["unique_two_pad"]:
                raise _Stop("opening_without_unique_same_cube_hold")
        super()._gripper(value, settle=settle)

    def place_with(self, position, frame):
        offset, rotation = self._pick(self.cube, position, frame)
        self.pick = self._evidence()
        if (not self.pick["unique_two_pad"]
                or self.pick["sustained_lift_ticks"] < LIFT_HOLD_STEPS):
            raise _Stop("pick_without_sustained_same_cube_hold")
        self.phase = "place"
        self._place_held(self.cube, self.slot, offset, rotation)
        while self.placement.slot != self.slot or self.placement.hold < HOLD_STEPS:
            self._step(self.target)


def _matrix_choices(rotation):
    return [gripper_frame(sign * rotation[:, axis]) for axis in (0, 1) for sign in (1, -1)]


def _nearest_axis(frames, direction):
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("Invalid signed jaw-axis observation")
    horizontal = direction[:2]
    norm = np.linalg.norm(horizontal)
    if norm < 0.90:
        return None
    dots = [frame.as_matrix()[:2, 0] @ horizontal / norm for frame in frames]
    index = int(np.argmax(dots))
    return NAMES[index] if dots[index] >= AXIS_MATCH else None


def _start(sim, row, protected):
    integration = np.asarray(row["integration"], dtype=np.float64)
    joints = np.asarray(row["joint_history"], dtype=np.float32)
    motions = np.asarray(row["motion_prehistory"], dtype=np.float32)
    step, goal_hold = row["step"], row["goal_hold"]
    if (
        integration.shape != (mujoco.mj_stateSize(sim.model, STATE_SPEC),)
        or joints.ndim != 2
        or joints.shape[1] != len(sim.joint_addresses)
        or not 1 <= len(joints) <= max(HISTORY_AGES) + 1
        or motions.shape != (HISTORY_COUNT, HISTORY_WIDTH)
        or not all(np.isfinite(value).all() for value in (integration, joints, motions))
        or type(step) is not int
        or type(goal_hold) is not int
        or not 0 <= goal_hold < HOLD_STEPS
        or not 0 <= step < row["issued_close_tick"] <= row["issued_open_tick"] <= 3600
    ):
        raise ValueError(f"Invalid pre-pick snapshot or causal times for {row['seed']}")
    start = RecoveryStart(
        integration, goal_hold, joints, step, "signed_grasp_probe", len(protected),
        tuple(sorted(protected)), motions,
    )
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, joints[-1]
    ):
        raise RuntimeError(f"Snapshot q or integration did not restore exactly for {row['seed']}")
    return start


def _read(path, limit):
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("split") != "train" or data.get("official_score_eligible") is not False:
        raise ValueError("Expected the training-only native pre-pick audit report")
    rows = data["pre_pick_anchors"]
    seeds = [row["seed"] for row in rows]
    if len(set(seeds)) != len(seeds) or any(
        type(seed) is not int or not 0 <= seed < SPLIT_SIZE for seed in seeds
    ):
        raise ValueError("Anchors must contain distinct training seeds")
    coverage = {domain: 0 for domain in PLACEMENT_DOMAINS}
    selected, skipped = [], []
    for row in sorted(rows, key=lambda value: value["seed"]):
        domain = row["domain"]
        if domain not in coverage or row["group"] not in FACE_NAMES:
            raise ValueError("Invalid native layout domain or face group")
        if row["same_cube_contact_through_release"] is not True:
            skipped.append(dict(seed=row["seed"], reason="native_same_cube_contact_unconfirmed"))
        elif coverage[domain] == limit:
            skipped.append(dict(seed=row["seed"], reason="predeclared_domain_limit"))
        else:
            selected.append(row)
            coverage[domain] += 1
    return selected, skipped, sha256(raw).hexdigest()


def _branch(sim, start, cube, slot, protected, position, frame, trace_path):
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration):
        raise RuntimeError("Signed grasp branch altered initial integration")
    teacher = _Teacher(sim, cube, slot, protected)
    status, detail = "strict_seat", None
    try:
        teacher.place_with(position, frame)
    except ExpertFailure as error:
        status, detail = "expert_failure", str(error)
    except _Stop as stopped:
        status = str(stopped)
    outcome = dict(
        status=status, detail=detail, ticks=len(teacher.action_log), pick=teacher.pick,
        high_carry=teacher.carry, pre_open=teacher.release,
        pick_to_open_missing_pad_ticks=teacher.missing_pad_ticks,
        prior_retained=not teacher.placement.disturbed,
        stable_ticks=teacher.placement.hold, terminal_slot=teacher.placement.slot,
    )
    if status == "strict_seat" and not all((teacher.pick, teacher.carry, teacher.release)):
        raise RuntimeError("Placement scored without its full same-cube evidence")
    actions = np.asarray(teacher.action_log, dtype=np.float32).reshape(-1, len(sim.actions))
    terminal, goal_hold = _integration(sim), sim._hold
    _restore(sim, start)
    for command in actions:
        sim.step(command)
    if not np.array_equal(_integration(sim), terminal) or sim._hold != goal_hold:
        raise RuntimeError("Signed grasp teacher tape did not replay exactly")
    np.savez_compressed(trace_path, actions=actions, terminal=terminal, goal_hold=goal_hold)
    return outcome | dict(tape=trace_path.name, action_sha256=_digest(actions), exact_replay=True)


def _case(sim, row, output):
    seed, cube, slot = (row[key] for key in ("seed", "cube", "slot"))
    protected = {int(key): value for key, value in row["protected"].items()}
    indices = [cube, slot, *protected, *protected.values()]
    if (
        len(protected) not in (2, 3)
        or any(type(value) is not int or not 0 <= value < CUBE_COUNT for value in indices)
        or len(set(protected.values())) != len(protected)
        or cube in protected.values()
        or slot in protected
    ):
        raise ValueError(f"Ambiguous cube or vacant goal identity for {seed}")
    sim.reset(seed, row["group"], domain=row["domain"])
    if sim.layout.arm_profile != row["arm_profile"]:
        raise ValueError(f"Reset arm profile differs for {seed}")
    start = _start(sim, row, protected)
    probe = Expert(sim)
    rotation = sim.cube_rotations[cube].as_matrix()
    body = sim.cubes[cube]
    supported, touched = _cube_contacts(sim)
    report = {key: row[key] for key in (
        "seed", "domain", "group", "arm_profile", "cube", "slot", "protected", "step",
        "issued_close_tick", "issued_open_tick", "native_wrong_yaw_deg",
    )} | dict(integration_sha256=_digest(start.integration))
    if (staged_assignments(probe) != protected
            or _staging_disturbed(probe, protected, supported, touched)):
        return report | {"status": "prior_staging_unconfirmed_at_start"}
    if body not in supported or body in touched or sim.state[-1] < STAGED_RELEASE_MIN_JAW_RAD:
        return report | {"status": "pre_pick_not_clear_and_table_supported"}
    if rotation[2, 2] < MIN_UP or not (np.abs(rotation[2, :2]) < 0.15).all():
        return report | {"status": "target_not_already_blue_up"}
    frames = _matrix_choices(rotation)
    native = _nearest_axis(frames, row["native_grasp_x_world"])
    if native is None:
        return report | {"status": "native_signed_axis_ambiguous"}
    probe.target = sim.data.ctrl[sim.actions].copy()
    position = np.r_[sim.cube_positions[cube, :2], GRASP_HEIGHT]
    default, refusal = None, None
    try:
        position, chosen = probe._pick_frame(cube, slot)
        default = _nearest_axis(frames, chosen.as_matrix()[:, 0])
    except ExpertFailure as error:
        refusal = str(error)
    axes = {}
    for name, frame in zip(NAMES, frames, strict=True):
        path = output / f"{seed}-{name}.npz"
        axes[name] = _branch(sim, start, cube, slot, protected, position, frame, path)
    solved = [key for key, value in axes.items() if value["status"] == "strict_seat"]
    return report | dict(
        status="paired", native_axis=native, teacher_axis=default, teacher_preflight_error=refusal,
        branches=axes, native_axis_strict=native in solved, teacher_axis_strict=default in solved,
        any_axis_strict=bool(solved),
    )


def _domain_stats(cases, domain):
    rows = [row for row in cases if row["domain"] == domain and row["status"] == "paired"]
    return dict(
        paired=len(rows),
        native_axis_strict=sum(row["native_axis_strict"] for row in rows),
        teacher_axis_strict=sum(row["teacher_axis_strict"] for row in rows),
        teacher_gains=sum(row["teacher_axis_strict"] and not row["native_axis_strict"] for row in rows),
        teacher_losses=sum(row["native_axis_strict"] and not row["teacher_axis_strict"] for row in rows),
        any_alternate_gains=sum(row["any_axis_strict"] and not row["native_axis_strict"] for row in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Exact train-only native orientation audit")
    parser.add_argument("output", type=Path, help="New directory for report and actuator tapes")
    parser.add_argument("--cases-per-domain", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    rows, skipped, audit_sha = _read(args.report, args.cases_per_domain)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "result"
        root.mkdir()
        with DiamondSim() as sim:
            limits = sim.limits.copy(), sim.model.actuator_forcerange.copy()
            cases = [_case(sim, row, root) for row in rows]
            if not all(np.array_equal(a, b) for a, b in zip(
                    limits, (sim.limits, sim.model.actuator_forcerange), strict=True)):
                raise RuntimeError("Signed grasp assay changed the original actuator limits")
        domains = {domain: _domain_stats(cases, domain) for domain in PLACEMENT_DOMAINS}
        write_json(root / "report.json", dict(
            split="train", official_score_eligible=False, training_allowed=False,
            primary_comparison="fixed teacher selected axis vs recorded native axis under same teacher",
            window_ticks=WINDOW, native_audit_sha256=audit_sha, rejected_before_replay=skipped,
            by_domain=domains,
            paired_signal_both_domains=all(
                row["teacher_gains"] > 0 and row["teacher_losses"] == 0
                for row in domains.values()
            ),
            cases=cases,
        ))
        root.rename(args.output)


if __name__ == "__main__":
    main()
