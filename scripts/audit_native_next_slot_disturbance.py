"""Audit first protected-neighbor violations on original native next-slot training starts."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from native_held_release import _check_policy, _read_start, write_json
from probe_held_query import CONTROL_RECEIPT_ENCODING, ControlDigest
from probe_raw_act_seating_repair import run_trial

from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE, Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.learning import SPLIT_SIZE, _load_act
from so101_diamond.motion_context import MOTION_HISTORY
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    RecoveryStart,
    _integration,
    _loose_rejection,
    _restore,
    _snapshot,
    _write_snapshot,
)
from so101_diamond.repair_pickup_cue import PICKUP_CLOSED_JAW_RAD
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import ANGLE_TOLERANCE, PLACEMENT_DOMAINS, DiamondSim

OUTCOME = "native_next_slot_prior_disturbance_audit"
CADENCE = 6
MAX_STEPS = 800
MIN_JAW_RAD = 0.28
MIN_PINCH_Z_M = 0.055


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _sources(roots):
    groups, receipts, identities = defaultdict(list), [], set()
    for root in roots:
        path = (root / "generation.json").resolve()
        payload = path.read_bytes()
        data = json.loads(payload)
        if (
            data["outcome"] != "native_next_slot"
            or data["split"] != "train"
            or data["official_score_eligible"] is not False
        ):
            raise ValueError(f"Expected original native next-slot training roots in {path}")
        accepted = [
            trial | attempt
            for trial in data["trials"]
            for attempt in trial["attempts"]
            if attempt.get("admission") == "accepted"
        ]
        episodes = data["episodes"]
        indices = list(range(len(episodes)))
        if (
            [row["episode_index"] for row in episodes] != indices
            or [trial["episode_index"] for trial in accepted] != indices
            or data["accepted_episodes"] != len(episodes)
        ):
            raise ValueError(f"Native episode and receipt ordering differ in {path}")
        for row, trial in zip(episodes, accepted, strict=True):
            if row["variant"] is not None:
                continue
            seed, count, domain = row["seed"], row["staged_cubes"], row["domain"]
            if (
                row["event"] != "native_next_slot"
                or not 0 <= seed < SPLIT_SIZE
                or seed != row["source_seed"]
                or seed != trial["seed"]
                or count not in (1, 2, 3)
                or count != trial["staged_cubes"]
                or domain not in PLACEMENT_DOMAINS
                or domain != trial["domain"]
                or row["native_opening_tick"] != trial["opening_tick"]
                or not row["native_frame_tick"] == row["prefix_steps"] == trial["tick"]
                or trial["variant"] is not None
                or trial["variant_index"] != 0
                or trial["outcome"] != "repaired"
                or trial["prior_staging_retained"] is not True
            ):
                raise ValueError(f"Invalid original train receipt in {path}, seed {seed}")
            key = (count, domain, seed)
            if key in identities:
                raise ValueError(f"Repeated original stage/scene in {path}, seed {seed}")
            identities.add(key)
            groups[count, domain].append((path, row, trial))
        receipts.append({"manifest": str(path), "sha256": sha256(payload).hexdigest()})
    return groups, receipts


def _select(groups, per_stratum, selection_seed, *, stages=(1, 2, 3)):
    strata = [(count, domain) for count in stages for domain in PLACEMENT_DOMAINS]
    rng = np.random.default_rng(selection_seed)
    ordered = {}
    for key in strata:
        rows = sorted(groups[key], key=lambda item: item[1]["seed"])
        ordered[key] = [rows[index] for index in rng.permutation(len(rows))]
    assignments = {}

    def assign(key, seen):
        for entry in ordered[key]:
            seed = entry[1]["seed"]
            if seed in seen:
                continue
            seen.add(seed)
            previous = assignments.get(seed)
            if previous is None or assign(previous[0], seen):
                assignments[seed] = key, entry
                return True
        return False

    for key in sorted(strata, key=lambda key: len(ordered[key])):
        for _ in range(per_stratum):
            if not assign(key, set()):
                raise ValueError("Cannot balance distinct native families across all six strata")
    return [entry for key in strata for assigned, entry in assignments.values() if assigned == key]


def _origin(sim, path, row, trial):
    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    start = _read_start(sim, path, row)
    _restore(sim, start)
    protected = {int(slot): cube for slot, cube in trial["protected_staged"].items()}
    observation = sim.observe()
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    source = trial["frame_receipt"]
    if (
        len(protected) != row["staged_cubes"]
        or len(set(protected.values())) != len(protected)
        or sorted(protected) != row["occupied_slots"]
        or staged_assignments(Expert(sim)) != protected
        or _loose_rejection(sim) is not None
        or not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(observation[STATE], start.joint_history[-1])
        or start.joint_history[-1].tolist() != source["q_rad"]
        or _digest(rgb) != source["rgb_sha256"]
    ):
        raise ValueError(f"Source frame or original staged map differs for seed {row['seed']}")
    return start, protected, rgb


def _violation(sim, probe, occupied):
    supported, touched = _cube_contacts(sim)
    components = []
    for slot, cube in sorted(occupied.items()):
        body = sim.cubes[cube]
        xy = float(np.linalg.norm(sim.cube_positions[cube, :2] - probe._staging_xy(slot)))
        height = float(abs(sim.cube_positions[cube, 2] - HALF_CUBE))
        rotation = float((sim.goal_rotations[slot].inv() * sim.cube_rotations[cube]).magnitude())
        dof = int(sim.cube_joints[cube].dofadr[0])
        velocity = sim.data.qvel[dof : dof + 6]
        linear, angular = float(np.linalg.norm(velocity[:3])), float(np.linalg.norm(velocity[3:]))
        flags = dict(
            no_table_support=body not in supported,
            non_table_contact=body in touched,
            xy_tolerance=xy > STAGING_XY_TOLERANCE,
            height_tolerance=height > STAGING_Z_TOLERANCE,
            rotation_tolerance=rotation > 1.5 * ANGLE_TOLERANCE,
            linear_speed=linear > 0.01,
            angular_speed=angular > 0.25,
        )
        if any(flags.values()):
            components.append(
                dict(
                    slot=slot,
                    cube=cube,
                    reasons=[key for key, value in flags.items() if value],
                    xy_error_mm=xy * 1000,
                    height_error_mm=height * 1000,
                    rotation_error_deg=float(np.rad2deg(rotation)),
                    linear_m_s=linear,
                    angular_rad_s=angular,
                )
            )
    if not components:
        raise RuntimeError("Prior disturbance scorer did not identify any failing component")
    return components


@dataclass(frozen=True)
class Query:
    start: RecoveryStart
    rgb: np.ndarray
    tick: int
    receipt: dict


class _Watch:
    def __init__(self, start, occupied, initial_rgb):
        self.start = start
        self.occupied = occupied
        self.initial_rgb = _digest(initial_rgb)
        self.initial = self.latest = None
        self.event = self.terminal = self.goal_hold = None
        self.controls = ControlDigest()
        self.actions = []
        self.denied = Counter()

    def _query(self, rollout, observation, rgb):
        sim = rollout.sim
        motion = rollout.motion_history.observe()
        measured = rollout.history.samples()
        if (
            not np.array_equal(observation[STATE], measured[-1])
            or not np.array_equal(observation[STATE], sim.state)
            or not np.array_equal(observation[JOINT_HISTORY], rollout.history.observation())
            or not np.array_equal(observation[MOTION_HISTORY], motion)
            or not np.array_equal(rollout.last_command, sim.data.ctrl[sim.actions])
        ):
            raise RuntimeError("Regular Q query does not match live measured and issued inputs")
        start = _snapshot(
            sim,
            rollout.history,
            self.start.step + rollout.steps,
            OUTCOME,
            len(self.occupied),
            occupied_slots=tuple(sorted(self.occupied)),
            motion_prehistory=motion,
        )
        return Query(
            start,
            rgb,
            rollout.steps,
            dict(
                tick=rollout.steps,
                absolute_native_tick=start.step,
                query=rollout.queries + 1,
                rgb_sha256=_digest(rgb),
                q_rad=measured[-1].tolist(),
                q_sha256=_digest(measured[-1]),
                joint_history_sha256=_digest(measured),
                motion_prehistory_sha256=_digest(motion),
                integration_sha256=_digest(start.integration),
                issued_target=rollout.last_command.tolist(),
                controller_target=rollout.controller.target.tolist(),
            ),
        )

    def before_query(self, rollout, observation):
        if self.event is not None:
            return "first_prior_violation_observed"
        sim = rollout.sim
        if self.initial is None:
            rgb = np.stack([observation[key] for key in CAMERA_KEYS])
            self.initial = self._query(rollout, observation, rgb)
        if rollout.steps == 0:
            return None
        if rollout.first_new_hold_tick is not None:
            self.denied["already_advanced"] += 1
        elif sim.state[-1] < MIN_JAW_RAD or sim.data.site("pinch").xpos[2] < MIN_PINCH_Z_M:
            self.denied["not_open_clear"] += 1
        elif reason := _loose_rejection(sim):
            self.denied[reason] += 1
        elif staged_assignments(rollout.scores[0].probe) != self.occupied:
            self.denied["original_mapping_changed"] += 1
        else:
            rgb = np.stack([observation[key] for key in CAMERA_KEYS])
            if (
                _digest(rgb) == self.initial_rgb
                and np.array_equal(observation[STATE], self.start.joint_history[-1])
                and np.array_equal(observation[MOTION_HISTORY], self.start.motion_prehistory)
                and _digest(rollout.history.samples())
                == self.initial.receipt["joint_history_sha256"]
            ):
                self.denied["identical_to_initial_observation"] += 1
            else:
                self.latest = self._query(rollout, observation, rgb)
        return None

    def observe(self, rollout):
        self.controls.observe(rollout)
        self.actions.append(np.asarray(rollout.last_command, dtype="<f8").copy())
        if self.event is None and rollout.disturb_tick == rollout.steps:
            sim = rollout.sim
            self.terminal, self.goal_hold = _integration(sim), sim._hold
            self.event = dict(
                tick=rollout.steps,
                query=rollout.queries,
                jaw_rad=float(sim.state[-1]),
                issued_target=rollout.last_command.tolist(),
                components=_violation(sim, rollout.scores[0].probe, self.occupied),
                integration_sha256=_digest(self.terminal),
            )

    def verify(self, sim, from_query):
        if self.event is None:
            return None, None
        through = self.event["tick"]
        tape = np.stack(self.actions[from_query.tick : through])
        _restore(sim, from_query.start)
        for action in tape:
            sim.step(action)
        if not np.array_equal(_integration(sim), self.terminal) or sim._hold != self.goal_hold:
            raise RuntimeError("Q witness controls did not replay to the first violation")
        return tape, dict(ticks=len(tape), servo_targets_sha256=_digest(tape))


def _capture(sim, path, row, trial, actor, output, index):
    start, occupied, rgb = _origin(sim, path, row, trial)
    watch = _Watch(start, occupied, rgb)
    loose = tuple(sorted(set(range(CUBE_COUNT)).difference(occupied.values())))
    result = run_trial(
        sim,
        row,
        start,
        rgb,
        loose,
        None,
        occupied,
        actor,
        CADENCE,
        explicit=False,
        limit=MAX_STEPS,
        target_name="loose_cube",
        step_observer=watch.observe,
        stop_before_query=watch.before_query,
    )
    event, candidate = watch.event, watch.latest
    archived = None
    witness = None
    if event is not None:
        close = result["first_measured_close_tick"]
        tick = event["tick"]
        event["relative_to_first_close"] = (
            "before_any_measured_close"
            if close is None
            else "before"
            if tick < close
            else "after"
            if tick > close
            else "at"
        )
        hold = result["first_strict_intended_slot_hold_tick"]
        event["before_first_new_seat"] = hold is None or tick < hold
        if not event["before_first_new_seat"]:
            candidate = None
        witness_query = candidate or watch.initial
        tape, witness = watch.verify(sim, witness_query)
        witness.update(start_tick=witness_query.tick, violation_tick=tick)
        if candidate is not None and output is not None:
            snapshot = _write_snapshot(output, index, candidate.start)
            path_out = f"witnesses/episode-{index:06d}.npz"
            (output / path_out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output / path_out,
                actions=tape,
                terminal=watch.terminal,
                terminal_goal_hold=watch.goal_hold,
                rgb=candidate.rgb,
            )
            archived = dict(snapshot=snapshot, witness=path_out)
    if event is None:
        candidate = None
    return dict(
        **{
            key: row[key]
            for key in (
                "seed",
                "domain",
                "group",
                "arm_profile",
                "staged_cubes",
                "desired_slot",
                "native_opening_tick",
                "native_frame_tick",
                "prefix_steps",
            )
        },
        source_manifest=str(path),
        source_episode_index=row["episode_index"],
        source_snapshot=row["snapshot"],
        protected_staged=occupied,
        q=result | watch.controls.receipt(result),
        first_prior_violation=event,
        first_query=watch.initial.receipt,
        last_clean_regular_query=(watch.latest.receipt if watch.latest is not None else None),
        has_genuine_later_predisturbance_query=candidate is not None,
        witness=witness,
        archived=archived,
        rejected_queries=dict(watch.denied),
    )


def audit(args, actor, root=None):
    groups, sources = _sources(args.sources)
    selected = _select(groups, args.per_stratum, args.selection_seed)
    with DiamondSim() as sim:
        rows = [
            _capture(sim, path, row, trial, actor, root, index)
            for index, (path, row, trial) in enumerate(selected)
        ]
    counts = {}
    for count, domain in sorted(groups):
        subset = [r for r in rows if r["staged_cubes"] == count and r["domain"] == domain]
        counts[f"{count}/{domain}"] = dict(
            originals_available=len(groups[count, domain]),
            examined=len(subset),
            first_violations=sum(row["first_prior_violation"] is not None for row in subset),
            genuine_later_eligible=sum(
                row["has_genuine_later_predisturbance_query"] for row in subset
            ),
            relative_to_close=dict(
                Counter(
                    row["first_prior_violation"]["relative_to_first_close"]
                    for row in subset
                    if row["first_prior_violation"] is not None
                )
            ),
        )
    return dict(
        outcome=OUTCOME,
        split="train",
        official_score_eligible=False,
        audit_only=True,
        q_checkpoint=str(args.q.resolve()),
        cadence=CADENCE,
        max_steps=MAX_STEPS,
        selection_seed=args.selection_seed,
        originals_per_stratum=args.per_stratum,
        measured_close_jaw_rad=PICKUP_CLOSED_JAW_RAD,
        query_clearance={"jaw_rad": MIN_JAW_RAD, "pinch_z_m": MIN_PINCH_Z_M},
        control_receipt_encoding=CONTROL_RECEIPT_ENCODING,
        sources=sources,
        by_stratum=counts,
        candidate_root=str(args.save_candidates.resolve()) if root is not None else None,
        candidate_snapshots=sum(row["archived"] is not None for row in rows),
        rows=rows,
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save-candidates", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--per-stratum", type=int, default=8)
    parser.add_argument("--selection-seed", type=int, default=2026)
    args = parser.parse_args()
    if (
        args.per_stratum < 1
        or args.selection_seed < 0
        or args.report.exists()
        or (args.save_candidates is not None and args.save_candidates.exists())
    ):
        parser.error("Use new output paths, a positive count, and a nonnegative selection seed")
    actor = _load_act(str(args.q), args.device)[:2]
    _check_policy(actor[0], CADENCE)
    if getattr(actor[0].config, "use_desired_staging_slot", False):
        parser.error("The audit requires unconditioned native Q")
    with torch.inference_mode():
        if args.save_candidates is None:
            report = audit(args, actor)
        else:
            output = args.save_candidates.absolute()
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".native-predisturbance-", dir=output.parent) as temp:
                root = Path(temp) / "candidates"
                root.mkdir()
                report = audit(args, actor, root)
                root.rename(output)
    write_json(args.report, report)


if __name__ == "__main__":
    main()
