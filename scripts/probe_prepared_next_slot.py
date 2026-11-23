"""Compare raw ACT policies on every accepted, independently prepared stage-three fixture."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_midpoint import CADENCE
from native_held_release import _check_policy, _held_geometry, _read_start, write_json
from probe_raw_act_seating_repair import run_trial, summarize

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.joint_history import JOINT_HISTORY
from so101_diamond.learning import SPLIT_SIZE, SPLIT_START, _load_act
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, LIFT_Z_M, _validate_staged_policy
from so101_diamond.motion_context import MOTION_HISTORY
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _loose_rejection, _restore, _snapshot
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

OUTCOME = "expert_prepared_next_slot_validation"
OBJECTIVE = "single_strict_next_stage_from_expert_prepared_scene"
LIMIT = 520
MAX_LIMIT = 800
HELD_PLACEMENT_LIMIT = 200
BLUE_UP_MIN = 0.96
MATCH_KEYS = ("seed", "group", "target_face", "desired_slot", "episode_index")
TURN_EVENTS = (
    "blue_up",
    "held_blue_up",
    "sustained_held_blue_up",
    "free_table_blue_up",
    "sustained_free_table_blue_up",
)


def read_cohort(manifest, seen):
    data = json.loads(manifest.read_text())
    if (
        data.get("outcome") != OUTCOME
        or data.get("objective") != OBJECTIVE
        or data.get("split") != "validation"
        or data.get("fixtures_only") is not True
        or data.get("expert_selects_fixtures") is not False
        or data.get("domain") not in PLACEMENT_DOMAINS
    ):
        raise ValueError(f"Expected independently prepared validation fixtures in {manifest}")
    domain, episodes = data["domain"], data["episodes"]
    trials = [trial | {"domain": domain} for trial in data["trials"]]
    accepted = [trial for trial in trials if trial["admission"] == "prepared"]
    refused = Counter(trial["admission"] for trial in trials if trial["admission"] != "prepared")
    if (
        not len(trials) == data["requested_fixtures"] == data["requested_episodes"]
        or not len(accepted)
        == len(episodes)
        == data["prepared_fixtures"]
        == data["accepted_episodes"]
        or data["shortfall"] != len(trials) - len(episodes)
        or dict(refused) != data["setup_refusals"]
    ):
        raise ValueError(f"Prepared fixtures and preparation accounting disagree in {manifest}")
    seeds = {trial["seed"] for trial in trials}
    base = SPLIT_START["validation"]
    if (
        len(seeds) != len(trials)
        or seen & seeds
        or not all(type(seed) is int and base <= seed < base + SPLIT_SIZE for seed in seeds)
        or any(
            trial["group"] != trial["target_face"]
            or trial["target_face"] not in FACE_NAMES
            or trial["desired_slot"] not in range(CUBE_COUNT)
            for trial in trials
        )
    ):
        raise ValueError(f"Invalid or overlapping prepared validation seed coverage in {manifest}")
    for index, (row, trial) in enumerate(zip(episodes, accepted, strict=True)):
        if (
            row["episode_index"] != index
            or row["domain"] != domain
            or row["event"] != OUTCOME
            or any(row[key] != trial[key] for key in MATCH_KEYS)
        ):
            raise ValueError(
                f"Accepted snapshot does not match preparation trial {index} in {manifest}"
            )
    seen.update(seeds)
    return episodes, trials


def restore_prepared(sim, manifest, row):
    start = _read_start(sim, manifest, row)
    sim.layout = SimpleNamespace(**{key: row[key] for key in ("domain", "group", "arm_profile")})
    _restore(sim, start)
    q = start.joint_history[-1]
    if (
        not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(sim.state, q)
        or sim._hold != start.goal_hold
        or q.tolist() != row["frame_receipt"]["q_rad"]
    ):
        raise ValueError(f"Prepared snapshot differs after restore for seed {row['seed']}")
    occupied = {int(slot): cube for slot, cube in row["occupied"].items()}
    slot, cube = row["desired_slot"], row["target_cube"]
    if (
        start.staged_count != CUBE_COUNT - 1
        or tuple(sorted(occupied)) != start.occupied_slots
        or set(range(CUBE_COUNT)).difference(occupied) != {slot}
        or set(range(CUBE_COUNT)).difference(occupied.values()) != {cube}
        or len(occupied) != CUBE_COUNT - 1
    ):
        raise ValueError(
            f"Expected exactly one prepared vacancy and one loose body at seed {row['seed']}"
        )
    probe = Expert(sim)
    blue = sim.cube_rotations.as_matrix()[cube, 2, 2]
    face_matches = {
        "blue_up": blue >= BLUE_UP_MIN,
        "blue_down": blue <= -BLUE_UP_MIN,
        "blue_side": abs(blue) <= 0.15,
    }
    if (
        not face_matches[row["target_face"]]
        or staged_assignments(probe) != occupied
        or _loose_rejection(sim) is not None
        or _staging_disturbed(probe, occupied, *_cube_contacts(sim))
    ):
        raise ValueError(f"Restored stage-three physical labels differ at seed {row['seed']}")
    observation = sim.observe()
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (len(CAMERA_KEYS), sim.image_size, sim.image_size, 3)
        or sha256(rgb.tobytes()).hexdigest() != row["frame_receipt"]["rgb_sha256"]
        or not np.array_equal(observation[STATE], q)
        or not np.array_equal(_integration(sim), start.integration)
    ):
        raise ValueError(f"Prepared RGB or q receipt differs at seed {row['seed']}")
    return start, rgb, occupied, cube, slot


class _TurnProgress:
    def __init__(self, cube):
        self.cube = cube
        self.first = dict.fromkeys(TURN_EVENTS)
        self.after_lift = dict.fromkeys(TURN_EVENTS)
        self.held = self.table = 0
        self.longest_table = 0

    def observe(self, rollout):
        sim = rollout.sim
        body = sim.cubes[self.cube]
        blue_up = sim.data.xmat[body, 8] >= BLUE_UP_MIN
        if not blue_up:
            self.held = self.table = 0
            return
        supported, touched = _cube_contacts(sim)
        on_table = body in supported and body not in touched
        held = body not in supported and rollout.lift_score.pad_support(sim)[self.cube] == 3
        self.held = self.held + 1 if held else 0
        self.table = self.table + 1 if on_table else 0
        self.longest_table = max(self.longest_table, self.table)
        qualifying = (True, held, self.held >= LIFT_HOLD_STEPS, on_table, self.table >= HOLD_STEPS)
        for name, reached in zip(TURN_EVENTS, qualifying, strict=True):
            if reached:
                if self.first[name] is None:
                    self.first[name] = rollout.steps
                if self.after_lift[name] is None and rollout.target_lift_tick is not None:
                    self.after_lift[name] = rollout.steps - rollout.target_lift_tick

    def report(self):
        return {
            "first_ticks": self.first,
            "first_ticks_after_target_lift": self.after_lift,
            "longest_blue_up_free_table_ticks": self.longest_table,
        }


class _ControlDigest:
    def __init__(self):
        self.digest = sha256()
        self.ticks = 0

    def observe(self, rollout):
        self.digest.update(np.asarray(rollout.last_command, dtype="<f8").tobytes())
        self.ticks += 1

    def receipt(self, result):
        if self.ticks != result["ticks"]:
            raise RuntimeError("Control receipt does not cover every executed servo tick")
        return {"servo_targets_sha256": self.digest.hexdigest(), "servo_target_ticks": self.ticks}


class _HeldCapture:
    def __init__(self, cube, occupied):
        self.cube = cube
        self.occupied = occupied
        self.streak = 0
        self.first_qualified_tick = None
        self.frame = None
        self.receipt = None
        self.controls = _ControlDigest()

    def observe(self, rollout):
        self.controls.observe(rollout)
        sim = rollout.sim
        body = sim.cubes[self.cube]
        qualified = (
            rollout.disturb_tick is None
            and rollout.lift_score.held[self.cube] > 0
            and sim.data.xmat[body, 8] >= BLUE_UP_MIN
        )
        self.streak = self.streak + 1 if qualified else 0
        if self.streak >= LIFT_HOLD_STEPS and self.first_qualified_tick is None:
            self.first_qualified_tick = rollout.steps

    def before_query(self, rollout, observation):
        if rollout.disturb_tick is not None:
            return "held_search_prior_disturbed"
        if rollout.first_strict_hold_tick is not None:
            return "held_search_already_placed"
        if self.streak < LIFT_HOLD_STEPS:
            return None
        sim = rollout.sim
        if (
            np.flatnonzero(rollout.lift_score.pad_support(sim) == 3).tolist() != [self.cube]
            or _held_geometry(sim, rollout.scores[0].probe, self.cube) != self.occupied
        ):
            return None
        if self.frame is not None:
            raise RuntimeError("Held continuation can capture only the first eligible query")
        motions = rollout.motion_history.observe()
        if (
            not np.array_equal(rollout.last_command, sim.data.ctrl[sim.actions])
            or not np.array_equal(observation[STATE], sim.state)
            or not np.array_equal(observation[STATE], rollout.history.samples()[-1])
            or not np.array_equal(observation[JOINT_HISTORY], rollout.history.observation())
            or not np.array_equal(observation[MOTION_HISTORY], motions)
        ):
            raise ValueError(
                "Held query inputs differ from the live measured and executed histories"
            )
        start = _snapshot(
            sim,
            rollout.history,
            rollout.steps,
            "prepared_validation_held_continuation",
            len(self.occupied),
            occupied_slots=tuple(sorted(self.occupied)),
            motion_prehistory=motions,
        )
        rgb = np.stack([observation[key] for key in CAMERA_KEYS])
        self.frame = (start, rgb)
        self.receipt = {
            "capture_tick": rollout.steps,
            "query_index": rollout.queries + 1,
            "integration_sha256": sha256(start.integration.tobytes()).hexdigest(),
            "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
            "q_rad": start.joint_history[-1].tolist(),
            "joint_history_sha256": sha256(start.joint_history.tobytes()).hexdigest(),
            "motion_prehistory_sha256": sha256(motions.tobytes()).hexdigest(),
            "last_actuator_target": rollout.last_command.tolist(),
        }
        return "held_captured_before_query"

    def admission(self, prefix):
        if self.frame is not None:
            return "admitted"
        if prefix["prior_staging_disturbed_tick"] is not None:
            return "prior_staging_disturbed"
        if prefix["first_strict_intended_slot_hold_tick"] is not None:
            return "already_placed_before_capture"
        if self.first_qualified_tick is not None:
            return "qualified_hold_not_live_at_query"
        if prefix["remaining_cube_lift_tick"] is None:
            return "remaining_cube_not_lifted"
        return "no_qualified_blue_up_hold"


def held_pair(sim, row, start, rgb, occupied, cube, slot, actors, limit):
    capture = _HeldCapture(cube, occupied)
    prefix = run_trial(
        sim,
        row,
        start,
        rgb,
        cube,
        slot,
        occupied,
        actors["q"],
        CADENCE["primary"],
        explicit=False,
        limit=limit,
        target_name="remaining_cube",
        step_observer=capture.observe,
        stop_before_query=capture.before_query,
    )
    result = {
        "held_admission": capture.admission(prefix),
        "q_prefix": prefix
        | capture.controls.receipt(prefix)
        | {
            "first_qualified_held_tick": capture.first_qualified_tick,
        },
    }
    if capture.frame is None:
        return result
    result["held_receipt"] = capture.receipt
    held, held_rgb = capture.frame
    for role, actor in actors.items():
        controls = _ControlDigest()
        placed = run_trial(
            sim,
            row,
            held,
            held_rgb,
            cube,
            slot,
            occupied,
            actor,
            CADENCE["primary"],
            explicit=role == "explicit",
            limit=HELD_PLACEMENT_LIMIT,
            target_name="remaining_cube",
            step_observer=controls.observe,
        )
        result[role] = placed | controls.receipt(placed)
    return result


def evaluate(sim, manifest, episodes, actors, limit=LIMIT, *, held_continuation=False):
    for row in episodes:
        start, rgb, occupied, cube, slot = restore_prepared(sim, manifest, row)
        saved = {
            key: row[key]
            for key in (
                "seed",
                "domain",
                "group",
                "arm_profile",
                "target_face",
                "desired_slot",
                "target_cube",
            )
        }
        saved.update(
            manifest=str(manifest),
            prefix_steps=start.step,
            protected_staged=occupied,
            frame_receipt=row["frame_receipt"],
            expert_assay_succeeded=row.get("expert_assay", {}).get("succeeded"),
        )
        if held_continuation:
            yield saved | held_pair(sim, row, start, rgb, occupied, cube, slot, actors, limit)
            continue
        for role, actor in actors.items():
            progress = _TurnProgress(cube)
            saved[role] = run_trial(
                sim,
                row,
                start,
                rgb,
                cube,
                slot,
                occupied,
                actor,
                CADENCE["primary"],
                explicit=role == "explicit",
                limit=limit,
                target_name="remaining_cube",
                step_observer=progress.observe,
            )
            saved[role]["turning_progress"] = progress.report()
        yield saved


def turn_counts(rows, role):
    progress = [row[role]["turning_progress"] for row in rows]
    return {
        "observed": {
            name: sum(p["first_ticks"][name] is not None for p in progress) for name in TURN_EVENTS
        },
        "observed_after_target_lift": {
            name: sum(p["first_ticks_after_target_lift"][name] is not None for p in progress)
            for name in TURN_EVENTS
        },
        "by_tick_520_of_this_run": {
            name: sum(
                p["first_ticks"][name] is not None and p["first_ticks"][name] <= LIMIT
                for p in progress
            )
            for name in TURN_EVENTS
        },
    }


def report_group(rows, trials, *, held_continuation=False):
    refused = Counter(trial["admission"] for trial in trials if trial["admission"] != "prepared")
    report = {
        "preparation": {
            "requested": len(trials),
            "prepared": len(rows),
            "not_prepared": len(trials) - len(rows),
            "refused": dict(refused),
        },
    }
    if not held_continuation:
        return report | {
            "turning_progress": {role: turn_counts(rows, role) for role in ("q", "explicit")},
            **summarize(rows),
        }
    admitted = [row for row in rows if row["held_admission"] == "admitted"]
    paired = summarize(admitted)
    return report | {
        "held_admission": dict(Counter(row["held_admission"] for row in rows)),
        "paired_trials": len(admitted),
        "strict_intended_slot_hold": paired["strict_intended_slot_hold"],
        "prior_staging_retained_to_horizon": paired["prior_staging_retained_to_horizon"],
    }


def report_groups(rows, trials, key, *, held_continuation=False):
    return {
        str(value): report_group(
            [row for row in rows if row[key] == value],
            [trial for trial in trials if trial[key] == value],
            held_continuation=held_continuation,
        )
        for value in sorted({trial[key] for trial in trials})
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True, metavar="ROOT")
    parser.add_argument("--q", type=Path, required=True)
    parser.add_argument("--explicit", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", choices=("next-slot", "held-continuation"), default="next-slot")
    parser.add_argument("--max-steps", type=int, help="Servo cap (next-slot 520, held search 800)")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
    held_continuation = args.task == "held-continuation"
    limit = MAX_LIMIT if held_continuation else LIMIT
    if args.max_steps is not None:
        limit = args.max_steps
    if not 1 <= limit <= MAX_LIMIT:
        parser.error("Servo cap must be between 1 and 800")
    checkpoints = {"q": args.q, "explicit": args.explicit}
    actors = {role: _load_act(str(path), args.device)[:2] for role, path in checkpoints.items()}
    for role, (policy, _) in actors.items():
        _check_policy(policy, CADENCE["primary"])
        if getattr(policy.config, "use_desired_staging_slot", False) != (role == "explicit"):
            parser.error(f"{role} checkpoint has incompatible desired-slot conditioning")
    _validate_staged_policy(actors["q"][0], actors["explicit"][0], label="explicit")

    seen, sources, rows, trials = set(), [], [], []
    with DiamondSim() as sim, torch.inference_mode():
        for root in args.fixtures:
            manifest = (root / "generation.json").resolve()
            episodes, requested = read_cohort(manifest, seen)
            sources.append(str(manifest))
            trials.extend(requested)
            rows.extend(
                evaluate(
                    sim,
                    manifest,
                    episodes,
                    actors,
                    limit,
                    held_continuation=held_continuation,
                )
            )
    scope = (
        {
            "q_search_servo_cap": limit,
            "control_receipt_encoding": "row_major_little_endian_float64_actuator_targets",
        }
        if held_continuation
        else {}
    )
    write_json(
        args.report,
        {
            "objective": "prepared_stage_three_held_continuation_pair"
            if held_continuation
            else "prepared_stage_three_raw_act_pair",
            "official_score_eligible": False,
            "split": "validation",
            "explicit_goal_source": "unique_prepared_vacancy_diagnostic_only",
            "checkpoints": {role: str(path.resolve()) for role, path in checkpoints.items()},
            "sources": sources,
            "cadence": CADENCE["primary"],
            "servo_ticks_per_role": HELD_PLACEMENT_LIMIT if held_continuation else limit,
            **scope,
            "required_strict_stable_ticks": HOLD_STEPS,
            "blue_up_normal_min": BLUE_UP_MIN,
            "required_blue_up_free_table_ticks": HOLD_STEPS,
            "required_two_pad_lift_ticks": LIFT_HOLD_STEPS,
            "required_lift_height_m": LIFT_Z_M,
            "overall": report_group(rows, trials, held_continuation=held_continuation),
            "by_target_slot": report_groups(
                rows, trials, "desired_slot", held_continuation=held_continuation
            ),
            "by_target_face": report_groups(
                rows, trials, "target_face", held_continuation=held_continuation
            ),
            "by_domain": report_groups(rows, trials, "domain", held_continuation=held_continuation),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
