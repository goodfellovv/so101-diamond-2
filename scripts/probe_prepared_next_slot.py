"""Compare raw ACT policies on every accepted, independently prepared stage-three fixture."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_midpoint import CADENCE
from native_held_release import _check_policy, _read_start, write_json
from probe_raw_act_seating_repair import run_trial, summarize

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import SPLIT_SIZE, SPLIT_START, _load_act
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, LIFT_Z_M, _validate_staged_policy
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _loose_rejection, _restore
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim

OUTCOME = "expert_prepared_next_slot_validation"
OBJECTIVE = "single_strict_next_stage_from_expert_prepared_scene"
LIMIT = 520
MATCH_KEYS = ("seed", "group", "target_face", "desired_slot", "episode_index")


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
        "blue_up": blue >= 0.96,
        "blue_down": blue <= -0.96,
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


def evaluate(sim, manifest, episodes, actors):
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
        for role, actor in actors.items():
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
                limit=LIMIT,
                target_name="remaining_cube",
            )
        yield saved


def report_group(rows, trials):
    refused = Counter(trial["admission"] for trial in trials if trial["admission"] != "prepared")
    return {
        "preparation": {
            "requested": len(trials),
            "prepared": len(rows),
            "not_prepared": len(trials) - len(rows),
            "refused": dict(refused),
        },
        **summarize(rows),
    }


def report_groups(rows, trials, key):
    return {
        str(value): report_group(
            [row for row in rows if row[key] == value],
            [trial for trial in trials if trial[key] == value],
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
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose an unused report path")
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
            rows.extend(evaluate(sim, manifest, episodes, actors))
    write_json(
        args.report,
        {
            "objective": "prepared_stage_three_raw_act_pair",
            "official_score_eligible": False,
            "split": "validation",
            "explicit_goal_source": "unique_prepared_vacancy_diagnostic_only",
            "checkpoints": {role: str(path.resolve()) for role, path in checkpoints.items()},
            "sources": sources,
            "cadence": CADENCE["primary"],
            "servo_ticks_per_role": LIMIT,
            "required_strict_stable_ticks": HOLD_STEPS,
            "required_two_pad_lift_ticks": LIFT_HOLD_STEPS,
            "required_lift_height_m": LIFT_Z_M,
            "overall": report_group(rows, trials),
            "by_target_slot": report_groups(rows, trials, "desired_slot"),
            "by_target_face": report_groups(rows, trials, "target_face"),
            "by_domain": report_groups(rows, trials, "domain"),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
