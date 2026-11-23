"""Label every vacant slot by replaying a fixed RGB+joint actor on exact held starts."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_first_held_command import fixture_rows
from collect_native_midpoint import CADENCE
from held_carried_goal_yaw import (
    HELD_CONFIDENCE,
    MIN_UP_ALIGNMENT,
    ORIENTATION_CONFIDENCE,
    STAGING_RADIUS_M,
    FrozenGoalYaw,
    load_estimator,
)
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json
from probe_explicit_held_slot import _rollout

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import MAX_STEPS
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.sim import HOLD_STEPS, IMAGE_SIZE, PLACEMENT_DOMAINS, DiamondSim

MAX_FIXTURES = 64


def _source_fixtures(corpus: Path, limit: int, validation_fixtures=None):
    report = json.loads(corpus.read_text())
    if (
        report.get("split") != "train"
        or report.get("objective") != "held_multitarget_placement"
        or report.get("prefix_source") != "native_act"
    ):
        raise ValueError("Expected the native train goal corpus manifest")
    wanted = {}
    train_seeds = seeds("train", 0, SPLIT_SIZE)
    for row in (*report["episodes"], *report["rejections"]):
        seed = row["source_seed"]
        domain = row["domain"]
        if (
            type(seed) is not int
            or seed != row["seed"]
            or seed not in train_seeds
            or domain not in PLACEMENT_DOMAINS
        ):
            raise ValueError("Invalid native training source identity")
        key = domain, seed
        source = Path(row["source_manifest"]).resolve(), row["source_snapshot"]
        if wanted.setdefault(key, source) != source:
            raise ValueError(f"Conflicting native snapshots for {key}")
    if (
        not wanted
        or len(wanted) != report["source_fixtures"]
        or len({seed for _, seed in wanted}) != len(wanted)
    ):
        raise ValueError("The goal corpus must identify every distinct train fixture")
    if validation_fixtures:
        cases = list(
            fixture_rows(
                validation_fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), True
            )
        )
        identities = [row["seed"] for _, row in cases]
        if (
            not cases
            or len(set(identities)) != len(cases)
            or any(row["domain"] not in PLACEMENT_DOMAINS for _, row in cases)
            or set(identities).intersection(seed for _, seed in wanted)
        ):
            raise ValueError("Expected distinct validation fixtures disjoint from the train corpus")
        return cases[:limit]

    origins = list(dict.fromkeys(manifest for manifest, _ in wanted.values()))
    originals = {
        (row["domain"], row["seed"]): (manifest, row)
        for manifest, row in fixture_rows(origins, EVENT, train_seeds, True, split="train")
    }
    for key, (source, snapshot) in wanted.items():
        match = originals.get(key)
        if match is None or (match[0], match[1]["snapshot"]) != (source, snapshot):
            raise ValueError(f"Original source manifest or snapshot differs for {key}")
    return [originals[key] for key in list(wanted)[:limit]]


def collect(args):
    cases = _source_fixtures(args.corpus, args.limit, args.validation_fixtures)
    split = "validation" if args.validation_fixtures else "train"
    settings = SimpleNamespace(
        max_steps=MAX_STEPS,
        motions_per_query=CADENCE["primary"],
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    actor = _load_act(str(args.actor), args.device)[:2]
    _check_policy(actor[0], settings.motions_per_query)
    if not actor[0].config.use_desired_staging_slot:
        raise ValueError("Expected explicit goal-conditioned spatial ACT")
    estimate = load_estimator(args.carried_goal_yaw_checkpoint, args.device)
    count = len(cases)
    rgb = np.empty((count, len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    joints = np.empty((count, len(JOINTS)), dtype=np.float32)
    status = np.full((count, CUBE_COUNT), -1, dtype=np.int8)
    released = np.full_like(status, -1)
    retained = np.zeros_like(status, dtype=np.bool_)
    entries = []
    with DiamondSim() as sim, torch.inference_mode():
        for i, (manifest, row) in enumerate(cases):
            fixture, probe = _restore_fixture(sim, manifest, row)
            observation = sim.observe()
            rgb[i] = np.stack([observation[key] for key in CAMERA_KEYS])
            joints[i] = observation[STATE]
            heading, yaw = estimate(observation)
            slots = []
            for slot in range(CUBE_COUNT):
                if slot in fixture.occupied:
                    slots.append({"slot": slot, "outcome": "occupied"})
                    continue
                correction = FrozenGoalYaw(heading, slot) if heading is not None else None
                result = _rollout(
                    sim,
                    fixture,
                    probe,
                    row,
                    actor,
                    settings,
                    desired_slot=slot,
                    motion_adjustment=correction,
                )
                actual = result["released_slot"]
                if result["any_verified_release"]:
                    released[i, slot] = actual
                retained[i, slot] = result["prior_staging_retained"]
                success = result["any_verified_release"] and actual == slot and retained[i, slot]
                status[i, slot] = success
                slots.append(
                    {
                        "slot": slot,
                        "outcome": "correct_release" if success else "failed",
                        **result,
                        "success": bool(success),
                        "modified_commands": correction.modified_commands if correction else 0,
                    }
                )
            entries.append(
                {
                    "fixture": row,
                    "manifest": str(manifest),
                    "carried_goal_yaw": yaw,
                    "slots": slots,
                }
            )
            print(row["domain"], row["seed"], status[i].tolist(), flush=True)

    _save(
        args.output,
        {
            "split": np.asarray(split),
            "rgb": rgb,
            "q": joints,
            "seed": np.asarray([row["seed"] for _, row in cases], dtype=np.int64),
            "domain": np.asarray([row["domain"] for _, row in cases]),
            "slot_status": status,
            "slot_observed": status >= 0,
            "released_slot": released,
            "prior_staging_retained": retained,
        },
    )
    write_json(
        args.output.with_suffix(".json"),
        {
            "objective": "actor_specific_held_slot_outcomes",
            "split": split,
            "official_score_eligible": False,
            "actor": str(args.actor.resolve()),
            "goal_corpus": str(args.corpus.resolve()),
            **(
                {"validation_sources": [str(path.resolve()) for path in args.validation_fixtures]}
                if args.validation_fixtures
                else {}
            ),
            "carried_goal_yaw": {
                "checkpoint": str(args.carried_goal_yaw_checkpoint.resolve()),
                "held_confidence": HELD_CONFIDENCE,
                "orientation_confidence": ORIENTATION_CONFIDENCE,
                "upright_alignment": MIN_UP_ALIGNMENT,
                "staging_radius_m": STAGING_RADIUS_M,
            },
            "settings": vars(settings),
            "release_hold_ticks": HOLD_STEPS,
            "slot_status": {"-1": "occupied", "0": "failed", "1": "correct_release"},
            "fixtures": count,
            "attempted_slots": int((status >= 0).sum()),
            "correct_slots": int((status == 1).sum()),
            "fixtures_with_correct_slot": int((status == 1).any(axis=1).sum()),
            "episodes": entries,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new actor outcomes NPZ path")
    parser.add_argument("corpus", type=Path, help="native goal corpus generation.json")
    parser.add_argument("actor", type=Path, help="fixed goal-conditioned ACT checkpoint")
    parser.add_argument("--carried-goal-yaw-checkpoint", type=Path, required=True)
    parser.add_argument("--validation-fixtures", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=MAX_FIXTURES)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_FIXTURES:
        parser.error(f"Require 1–{MAX_FIXTURES} original fixtures")
    if (
        args.output.suffix != ".npz"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
    ):
        parser.error("Choose an unused .npz output path")
    collect(args)


if __name__ == "__main__":
    main()
