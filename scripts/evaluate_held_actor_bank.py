"""Measure the strict release coverage of frozen ACT actors on identical held starts."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_first_held_command import fixture_rows
from native_held_release import EVENT, _check_policy, _restore_fixture, write_json

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import MAX_STEPS, _run_case
from so101_diamond.joint_history import JointHistory
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.macro_rollout import _validate_staged_policy
from so101_diamond.recovery import _integration, _restore
from so101_diamond.scene import CUBE_COUNT, JOINTS
from so101_diamond.sim import IMAGE_SIZE, PLACEMENT_DOMAINS, DiamondSim

CADENCE = 6


def _actor_paths(q, supplied):
    paths = {"q": str(q.resolve())}
    for spec in supplied:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path or name in paths:
            raise ValueError("Supply each candidate as a distinct NAME=CHECKPOINT")
        paths[name] = str(Path(path).resolve())
    if len(set(paths.values())) != len(paths):
        raise ValueError("Actor checkpoints must be distinct")
    return paths


def _cases(train, validation, *, allow_incomplete, limit):
    result, seen = {}, set()
    for split, sources in (("train", train), ("validation", validation)):
        if not sources:
            continue
        rows = list(
            fixture_rows(
                sources,
                EVENT,
                seeds(split, 0, SPLIT_SIZE),
                allow_incomplete,
                captures=("first-held", "pre-open"),
                split=split,
            )
        )
        for _, row in rows:
            seed = row["seed"]
            if seed in seen or row["domain"] not in PLACEMENT_DOMAINS:
                raise ValueError(f"Invalid domain or duplicate fixture seed {seed}")
            seen.add(seed)
        if not rows:
            raise ValueError(f"No admitted held fixtures for {split}")
        result[split] = rows[:limit]
    if not result:
        raise ValueError("Supply train or validation fixture sources")
    return result


def _run_actor(sim, fixture, probe, row, actors, args):
    start = fixture.start
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise RuntimeError(f"Actor start differed from recorded integration at seed {row['seed']}")
    history = JointHistory()
    for state in start.joint_history:
        history.advance(state)
    prefix = SimpleNamespace(
        sim=sim,
        history=history,
        motion_prehistory=lambda _: start.motion_prehistory.copy(),
        _staged=probe._staged,
    )
    outcome = _run_case(
        *actors, prefix, fixture.cube, fixture.occupied, row["seed"], row["group"], args
    )
    retained = not outcome["disturbed_staged_cube"]
    release = outcome.pop("success")
    if release and (
        not retained
        or outcome["released_slot"] not in range(CUBE_COUNT)
        or outcome["released_slot"] in fixture.occupied
    ):
        raise RuntimeError("A verified release must retain prior cubes and use a vacant slot")
    return {**outcome, "verified_release": release, "retained_prior_staging": retained}


def _overlap(rows, names):
    releases = np.array(
        [[row["actors"][name]["verified_release"] for name in names] for row in rows], dtype=bool
    )
    retained = np.array(
        [[row["actors"][name]["retained_prior_staging"] for name in names] for row in rows],
        dtype=bool,
    )
    candidate_any = releases[:, 1:].any(axis=1)
    rescued = ~releases[:, 0] & candidate_any
    pairs = []
    for first, second in combinations(range(len(names)), 2):
        a, b = releases[:, first], releases[:, second]
        pairs.append(
            dict(
                first=names[first],
                second=names[second],
                both=int((a & b).sum()),
                first_only=int((a & ~b).sum()),
                second_only=int((~a & b).sum()),
                neither=int((~a & ~b).sum()),
            )
        )
    return {
        "fixtures": len(rows),
        "verified_releases": dict(zip(names, releases.sum(axis=0).tolist(), strict=True)),
        "retained_prior_staging": dict(zip(names, retained.sum(axis=0).tolist(), strict=True)),
        "q_plus_candidate_union": int(releases.any(axis=1).sum()),
        "q_only_releases": int((releases[:, 0] & ~candidate_any).sum()),
        "q_failure_rescues": int(rescued.sum()),
        "rescue_seeds": [
            row["fixture"]["seed"] for row, hit in zip(rows, rescued, strict=True) if hit
        ],
        "pairs": pairs,
    }


def collect(cases, paths, args):
    import torch

    bank = {name: _load_act(path, args.device)[:2] for name, path in paths.items()}
    for name, (actor, _) in bank.items():
        _check_policy(actor, CADENCE)
        if name != "q":
            _validate_staged_policy(bank["q"][0], actor, label=name)
    splits, feature_rows = {}, []
    with DiamondSim() as sim, torch.inference_mode():
        for split, fixtures in cases.items():
            rows = []
            for manifest, fixture_row in fixtures:
                fixture, probe = _restore_fixture(sim, manifest, fixture_row)
                if args.features is not None:
                    observation = sim.observe()
                    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
                    q = observation[STATE].copy()
                    if (
                        rgb.shape != (len(CAMERA_KEYS), IMAGE_SIZE, IMAGE_SIZE, 3)
                        or rgb.dtype != np.uint8
                        or q.shape != (len(JOINTS),)
                        or q.dtype != np.float32
                        or not np.array_equal(q, fixture.start.joint_history[-1])
                    ):
                        raise RuntimeError("Inexact fixture sensor observation")
                outcomes = {
                    name: _run_actor(sim, fixture, probe, fixture_row, actor, args)
                    for name, actor in bank.items()
                }
                rows.append(
                    dict(manifest=str(manifest.resolve()), fixture=fixture_row, actors=outcomes)
                )
                if args.features is not None:
                    feature_rows.append(
                        (
                            split,
                            fixture_row["seed"],
                            fixture_row["domain"],
                            rgb,
                            q,
                            [result["verified_release"] for result in outcomes.values()],
                            [result["retained_prior_staging"] for result in outcomes.values()],
                        )
                    )
                print(
                    f"{split} {fixture_row['seed']} "
                    + " ".join(
                        name for name, result in outcomes.items() if result["verified_release"]
                    ),
                    flush=True,
                )
            splits[split] = {**_overlap(rows, list(bank)), "episodes": rows}
    if args.features is not None:
        split, seed, domain, rgb, q, success, retained = zip(*feature_rows, strict=True)
        _save(
            args.features,
            dict(
                actor_names=np.asarray(list(bank)),
                split=np.asarray(split),
                seed=np.asarray(seed),
                domain=np.asarray(domain),
                rgb=np.stack(rgb),
                q=np.stack(q),
                verified_release=np.asarray(success),
                retained_prior_staging=np.asarray(retained),
            ),
        )
    return {
        "objective": "held_actor_bank_release_ceiling",
        "official_score_eligible": False,
        "actors": paths,
        "motions_per_query": CADENCE,
        "max_steps": args.max_steps,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q", type=Path)
    parser.add_argument("--actor", action="append", required=True, help="repeat NAME=CHECKPOINT")
    parser.add_argument("--train", type=Path, nargs="+", default=[])
    parser.add_argument("--validation", type=Path, nargs="+", default=[])
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, help="cap evaluated fixtures per split")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--features", type=Path, help="optional RGB/q observations and outcomes NPZ"
    )
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(
        motions_per_query=CADENCE,
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    args = parser.parse_args()
    if not 0 < args.max_steps <= MAX_STEPS or (args.limit is not None and args.limit < 1):
        parser.error(f"Require 1–{MAX_STEPS} ticks and a positive fixture limit")
    if args.report.exists() or (
        args.features is not None
        and (
            args.features.suffix != ".npz"
            or args.features.exists()
            or args.features.resolve() == args.report.resolve()
        )
    ):
        parser.error("Choose new report and optional .npz paths")
    cases = _cases(
        args.train,
        args.validation,
        allow_incomplete=args.allow_incomplete_fixtures,
        limit=args.limit,
    )
    report = collect(cases, _actor_paths(args.q, args.actor), args)
    write_json(args.report, report)
    print(
        json.dumps(
            {
                split: {key: value for key, value in data.items() if key != "episodes"}
                for split, data in report["splits"].items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
