#!/usr/bin/env python3
"""Freeze expert-certified starts with exactly three or four inverted cubes, then score ACT."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from evaluate_slot_reroute import B1_MAX_STEPS, evaluate
from native_held_release import write_json
from scipy.spatial.transform import Rotation

from so101_diamond import macro_rollout
from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.learning import _episode_result, _summary, seeds
from so101_diamond.recovery import STATE_SPEC, _integration, _loose_rejection
from so101_diamond.sim import FACE_ROTATIONS, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim, Layout

SPLIT = "validation"
GROUP = "blue_down"
OFFSETS = {
    ("grid", 3): 591_000,
    ("grid", 4): 592_000,
    ("continuous", 3): 601_000,
    ("continuous", 4): 602_000,
}
ATTEMPTS_PER_STRATUM = 32
ARMS = ("nominal", "expanded")
PER_ARM = 2
DOWN_DOT = -0.96


class InvalidReset(RuntimeError):
    pass


def _sha(array):
    return sha256(array.tobytes()).hexdigest()


def _file_sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


# Same reset transformation as ce44cbf, with the older incumbent runtime imports.
def _layout_with_down_count(layout: Layout, seed: int, count: int) -> Layout:
    faces = layout.faces.copy()
    down = np.flatnonzero(faces == 1)
    missing = count - len(down)
    if missing == 0:
        return layout
    rng = np.random.default_rng([seed, count])
    if missing > 0:
        changed = rng.choice(np.flatnonzero(faces != 1), missing, replace=False)
        faces[changed] = 1
    else:
        changed = rng.choice(down, -missing, replace=False)
        faces[changed] = rng.choice((0, 2, 3, 4, 5), size=-missing)

    # Keep the sampled table yaw while replacing only the face orientation.
    yaw = layout.rotations[changed] * FACE_ROTATIONS[layout.faces[changed]].inv()
    quaternions = layout.rotations.as_quat()
    quaternions[changed] = (yaw * FACE_ROTATIONS[faces[changed]]).as_quat()
    return replace(layout, faces=faces, rotations=Rotation.from_quat(quaternions))


def _reset_exact(sim, seed, domain, count):
    DiamondSim.reset(sim, seed, GROUP, domain=domain)
    layout = _layout_with_down_count(sim.layout, seed, count)
    if layout is not sim.layout:
        sim.set_layout(layout)
    measured = sim.cube_rotations.as_matrix()[:, 2, 2]
    down = measured <= DOWN_DOT
    if down.sum() != count or not np.array_equal(down, layout.faces == 1):
        raise InvalidReset("initial_blue_down_count_unstable")
    if reason := _loose_rejection(sim):
        raise InvalidReset(reason)
    state = _integration(sim)
    return state, {
        "seed": seed,
        "domain": domain,
        "group": GROUP,
        "arm_profile": layout.arm_profile,
        "initial_blue_down_count": count,
        "layout_faces": layout.faces.tolist(),
        "blue_z": measured.tolist(),
        "initial_arm_rad": sim.state.tolist(),
        "initial_cube_positions_m": sim.cube_positions.tolist(),
        "initial_integration_sha256": _sha(state),
    }


class _BoundedExpert(Expert):
    def _step(self, action):
        if len(self.action_log) >= B1_MAX_STEPS:
            raise ExpertFailure("teacher_tick_limit")
        return super()._step(action)


def _teacher_witness(sim, initial, row, path):
    expert = _BoundedExpert(sim)
    if not expert.run():
        raise ExpertFailure("teacher_strict_goal_missed")
    actions = np.asarray(expert.action_log, dtype="<f4")
    terminal = _integration(sim)
    terminal_hold = sim._hold
    start, repeated = _reset_exact(sim, row["seed"], row["domain"], row["initial_blue_down_count"])
    if repeated != row or not np.array_equal(start, initial):
        raise RuntimeError(f"Teacher start is not deterministic for seed {row['seed']}")
    for action in actions:
        sim.step(action)
    if (
        not sim.succeeded
        or sim._hold != terminal_hold
        or not np.array_equal(_integration(sim), terminal)
    ):
        raise RuntimeError(f"Teacher tape did not reproduce strict assembly for seed {row['seed']}")
    np.savez_compressed(path, initial=initial, actions=actions, terminal=terminal)
    return {
        "source": "offline_geometry_expert",
        "uses_simulator_truth": True,
        "eligible_as_act_success": False,
        "actions_sha256": _sha(actions),
        "terminal_integration_sha256": _sha(terminal),
        "terminal_goal_hold_ticks": terminal_hold,
        "tape": str(path.relative_to(path.parent.parent)),
        "tape_sha256": _file_sha(path),
        "strict_result": _episode_result(sim, row["seed"], GROUP, True, len(actions)),
    }


def _stratum(sim, output, domain, count, offset):
    outcomes = []
    counts = Counter()
    for seed in seeds(SPLIT, offset, ATTEMPTS_PER_STRATUM):
        try:
            initial, row = _reset_exact(sim, seed, domain, count)
        except InvalidReset as error:
            outcomes.append({"seed": seed, "outcome": "invalid_reset", "detail": str(error)})
            continue
        except RuntimeError as error:
            if not str(error).startswith("Could not sample a contact-free continuous layout"):
                raise
            outcomes.append(
                {"seed": seed, "outcome": "layout_sampling_failed", "detail": str(error)}
            )
            continue
        arm = row["arm_profile"]
        if counts[arm] >= PER_ARM:
            outcomes.append(row | {"outcome": "arm_quota_filled"})
            continue
        if arm not in ARMS:
            raise ValueError(f"Unexpected arm profile {arm}")
        try:
            witness = _teacher_witness(sim, initial, row, output / "tapes" / f"{seed}.npz")
        except ExpertFailure as error:
            outcomes.append(row | {"outcome": "teacher_refused", "detail": str(error)})
            print(f"{domain}/{count} {seed} {arm} teacher_refused {error}", flush=True)
            continue
        outcomes.append(row | {"outcome": "accepted", "teacher": witness})
        counts[arm] += 1
        print(
            f"{domain}/{count} {seed} {arm} certified {witness['strict_result']['steps']}",
            flush=True,
        )
        if all(counts[profile] == PER_ARM for profile in ARMS):
            break
    return {
        "domain": domain,
        "initial_blue_down_count": count,
        "seed_offset": offset,
        "attempt_limit": ATTEMPTS_PER_STRATUM,
        "accepted_by_arm_profile": dict(counts),
        "outcome_counts": dict(Counter(row["outcome"] for row in outcomes)),
        "attempts": outcomes,
    }


def qualify(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".exact-down-validation-", dir=output.parent) as scratch:
        root = Path(scratch) / "result"
        (root / "tapes").mkdir(parents=True)
        with DiamondSim() as sim:
            strata = [
                _stratum(sim, root, domain, count, offset)
                for (domain, count), offset in OFFSETS.items()
            ]
        quota_complete = all(
            row["accepted_by_arm_profile"] == dict.fromkeys(ARMS, PER_ARM) for row in strata
        )
        write_json(
            root / "manifest.json",
            {
                "objective": "expert_certified_exact_initial_blue_down_starts",
                "split": SPLIT,
                "group": GROUP,
                "teacher_servo_limit": B1_MAX_STEPS,
                "required_strict_stable_ticks": HOLD_STEPS,
                "state_spec": int(STATE_SPEC),
                "teacher_action_encoding": "row_major_little_endian_float32_actuator_targets",
                "selection": "seed_order_first_expert_strict_per_domain_count_arm_profile",
                "quota_complete": quota_complete,
                "strata": strata,
            },
        )
        root.rename(output)
    if not quota_complete:
        raise RuntimeError(
            f"Expert qualification ran out of seeds; inspect {output / 'manifest.json'}"
        )


def _read_cohort(manifest):
    data = json.loads(manifest.read_bytes())
    if data["split"] != SPLIT or data["group"] != GROUP or not data["quota_complete"]:
        raise ValueError(f"Cohort lacks certified validation coverage: {manifest}")
    rows = {}
    seen = set()
    strata = {(row["domain"], row["initial_blue_down_count"]): row for row in data["strata"]}
    if len(data["strata"]) != len(OFFSETS) or strata.keys() != OFFSETS.keys():
        raise ValueError(f"Cohort strata changed: {manifest}")
    for (domain, count), offset in OFFSETS.items():
        stratum = strata[domain, count]
        attempts = stratum["attempts"]
        allowed = seeds(SPLIT, offset, ATTEMPTS_PER_STRATUM)
        expected_attempts = list(allowed)[: len(attempts)]
        if [row["seed"] for row in attempts] != expected_attempts:
            raise ValueError(
                f"Seed iteration does not match the locked validation block: {manifest}"
            )
        accepted = [row for row in attempts if row["outcome"] == "accepted"]
        if Counter(row["arm_profile"] for row in accepted) != dict.fromkeys(ARMS, PER_ARM):
            raise ValueError(f"Cohort lacks both arm profiles in {domain}/{count}")
        rows[domain, count] = accepted
        for row in accepted:
            seed, proof = row["seed"], row["teacher"]
            tape = manifest.parent / "tapes" / f"{seed}.npz"
            if (
                seed in seen
                or row["domain"] != domain
                or row["group"] != GROUP
                or row["initial_blue_down_count"] != count
                or proof["terminal_goal_hold_ticks"] < HOLD_STEPS
                or not proof["strict_result"]["success"]
                or proof["tape"] != f"tapes/{seed}.npz"
                or _file_sha(tape) != proof["tape_sha256"]
            ):
                raise ValueError(f"Teacher witness is incomplete or mismatched for seed {seed}")
            seen.add(seed)
    return rows


def _evaluate_count(args, count, cohort):
    expected = {
        (domain, row["seed"]): {
            key: value for key, value in row.items() if key not in ("outcome", "teacher")
        }
        for domain in PLACEMENT_DOMAINS
        for row in cohort[domain, count]
    }
    observed = {}

    class ExactInitialDownSim(DiamondSim):
        def reset(self, seed, group="mixed", *, domain="grid"):
            key = domain, seed
            if group != GROUP or key not in expected or key in observed:
                raise ValueError(f"Unexpected exact-down rollout reset for {key}")
            _, row = _reset_exact(self, seed, domain, count)
            if row != expected[key]:
                raise ValueError(f"Rollout reset differs from the teacher-certified start: {key}")
            observed[key] = row

    settings = SimpleNamespace(
        **vars(args),
        domain="both",
        split=SPLIT,
        group=GROUP,
        episodes_per_domain=PER_ARM * len(ARMS),
        grid_offset=OFFSETS["grid", count],
        continuous_offset=OFFSETS["continuous", count],
        max_steps=B1_MAX_STEPS,
        candidate_only=True,
        baseline_dir=None,
        refresh_after_redirect=True,
        compensate_carried_center=True,
    )
    requests = {
        domain: tuple(row["seed"] for row in cohort[domain, count]) for domain in PLACEMENT_DOMAINS
    }
    with patch.object(macro_rollout, "DiamondSim", ExactInitialDownSim):
        report = evaluate(settings, requests=requests)
    if observed != expected:
        raise ValueError("Not all teacher-certified starts entered the rollout")
    for domain, domain_report in report["reports"].items():
        for episode in domain_report["candidate"]["episodes"]:
            row = observed[domain, episode["seed"]]
            if any(episode[key] != row[key] for key in ("domain", "group", "arm_profile")):
                raise ValueError(f"Episode metadata differs from the reset: {episode['seed']}")
            episode["initial_blue_down_count"] = count
            episode["initial_integration_sha256"] = row["initial_integration_sha256"]
    return report


def run_evaluation(args):
    if args.report.exists():
        raise FileExistsError(args.report)
    manifest = args.cohort.resolve()
    cohort = _read_cohort(manifest)
    reports = {str(count): _evaluate_count(args, count, cohort) for count in (3, 4)}
    rows = [
        episode
        for report in reports.values()
        for domain in report["reports"].values()
        for episode in domain["candidate"]["episodes"]
    ]
    success = sum(row["success"] for row in rows)
    write_json(
        args.report,
        {
            "objective": "exact_initial_blue_down_strict_assembly",
            "split": SPLIT,
            "global_score_eligible": False,
            "cohort": str(manifest),
            "cohort_sha256": _file_sha(manifest),
            "overall": _summary(success, len(rows)),
            "by_initial_blue_down_count": reports,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("qualify")
    inputs.add_argument("output", type=Path)
    rollout = commands.add_parser("evaluate")
    rollout.add_argument("cohort", type=Path, help="previously frozen manifest.json")
    rollout.add_argument("bundle", type=Path)
    rollout.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    rollout.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    rollout.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    rollout.add_argument("--report", type=Path, required=True)
    rollout.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "qualify":
        qualify(args.output)
    else:
        run_evaluation(args)


if __name__ == "__main__":
    main()
