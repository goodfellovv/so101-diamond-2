"""Read and replay balanced expert-prepared TRAIN sources for the native Q-held collector."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from native_held_release import _read_start

from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.joint_history import JointHistory
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _loose_rejection
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS

OUTCOME = "expert_prepared_next_slot"
OFFSETS = {"grid": 550_000, "continuous": 560_000}
FACES = ("blue_up", "blue_side", "blue_down")
VACANCY_PAIRS = ((0, 1), (2, 3))
BLOCK = 512


def _strata(data, domain):
    windows = {}
    for row in data["strata"]:
        key = row["slot"], row["face"]
        if (
            key in windows
            or type(key[0]) is not int
            or key[0] not in range(CUBE_COUNT)
            or key[1] not in FACES
        ):
            raise ValueError(f"Invalid prepared vacancy/face stratum in {domain}")
        low = OFFSETS[domain] + (key[0] * len(FACES) + FACES.index(key[1])) * BLOCK
        first, last = row["seed_start"], row["seed_stop"]
        if not low <= first < last <= low + BLOCK:
            raise ValueError(f"Prepared training seed interval is outside the {domain} block")
        windows[key] = range(first, last)
    slots = tuple(sorted({slot for slot, _ in windows}))
    if slots not in VACANCY_PAIRS or set(windows) != {
        (slot, face) for slot in slots for face in FACES
    }:
        raise ValueError(f"Expected a complete prepared pair 0/1 or 2/3 in {domain}")
    return windows


def prepared_sources(roots, per_stratum, selection_seed):
    groups, receipts, seen, covered = defaultdict(list), [], set(), set()
    for root in roots:
        path = (root / "generation.json").resolve()
        payload = path.read_bytes()
        data = json.loads(payload)
        domain = data["domain"]
        if (
            data["outcome"] != OUTCOME
            or data["split"] != "train"
            or data["objective"] != "single_strict_next_stage_from_expert_prepared_scene"
            or data["official_score_eligible"] is not False
            or data.get("fixtures_only")
            or domain not in OFFSETS
        ):
            raise ValueError(f"Expected independent balanced TRAIN preparation in {path}")
        windows = _strata(data, domain)
        slots = {(domain, slot) for slot, _ in windows}
        if covered & slots:
            raise ValueError(f"Repeated prepared domain/vacancy coverage in {path}")
        covered.update(slots)
        rows = data["episodes"]
        trials = data["trials"]
        actual = Counter((row["desired_slot"], row["target_face"]) for row in rows)
        declared = {(row["slot"], row["face"]): row["accepted"] for row in data["strata"]}
        accepted = [trial for trial in trials if trial.get("admission") == "accepted"]
        indices = list(range(len(rows)))
        trial_seeds = {trial["seed"] for trial in trials}
        if (
            actual != declared
            or len(trial_seeds) != len(trials)
            or seen & trial_seeds
            or any(
                trial["seed"] not in windows[trial["desired_slot"], trial["target_face"]]
                for trial in trials
            )
            or [row["episode_index"] for row in rows] != indices
            or [trial["episode_index"] for trial in accepted] != indices
            or data["accepted_episodes"] != len(rows)
            or data["training_seeds"] != [row["seed"] for row in rows]
        ):
            raise ValueError(f"Invalid prepared episode/stratum order or training seed in {path}")
        seen.update(trial_seeds)
        receipts.append(dict(manifest=str(path), sha256=sha256(payload).hexdigest()))
        for row, trial in zip(rows, accepted, strict=True):
            _validate_row(row, trial, domain, data["max_steps"])
            groups[domain, row["desired_slot"], row["target_face"]].append((path, row, trial))

    rng = np.random.default_rng(selection_seed)
    selected = []
    for domain, slot in sorted(covered):
        for face in FACES:
            choices = sorted(groups[domain, slot, face], key=lambda entry: entry[1]["seed"])
            if len(choices) < per_stratum:
                raise ValueError(f"Too few prepared starts for {domain}, slot {slot}, {face}")
            selected.extend(choices[i] for i in rng.permutation(len(choices))[:per_stratum])
    return selected, receipts


def _validate_row(row, trial, domain, max_steps):
    occupied = {int(slot): cube for slot, cube in trial["prior_staged"].items()}
    slot, cube = row["desired_slot"], row["target_cube"]
    if (
        row["event"] != OUTCOME
        or row["domain"] != domain
        or row["seed"] != row["source_seed"]
        or row["seed"] != trial["seed"]
        or row["group"] != trial["group"]
        or row["target_face"] != trial["active_face"]
        or row["target_face"] != row["group"]
        or slot not in range(CUBE_COUNT)
        or slot != trial["desired_slot"]
        or cube != trial["target_cube"]
        or not 0 <= cube < CUBE_COUNT
        or len(occupied) != row["staged_cubes"]
        or len(occupied) != CUBE_COUNT - 1
        or sorted(occupied) != row["occupied_slots"]
        or set(occupied) != set(range(CUBE_COUNT)) - {slot}
        or set(occupied.values()) != set(range(CUBE_COUNT)) - {cube}
        or trial["outcome"] != "repaired"
        or trial["terminal_slot"] != slot
        or not 0 < row["steps"] == trial["servo_ticks"] <= max_steps
        or trial["stable_ticks"] < HOLD_STEPS
        or trial["prior_staging_retained"] is not True
    ):
        raise ValueError(
            f"Prepared receipt lost the unique loose cube/vacancy for seed {row['seed']}"
        )


def restore_prepared(sim, manifest, row, trial):
    start = _read_start(sim, manifest, row)
    path = (manifest.parent / row["preparation_tape"]).resolve()
    if (
        not path.is_relative_to(manifest.parent)
        or sha256(path.read_bytes()).hexdigest() != (row["preparation_tape_sha256"])
    ):
        raise ValueError(f"Invalid prepared control tape for seed {row['seed']}")
    occupied = {int(slot): cube for slot, cube in trial["prior_staged"].items()}
    with np.load(path, allow_pickle=False) as data:
        actions, initial, assignments = (
            data[key] for key in ("actions", "initial_state", "assignments")
        )
        initial_hold = data["initial_goal_hold"].item()
        if (
            actions.shape != (start.step, len(sim.actions))
            or actions.dtype != np.float32
            or not np.isfinite(actions).all()
            or assignments.shape != (CUBE_COUNT - 1, 2)
            or dict(assignments.tolist()) != occupied
            or not np.array_equal(data["motion_prehistory"], start.motion_prehistory)
            or not np.array_equal(data["measured_q"], start.joint_history[-1])
        ):
            raise ValueError(f"Prepared tape and snapshot disagree for seed {row['seed']}")
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    if (
        not np.array_equal(_integration(sim), initial)
        or sim._hold != initial_hold
        or sim.layout.arm_profile != row["arm_profile"]
    ):
        raise RuntimeError(f"Prepared train reset did not reproduce seed {row['seed']}")
    history = JointHistory()
    history.reset(sim.state)
    for action in actions:
        sim.step(action)
        history.advance(sim.state)
    probe = Expert(sim)
    blue_z = sim.cube_rotations.as_matrix()[row["target_cube"], 2, 2]
    face = (
        "blue_up"
        if blue_z >= 0.96
        else "blue_down"
        if blue_z <= -0.96
        else "blue_side"
        if abs(blue_z) <= 0.15
        else "tilted"
    )
    if (
        not np.array_equal(_integration(sim), start.integration)
        or not np.array_equal(history.samples(), start.joint_history)
        or sim._hold != start.goal_hold
        or staged_assignments(probe) != occupied
        or _loose_rejection(sim) is not None
        or _staging_disturbed(probe, occupied, *_cube_contacts(sim))
        or sim.state[-1] < 0.28
        or sim.data.site("pinch").xpos[2] < 0.055
        or face != row["target_face"]
    ):
        raise RuntimeError(
            f"Exact prepared state lost clearance, support or geometry for {row['seed']}"
        )
    observation = sim.observe()
    if not np.array_equal(observation[STATE], start.joint_history[-1]):
        raise RuntimeError(f"Prepared RGB query is misaligned for seed {row['seed']}")
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    return start, occupied, rgb
