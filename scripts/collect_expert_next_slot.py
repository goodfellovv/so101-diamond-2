"""Collect slot-balanced, physically prepared next-slot ACT training clips."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from collect_native_next_slot import Parent, _plan
from collect_native_seating_repairs import _sha
from native_held_release import write_json

from so101_diamond.expert import ExpertFailure
from so101_diamond.held_orientation import CAMERA_KEYS
from so101_diamond.held_placement_demo import _held_snapshot
from so101_diamond.held_placement_eval import _cube_contacts, _PlacementPrefix, _staging_disturbed
from so101_diamond.learning import _create_dataset, seeds
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import (
    _integration,
    _loose_rejection,
    _restore,
    _write_recovery,
    _write_recovery_sidecars,
    _write_snapshot,
)
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import _write_labels

OUTCOME = "expert_prepared_next_slot"
VALIDATION_OUTCOME = "expert_prepared_next_slot_validation"
VALIDATION_OFFSETS = {"grid": 524_000, "continuous": 534_000}
SEED_OFFSETS = {"grid": 550_000, "continuous": 560_000}
SEEDS_PER_STRATUM = 512
FACES = ("blue_up", "blue_side", "blue_down")


class _ProtectedPrefix(_PlacementPrefix):
    def __init__(self, sim):
        super().__init__(sim)
        self.protected = {}

    def _step(self, action):
        super()._step(action)
        if self.protected and _staging_disturbed(self, self.protected, *_cube_contacts(self.sim)):
            raise ExpertFailure("prepared_neighbors_disturbed")


def _faces(sim):
    blue_z = sim.cube_rotations.as_matrix()[:, 2, 2]
    return np.select(
        (blue_z >= 0.96, np.abs(blue_z) <= 0.15, blue_z <= -0.96), FACES, default="tilted"
    )


def _prepare(sim, seed, face, vacancy):
    rng = np.random.default_rng([seed, 417])
    eligible = np.flatnonzero(_faces(sim) == face)
    if not len(eligible):
        raise ExpertFailure("requested_target_face_missing")
    target = int(rng.choice(eligible))
    cubes = rng.permutation([cube for cube in range(CUBE_COUNT) if cube != target]).tolist()
    slots = rng.permutation([slot for slot in range(CUBE_COUNT) if slot != vacancy]).tolist()
    prefix = _ProtectedPrefix(sim)
    for cube, slot in zip(cubes, slots, strict=True):
        prefix._stage(cube, slot)
        prefix.protected[slot] = cube
        if staged_assignments(prefix) != prefix.protected:
            raise ExpertFailure("prepared_staging_mapping_changed")
    # Record genuine settled servo ticks at the final released pose.
    prefix._move(prefix.target, settle=HOLD_STEPS)
    if reason := _loose_rejection(sim):
        raise ExpertFailure(reason)
    if sim.state[-1] < 0.28 or sim.data.site("pinch").xpos[2] < 0.055:
        raise ExpertFailure("prepared_jaw_not_clear")
    if _faces(sim)[target] != face:
        raise ExpertFailure("prepared_target_orientation_changed")
    context = _held_snapshot(prefix, OUTCOME, prefix.protected)
    assignments = list(zip(slots, cubes, strict=True))
    return Parent(context, prefix.protected, {"seed": seed}), prefix, target, assignments


def _window(split, domain, slot, face, offset, attempts):
    offsets = SEED_OFFSETS if split == "train" else VALIDATION_OFFSETS
    first = offsets[domain] + (slot * len(FACES) + FACES.index(face)) * SEEDS_PER_STRATUM
    return seeds(split, first + offset, attempts)


def _write_prefix(root, index, actions, initial, initial_hold, assignments, context):
    path = Path("prefixes") / f"episode-{index:06d}.npz"
    (root / path.parent).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / path,
        actions=actions,
        initial_state=initial,
        initial_goal_hold=initial_hold,
        assignments=np.asarray(assignments, dtype=np.int8),
        measured_q=context.joint_history[-1],
        motion_prehistory=context.motion_prehistory,
    )
    return path.as_posix(), _sha(root / path)


def _save_fixture(sim, root, index, trial, args, start, occupied, target, tape):
    snapshot = _write_snapshot(root, index, start)
    observation = sim.observe()
    rgb = np.stack([observation[key] for key in CAMERA_KEYS])
    trial.update(admission="prepared", episode_index=index)
    return dict(
        **{key: trial[key] for key in ("group", "target_face", "desired_slot")},
        episode_index=index,
        seed=trial["seed"],
        domain=args.domain,
        arm_profile=sim.layout.arm_profile,
        event=VALIDATION_OUTCOME,
        prefix_steps=start.step,
        staged_cubes=len(occupied),
        occupied_slots=sorted(occupied),
        occupied=occupied,
        target_cube=target,
        snapshot=snapshot,
        preparation_tape=tape[0],
        preparation_tape_sha256=tape[1],
        frame_receipt={
            "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
            "q_rad": start.joint_history[-1].tolist(),
        },
    )


def _assay(sim, parent, args, rejected):
    result, notes = _plan(sim, parent, 0, args, rejected)
    if result is not None:
        start, plan, _, verify = result
        _restore(sim, start)
        for action in plan.actions:
            sim.step(action)
        if not verify(sim) or not np.array_equal(_integration(sim), plan.terminal):
            raise RuntimeError("Optional prepared validation teacher replay diverged")
    return dict(succeeded=result is not None, tick_limit=args.max_steps, attempts=notes)


def collect(root, args):
    validation = args.split == "validation"
    strata = [
        (slot, args.faces[(offset + index) % len(args.faces)])
        for offset in range(len(args.faces))
        for index, slot in enumerate(args.slots)
    ]
    windows = {
        (slot, face): _window(
            args.split, args.domain, slot, face, args.seed_offset, args.attempts_per_stratum
        )
        for slot, face in strata
    }
    requested = (
        len(strata) * args.attempts_per_stratum
        if validation
        else (args.episodes or len(strata) * args.episodes_per_stratum)
    )
    accepted, setup_refusals, teacher_refusals = Counter(), Counter(), Counter()
    episodes, plans, contexts, histories, trials = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for attempt in range(args.attempts_per_stratum):
                for slot, face in strata:
                    if len(episodes) == requested:
                        break
                    if not validation and accepted[slot, face] >= args.episodes_per_stratum:
                        continue
                    seed = windows[slot, face][attempt]
                    trial = dict(seed=seed, group=face, desired_slot=slot, target_face=face)
                    trials.append(trial)
                    try:
                        sim.reset(seed, face, domain=args.domain)
                    except RuntimeError as error:
                        setup_refusals["layout_sampling_failed"] += 1
                        trial.update(admission="layout_sampling_failed", detail=str(error))
                        continue
                    initial, initial_hold = _integration(sim), sim._hold
                    try:
                        parent, prefix, target, assignments = _prepare(sim, seed, face, slot)
                    except ExpertFailure as error:
                        reason = str(error).partition(" for cube ")[0]
                        setup_refusals[reason] += 1
                        trial["admission"] = reason
                        continue
                    start = parent.context
                    assert start.event == OUTCOME
                    actions = np.stack(prefix.action_log)
                    sim.reset(seed, face, domain=args.domain)
                    if not np.array_equal(_integration(sim), initial) or sim._hold != initial_hold:
                        raise RuntimeError("Prepared reset differs on exact replay")
                    for action in actions:
                        sim.step(action)
                    if (
                        not np.array_equal(_integration(sim), start.integration)
                        or sim._hold != start.goal_hold
                        or not np.array_equal(sim.state, start.joint_history[-1])
                    ):
                        raise RuntimeError("Prepared prefix differs on exact replay")
                    if validation:
                        index = len(episodes)
                        tape = _write_prefix(
                            root, index, actions, initial, initial_hold, assignments, start
                        )
                        row = _save_fixture(
                            sim, root, index, trial, args, start, parent.occupied, target, tape
                        )
                        episodes.append(row)
                        accepted[slot, face] += 1
                        if args.assay_expert:
                            row["expert_assay"] = _assay(sim, parent, args, teacher_refusals)
                        continue
                    result, notes = _plan(sim, parent, 0, args, teacher_refusals)
                    if len(notes) != 1 or (notes[0]["target_cube"], notes[0]["desired_slot"]) != (
                        target,
                        slot,
                    ):
                        raise RuntimeError(
                            "Prepared next slot stopped targeting the sole free cube"
                        )
                    trial.update(notes[0], prior_staged=parent.occupied)
                    if result is None:
                        continue
                    start, plan, evidence, verify = result
                    if dataset is None:
                        dataset = _create_dataset(
                            root, "local/diamond-expert-next-slot", use_videos=True
                        )
                    index = len(episodes)
                    snapshot, history = _write_recovery(
                        sim,
                        dataset,
                        root,
                        index,
                        start,
                        plan,
                        use_videos=True,
                        verify=verify,
                    )
                    tape, digest = _write_prefix(
                        root,
                        index,
                        actions,
                        initial,
                        initial_hold,
                        assignments,
                        start,
                    )
                    trial["episode_index"] = index
                    row = dict(
                        episode_index=index,
                        seed=seed,
                        source_seed=seed,
                        domain=args.domain,
                        group=face,
                        arm_profile=sim.layout.arm_profile,
                        event=OUTCOME,
                        prefix_steps=start.step,
                        staged_cubes=len(parent.occupied),
                        occupied_slots=sorted(parent.occupied),
                        target_cube=target,
                        desired_slot=slot,
                        target_face=evidence["active_face"],
                        steps=len(plan.actions),
                        macro_ticks=[span.stop - span.start for span in plan.spans],
                        snapshot=snapshot,
                        preparation_tape=tape,
                        preparation_tape_sha256=digest,
                    )
                    episodes.append(row)
                    plans.append(plan)
                    contexts.append(history)
                    histories.append(start.motion_prehistory)
                    accepted[slot, face] += 1
        finally:
            if dataset is not None:
                dataset.finalize()

    if plans:
        _write_recovery_sidecars(root, episodes, plans, contexts, histories)
        slots = np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8)
        _write_labels(
            root / "desired-slot.npy", np.repeat(slots, [row["steps"] for row in episodes])
        )
    write_json(
        root / "generation.json",
        dict(
            outcome=VALIDATION_OUTCOME if validation else OUTCOME,
            objective="single_strict_next_stage_from_expert_prepared_scene",
            split=args.split,
            **(
                dict(
                    fixtures_only=True,
                    expert_selects_fixtures=False,
                    assay_expert=args.assay_expert,
                    requested_fixtures=requested,
                    prepared_fixtures=len(episodes),
                )
                if validation
                else {"training_seeds": [row["seed"] for row in episodes]}
            ),
            domain=args.domain,
            official_score_eligible=False,
            use_videos=not validation,
            desired_slot_sidecar="desired-slot.npy" if plans else None,
            requested_episodes=requested,
            accepted_episodes=len(episodes),
            shortfall=requested - len(episodes),
            episodes_per_stratum=None if validation else args.episodes_per_stratum,
            max_steps=args.max_steps,
            strata=[
                dict(
                    slot=slot,
                    face=face,
                    seed_start=windows[slot, face].start,
                    seed_stop=windows[slot, face].stop,
                    accepted=accepted[slot, face],
                )
                for slot, face in strata
            ],
            setup_refusals=dict(setup_refusals),
            teacher_refusals=dict(teacher_refusals),
            trials=trials,
            episodes=episodes,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument(
        "--assay-expert",
        action="store_true",
        help="report completion in validation after committing the prepared fixture to the cohort",
    )
    parser.add_argument(
        "--slots", type=int, choices=range(CUBE_COUNT), nargs="+", default=list(range(CUBE_COUNT))
    )
    parser.add_argument("--faces", choices=FACE_NAMES, nargs="+", default=FACES)
    parser.add_argument(
        "--episodes", type=int, help="optional total cap across the selected strata"
    )
    parser.add_argument("--episodes-per-stratum", type=int, default=1)
    parser.add_argument("--attempts-per-stratum", type=int, default=2)
    parser.add_argument(
        "--seed-offset", type=int, default=0, help="within each reserved slot/face block"
    )
    parser.add_argument("--max-steps", type=int, default=520)
    args = parser.parse_args()
    if args.split == "validation" and (args.episodes is not None or args.episodes_per_stratum != 1):
        parser.error("Validation attempts every requested seed. Set --attempts-per-stratum only.")
    if args.assay_expert and args.split != "validation":
        parser.error("--assay-expert requires --split validation")
    available = len(args.slots) * len(args.faces) * args.episodes_per_stratum
    if (
        len(set(args.slots)) != len(args.slots)
        or len(set(args.faces)) != len(args.faces)
        or not 0 < args.episodes_per_stratum <= args.attempts_per_stratum
        or not 0 <= args.seed_offset <= SEEDS_PER_STRATUM - args.attempts_per_stratum
        or (args.episodes is not None and not 0 < args.episodes <= available)
        or not HOLD_STEPS < args.max_steps <= 800
    ):
        parser.error("Choose distinct strata and positive quotas within the reserved seed blocks")
    root = args.root.absolute()
    if root.exists():
        parser.error("Output must be a new directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".expert-next-slot-", dir=root.parent) as temporary:
        target = Path(temporary) / "raw"
        collect(target, args)
        target.rename(root)


if __name__ == "__main__":
    main()
