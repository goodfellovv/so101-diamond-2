"""Collect strict PLACE-only clips from original native Q physically held training queries."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_native_next_slot_disturbance import CADENCE, _digest, _origin, _select, _sources
from native_held_release import _check_policy, _held_geometry, write_json
from probe_held_query import CONTROL_RECEIPT_ENCODING, HELD_SEARCH_LIMIT, HeldCapture
from probe_raw_act_seating_repair import run_trial

from so101_diamond.expert import Expert, ExpertFailure
from so101_diamond.held_placement_demo import _plan_held_release
from so101_diamond.held_placement_eval import _cube_contacts, _staging_disturbed
from so101_diamond.learning import _create_dataset, _load_act
from so101_diamond.macro_rollout import _LiftScore
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.recovery import _integration, _restore, _write_recovery, _write_recovery_sidecars
from so101_diamond.scene import CUBE_COUNT
from so101_diamond.sim import HOLD_STEPS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase, _write_labels

OUTCOME = "native_q_held_place"


class _HeldQuery(HeldCapture):
    def __init__(self, bodies, occupied):
        super().__init__(bodies, occupied)
        self.actions = []

    def observe(self, rollout):
        super().observe(rollout)
        self.actions.append(np.asarray(rollout.last_command, dtype="<f8").copy())

    def replay(self, sim, source, held, result):
        actions = np.stack(self.actions)
        receipt = self.controls.receipt(result)
        if _digest(actions) != receipt["servo_targets_sha256"] or len(actions) != held.step:
            raise RuntimeError("Held query control tape differs from executed native Q")
        _restore(sim, source)
        for action in actions:
            sim.step(action)
        if (
            not np.array_equal(_integration(sim), held.integration)
            or not np.array_equal(sim.state, held.joint_history[-1])
            or sim._hold != held.goal_hold
        ):
            raise RuntimeError("Native Q controls did not reproduce the held query")
        return actions


def _terminal(sim, cube, slot, occupied):
    probe = Expert(sim)
    supported, touched = _cube_contacts(sim)
    body = sim.cubes[cube]
    return (
        body in supported
        and body not in touched
        and not _staging_disturbed(probe, occupied, supported, touched)
        and staged_assignments(probe) == occupied | {slot: cube}
    )


def _place(sim, start, occupied, cube, slot, max_steps):
    _restore(sim, start)
    probe, lift = Expert(sim), _LiftScore(sim)
    if (
        _held_geometry(sim, probe, cube) != occupied
        or np.flatnonzero(lift.pad_support(sim) == 3).tolist() != [cube]
        or not np.array_equal(sim.state, start.joint_history[-1])
        or not np.array_equal(_integration(sim), start.integration)
    ):
        raise RuntimeError("Saved native Q clamp or staged mapping changed on restore")
    target = sim.data.ctrl[sim.actions].copy()
    try:
        plan = _plan_held_release(sim, target, cube, slot, occupied, max_steps=max_steps)
    except ExpertFailure as error:
        return None, str(error).partition(":")[0], None
    if not np.all(plan.labels[:, -2:] == (cube, TaskPhase.PLACE)):
        raise RuntimeError("Native Q held teacher lost its PLACE-only target")
    apertures = np.r_[target[-1], plan.actions[:, -1]]
    openings = np.flatnonzero(apertures[1:] > apertures[0] + 1e-6)
    if not len(openings) or np.any(np.diff(apertures) < -1e-6):
        return None, "jaw_reclosed_or_never_opened", None
    opening = int(openings[0])

    _restore(sim, start)
    for action in plan.actions[:opening]:
        sim.step(action)
        if not lift.pad_support(sim)[cube] and not probe._staged(cube, slot):
            return None, "clamp_lost_before_opening", None
    for action in plan.actions[opening:]:
        sim.step(action)
    if not np.array_equal(_integration(sim), plan.terminal):
        raise RuntimeError("Held PLACE actuator tape diverged from the teacher")
    if not _terminal(sim, cube, slot, occupied):
        return None, "wrong_terminal_mapping_or_contact", None
    return plan, None, opening + 1


def _native_prefix(sim, path, row, trial, actor, source_restore=_origin):
    start, occupied, rgb = source_restore(sim, path, row, trial)
    bodies = tuple(sorted(set(range(CUBE_COUNT)).difference(occupied.values())))
    capture = _HeldQuery(bodies, occupied)
    result = run_trial(
        sim,
        row,
        start,
        rgb,
        bodies,
        None,
        occupied,
        actor,
        CADENCE,
        explicit=False,
        limit=HELD_SEARCH_LIMIT,
        target_name="remaining_cube",
        step_observer=capture.observe,
        stop_before_query=capture.before_query,
    )
    evidence = capture.report(result)
    if capture.frame is None:
        return occupied, evidence, None
    held, _ = capture.frame
    actions = capture.replay(sim, start, held, result)
    held = replace(held, step=start.step + held.step, event=OUTCOME)
    return (
        occupied,
        evidence | {"held_receipt": capture.receipt},
        (held, capture.held_cube, actions),
    )


def collect(root, args, actor):
    source_restore = _origin
    prepared = getattr(args, "prepared_sources", None) is not None
    if prepared:
        from prepared_q_held_source import prepared_sources, restore_prepared

        selected, receipts = prepared_sources(
            args.prepared_sources, args.per_stratum, args.selection_seed
        )
        source_restore = restore_prepared
    else:
        groups, receipts = _sources(args.sources)
        selected = _select(groups, args.per_stratum, args.selection_seed, stages=tuple(args.stages))
    episodes, plans, histories, prefixes, trials = [], [], [], [], []
    dataset = None
    with DiamondSim() as sim:
        try:
            for index, (path, row, source) in enumerate(selected):
                occupied, evidence, captured = _native_prefix(
                    sim, path, row, source, actor, source_restore
                )
                identity = {
                    key: row[key]
                    for key in (
                        "seed",
                        "domain",
                        "group",
                        "arm_profile",
                        "staged_cubes",
                        "occupied_slots",
                    )
                }
                source_context = (
                    dict(
                        source_kind="expert_prepared_train",
                        source_vacancy=row["desired_slot"],
                        source_target_face=row["target_face"],
                        source_preparation_tape=row["preparation_tape"],
                        source_preparation_tape_sha256=row["preparation_tape_sha256"],
                    )
                    if prepared
                    else dict(
                        native_opening_tick=row["native_opening_tick"],
                        native_frame_tick=row["native_frame_tick"],
                    )
                )
                trial = (
                    identity
                    | evidence
                    | (source_context if prepared else {})
                    | dict(
                        source_manifest=str(path),
                        source_episode_index=row["episode_index"],
                        source_snapshot=row["snapshot"],
                        protected_staged=occupied,
                        branches=[],
                    )
                )
                trials.append(trial)
                if captured is None:
                    continue
                held, cube, commands = captured
                prefix_path = f"native-prefixes/scene-{index:06d}.npz"
                trial["held_cube"] = cube
                for slot in range(CUBE_COUNT):
                    if slot in occupied:
                        continue
                    plan, refusal, opening = _place(sim, held, occupied, cube, slot, args.max_steps)
                    branch = {"desired_slot": slot, "admission": refusal or "accepted"}
                    trial["branches"].append(branch)
                    if plan is None:
                        continue
                    if dataset is None:
                        dataset = _create_dataset(
                            root, "local/diamond-native-q-held-place", use_videos=True
                        )
                    number = len(episodes)
                    snapshot, history = _write_recovery(
                        sim,
                        dataset,
                        root,
                        number,
                        held,
                        plan,
                        use_videos=True,
                        verify=partial(_terminal, cube=cube, slot=slot, occupied=occupied),
                    )
                    branch["episode_index"] = number
                    branch["steps"] = len(plan.actions)
                    episodes.append(
                        identity
                        | dict(
                            episode_index=number,
                            source_seed=row["seed"],
                            event=OUTCOME,
                            source_manifest=str(path),
                            source_episode_index=row["episode_index"],
                            source_snapshot=row["snapshot"],
                            **source_context,
                            prefix_steps=held.step,
                            snapshot=snapshot,
                            native_q_prefix=prefix_path,
                            held_cube=cube,
                            desired_slot=slot,
                            steps=len(plan.actions),
                            first_intentional_open_tick=opening,
                            macro_ticks=[span.stop - span.start for span in plan.spans],
                        )
                    )
                    plans.append(plan)
                    histories.append(history)
                    prefixes.append(held.motion_prehistory)
                if any(branch["admission"] == "accepted" for branch in trial["branches"]):
                    (root / prefix_path).parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(root / prefix_path, actions=commands)
        finally:
            if dataset is not None:
                dataset.finalize()

    if episodes:
        _write_recovery_sidecars(root, episodes, plans, histories, prefixes)
        slots = np.asarray([row["desired_slot"] for row in episodes], dtype=np.int8)
        _write_labels(
            root / "desired-slot.npy", np.repeat(slots, [row["steps"] for row in episodes])
        )
    write_json(
        root / "generation.json",
        dict(
            outcome=OUTCOME,
            objective="strict_place_from_native_q_held_query",
            split="train",
            official_score_eligible=False,
            use_videos=True,
            desired_slot_sidecar="desired-slot.npy" if episodes else None,
            **({"source_kind": "expert_prepared_train"} if prepared else {}),
            q_checkpoint=str(args.q.resolve()),
            q_cadence=CADENCE,
            q_search_steps=HELD_SEARCH_LIMIT,
            max_steps=args.max_steps,
            stable_ticks=HOLD_STEPS,
            selection_seed=args.selection_seed,
            control_receipt_encoding=CONTROL_RECEIPT_ENCODING,
            sources=receipts,
            requested_scenes=len(selected),
            accepted_episodes=len(episodes),
            training_seeds=sorted({row["seed"] for row in episodes}),
            held_admissions=dict(Counter(row["held_admission"] for row in trials)),
            branch_admissions=dict(
                Counter(branch["admission"] for row in trials for branch in row["branches"])
            ),
            trials=trials,
            episodes=episodes,
        ),
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=Path, required=True)
    source_options = parser.add_mutually_exclusive_group(required=True)
    source_options.add_argument(
        "--sources", type=Path, nargs="+", help="original native training roots"
    )
    source_options.add_argument(
        "--prepared-sources", type=Path, nargs="+", help="balanced stage-three TRAIN roots"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--stages",
        type=int,
        choices=(1, 2, 3),
        nargs="+",
        default=(1, 2, 3),
        help="stage counts for the native input mode",
    )
    parser.add_argument(
        "--per-stratum",
        type=int,
        default=8,
        help="requests per stage/domain (native) or domain/vacancy/face (prepared)",
    )
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=220)
    args = parser.parse_args()
    output = args.output.absolute()
    if (
        output.exists()
        or len(set(args.stages)) != len(args.stages)
        or args.per_stratum < 1
        or args.selection_seed < 0
        or not 200 <= args.max_steps <= 240
    ):
        parser.error("Use a new output, distinct stages, positive quotas and a 200–240 tick cap")
    actor = _load_act(str(args.q), args.device)[:2]
    _check_policy(actor[0], CADENCE)
    if getattr(actor[0].config, "use_desired_staging_slot", False):
        parser.error("Capture requires ordinary unconditioned Q")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".native-held-place-", dir=output.parent) as temporary:
        root = Path(temporary) / "raw"
        with torch.inference_mode():
            collect(root, args, actor)
        root.rename(output)


if __name__ == "__main__":
    main()
