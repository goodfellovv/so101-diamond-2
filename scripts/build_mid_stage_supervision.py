"""Limit mid-stage ACT supervision to one physically verified staged placement."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from so101_diamond.expert import Expert
from so101_diamond.held_placement_eval import _PlacementScore
from so101_diamond.macro_labels import _save
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import _SpecialistRouting
from so101_diamond.recovery import STATE_SPEC, RecoveryStart, _integration, _restore
from so101_diamond.sim import HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import _recorded_actions


def _restore_fixture(sim, root, episode, prehistory):
    path = root / episode["snapshot"]
    with np.load(path, allow_pickle=False) as data:
        if data["state_spec"].item() != int(STATE_SPEC) or not np.array_equal(
            data["motion_prehistory"], prehistory
        ):
            raise ValueError(f"Snapshot state format or motion history disagrees in {path}")
        start = RecoveryStart(
            data["state"],
            data["goal_hold"].item(),
            data["joint_history"],
            episode["prefix_steps"],
            episode["event"],
            episode["staged_cubes"],
        )
    if start.integration.shape != _integration(sim).shape:
        raise ValueError(f"Wrong integration state size in {path}")
    _restore(sim, start)
    if not np.array_equal(_integration(sim), start.integration) or not np.array_equal(
        sim.state, start.joint_history[-1]
    ):
        raise ValueError(f"Exact integration or latest joint observation disagrees in {path}")


def _placement_cutoff(probe, occupied, actions, active, macro_ends):
    cube = int(active[0])
    if cube not in set(range(len(probe.sim.cubes))) - set(occupied.values()):
        raise ValueError("The first teacher target must be an unstaged cube")
    next_target = np.flatnonzero(active != cube)
    if not len(next_target) or next_target[0] not in macro_ends:
        raise ValueError("The first teacher target must end at a native macro boundary")
    stage_end = int(next_target[0])
    boundaries = set(macro_ends[macro_ends <= stage_end])
    score = _PlacementScore(probe, cube, occupied)
    sim = probe.sim
    stage_end_slot = None
    confirmed = None
    for step, action in enumerate(actions[: stage_end + HOLD_STEPS - 1], start=1):
        sim.step(action)
        stable = score.observe()
        if score.disturbed:
            raise ValueError("An original staged cube lost its released placement")
        if stable and confirmed is None:
            confirmed = step
        elif not stable and confirmed is not None:
            raise ValueError("The first confirmed placement lost stability before a macro end")
        if step > stage_end:
            # Use later physics only to confirm the release, never as next-target labels.
            if score.slot != stage_end_slot:
                break
            if stable:
                return stage_end, confirmed, cube, score.slot
            continue
        if step not in boundaries:
            continue
        released = score.slot is not None and _SpecialistRouting.release_clearance(
            sim.data.site_xpos[probe.site], float(sim.state[-1])
        )
        if released:
            if staged_assignments(probe) != {**occupied, score.slot: cube}:
                raise ValueError("The released placement changed an ambiguous number of slots")
            if stable:
                return step, confirmed, cube, score.slot
            if step == stage_end:
                stage_end_slot = score.slot
        if step == stage_end and stage_end_slot is None:
            break
    raise ValueError("No stable released placement at a first-target macro boundary")


def _verify_tail(merged, source, stops, first_episode):
    row = int(np.searchsorted(merged["episode_index"], first_episode))
    if row == len(merged["start"]) or not len(source["start"]):
        raise ValueError(f"Missing source macros at merged episode {first_episode}")
    frame = int(merged["start"][row])
    interval = slice(row, row + len(source["start"]))
    shifts = {"start": frame, "stop": frame, "episode_index": first_episode}
    for key in ("start", "stop", "episode_index", "kind", "steps", "settle", "params"):
        expected = source[key] + shifts[key] if key in shifts else source[key]
        if not np.array_equal(merged[key][interval], expected):
            raise ValueError(f"Merged macro array {key} disagrees at episode {first_episode}")
    episode_rows = slice(first_episode, first_episode + len(stops))
    if not np.array_equal(merged["prehistory"][episode_rows], source["prehistory"]):
        raise ValueError(f"Merged prehistory disagrees at episode {first_episode}")
    last_per_episode = np.r_[source["episode_index"][:-1] != source["episode_index"][1:], True]
    if not np.array_equal(source["stop"][last_per_episode], stops) or not np.array_equal(
        source["episode_index"][last_per_episode], np.arange(len(stops))
    ):
        raise ValueError("Source macro episode IDs disagree with the manifest")
    return frame


def _overlay(merged_path, roots):
    manifests = [json.loads((root / "generation.json").read_text()) for root in roots]
    with np.load(merged_path, allow_pickle=False) as file:
        merged = dict(file)
    if "supervision_stop" in merged:
        raise ValueError("Use the original merged motion sidecar")
    ep = merged["episode_index"]
    if ep.ndim != 1 or not ep.size or ep.dtype.kind not in "iu" or np.any(ep[1:] < ep[:-1]):
        raise ValueError("Merged motion episode IDs must be nonempty, integral and ordered")
    ends = np.r_[ep[:-1] != ep[1:], True]
    stop = merged["stop"][ends].copy()
    first = len(stop) - sum(len(report["episodes"]) for report in manifests)
    if first < 0 or not np.array_equal(ep[ends], np.arange(len(stop))):
        raise ValueError("Merged episode IDs must be consecutive and contain the source tail")
    preserved = first
    rows = []
    with DiamondSim() as sim:
        probe = Expert(sim)
        for root, manifest in zip(roots, manifests, strict=True):
            episodes = manifest["episodes"]
            if not episodes or manifest["outcome"] != "spatial_dagger_recovery":
                raise ValueError(f"Expected nonempty spatial recovery data in {root}")
            stops = np.cumsum([episode["steps"] for episode in episodes])
            actions = _recorded_actions(root, episodes)
            phases = np.load(root / "active-phases.npy", allow_pickle=False)
            if phases.shape != (len(actions), 2) or phases.dtype != np.int8:
                raise ValueError(f"Misaligned active phase rows in {root}")
            with np.load(root / "macros.npz", allow_pickle=False) as file:
                source = dict(file)
            frame = _verify_tail(merged, source, stops, first)
            starts = np.r_[0, stops[:-1]]
            for index, (episode, lo, hi) in enumerate(zip(episodes, starts, stops, strict=True)):
                domain, count = episode["domain"], episode["staged_cubes"]
                try:
                    _restore_fixture(sim, root, episode, source["prehistory"][index])
                    occupied = staged_assignments(probe)
                    if (
                        domain not in PLACEMENT_DOMAINS
                        or count not in (1, 2)
                        or len(occupied) != count
                        or sorted(occupied) != sorted(episode["occupied_slots"])
                    ):
                        raise ValueError("Saved and measured one- or two-stage slots disagree")
                    ends = source["stop"][source["episode_index"] == index] - lo
                    cutoff, confirmed, cube, slot = _placement_cutoff(
                        probe, occupied, actions[lo:hi], phases[lo:hi, 0], ends
                    )
                except ValueError as error:
                    raise ValueError(f"{root}, seed {episode['seed']}: {error}") from error
                stop[first + index] = frame + lo + cutoff
                rows.append(
                    dict(
                        source=str(root),
                        episode_index=first + index,
                        seed=episode["seed"],
                        domain=domain,
                        staged_cubes=count,
                        added_cube=cube,
                        added_slot=slot,
                        cutoff_steps=cutoff,
                        stable_confirmed_steps=confirmed,
                        original_steps=int(hi - lo),
                    )
                )
            first += len(episodes)
    merged["supervision_stop"] = stop
    return merged, dict(
        preserved_episodes=preserved,
        truncated_episodes=len(rows),
        strata=Counter(f"{row['domain']}/{row['staged_cubes']}" for row in rows),
        episodes=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("merged_motions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+", help="mid-stage roots in merged order")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sources = [root.resolve() for root in args.sources]
    protected = {args.merged_motions.resolve(), *(root / "macros.npz" for root in sources)}
    outputs = [args.output.resolve()] + ([args.report.resolve()] if args.report else [])
    if (
        len(set(sources)) != len(sources)
        or len(set(outputs)) != len(outputs)
        or (protected.intersection(outputs))
    ):
        parser.error("Use distinct source roots and output paths")
    labels, report = _overlay(args.merged_motions, sources)
    _save(args.output, labels)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}))


if __name__ == "__main__":
    main()
