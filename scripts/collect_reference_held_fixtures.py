"""Extract fixture-only first-held snapshots from exact full reference replays."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from native_held_release import EVENT, _held_geometry, _restore_fixture, _vacant_target, write_json

from so101_diamond.expert import Expert
from so101_diamond.joint_history import HISTORY_AGES, JointHistory, _read_dataset
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.macro_labels import _recorded_actions
from so101_diamond.macro_rollout import LIFT_HOLD_STEPS, _LiftScore
from so101_diamond.macro_targets import MacroTargets
from so101_diamond.recovery import (
    FULL_REFERENCE_OUTCOME,
    RESET_REFERENCE_EVENT,
    STATE_SPEC,
    _integration,
    _snapshot,
    _write_snapshot,
)
from so101_diamond.scene import CAMERAS, JOINTS
from so101_diamond.sim import FACE_NAMES, PLACEMENT_DOMAINS, DiamondSim
from so101_diamond.waypoint_labels import TaskPhase
from tools.runpod.prepare_data import episode_stops, load_macro_labels, staged_output

PREFIX_SOURCE = "exact_expert_reference"
PRIOR_STAGE_COUNTS = (0, 1, 2)


def _source(root: Path):
    manifest = json.loads((root / "generation.json").read_text())
    info = json.loads((root / "meta" / "info.json").read_text())
    episodes = manifest["episodes"]
    provenance = manifest.get("motion_rollout", {})
    lower, upper = manifest["train_seed_start"], manifest["train_seed_stop"]
    if (
        manifest.get("outcome") != FULL_REFERENCE_OUTCOME
        or manifest.get("split") != "train"
        or "checkpoint" not in manifest
        or manifest["checkpoint"] is not None
        or manifest.get("quota_complete") is not True
        or manifest.get("requested_episodes") != len(episodes)
        or provenance.get("prefix_source") != "reset"
        or provenance.get("prefix_steps") != 0
        or not 0 <= lower < upper <= SPLIT_SIZE
        or any(
            info["features"][f"observation.images.{camera}"]["dtype"] != "video"
            for camera in CAMERAS
        )
        or any(
            row.get("event") != RESET_REFERENCE_EVENT
            or row.get("teacher") != "Expert"
            or row.get("prefix_steps") != 0
            or row.get("staged_cubes") != 0
            or row.get("occupied_slots") != []
            or row["domain"] not in PLACEMENT_DOMAINS
            or row["group"] not in FACE_NAMES
            or type(row["seed"]) is not int
            or not lower <= row["seed"] < upper
            for row in episodes
        )
    ):
        raise ValueError(f"Expected complete expert full-reset video references in {root}")
    stops = episode_stops(root, len(episodes), info["total_frames"])
    if [row["steps"] for row in episodes] != np.diff(stops, prepend=0).tolist():
        raise ValueError(f"Reference lengths disagree with LeRobot metadata in {root}")
    return episodes, stops


def _verify_reset(sim, root, row):
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    path = (root / row["snapshot"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Reference snapshot escapes its source: {path}")
    with np.load(path, allow_pickle=False) as saved:
        if (
            saved["state_spec"].item() != int(STATE_SPEC)
            or saved["goal_hold"].item() != 0
            or not np.array_equal(saved["state"], _integration(sim))
            or not np.array_equal(saved["joint_history"], sim.state[None])
            or sim.layout.arm_profile != row["arm_profile"]
        ):
            raise ValueError(f"Reset snapshot does not reproduce seed {row['seed']}")


def _replay(sim, states, actions, phases, contexts, macros, start, stop, staged_count):
    probe = Expert(sim)
    previous = JointHistory()
    previous.reset(sim.state)
    lift = _LiftScore(sim)
    macro_starts = set(macros.start[(macros.start >= start) & (macros.start < stop)].tolist())
    candidate = None
    for frame in range(start, stop):
        if not np.array_equal(states[frame], sim.state):
            raise ValueError(f"Recorded joint positions differ from replay at frame {frame}")
        if candidate is None and frame in macro_starts and phases[frame, 1] == TaskPhase.PLACE:
            cube = int(phases[frame, 0])
            if (
                cube >= 0
                and np.flatnonzero(lift.held >= LIFT_HOLD_STEPS).tolist() == [cube]
                and np.flatnonzero(lift.pad_support(sim) == 3).tolist() == [cube]
                and (occupied := _held_geometry(sim, probe, cube)) is not None
                and len(occupied) == staged_count
            ):
                if not np.array_equal(previous.observation(), contexts[frame]):
                    raise ValueError(f"Recorded joint history differs at frame {frame}")
                ctrl = np.clip(actions[frame - 1], sim.limits[:, 0], sim.limits[:, 1])
                if not np.array_equal(sim.data.ctrl[sim.actions], ctrl):
                    raise ValueError(f"Previous issued control differs at frame {frame}")
                occupied = {int(slot): int(body) for slot, body in occupied.items()}
                slot, distance = _vacant_target(probe, cube, occupied)
                snapshot = _snapshot(
                    sim,
                    previous,
                    frame - int(start),
                    EVENT,
                    staged_count,
                    occupied_slots=tuple(sorted(occupied)),
                    motion_prehistory=macros.history(torch.tensor([frame]))[0].numpy(),
                )
                candidate = (
                    snapshot,
                    ctrl,
                    {
                        "held_cube": cube,
                        "occupied": occupied,
                        "target_slot": slot,
                        "target_distance_m": distance,
                        "slot_strategy": "nearest",
                        "slot_provenance": "geometric_nearest_for_fixture_schema",
                        "source_frame": frame,
                        "source_motion_phase": TaskPhase.PLACE.name.lower(),
                    },
                )
        sim.step(actions[frame])
        if candidate is None:
            previous.advance(sim.state)
            lift.observe(sim)
    if not sim.succeeded:
        raise ValueError(f"Strict reference replay did not complete at frame {stop}")
    return candidate


def collect(output: Path, roots: list[Path], limit: int | None) -> None:
    sources = [(root, *_source(root)) for root in roots]
    identities = [(row["domain"], row["seed"]) for _, rows, _ in sources for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Reference roots repeat a domain and seed")
    requested = len(identities) if limit is None else min(limit, len(identities))
    recorded, counts, rejected = [], Counter(), Counter()
    attempted = 0
    with staged_output(output) as (_, target), DiamondSim() as sim, torch.inference_mode():
        for source_index, (root, rows, stops) in enumerate(sources):
            if attempted == requested:
                break
            macros_path = root / "macros.npz"
            labels = load_macro_labels(macros_path, stops)
            if labels["prehistory"].any():
                raise ValueError(f"Expected empty prehistory at every reference reset in {root}")
            macros = MacroTargets(macros_path, 1, spatial=True)
            states, episode_ids = _read_dataset(root)
            actions = _recorded_actions(root, stops)
            phases = np.load(root / "active-phases.npy", allow_pickle=False, mmap_mode="r")
            contexts = np.load(root / "joint-history.npy", allow_pickle=False, mmap_mode="r")
            frames = int(stops[-1])
            if (
                states.shape != (frames, len(JOINTS))
                or not np.array_equal(
                    episode_ids, np.searchsorted(stops, np.arange(frames), "right")
                )
                or phases.shape != (frames, 2)
                or phases.dtype != np.int8
                or np.any((phases[:, 0] < -1) | (phases[:, 0] >= len(sim.cubes)))
                or np.any((phases[:, 1] < 0) | (phases[:, 1] >= len(TaskPhase)))
                or contexts.shape != (frames, len(HISTORY_AGES), len(JOINTS))
                or contexts.dtype != np.float32
            ):
                raise ValueError(f"Malformed reference sidecars in {root}")
            within_group = Counter()
            for source_episode, (row, start, stop) in enumerate(
                zip(rows, np.r_[0, stops[:-1]], stops, strict=True)
            ):
                if attempted == requested:
                    break
                attempted += 1
                group = row["group"]
                group_index = source_index + FACE_NAMES.index(group) + within_group[group]
                staged_count = PRIOR_STAGE_COUNTS[group_index % len(PRIOR_STAGE_COUNTS)]
                within_group[group] += 1
                stratum = f"{row['domain']}/{staged_count}"
                _verify_reset(sim, root, row)
                try:
                    capture = _replay(
                        sim, states, actions, phases, contexts, macros, start, stop, staged_count
                    )
                except ValueError as error:
                    raise ValueError(f"{root}, seed {row['seed']}: {error}") from error
                if capture is None:
                    rejected[stratum] += 1
                    continue
                snapshot, ctrl, details = capture
                fixture = {
                    **{key: row[key] for key in ("seed", "group", "domain", "arm_profile")},
                    "capture": "first-held",
                    "event": EVENT,
                    "prefix_source": PREFIX_SOURCE,
                    "prefix_steps": snapshot.step,
                    "predicted_phase": None,
                    "staged_cubes": staged_count,
                    "occupied_slots": snapshot.occupied_slots,
                    "source_root": str(root.resolve()),
                    "source_episode_index": source_episode,
                    "snapshot": _write_snapshot(target, len(recorded), snapshot),
                    **details,
                }
                _restore_fixture(sim, target / "generation.json", fixture)
                if not np.array_equal(sim.data.ctrl[sim.actions], ctrl):
                    raise ValueError(f"Restored previous control differs for seed {row['seed']}")
                recorded.append(fixture)
                counts[stratum] += 1
            print(f"{attempted}/{requested} strict replays, {len(recorded)} fixtures", flush=True)

        if not recorded:
            raise RuntimeError("No exact first-held placement fixtures were found")
        write_json(
            target / "generation.json",
            {
                "outcome": "expert_reference_held_fixtures",
                "objective": EVENT,
                "split": "train",
                "official_score_eligible": False,
                "checkpoint": None,
                "prefix_source": PREFIX_SOURCE,
                "state_spec": "mjSTATE_INTEGRATION",
                "requested_episodes": requested,
                "quota_complete": len(recorded) == requested,
                "attempted": attempted,
                "accepted_by_domain_and_staged_count": dict(counts),
                "missing_by_domain_and_staged_count": dict(rejected),
                "episodes": recorded,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new fixture-only root")
    parser.add_argument("roots", nargs="+", type=Path, help="raw full-reference dataset roots")
    parser.add_argument("--limit", type=int, help="maximum original episodes replayed")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    torch.set_num_threads(1)
    collect(args.output, args.roots, args.limit)


if __name__ == "__main__":
    main()
