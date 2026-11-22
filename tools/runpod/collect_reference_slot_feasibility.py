"""Label all slots from verified carry starts in one raw expert video root."""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from append_corrections import correction_source
from collect_held_slot_feasibility import all_slots
from native_held_release import _held_geometry, write_json
from prepare_data import episode_stops, load_macro_labels

from so101_diamond.expert import Expert
from so101_diamond.joint_history import _read_dataset
from so101_diamond.macro_labels import _recorded_actions, _save
from so101_diamond.macro_rollout import LIFT_Z_M, _LiftScore
from so101_diamond.macro_targets import MacroTargets
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME, STATE_SPEC, RecoveryStart, _integration
from so101_diamond.scene import CAMERAS, CUBE_COUNT, JOINTS
from so101_diamond.sim import DiamondSim

CAMERA_KEYS = tuple(f"observation.images.{view}" for view in CAMERAS)


def carry_frames(macros, phases):
    starts = np.flatnonzero(macros.replan_boundaries & ~np.r_[False, macros.replan_boundaries[:-1]])
    carry = starts - 1
    axes = macros.targets[carry, 11:17].reshape(-1, 2, 3)
    upright = np.cross(axes[:, 0], axes[:, 1])[:, 2] >= 0.90
    frames = macros.start[carry[upright]]
    if np.any((phases[frames, 0] < 0) | (phases[frames, 0] >= CUBE_COUNT)):
        raise ValueError("PLACE carries refer to an invalid cube")
    return {int(frame): int(phases[frame, 0]) for frame in frames}


def verify_reset(sim, root, row):
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    snapshot = (root / row["snapshot"]).resolve()
    if not snapshot.is_relative_to(root):
        raise ValueError(f"Reset snapshot escapes source root: {snapshot}")
    with np.load(snapshot, allow_pickle=False) as saved:
        if (
            saved["state_spec"].item() != int(STATE_SPEC)
            or saved["goal_hold"].item() != 0
            or not np.array_equal(saved["state"], _integration(sim))
        ):
            raise ValueError(f"Recorded reset state differs for seed {row['seed']}")


def replay(root, manifest, stops, states, actions, selected, limit):
    rows, labels, rejected = [], [], Counter()
    with DiamondSim() as sim:
        lift = _LiftScore(sim)
        bounds = zip(manifest["episodes"], np.r_[0, stops[:-1]], stops, strict=True)
        for episode, (row, first, stop) in enumerate(bounds):
            if limit is not None and episode >= limit:
                break
            verify_reset(sim, root, row)
            probe = Expert(sim)
            for frame in range(first, stop):
                if not np.array_equal(states[frame], sim.state):
                    raise ValueError(f"Reference joints differ at source frame {frame}")
                cube = selected.get(frame)
                if cube is not None:
                    occupied = _held_geometry(sim, probe, cube)
                    if (
                        occupied is None
                        or sim.cube_positions[cube, 2] < LIFT_Z_M
                        or np.flatnonzero(lift.pad_support(sim) == 3).tolist() != [cube]
                    ):
                        rejected["not_unique_upright_carry"] += 1
                    else:
                        start = RecoveryStart(
                            _integration(sim), sim._hold, states[frame : frame + 1],
                            frame - int(first), "reference_first_carry", len(occupied),
                            tuple(sorted(occupied)),
                        )
                        fixture = SimpleNamespace(start=start, cube=cube, occupied=occupied)
                        status, attempts = all_slots(sim, fixture, probe)
                        if not np.array_equal(_integration(sim), start.integration):
                            raise RuntimeError(f"Slot branches changed replay at frame {frame}")
                        labels.append(status)
                        rows.append({
                            "seed": row["seed"], "domain": row["domain"], "group": row["group"],
                            "episode_index": episode, "frame": frame, "cube": cube,
                            "slots": attempts,
                        })
                sim.step(actions[frame])
            if not sim.succeeded:
                raise ValueError(f"Recorded reference no longer assembles seed {row['seed']}")
            print(f"Verified seed {row['seed']}; {len(rows)} labeled carry starts", flush=True)
    return rows, labels, rejected


def video_frames(root, rows, states):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        "local/reference-slot-feasibility", root=root, video_backend="torchcodec", return_uint8=True
    )
    for records in batched(rows, 32):
        items = dataset.__getitems__([row["frame"] for row in records])
        for row, item in zip(records, items, strict=True):
            frame = row["frame"]
            if (
                int(item["index"]) != frame
                or int(item["episode_index"]) != row["episode_index"]
                or not np.array_equal(item["observation.state"].numpy(), states[frame])
            ):
                raise ValueError(f"Decoded frame does not match source row {frame}")
            images = np.stack([item[key].permute(1, 2, 0).numpy() for key in CAMERA_KEYS])
            if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
                raise ValueError(f"Expected two uint8 RGB video frames at row {frame}")
            yield images


def collect(root, output, limit):
    elapsed = perf_counter()
    source, _ = correction_source(root)
    manifest = json.loads((root / "generation.json").read_text())
    features = json.loads((root / "meta/info.json").read_text())["features"]
    if manifest["outcome"] != FULL_REFERENCE_OUTCOME or any(
        features[key]["dtype"] != "video" for key in CAMERA_KEYS
    ):
        raise ValueError("Expected an exact full-reset training video root")
    stops = episode_stops(root, source.episodes, source.frames)
    path = root / source.macro_file
    load_macro_labels(path, stops)
    phases = np.load(root / "active-phases.npy", allow_pickle=False)
    if phases.dtype != np.int8:
        raise ValueError("Expected recorded int8 cube/phase labels")
    macros = MacroTargets(
        path, 1, spatial=True, active_phases=phases, held_replan_boundary_weight=2
    )
    states, episodes = _read_dataset(root)
    if states.shape != (source.frames, len(JOINTS)) or not np.array_equal(
        episodes, np.searchsorted(stops, np.arange(source.frames), side="right")
    ):
        raise ValueError("Recorded joint/episode rows do not match the verified dataset")
    actions = _recorded_actions(root, stops)
    selected = carry_frames(macros, phases)
    rows, labels, rejected = replay(root, manifest, stops, states, actions, selected, limit)
    if not rows:
        raise ValueError("No physically eligible upright carry starts")
    names = ("seed", "episode_index", "frame", "cube")
    columns = {key: np.asarray([row[key] for row in rows]) for key in names}
    _save(output, {
        "rgb": np.stack(list(video_frames(root, rows, states))), "q": states[columns["frame"]],
        "slot_status": np.stack(labels), "split": np.asarray("train"),
        "source_root": np.asarray(str(root)), **columns,
    })
    write_json(output.with_suffix(".json"), {
        "objective": "reference_held_slot_teacher_counterfactuals", "split": "train",
        "source_root": str(root), "fixtures": len(rows), "rejected": dict(rejected),
        "slots": dict(Counter(slot["outcome"] for row in rows for slot in row["slots"])),
        "seconds": perf_counter() - elapsed, "episodes": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path, help="one raw training reference video root")
    parser.add_argument("--limit-episodes", type=int, help="bounded replay for a timing smoke test")
    args = parser.parse_args()
    if (
        args.output.suffix != ".npz"
        or args.output.exists()
        or args.output.with_suffix(".json").exists()
        or (args.limit_episodes is not None and args.limit_episodes < 1)
    ):
        parser.error("Require a new .npz output, a new sibling report and a positive episode limit")
    collect(args.root.resolve(), args.output, args.limit_episodes)
