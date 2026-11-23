"""Capture sensor-gated native Q windows, then score two exact continuations."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from collect_native_causal_recovery import PREFIX_STEPS, STALL_TICKS, WITNESS_STEPS
from collect_native_down_turn import _exact_replay, _native_prefixes
from native_held_release import _check_policy, write_json
from probe_native_causal_recovery import _candidate, _counts, _native

from so101_diamond import macro_rollout
from so101_diamond.expert import Expert
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
from so101_diamond.macro_labels import _save
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import PlacementRouting, _blue_normal, _estimated_staged_slots
from so101_diamond.recovery import RecoveryStart, _integration, _restore, _snapshot, _write_snapshot
from so101_diamond.sim import PLACEMENT_DOMAINS, DiamondSim

OBJECTIVE = "counterfactual_actor_selector"
MIN_ACTIVITY_TICKS = 160
Q_CADENCE = 6
TRAIN_OFFSETS = {"grid": 884_000, "continuous": 885_000}


@dataclass
class _Window:
    start: RecoveryStart
    band: str
    inputs: dict[str, np.ndarray]
    actions: list[np.ndarray] = field(default_factory=list)
    terminal: np.ndarray | None = None
    goal_hold: int | None = None
    completed: bool = False


class _Capture(macro_rollout._MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.windows = {}
        self.pending = None
        self.denied = Counter()
        self.observation = None

    def observe(self, renderer=None):
        self.observation = super().observe(renderer)
        return self.observation

    def capture(self, commands, poses):
        band = "early" if self.steps < STALL_TICKS else "late"
        if self.pending is not None or band in self.windows:
            return
        if self.steps < MIN_ACTIVITY_TICKS or self.steps + WITNESS_STEPS > self.limit:
            return
        jaw = float(self.observation[STATE][-1])
        pinch = self._read_pinch()
        if not _blue_normal(poses)[0].all() or not PlacementRouting().released(poses, pinch, jaw):
            self.denied["not_rgb_clear"] += 1
            return
        staged, unique = _estimated_staged_slots(poses)
        if staged or not unique:
            self.denied["staged_or_ambiguous"] += 1
            return
        if not np.isfinite(commands).all():
            self.denied["invalid_q_chunk"] += 1
            return
        if self.history is None or self.motion_history is None:
            raise ValueError("Selector capture requires Q's measured and executed histories")
        start = _snapshot(
            self.sim,
            self.history,
            self.steps,
            "clear_primary",
            0,
            motion_prehistory=self.motion_history.observe(),
        )
        recovery = self.assembly_recovery_routing
        inputs = {
            "rgb": np.stack([self.observation[key] for key in CAMERA_KEYS]),
            "q": self.observation[STATE].copy(),
            "q_commands": commands.copy(),
            "q_poses": poses.copy(),
            "pinch_height_m": np.asarray(pinch[2], dtype=np.float32),
            "rejection_streak": np.asarray(recovery.rejection_streak, dtype=np.int32),
            "ticks_since_rgb_progress": np.asarray(self.steps - recovery.last_progress_at),
        }
        self.pending = self.windows[band] = _Window(start, band, inputs)

    def _step_success(self, assembly_succeeded):
        success = super()._step_success(assembly_succeeded)
        if self.pending is not None:
            window = self.pending
            window.actions.append(self.last_command.copy())
            if success or len(window.actions) == WITNESS_STEPS:
                window.terminal = _integration(self.sim)
                window.goal_hold = self.sim._hold
                window.completed = success
                self.pending = None
        return success

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None:
            if self.pending is not None:
                raise RuntimeError("A recorded Q window ended without a terminal measurement")
            self.candidates[self.seed] = list(self.windows.values())
            result["selector_capture"] = {
                "bands": list(self.windows),
                "denied_queries": dict(self.denied),
            }
        return result


def _stock_window(sim, window):
    actions = np.stack(window.actions)
    _exact_replay(sim, window.start, actions, window.terminal)
    if sim._hold != window.goal_hold:
        raise RuntimeError("Recorded stock goal-hold state was not reproduced")
    executed = len(actions)
    if executed < WITNESS_STEPS:
        if not window.completed:
            raise ValueError("Only a strict terminal success can end stock early")
        # Once stock stops at a strict goal, hold its final target for the remaining ticks.
        padding = np.repeat(actions[-1:], WITNESS_STEPS - executed, axis=0)
        for action in padding:
            sim.step(action)
        actions = np.concatenate((actions, padding))
    return {
        "native_actions": actions,
        "native_terminal": _integration(sim),
        "native_goal_hold": np.asarray(sim._hold),
    }, executed


def collect(args):
    if args.root.exists():
        raise FileExistsError(args.root)
    split = args.split
    offset = TRAIN_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    requested = seeds(split, offset, args.seeds)
    stock_primary = macro_rollout._primary_chunk

    def _observe_primary(rollout, primary, commands, estimate, count, *, compressing=False):
        if not compressing:
            rollout.capture(commands[0, :count], estimate)
        return stock_primary(rollout, primary, commands, estimate, count, compressing=compressing)

    args.witness_steps = WITNESS_STEPS
    args.min_pinch_height_mm = 55
    with patch.object(macro_rollout, "_primary_chunk", _observe_primary):
        windows, trials = _native_prefixes(args, requested, watch=_Capture, group="mixed")
    args.root.mkdir(parents=True)
    rows = []
    with DiamondSim() as sim:
        for trial in trials:
            for window in windows.get(trial["seed"], ()):
                _restore(sim, window.start)
                occupied = staged_assignments(Expert(sim))
                start = replace(
                    window.start, staged_count=len(occupied), occupied_slots=tuple(sorted(occupied))
                )
                evidence, executed = _stock_window(sim, window)
                index = len(rows)
                witness = f"witnesses/episode-{index:06d}.npz"
                features = f"features/episode-{index:06d}.npz"
                _save(args.root / witness, evidence)
                _save(args.root / features, window.inputs)
                rows.append(
                    {
                        **{key: trial[key] for key in ("domain", "group", "seed", "arm_profile")},
                        "band": window.band,
                        "stock_episode_success": trial["success"],
                        "stock_goal_at_tick": executed if window.completed else None,
                        "stock_executed_ticks": executed,
                        "prefix_steps": start.step,
                        "staged_cubes": len(occupied),
                        "occupied_slots": list(start.occupied_slots),
                        "occupied": occupied,
                        "physical_fault": {"kind": "unlabeled_clear_query"},
                        "snapshot": _write_snapshot(args.root, index, start),
                        "witness": witness,
                        "witness_steps": WITNESS_STEPS,
                        "features": features,
                    }
                )
    write_json(
        args.root / "generation.json",
        {
            "objective": OBJECTIVE,
            "split": split,
            "domain": args.domain,
            "seed_start": requested.start,
            "seed_stop": requested.stop,
            "bundle": str(args.bundle.resolve()),
            "observers": {
                key: str(getattr(args, key).resolve())
                for key in (
                    "carried_yaw_checkpoint",
                    "staged_slots_checkpoint",
                    "slot_feasibility_checkpoint",
                )
            },
            "query_cadence": Q_CADENCE,
            "prefix_ticks": PREFIX_STEPS,
            "minimum_activity_ticks": MIN_ACTIVITY_TICKS,
            "late_at_tick": STALL_TICKS,
            "window_ticks": WITNESS_STEPS,
            "episodes": rows,
            "trials": trials,
        },
    )


def probe(args):
    actor = _load_act(str(args.candidate), args.device)[:2]
    _check_policy(actor[0], Q_CADENCE)
    rows, seen = [], set()
    with DiamondSim() as sim, torch.inference_mode():
        for source in args.fixtures:
            manifest = (source / "generation.json" if source.is_dir() else source).resolve()
            metadata = json.loads(manifest.read_text())
            if metadata["objective"] != OBJECTIVE or metadata["window_ticks"] != WITNESS_STEPS:
                raise ValueError(f"Expected 320-tick counterfactual selector frames in {manifest}")
            split = metadata["split"]
            allowed = seeds(split, 0, SPLIT_SIZE)
            for row in metadata["episodes"]:
                key = row["seed"], row["band"]
                if (
                    key in seen
                    or row["seed"] not in allowed
                    or row["domain"] != metadata["domain"]
                    or not metadata["seed_start"] <= row["seed"] < metadata["seed_stop"]
                    or row["band"] not in ("early", "late")
                ):
                    raise ValueError(f"Duplicate or out-of-split window {key}")
                seen.add(key)
                start, occupied, _, stock = _native(
                    sim, manifest, row, WITNESS_STEPS, require_loose=False
                )
                broad = _candidate(
                    sim,
                    start,
                    row,
                    occupied,
                    actor,
                    Q_CADENCE,
                    WITNESS_STEPS,
                    require_loose=False,
                )
                rows.append(
                    {
                        "fixture": row,
                        "manifest": str(manifest),
                        "split": split,
                        "archived_native": stock,
                        "candidate": broad,
                        "gain": broad["success"] and not stock["success"],
                        "harm": stock["success"] and not broad["success"],
                    }
                )
    if not rows:
        raise ValueError("No paired selector windows")
    write_json(
        args.report,
        {
            "objective": OBJECTIVE,
            "official_score_eligible": False,
            "candidate": str(args.candidate.resolve()),
            "window_ticks": WITNESS_STEPS,
            "candidate_cadence": Q_CADENCE,
            "overall": _counts(rows),
            "by_band": {
                band: _counts([row for row in rows if row["fixture"]["band"] == band])
                for band in ("early", "late")
            },
            "episodes": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture = modes.add_parser("collect")
    capture.add_argument("root", type=Path)
    capture.add_argument("bundle", type=Path)
    capture.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    capture.add_argument("--split", choices=("train", "validation"), default="train")
    capture.add_argument("--seed-offset", type=int)
    capture.add_argument("--seeds", type=int, default=4)
    capture.add_argument("--carried-yaw-checkpoint", type=Path, required=True)
    capture.add_argument("--staged-slots-checkpoint", type=Path, required=True)
    capture.add_argument("--slot-feasibility-checkpoint", type=Path, required=True)
    capture.add_argument("--device", default="cuda")
    compare = modes.add_parser("probe")
    compare.add_argument("candidate", type=Path)
    compare.add_argument("fixtures", type=Path, nargs="+")
    compare.add_argument("--report", type=Path, required=True)
    compare.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.mode == "collect":
        if args.split != "train" and args.seed_offset is None:
            parser.error("Use a separate explicit seed offset for held validation")
        target = args.root.absolute()
        if target.exists():
            parser.error("Choose an unused capture directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as scratch:
            args.root = Path(scratch) / "result"
            collect(args)
            if target.exists():
                raise FileExistsError(target)
            args.root.rename(target)
    else:
        if args.report.exists():
            parser.error("Choose an unused report path")
        probe(args)


if __name__ == "__main__":
    main()
