"""Audit open Q approaches against persistent physical loss of a protected seat."""

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from audit_native_next_slot_disturbance import (
    CADENCE,
    MAX_STEPS,
    MIN_JAW_RAD,
    MIN_PINCH_Z_M,
    _origin,
    _select,
    _sources,
    _Watch,
)
from native_held_release import _check_policy, write_json
from probe_held_query import CONTROL_RECEIPT_ENCODING
from probe_native_seating_repair import _cohort
from probe_raw_act_seating_repair import assay, run_trial

from so101_diamond.expert import (
    FIXED_PAD_OFFSET,
    NOMINAL_PAD_DISTANCE,
    PAD_DISTANCE_PER_RADIAN,
    STAGING_XY_TOLERANCE,
    STAGING_Z_TOLERANCE,
)
from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.learning import _load_act
from so101_diamond.macro_rollout import decode_motion
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE
from so101_diamond.partial_demo import staged_assignments
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.recovery import _integration, _write_snapshot
from so101_diamond.scene import CUBE_COUNT, HALF_CUBE
from so101_diamond.sim import ANGLE_TOLERANCE, DiamondSim

WINDOW = 40
LOSS_TICKS = 5
SLOT_THRESHOLD = 0.75
PAD_RADIUS_M = 0.0102
SEGMENT_SAMPLES = 9
LOSS_REASONS = ("xy_tolerance", "height_tolerance", "rotation_tolerance", "no_table_support")
RECEIPT_OUTCOME = "native_q_persistent_seat_loss_before_visual_full"


def _digest(array):
    return sha256(array.tobytes()).hexdigest()


def _contact_anatomy(partners):
    return [{"kind": kind, "body": body, "geom": geom} for kind, body, geom in sorted(partners)]


def _pad_centers(position, frame, jaw):
    moving = NOMINAL_PAD_DISTANCE - FIXED_PAD_OFFSET + PAD_DISTANCE_PER_RADIAN * (jaw - 0.20)
    return position + np.array([-FIXED_PAD_OFFSET, moving])[:, None] * frame[:, 0]


def _open_clearance(commands, limits, position, frame, jaw):
    """Approximate planned pad paths by straight segments between decoded endpoints."""
    pads = _pad_centers(position, frame, jaw)
    minimum = np.full(CUBE_COUNT, np.inf)
    fractions = np.linspace(0, 1, SEGMENT_SAMPLES)
    cube_centers = np.column_stack((STAGING_CENTERS, np.full(CUBE_COUNT, HALF_CUBE)))
    decoded = 0
    for command in commands:
        try:
            motion = decode_motion(command[:MOTION_OUTPUT_SIZE], limits, MAX_STEPS, spatial=True)
        except ValueError:
            break
        end_jaw = motion.gripper if isinstance(motion, PoseMove) else jaw
        end_pads = _pad_centers(motion.position, motion.frame, end_jaw)
        opening = (jaw + fractions * (end_jaw - jaw)) >= MIN_JAW_RAD
        segment = pads + fractions[opening, None, None] * (end_pads - pads)
        separation = np.abs(segment[:, :, None] - cube_centers) - HALF_CUBE
        clearance = np.linalg.norm(separation.clip(0, None), axis=-1)
        minimum = np.minimum(minimum, clearance.min(axis=(0, 1)) - PAD_RADIUS_M)
        decoded += 1
        if end_jaw < MIN_JAW_RAD:
            break
        pads, jaw = end_pads, end_jaw
    return decoded, minimum


class _PhysicalTrace:
    def __init__(self, sim, occupied):
        self.sim = sim
        self.slots = sorted(occupied)
        self.cubes = [occupied[slot] for slot in self.slots]
        self.bodies = [sim.cubes[cube] for cube in self.cubes]
        self.index = {body: index for index, body in enumerate(self.bodies)}
        self.table = sim.model.geom("table").id
        self.pads = {sim.model.geom(name).id: name for name in ("fixed_pad", "moving_pad")}
        self.frames = [self._frame()]
        self.commands = []

    def _partner_kind(self, geom, body):
        if body in self.index:
            return "protected_cube"
        if body in self.sim.cubes:
            return "loose_cube"
        if body == 0:
            return "world_non_table"
        return self.pads.get(geom, "other_robot_geom")

    def _partner(self, geom, body):
        return (
            self._partner_kind(geom, body),
            self.sim.model.body(int(body)).name or f"body-{body}",
            self.sim.model.geom(int(geom)).name or f"geom-{geom}",
        )

    def _frame(self):
        sim = self.sim
        supported = np.zeros(len(self.slots), dtype=bool)
        contacts = [set() for _ in self.slots]
        for contact in sim.data.contact:
            left, right = contact.geom1, contact.geom2
            body_left, body_right = sim.model.geom_bodyid[[left, right]]
            for held, other, other_geom in (
                (body_left, body_right, right),
                (body_right, body_left, left),
            ):
                index = self.index.get(held)
                if index is None:
                    continue
                if other_geom == self.table:
                    supported[index] = True
                else:
                    contacts[index].add(self._partner(other_geom, other))
        positions = sim.cube_positions[self.cubes]
        xy = np.linalg.norm(positions[:, :2] - STAGING_CENTERS[self.slots], axis=1)
        angle = (sim.goal_rotations[self.slots].inv() * sim.cube_rotations[self.cubes]).magnitude()
        reasons = np.column_stack(
            (
                xy > STAGING_XY_TOLERANCE,
                np.abs(positions[:, 2] - HALF_CUBE) > STAGING_Z_TOLERANCE,
                angle > 1.5 * ANGLE_TOLERANCE,
                ~supported,
            )
        )
        return reasons, contacts

    def observe(self, rollout):
        if rollout.steps != len(self.frames):
            raise RuntimeError("Physical trace did not observe exactly one frame per issued tick")
        self.frames.append(self._frame())
        self.commands.append(np.asarray(rollout.last_command, dtype="<f8").copy())

    def label(self, tick):
        final = min(tick + WINDOW, len(self.commands))
        actions = np.asarray(self.commands[tick:final], dtype="<f8")
        initial, touching = self.frames[tick]
        receipt = {
            "observed_ticks": final - tick,
            "issued_controls_sha256": _digest(actions),
        }
        if initial.any():
            return receipt | {"status": "already_geometry_or_support_loss"}
        if any(touching):
            return receipt | {"status": "already_touching"}
        streak = np.zeros(len(self.slots), dtype=int)
        first_contact = None
        for step in range(tick + 1, final + 1):
            reasons, contacts = self.frames[step]
            if first_contact is None and any(contacts):
                partners = set().union(*contacts)
                first_contact = {
                    "lead_ticks": step - tick,
                    "partners": sorted({kind for kind, _, _ in partners}),
                    "anatomy": _contact_anatomy(partners),
                }
            streak = (streak + 1) * reasons.any(axis=1)
            if (streak >= LOSS_TICKS).any():
                index = int(streak.argmax())
                onset = step - LOSS_TICKS + 1
                failure, onset_contacts = self.frames[onset]
                return receipt | {
                    "status": "persistent_loss",
                    "slot": self.slots[index],
                    "onset_lead_ticks": onset - tick,
                    "confirmed_lead_ticks": step - tick,
                    "onset_reasons": np.asarray(LOSS_REASONS)[failure[index]].tolist(),
                    "onset_contact_partners": sorted(
                        {kind for kind, _, _ in onset_contacts[index]}
                    ),
                    "onset_contact_anatomy": _contact_anatomy(onset_contacts[index]),
                    "first_contact": first_contact,
                }
        return receipt | {
            "status": "clean" if final - tick == WINDOW else "censored",
            "first_contact": first_contact,
        }


def _score_queries(queries, limits, model, device):
    import torch

    for batch in range(0, len(queries), 32):
        selected = queries[batch : batch + 32]
        images = torch.from_numpy(np.stack([item.rgb for item in selected])).permute(0, 1, 4, 2, 3)
        joints = torch.from_numpy(np.stack([item.q for item in selected])).to(device)
        scores = model(images.to(device), joints).softmax(-1)[..., 2].cpu().numpy()
        positions, frames = (x.cpu().numpy() for x in model.pinch(joints))
        for query, score, position, frame in zip(selected, scores, positions, frames, strict=True):
            if position[2] < MIN_PINCH_Z_M:
                continue
            decoded, margin = _open_clearance(query.commands, limits, position, frame, query.q[-1])
            occupied = score >= SLOT_THRESHOLD
            risk = np.flatnonzero(occupied & (margin <= 0)).tolist()
            eligible = 0 < int(occupied.sum()) < CUBE_COUNT
            yield (
                query.tick,
                {
                    "query": query.index,
                    "rgb_sha256": _digest(query.rgb),
                    "q_sha256": _digest(query.q),
                    "raw_chunk_sha256": _digest(query.commands),
                    "raw_chunk_shape": list(query.commands.shape),
                    "pinch_z_m": float(position[2]),
                    "measured_jaw_rad": float(query.q[-1]),
                    "staged_probabilities": score.round(6).tolist(),
                    "predicted_occupied_slots": np.flatnonzero(occupied).tolist(),
                    "planned_open_min_clearance_mm": [
                        round(1000 * x, 3) if np.isfinite(x) else None for x in margin
                    ],
                    "decoded_open_waypoints": decoded,
                    "risk_slots": risk,
                    "eligible_before_visually_full": eligible,
                    "eligible_risk_slots": risk if eligible else [],
                },
            )


def _archive_query(root, row, origin, staged, query, commands, sample, tape, states):
    tick = query.tick
    confirmed = tick + sample["label"]["confirmed_lead_ticks"]
    witness = tape[tick:confirmed]
    terminal, hold = states[confirmed - 1]
    seed = row["seed"]
    snapshot = _write_snapshot(root, seed, query.start)
    path = Path("witnesses") / f"seed-{seed:06d}.npz"
    (root / path.parent).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / path,
        rgb=query.rgb,
        raw_query_commands=commands,
        actions=witness,
        terminal=terminal,
        terminal_goal_hold=hold,
    )
    return {
        **{key: row[key] for key in ("seed", "domain", "group", "arm_profile", "desired_slot")},
        "source_episode_index": row["episode_index"],
        "source_snapshot": row["snapshot"],
        "source_integration_sha256": _digest(origin.integration),
        "source_target_face": row.get("target_face"),
        "event": RECEIPT_OUTCOME,
        "snapshot": snapshot,
        "staged_cubes": len(staged),
        "occupied_slots": sorted(staged),
        "protected_staged": staged,
        "prefix_steps": query.start.step,
        "q_prefix_controls_sha256": _digest(tape[:tick]),
        "query_receipt": query.receipt,
        "query_rgb_staged_slots": sample["predicted_occupied_slots"],
        "raw_query_commands_sha256": _digest(commands),
        "next_query_lead_ticks": sample["next_query_lead_ticks"],
        "physical_label": sample["label"],
        "witness": {
            "path": path.as_posix(),
            "ticks": len(witness),
            "controls_sha256": _digest(witness),
            "terminal_integration_sha256": _digest(terminal),
        },
    }


def _evaluate(
    sim, row, start, rgb, staged, cubes, _vacancies, *, actor, model, device, archive=None
):
    trace = _PhysicalTrace(sim, staged)
    queries, query_ticks = [], []
    snapshots, states = {}, []
    watcher = _Watch(start, staged, rgb) if archive is not None else None

    def observe(rollout):
        trace.observe(rollout)
        if watcher is not None:
            states.append((_integration(sim), sim._hold))

    def query_observer(rollout, observation, commands):
        query_ticks.append(rollout.steps)
        q = observation[STATE]
        if q[-1] >= MIN_JAW_RAD:
            index = rollout.queries + 1
            pixels = np.stack([observation[key] for key in CAMERA_KEYS])
            proposed = commands.copy()
            queries.append(
                SimpleNamespace(
                    tick=rollout.steps,
                    index=index,
                    rgb=pixels,
                    q=q.copy(),
                    commands=proposed,
                )
            )
            # Physical staging gates the optional archive after the shadow inputs are recorded.
            if watcher is not None and staged_assignments(rollout.scores[0].probe) == staged:
                snapshots[index] = watcher._query(rollout, observation, pixels), proposed

    result = run_trial(
        sim,
        row,
        start,
        rgb,
        cubes,
        None,
        staged,
        actor,
        CADENCE,
        explicit=False,
        limit=MAX_STEPS,
        target_name="loose_cube",
        step_observer=observe,
        query_observer=query_observer,
    )
    tape = np.asarray(trace.commands, dtype="<f8")
    if len(tape) != result["ticks"]:
        raise RuntimeError("Issued command receipt does not span the Q trajectory")
    samples = []
    for tick, shadow in _score_queries(queries, sim.limits, model, device):
        label = trace.label(tick)
        next_index = bisect_right(query_ticks, tick)
        before_requery = query_ticks[next_index] - tick if next_index < len(query_ticks) else None
        samples.append(
            {"tick": tick, **shadow, "next_query_lead_ticks": before_requery, "label": label}
        )
    report = {
        "q": result,
        "servo_targets_sha256": _digest(tape),
        "measured_open_queries": len(queries),
        "queries": samples,
    }
    if watcher is not None:
        candidate = next(
            (
                sample
                for sample in samples
                if sample["eligible_before_visually_full"]
                and sample["label"]["status"] == "persistent_loss"
                and sample["query"] in snapshots
            ),
            None,
        )
        if candidate is not None:
            query, commands = snapshots[candidate["query"]]
            report["archived_training_receipt"] = _archive_query(
                archive, row, start, staged, query, commands, candidate, tape, states
            )
    return report


def _query_summary(samples):
    strict = [q for q in samples if q["label"]["status"] in ("persistent_loss", "clean")]
    counts = Counter(
        (q["label"]["status"] == "persistent_loss", bool(q["risk_slots"])) for q in strict
    )
    leads = sorted(
        q["label"]["onset_lead_ticks"]
        for q in strict
        if q["label"]["status"] == "persistent_loss" and q["label"]["slot"] in q["risk_slots"]
    )
    return {
        "eligible_clear_open_queries": len(samples),
        "label_status": dict(Counter(q["label"]["status"] for q in samples)),
        "query_confusion": {
            "tp": counts[True, True],
            "fp": counts[False, True],
            "tn": counts[False, False],
            "fn": counts[True, False],
        },
        "losses_first_confirmed_before_requery": sum(
            q["label"]["status"] == "persistent_loss"
            and (
                q["next_query_lead_ticks"] is None
                or q["label"]["confirmed_lead_ticks"] <= q["next_query_lead_ticks"]
            )
            for q in strict
        ),
        "matched_lost_slot_lead_ticks": leads,
    }


def _summary(rows):
    samples = [query for row in rows for query in row.get("queries", ())]
    early = [query for query in samples if query["eligible_before_visually_full"]]
    return _query_summary(samples) | {
        "measured_open_queries": sum(row.get("measured_open_queries", 0) for row in rows),
        "visually_staged_counts": dict(
            Counter(len(q["predicted_occupied_slots"]) for q in samples)
        ),
        "before_visually_full": _query_summary(early),
        "seed_families_with_scored_queries": len(
            {
                row["seed"]
                for row in rows
                if any(
                    q["label"]["status"] in ("persistent_loss", "clean")
                    for q in row.get("queries", ())
                )
            }
        ),
    }


def _load_slots(path, device):
    from safetensors import safe_open

    from so101_diamond.staged_slots import StagedSlots

    with safe_open(str(path), framework="pt", device="cpu") as state:
        if (state.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Expected the frozen StagedSlots checkpoint")
        model = StagedSlots()
        model.load_state_dict({key: state.get_tensor(key) for key in state.keys()})
    return model.to(device).eval()


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--cohort", nargs=2, type=Path, action="append", metavar=("CAPTURE", "SCORE")
    )
    sources.add_argument("--train-sources", nargs="+", type=Path)
    sources.add_argument("--prepared-train-sources", nargs="+", type=Path)
    parser.add_argument("--q", required=True, type=Path)
    parser.add_argument("--staged-slots-checkpoint", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-per-stratum", type=int, default=8)
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--save-training-receipts", type=Path)
    args = parser.parse_args()
    if args.report.exists() or args.train_per_stratum < 1 or args.selection_seed < 0:
        parser.error("Use a new report, positive train count, and nonnegative selection seed")
    target = args.save_training_receipts
    if target is not None and (
        args.cohort or target.exists() or target.resolve() == args.report.resolve()
    ):
        parser.error("Exact receipt export requires training sources and a new output directory")
    actor = _load_act(str(args.q), args.device)[:2]
    _check_policy(actor[0], CADENCE)
    if getattr(actor[0].config, "use_desired_staging_slot", False):
        parser.error("Open approach shadow requires the unconditioned native Q")
    model = _load_slots(args.staged_slots_checkpoint, args.device)
    rows, seen, receipts = [], set(), []
    archived = []
    with ExitStack() as stack:
        archive = None
        if target is not None:
            target = target.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            workspace = stack.enter_context(
                TemporaryDirectory(prefix=".pre-loss-receipts-", dir=target.parent)
            )
            archive = Path(workspace) / target.name
            archive.mkdir()
        sim = stack.enter_context(DiamondSim())
        stack.enter_context(torch.inference_mode())
        evaluate = partial(
            _evaluate, sim, actor=actor, model=model, device=args.device, archive=archive
        )
        if args.cohort:
            for capture, score in args.cohort:
                manifest = (capture / "generation.json").resolve()
                cases = _cohort(manifest, score.resolve(), seen, split="validation")
                receipts.append(
                    {
                        "manifest": str(manifest),
                        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
                        "score": str(score.resolve()),
                        "score_sha256": sha256(score.read_bytes()).hexdigest(),
                    }
                )
                for count in (1, 2, 3):
                    rows.extend(
                        item | {"initial_staged_count": count}
                        for item in assay(
                            sim,
                            manifest,
                            cases,
                            {"q": actor},
                            {"q": CADENCE},
                            staged_count=count,
                            evaluate_advance=evaluate,
                        )
                    )
        else:
            if args.prepared_train_sources:
                from prepared_q_held_source import prepared_sources, restore_prepared

                selected, receipts = prepared_sources(
                    args.prepared_train_sources, args.train_per_stratum, args.selection_seed
                )
                restore = restore_prepared
            else:
                groups, receipts = _sources(args.train_sources)
                selected = _select(groups, args.train_per_stratum, args.selection_seed)
                restore = _origin
            for manifest, row, trial in selected:
                start, occupied, rgb = restore(sim, manifest, row, trial)
                bodies = tuple(sorted(set(range(CUBE_COUNT)) - set(occupied.values())))
                seen.add(row["seed"])
                stratum = (
                    {"source_vacancy": row["desired_slot"], "source_face": row["target_face"]}
                    if args.prepared_train_sources
                    else {}
                )
                rows.append(
                    {
                        "seed": row["seed"],
                        "domain": row["domain"],
                        "initial_staged_count": len(occupied),
                        "protected_staged": occupied,
                        "source_manifest": str(manifest),
                    }
                    | stratum
                    | evaluate(row, start, rgb, occupied, bodies, ())
                )
        if archive is not None:
            entries = [row for row in rows if "archived_training_receipt" in row]
            archived = [
                row["archived_training_receipt"]
                | {"source_manifest": row["source_manifest"], "episode_index": index}
                for index, row in enumerate(entries)
            ]
            write_json(
                archive / "generation.json",
                {
                    "outcome": RECEIPT_OUTCOME,
                    "split": "train",
                    "official_score_eligible": False,
                    "fixtures_only": True,
                    "q_checkpoint": str(args.q.resolve()),
                    "staged_slots_checkpoint": str(args.staged_slots_checkpoint.resolve()),
                    "label_window_ticks": WINDOW,
                    "consecutive_loss_ticks": LOSS_TICKS,
                    "staged_probability_threshold": SLOT_THRESHOLD,
                    "issued_controls_encoding": CONTROL_RECEIPT_ENCODING,
                    "sources": receipts,
                    "requested_scenes": len(seen),
                    "accepted_episodes": len(archived),
                    "training_seeds": [row["seed"] for row in archived],
                    "episodes": archived,
                },
            )
            archive.rename(target)
    write_json(
        args.report,
        {
            "objective": "passive_rgb_open_approach_persistent_staging_loss_audit",
            "split": "validation" if args.cohort else "train",
            "official_score_eligible": False,
            "q_checkpoint": str(args.q.resolve()),
            "staged_slots_checkpoint": str(args.staged_slots_checkpoint.resolve()),
            "sources": receipts,
            "train_sampling": {
                "per_stratum": args.train_per_stratum,
                "selection_seed": args.selection_seed,
            }
            if not args.cohort
            else None,
            "prepared_train_sources": bool(args.prepared_train_sources),
            **({"training_receipts": len(archived), "receipt_root": str(target)} if target else {}),
            "requested_seed_families": len(seen),
            "cadence": CADENCE,
            "q_servo_cap": MAX_STEPS,
            "issued_controls_encoding": CONTROL_RECEIPT_ENCODING,
            "label_window_ticks": WINDOW,
            "consecutive_loss_ticks": LOSS_TICKS,
            "physical_label": {
                "xy_tolerance_m": STAGING_XY_TOLERANCE,
                "height_tolerance_m": STAGING_Z_TOLERANCE,
                "rotation_tolerance_deg": float(np.rad2deg(1.5 * ANGLE_TOLERANCE)),
                "requires_table_support": True,
            },
            "shadow": {
                "path": "straight_segments_between_decoded_cartesian_pad_endpoints",
                "pad_radius_m": PAD_RADIUS_M,
                "samples_per_segment": SEGMENT_SAMPLES,
                "min_jaw_rad": MIN_JAW_RAD,
                "min_query_pinch_z_m": MIN_PINCH_Z_M,
                "staged_probability_threshold": SLOT_THRESHOLD,
            },
            "overall": _summary(rows),
            "by_stage_domain": {
                f"{count}/{domain}": _summary(
                    [r for r in rows if (r["initial_staged_count"], r["domain"]) == (count, domain)]
                )
                for count, domain in sorted(
                    {(r["initial_staged_count"], r["domain"]) for r in rows}
                )
            },
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
