"""Replay archived prepared holds, then pair a single placement macro on unseen families."""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from native_held_release import write_json
from probe_stage3_held_first_macro import PLACE_FILES, WEIGHTS, _checked_candidate, _load, _succeeded
from probe_stage3_held_q_context import CADENCE, LIMIT, Q_FILES, _array_sha, _trial

from so101_diamond.recovery import RecoveryStart
from so101_diamond.sim import DiamondSim

REFERENCE_SHA = "decc4186993c53d52c435bc1cac0d2c48dbc752390c9c88e6053bb19027f1c8d"
TRAINING_SEEDS_SHA = "00a577a6bf600d5eddab5629ac6a4288df3864ace749a16c5e5ca10b286b1936"
STAGED_SHA = "b8a64c1baf5c93797642f179a086a4f4b23cacbb3693654f68541d8139433dd6"
PREPARED_SHA = {
    "grid": "131814a0d64750b2b2b270e8a62a7b561e4e3e606b4439a4486f9a3da367869b",
    "continuous": "d2ab325de1583ad611a3e71f04b228494f9358a9761342a3ac9fdfa89f8ae629",
}
ORIGINAL_CAPTURE_BACKEND = {
    "probe_prepared_next_slot.py": "4dc1ae3e635c1fcc5b02844b2a6313a795bc26fd8d8e04de2e105a057559b438",
    "probe_raw_act_seating_repair.py": "4d9b6d0d408c4614a327bd4f061736995a93d1c871f02c897cc1aaeaafc6cd80",
    "configuration_diamond_act.py": "3fd8dfed1a782e1b3d654d7bbbe4b011c67bbab7a54ac411bbdb73df059b46d6",
    "modeling_diamond_act.py": "f3c2a81cd5562b4476cef87cdebfa507ae1a23a01fc2eef949b4a5bc078c94af",
    "processor_diamond_act.py": "f5958d2d0821173d4c7acffdd67b84d86c91f1be4e56cf43c6a438c7dc0cd342",
}
EXPECTED_HELD = {"grid": 15, "continuous": 16}
SLOT_CONFIDENCE = 0.75


def _file_sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _sealed_json(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected archive receipt: {path}")
    return json.loads(raw)


def _references(args):
    reference = _sealed_json(args.prepared_reference, REFERENCE_SHA)
    train = _sealed_json(args.training_seeds, TRAINING_SEEDS_SHA)
    rows = {row["seed"]: row for row in reference["rows"]}
    if (
        reference["split"] != "validation" or reference["cadence"] != CADENCE
        or reference["q_search_servo_cap"] != 800 or len(rows) != 48
        or len(set(train)) != 162 or rows.keys() & set(train)
        or Counter(row["domain"] for row in rows.values()) != {"grid": 24, "continuous": 24}
        or Counter(row["domain"] for row in rows.values() if row["held_admission"] == "admitted") != EXPECTED_HELD
    ):
        raise ValueError("The prepared admission roster or placement training exclusions differ")
    return rows


def _capture(args):
    import probe_prepared_next_slot as prepared
    import probe_raw_act_seating_repair as raw
    import so101_diamond

    backend = set()
    package = Path(so101_diamond.__file__).parent
    model_sources = (package / name for name in ORIGINAL_CAPTURE_BACKEND if name.startswith(
        ("configuration", "modeling", "processor"),
    ))
    for path in (
        Path(prepared.__file__), Path(raw.__file__), *model_sources,
    ):
        if _file_sha(path) != ORIGINAL_CAPTURE_BACKEND[path.name]:
            raise ValueError(f"Capture requires the exact archived prepared backend: {path}")
        backend.add(path.name)
    if backend != ORIGINAL_CAPTURE_BACKEND.keys():
        raise ValueError("Incomplete archival backend receipt")
    refs = _references(args)
    manifest = args.fixtures / "generation.json"
    if _file_sha(manifest) != PREPARED_SHA[args.domain]:
        raise ValueError("Wrong prepared snapshot manifest")
    rows, _ = prepared.read_cohort(manifest, set())
    if {r["seed"] for r in rows} != {seed for seed, r in refs.items() if r["domain"] == args.domain}:
        raise ValueError("Prepared capture did not receive the complete 24-family domain")
    q = _load(args.q, Q_FILES, args.device, conditioned=False)

    class Capture(prepared._HeldCapture):
        def __init__(self, cube, occupied):
            super().__init__(cube, occupied)
            self.actions = []

        def observe(self, rollout):
            super().observe(rollout)
            self.actions.append(np.asarray(rollout.last_command, dtype="<f8").copy())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary, DiamondSim() as sim, torch.inference_mode():
        root = Path(temporary) / "capture"
        root.mkdir()
        saved = []
        for row in rows:
            seed = row["seed"]
            start, rgb, occupied, cube, slot = prepared.restore_prepared(sim, manifest, row)
            capture = Capture(cube, occupied)
            prefix = raw.run_trial(
                sim, row, start, rgb, cube, slot, occupied, q, CADENCE,
                explicit=False, limit=800, target_name="remaining_cube",
                step_observer=capture.observe, stop_before_query=capture.before_query,
            )
            admission = capture.admission(prefix)
            prefix |= capture.controls.receipt(prefix) | {"first_qualified_held_tick": capture.first_qualified_tick}
            old = refs[seed]
            if (admission, prefix, capture.receipt) != (
                old["held_admission"], old["q_prefix"], old.get("held_receipt"),
            ):
                raise RuntimeError(f"The actual archived first-held query differs at {seed}")
            item = dict(seed=seed, admission=admission, q_prefix=prefix, held_receipt=capture.receipt)
            if capture.frame is not None:
                held, pixels = capture.frame
                actions = np.stack(capture.actions)
                if (
                    len(actions) != prefix["servo_target_ticks"]
                    or _array_sha(actions) != prefix["servo_targets_sha256"]
                ):
                    raise RuntimeError(f"The captured stock servo tape differs at {seed}")
                path = root / f"{seed}.npz"
                np.savez_compressed(
                    path, integration=held.integration, joint_history=held.joint_history,
                    motion_prehistory=held.motion_prehistory, goal_hold=np.int64(held.goal_hold),
                    rgb=pixels, prefix_actions=actions,
                )
                item.update(file=path.name, sha256=_file_sha(path))
            saved.append(item)
            print(f"{args.domain} {seed} exact stock prefix {admission}", flush=True)
        if sum(item["admission"] == "admitted" for item in saved) != EXPECTED_HELD[args.domain]:
            raise RuntimeError("The exact prepared hold denominator changed")
        write_json(root / "manifest.json", dict(
            domain=args.domain, split="validation", prepared_reference_sha256=REFERENCE_SHA,
            direct_train_seeds_sha256=TRAINING_SEEDS_SHA, fixture_manifest_sha256=PREPARED_SHA[args.domain],
            archive_backend=ORIGINAL_CAPTURE_BACKEND, q_files=Q_FILES, rows=saved,
        ))
        root.rename(args.output)


def _held_inputs(captures, refs):
    sources = {}
    handshakes = {}
    for root in captures:
        receipt_path = root / "manifest.json"
        capture = json.loads(receipt_path.read_bytes())
        domain = capture["domain"]
        if domain in sources or (
            capture["split"] != "validation" or capture["prepared_reference_sha256"] != REFERENCE_SHA
            or capture["direct_train_seeds_sha256"] != TRAINING_SEEDS_SHA
            or capture["fixture_manifest_sha256"] != PREPARED_SHA[domain] or capture["q_files"] != Q_FILES
            or capture["archive_backend"] != ORIGINAL_CAPTURE_BACKEND
        ):
            raise ValueError("Wrong or duplicate prepared capture receipt")
        sources[domain] = _file_sha(receipt_path)
        entries = {row["seed"]: row for row in capture["rows"]}
        if len(capture["rows"]) != 24 or entries.keys() != {s for s, r in refs.items() if r["domain"] == domain}:
            raise ValueError("The capture omitted or repeated requested families")
        for seed, row in entries.items():
            old = refs[seed]
            if (row["admission"], row["q_prefix"], row["held_receipt"]) != (
                old["held_admission"], old["q_prefix"], old.get("held_receipt"),
            ):
                raise ValueError(f"The capture is inconsistent with the archived Q execution at {seed}")
            if row["admission"] == "admitted":
                handshakes[seed] = (root, row)
    if sources.keys() != PREPARED_SHA.keys() or len(handshakes) != sum(EXPECTED_HELD.values()):
        raise ValueError("Both domains and all 31 usable holds are required")
    return sources, handshakes


def _read_hold(root, tape, row):
    path = root / f"{row['seed']}.npz"
    if path.name != tape["file"] or _file_sha(path) != tape["sha256"]:
        raise ValueError("Unexpected exact hold tape")
    held = row["held_receipt"]
    with np.load(path, allow_pickle=False) as saved:
        rgb, actions = saved["rgb"], saved["prefix_actions"]
        start = RecoveryStart(
            saved["integration"], int(saved["goal_hold"]), saved["joint_history"], held["capture_tick"],
            "independent_prepared_held", 3, tuple(sorted(map(int, row["protected_staged"]))),
            saved["motion_prehistory"],
        )
    if (
        rgb.dtype != np.uint8 or rgb.shape != (2, 144, 144, 3) or _array_sha(rgb) != held["rgb_sha256"]
        or actions.dtype != np.dtype("<f8") or actions.shape != (row["q_prefix"]["servo_target_ticks"], 6)
        or _array_sha(actions) != row["q_prefix"]["servo_targets_sha256"]
    ):
        raise ValueError("Exact held RGB or executed stock prefix tape differs")
    return start, rgb


def _slot(probabilities):
    if probabilities.shape != (4, 3) or not np.isfinite(probabilities).all():
        return None
    empty = np.flatnonzero(probabilities[:, 0] >= SLOT_CONFIDENCE)
    staged = set(np.flatnonzero(probabilities[:, 2] >= SLOT_CONFIDENCE))
    if len(empty) == 1 and staged == set(range(4)) - {int(empty[0])}:
        return int(empty[0])
    return None


def _summary(rows, arm):
    comparable = [r for r in rows if r.get(arm) is not None]
    before = [_succeeded(r["control"]) for r in comparable]
    after = [_succeeded(r[arm]) for r in comparable]
    return dict(
        pairs=len(comparable), control=sum(before), candidate=sum(after),
        gains=sum(b and not a for a, b in zip(before, after, strict=True)),
        losses=sum(a and not b for a, b in zip(before, after, strict=True)),
    )


def _evaluate(args):
    from safetensors import safe_open
    from so101_diamond.staged_slots import StagedSlots

    refs = _references(args)
    sources, holds = _held_inputs(args.captures, refs)
    if _file_sha(args.staged_checkpoint) != STAGED_SHA:
        raise ValueError("Expected the original frozen RGB StagedSlots observer")
    with safe_open(args.staged_checkpoint, framework="pt", device="cpu") as checkpoint:
        if (checkpoint.metadata() or {}).get("model") != "staged_slots":
            raise ValueError("Invalid StagedSlots checkpoint")
        staged = StagedSlots()
        staged.load_state_dict({name: checkpoint.get_tensor(name) for name in checkpoint.keys()})
    staged.to(args.device).eval()
    q = _load(args.q, Q_FILES, args.device, conditioned=False)
    candidate_files = PLACE_FILES | {"model.safetensors": WEIGHTS["003000"]}
    candidate = _load(args.p3000, candidate_files, args.device, conditioned=True)
    rows = []
    with (
        DiamondSim() as sim,
        mujoco.Renderer(sim.model, sim.image_size, sim.image_size) as renderer,
        torch.inference_mode(),
    ):
        for seed, (root, tape) in sorted(holds.items()):
            old = refs[seed]
            start, rgb = _read_hold(root, tape, old)
            identity = {key: old[key] for key in ("seed", "domain", "group", "arm_profile")}
            sim.layout = SimpleNamespace(**identity)
            p = staged(
                torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].to(args.device),
                torch.from_numpy(start.joint_history[-1])[None].to(args.device),
            ).softmax(-1)[0].cpu().numpy()
            observed_slot = _slot(p)
            truth = old["desired_slot"]
            fixture = identity | {"held_cube": old["target_cube"], "desired_slot": truth}
            options = dict(reset=False, initial_rgb=rgb)
            control = _trial(sim, renderer, fixture, old, start, q, **options)
            if observed_slot is None:
                tested = _trial(sim, renderer, fixture, old, start, q, **options)
                if tested != control:
                    raise RuntimeError(f"Abstained full Q execution differs at {seed}")
                observed_receipt = {"exact_noop": True}
            else:
                tested = _trial(
                    sim, renderer, fixture, old, start, q,
                    first_candidate=candidate, first_candidate_slot=observed_slot, **options,
                )
                observed_receipt = _checked_candidate(control, tested)
            row = identity | dict(
                observed_slot=observed_slot, staged_probabilities=p.tolist(), scoring_slot=truth,
                vacancy_correct=None if observed_slot is None else observed_slot == truth,
                runtime=observed_receipt, control=control, observed=tested,
            )
            if args.oracle:
                oracle = _trial(
                    sim, renderer, fixture, old, start, q,
                    first_candidate=candidate, first_candidate_slot=truth, **options,
                )
                _checked_candidate(control, oracle)
                if observed_slot == truth and oracle != tested:
                    raise RuntimeError(f"Identical goal arms diverged at {seed}")
                row["oracle"] = oracle
            rows.append(row)
            print(f"{old['domain']} {seed} observed vacancy {observed_slot}", flush=True)
    eligible = [r for r in rows if r["observed_slot"] is not None]
    by_domain = {}
    for domain in PREPARED_SHA:
        scoped = [row for row in rows if row["domain"] == domain]
        admitted = [row for row in scoped if row["observed_slot"] is not None]
        by_domain[domain] = dict(
            all_held=_summary(scoped, "observed"), observable_subset=_summary(admitted, "observed"),
            correct_vacancies=sum(row["vacancy_correct"] for row in admitted),
        )
    write_json(args.output, dict(
        split="validation", scope="raw_same_held_state", official_score_eligible=False,
        family_disjoint_from_003000_training=True, physical_hold_admission_and_scoring_only=True,
        archived_prepared_report_sha256=REFERENCE_SHA, direct_training_seeds_sha256=TRAINING_SEEDS_SHA,
        exact_capture_sha256=sources, staged_observer_sha256=STAGED_SHA, candidate_files=candidate_files,
        requested_prepared_families=48, held_pairs=len(rows), slot_confidence=SLOT_CONFIDENCE,
        servo_ticks=LIMIT, first_query_motion_rows=1, followup_q_cadence=CADENCE,
        observed_slot_eligible=len(eligible), observed_correct_vacancies=sum(r["vacancy_correct"] for r in eligible),
        exact_noop_abstentions=len(rows) - len(eligible),
        all_held=_summary(rows, "observed"), observable_subset=_summary(eligible, "observed"),
        by_domain=by_domain,
        oracle_diagnostic_only=_summary(rows, "oracle") if args.oracle else None,
        rows=rows,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--domain", choices=tuple(PREPARED_SHA), required=True)
    capture.add_argument("--fixtures", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--captures", type=Path, nargs=2, required=True)
    evaluate.add_argument("--p3000", type=Path, required=True)
    evaluate.add_argument("--staged-checkpoint", type=Path, required=True)
    evaluate.add_argument("--oracle", action="store_true")
    for subparser in (capture, evaluate):
        for name in ("q", "prepared-reference", "training-seeds", "output"):
            subparser.add_argument(f"--{name}", type=Path, required=True)
        subparser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    (_capture if args.command == "capture" else _evaluate)(args)


if __name__ == "__main__":
    main()
