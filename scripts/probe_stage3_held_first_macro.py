"""Test one goal-conditioned PLACE proposal, then return to Q on the sealed train holds."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace

import mujoco
import torch

from native_held_release import _check_policy, _read_start, write_json
from probe_stage3_held_q_context import CADENCE, LIMIT, MANIFEST_SHA, Q_FILES, _inputs, _trial

from so101_diamond.learning import _load_act
from so101_diamond.sim import DiamondSim

REFERENCE_SHA = "27abd99fa33c75d5e063da9c6084a8de3397f9fbc6d50c6deb268c55900a19e1"
MISSES = {611516, 611545, 611515, 621501}
PLACE_FILES = Q_FILES | {
    "config.json": "93c72197901492b9904a675ba993d5825fc432fe94eae0fddbd1f5cab130de49",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors":
        "a6b2d712a2942fd9cd354ef6e15fe716a62205da7da9531427e1bd13ca932b92",
    "policy_preprocessor_step_3_normalizer_processor.safetensors":
        "b516c0dee4a76cafe2bbb1623564d69193009bdadbe8f99dd966a843ce0fc682",
}
WEIGHTS = {
    "003000": "655ed1d21e3b81359a2e6498f136472d139a4d5ec1e6dce0b52109cd882b1974",
    "004500": "1f790a93f2e3a322b50b11a1b4af662edec5d3e2581799075a0293cde886fdb6",
}


def _reference(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != REFERENCE_SHA:
        raise ValueError("Expected the archived exact train14 Q control receipt")
    archived = json.loads(raw)
    rows = {row["seed"]: row["control"] for row in archived["trials"]}
    if (
        archived["split"] != "train" or archived["manifest_sha256"] != MANIFEST_SHA
        or archived["servo_ticks"] != LIMIT or archived["normal_cadence"] != CADENCE
        or archived["first_query_motions_executed_per_arm"] != 1 or archived["control"] != 10
        or len(rows) != 14 or {k for k, v in rows.items() if not _succeeded(v)} != MISSES
    ):
        raise ValueError("The prior report no longer identifies the fixed safety and miss strata")
    return rows


def _succeeded(arm):
    return arm["first_strict_same_cube_seat_tick"] is not None


def _load(path, hashes, device, *, conditioned):
    for name, expected in hashes.items():
        with (path / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen actor file differs: {path / name}")
    model = _load_act(str(path), device)[:2]
    _check_policy(model[0], CADENCE)
    if getattr(model[0].config, "use_desired_staging_slot", False) != conditioned:
        raise ValueError("Q must remain goal-free and only the first candidate may use a slot")
    return model


def _checked_candidate(control, branch):
    a, b = control["first_query"], branch["first_query"]
    fields = (
        "rgb_sha256", "q_sha256", "joint_context_sha256", "motion_context_sha256", "executed_motion_buffer_sha256",
    )
    if any(a[key] != b[key] for key in fields):
        raise RuntimeError("The candidate first query did not retain the exact Q context")
    macro = b["macro_receipt"]
    if macro["executed_prediction_rows"] != 1:
        raise RuntimeError("The candidate did not issue exactly one learned macro attempt")
    native = b.get("q_requery")
    if native is None:
        if macro["end_tick"] != LIMIT or branch["queries"] != 1:
            raise RuntimeError("The first candidate macro did not return to Q")
    elif native["tick"] != macro["end_tick"] or native["diagnostic_slot_passed"]:
        raise RuntimeError("The first candidate macro did not return immediately to goal-free Q")
    return dict(
        first_row_changed=a["executed_row"] != b["executed_row"],
        actuator_tape_changed=control["actuators_sha256"] != branch["actuators_sha256"],
        immediate_q_requery=native is not None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--q", type=Path, required=True)
    parser.add_argument("--control-reference", type=Path, required=True)
    parser.add_argument("--p3000", type=Path, required=True)
    parser.add_argument("--p4500", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    data, native = _inputs(args.manifest)
    reference = _reference(args.control_reference)
    if reference.keys() != {row["seed"] for row in data["episodes"]}:
        raise ValueError("Held manifest and exact control roster differ")
    q = _load(args.q, Q_FILES, args.device, conditioned=False)
    checkpoints = {"003000": args.p3000, "004500": args.p4500}
    modes = {}
    with (
        DiamondSim() as sim,
        mujoco.Renderer(sim.model, sim.image_size, sim.image_size) as renderer,
        torch.inference_mode(),
    ):
        fixtures, control = [], {}
        for row in data["episodes"]:
            seed = row["seed"]
            layout = {key: row[key] for key in ("domain", "group", "arm_profile")}
            sim.layout = SimpleNamespace(**layout)
            start = _read_start(sim, args.manifest, row)
            source = native[seed]
            trial = _trial(sim, renderer, row, source, start, q, reset=False)
            if trial != reference[seed]:
                raise RuntimeError(f"Archived control replay differs at {seed}")
            fixtures.append((row, start, source, layout))
            control[seed] = trial
        print("Archived Q control exact at all 14 holds", flush=True)

        for step, path in checkpoints.items():
            if path is None:
                continue
            hashes = PLACE_FILES | {"model.safetensors": WEIGHTS[step]}
            candidate = _load(path, hashes, args.device, conditioned=True)
            trials = []
            for row, start, source, layout in fixtures:
                seed = row["seed"]
                sim.layout = SimpleNamespace(**layout)
                arm = _trial(
                    sim, renderer, row, source, start, q, reset=False,
                    first_candidate=candidate, first_candidate_slot=row["desired_slot"],
                )
                prior = control[seed]
                receipts = _checked_candidate(prior, arm)
                trials.append(dict(
                    seed=seed, **layout, control_stratum="miss" if seed in MISSES else "safety",
                    control_succeeded=_succeeded(prior), candidate_succeeded=_succeeded(arm),
                    branch=arm, **receipts,
                ))
                print(f"{step} {row['domain']} {seed} complete", flush=True)
            modes[step] = dict(
                checkpoint_files=hashes, trials=trials,
                wins_on_four_control_misses=sum(
                    row["candidate_succeeded"] for row in trials if row["control_stratum"] == "miss"
                ),
                retained_out_of_ten_control_successes=sum(
                    row["candidate_succeeded"] for row in trials if row["control_stratum"] == "safety"
                ),
                losses=sum(r["control_succeeded"] and not r["candidate_succeeded"] for r in trials),
                strict=sum(row["candidate_succeeded"] for row in trials),
            )
            del candidate
    write_json(args.output, dict(
        split="train", official_score_eligible=False, scope="raw_held_stage3_single_macro",
        all_fixtures_seen_by_specialist_training=True, manifest_sha256=MANIFEST_SHA,
        frozen_control_report_sha256=REFERENCE_SHA,
        exact_archived_control_replays=len(control), control_strict=sum(map(_succeeded, control.values())),
        diagnostic_slot_scope="first learned PLACE query only", first_query_motions_executed_per_arm=1,
        normal_followup_q_cadence=CADENCE, servo_ticks=LIMIT, control=control, modes=modes,
    ))


if __name__ == "__main__":
    main()
