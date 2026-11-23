"""Read the frozen stage-three gate on two archived RGB/q queries without stepping."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from carried_yaw_pilot import load_adjustment
from evaluate_seating_repair_pilot import (
    CLEAR_HEIGHT,
    JAW_OPEN,
    STAGED_MIN,
    _Gate,
    _known_slots,
)
from native_held_release import write_json
from pilot_native_stage3_first_macro import CADENCE, PREDICT, Q_WEIGHTS_SHA, _sha

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.joint_history import JOINT_HISTORY, JointHistory
from so101_diamond.learning import _load_act
from so101_diamond.motion_context import MOTION_HISTORY
from so101_diamond.waypoint_labels import TaskPhase

SUMMARY_SHA = "fedcd708b8d8c559c5d9c6d40f9ae98f97223faa363084847af61d29ac94b68b"
CARRIED_SHA = "ec49237a29049d5f4e3b33f5d3e5196a7f263710a1710f3dbd06e52fe3f6cea4"
STAGED_SHA = "b8a64c1baf5c93797642f179a086a4f4b23cacbb3693654f68541d8139433dd6"
CASES = (
    ("grid", 1524000, "2911a5fdefc02393f3c16e44904efe645358627ca04eae9e904aeaee7c6407aa"),
    ("continuous", 1535025, "7e37d668163525b4189f09bdc93e5918cd7995340e0b11135a224d6a45238743"),
)


def _read_json(path, expected):
    if _sha(path) != expected:
        raise ValueError(f"Wrong frozen receipt {path}")
    return json.loads(path.read_bytes())


def _array_sha(value):
    return sha256(np.asarray(value).tobytes()).hexdigest()


def load_input(root, seed, domain, manifest_sha, scored):
    capture = root / f"capture-{domain}"
    data = _read_json(capture / "manifest.json", manifest_sha)
    tape = next(row for row in data["rows"] if row["seed"] == seed)
    path = capture / tape["file"]
    if tape["admission"] != "admitted" or _sha(path) != tape["sha256"]:
        raise ValueError("The exact held tape is unavailable")
    receipt = tape["held_receipt"]
    with np.load(path, allow_pickle=False) as archive:
        rgb = archive["rgb"]
        joints = archive["joint_history"]
        motions = archive["motion_prehistory"]
    history = JointHistory()
    for state in joints:
        history.advance(state)
    observation = dict(zip(CAMERA_KEYS, rgb, strict=True)) | {
        STATE: joints[-1],
        JOINT_HISTORY: history.observation(),
        MOTION_HISTORY: motions,
    }
    query = scored["control"]["first_query"]
    values = {
        "rgb_sha256": _array_sha(rgb),
        "q_sha256": _array_sha(observation[STATE]),
        "joint_context_sha256": _array_sha(observation[JOINT_HISTORY]),
        "motion_context_sha256": _array_sha(motions),
    }
    if (
        any(query[key] != value for key, value in values.items())
        or receipt["joint_history_sha256"] != _array_sha(joints)
        or receipt["q_rad"] != joints[-1].tolist()
        or rgb.dtype != np.uint8
        or rgb.shape != (2, 144, 144, 3)
    ):
        raise ValueError(f"Actual input RGB or measured/issued context differs at {seed}")
    return observation, receipt, query, values, tape["sha256"], data["q_files"]


def _gate_flags(prob_held, scores, up, height, measured, issued, phase, slot):
    known = _known_slots(scores)
    return {
        "measured_jaw_closed": measured <= 0.25,
        "issued_jaw_closed": issued < JAW_OPEN,
        "observed_three_other_staged": known == set(range(4)) - {slot},
        "learned_vacancy_confident": bool(scores[slot, 0] >= STAGED_MIN),
        "learned_phase_place": phase == TaskPhase.PLACE,
        "learned_hold_confident": 0.90 <= prob_held <= 1.0,
        "learned_carry_elevated": height is not None and height >= CLEAR_HEIGHT,
        "learned_blue_up_confident": up is not None and up >= 0.70,
    }


@torch.inference_mode()
def evaluate(args):
    if args.report.exists():
        raise ValueError("Choose a new receipt path")
    summary = _read_json(args.held_run / "summary.json", SUMMARY_SHA)
    scores = {row["seed"]: row for row in summary["rows"]}
    inputs = [
        load_input(args.held_run, seed, domain, digest, scores[seed])
        for domain, seed, digest in CASES
    ]
    q_files = inputs[0][-1]
    if (
        inputs[1][-1] != q_files
        or q_files["model.safetensors"] != Q_WEIGHTS_SHA
        or any(_sha(args.q / name) != digest for name, digest in q_files.items())
        or _sha(args.carried) != CARRIED_SHA
        or _sha(args.staged) != STAGED_SHA
    ):
        raise ValueError("Expected the exact archived Q, carried and staging observer weights")
    factory, _ = load_adjustment(
        args.carried,
        args.device,
        compensate=True,
        reroute_only=True,
        feasibility_path=args.feasibility,
        staged_path=args.staged,
    )
    gate = _Gate(factory, None, args.device)
    q, pre, _ = _load_act(str(args.q), args.device)
    rows = []
    for (domain, seed, _), item in zip(CASES, inputs, strict=True):
        observation, held, query, hashes, tape_sha, _ = item
        q.reset()
        commands, _, logits = PREDICT(q, pre, [observation], CADENCE, with_phase=True)
        if not np.isfinite(logits).all() or not np.isfinite(commands).all():
            raise RuntimeError(f"Nonfinite Q output at {seed}")
        chunk_exact = _array_sha(commands[0]) == query["proposed_chunk_sha256"]
        row_difference = float(np.max(np.abs(commands[0, 0] - query["executed_row"])))
        if args.require_exact_q and not chunk_exact:
            raise RuntimeError(f"Exact runtime Q chunk changed at {seed}")
        phase_indices = np.flatnonzero(logits[0] == logits[0].max())
        phase = TaskPhase(int(phase_indices[0])) if len(phase_indices) == 1 else None
        prob, z, staged, _, _, up, height = gate.read(observation, with_carried=True)
        slot = scores[seed]["observed_slot"]
        measured, issued = float(observation[STATE][-1]), held["last_actuator_target"][-1]
        flags = _gate_flags(prob, staged, up, height, measured, issued, phase, slot)
        rows.append(
            dict(
                seed=seed,
                domain=domain,
                tape_sha256=tape_sha,
                observation_hashes=hashes,
                q_chunk_byte_exact=chunk_exact,
                q_first_row_max_abs_error=row_difference,
                q_phase=phase.name.lower() if phase is not None else None,
                q_phase_logits=logits[0].tolist(),
                p_held=prob,
                p_blue_up=up,
                pinch_z_m=z,
                carried_z_m=height,
                staged_probabilities=staged.tolist(),
                measured_jaw_rad=measured,
                issued_jaw_rad=issued,
                known_goal_slot=slot,
                instantaneous_gate_checks=flags,
                passes_instantaneous_gate=all(flags.values()),
                third_release_arming_observable=False,
            )
        )
    write_json(
        args.report,
        dict(
            split="validation",
            diagnostic_only=True,
            physics_steps=0,
            official_score_eligible=False,
            summary_sha256=SUMMARY_SHA,
            actor=q_files,
            carried_sha256=CARRIED_SHA,
            staged_sha256=STAGED_SHA,
            feasibility_sha256=_sha(args.feasibility),
            source_sha256=_sha(Path(__file__)),
            device=args.device,
            rows=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("held_run", "q", "carried", "staged", "feasibility", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--require-exact-q", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
