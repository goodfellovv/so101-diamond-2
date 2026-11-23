"""Compare frozen Q and retained-stage ACT on the same archived first held queries."""

import argparse
from collections import Counter
from importlib.resources import files
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from native_held_release import write_json
from probe_prepared_stage3_first_macro import _held_inputs, _read_hold, _references, _sealed_json
from probe_stage3_held_first_macro import _load
from probe_stage3_held_q_context import CADENCE, LIMIT, Q_FILES, _array_sha

from so101_diamond.held_orientation import CAMERA_KEYS, STATE
from so101_diamond.joint_history import JOINT_HISTORY, JointHistory
from so101_diamond.learning import SPLIT_SIZE
from so101_diamond.macro_rollout import _predict_macros, decode_motion
from so101_diamond.motion import PoseMove
from so101_diamond.motion_context import JOINT_TARGET_SIZE, MOTION_HISTORY, MOTION_OUTPUT_SIZE
from so101_diamond.scene import JOINTS

PAIR_SHA = "fedcd708b8d8c559c5d9c6d40f9ae98f97223faa363084847af61d29ac94b68b"
FIT_FAMILIES_SHA = "764b298adaeeab9bfa9e4a14d932c3d62608ec56fbff95fa829431b1462e86b8"
RETAINED_FILES = Q_FILES | {
    "config.json": "06d0a53c2768ee9c62238c36ce14b320c5962f4c9f7ce7ae23e7d72c75efa3c7",
    "model.safetensors": "a55630038772ce9731d6128b9e15458ba95a0f3818b6a323181ffa3ef20da85b",
    "policy_preprocessor_step_3_normalizer_processor.safetensors":
        "024630c2bf43f3a6631ae17215f291f7aa509249b9e6c8e8de2a3936dc7a8180",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors":
        "5e816027449f6885614c9f35f7946ddb47687c129fff7f7c6dafe7b51b63f0f8",
}


def _limits():
    model = files("so101_diamond").joinpath("assets", "robot", "so101.xml")
    xml = ElementTree.fromstring(model.read_bytes())
    return np.asarray([
        [float(bound) for bound in xml.find(f"actuator/position[@name='{joint}']").attrib["ctrlrange"].split()]
        for joint in JOINTS
    ])


def _observation(root, tape, reference, archived_query):
    start, rgb = _read_hold(root, tape, reference)
    held = reference["held_receipt"]
    if (
        _array_sha(start.integration) != held["integration_sha256"]
        or _array_sha(start.joint_history) != held["joint_history_sha256"]
        or _array_sha(start.motion_prehistory) != held["motion_prehistory_sha256"]
        or start.joint_history[-1].tolist() != held["q_rad"]
    ):
        raise ValueError(f"Held state or recorded history differs at {reference['seed']}")
    history = JointHistory()
    history.reset(start.joint_history[0])
    for q in start.joint_history[1:]:
        history.advance(q)
    measured = start.joint_history[-1]
    past_q = history.observation()
    past_motion = start.motion_prehistory
    hashes = dict(
        rgb_sha256=_array_sha(rgb), q_sha256=_array_sha(measured),
        joint_context_sha256=_array_sha(past_q), motion_context_sha256=_array_sha(past_motion),
        executed_motion_buffer_sha256=_array_sha(past_motion),
    )
    if any(digest != archived_query[key] for key, digest in hashes.items()):
        raise ValueError(f"Input differs from the archived local Q query at {reference['seed']}")
    return dict(zip(CAMERA_KEYS, rgb, strict=True)) | {
        STATE: measured, JOINT_HISTORY: past_q, MOTION_HISTORY: past_motion,
    }


def _chunk(model, observation):
    policy, preprocess = model
    policy.eval()
    policy.reset()
    chunk = _predict_macros(policy, preprocess, [observation], CADENCE)[0]
    if chunk.shape != (CADENCE, MOTION_OUTPUT_SIZE + JOINT_TARGET_SIZE):
        raise ValueError("Expected the six native first-query proposals with joint fallback suffix")
    return chunk


def _decode(row, limits):
    try:
        motion = decode_motion(row[:MOTION_OUTPUT_SIZE], limits, LIMIT, spatial=True)
    except ValueError as exc:
        return None, str(exc)
    return motion, None


def _compare(control, candidate, limits):
    a, error_a = _decode(control[0], limits)
    b, error_b = _decode(candidate[0], limits)
    result = dict(
        q_chunk_sha256=_array_sha(control), candidate_chunk_sha256=_array_sha(candidate),
        first_chunk_unchanged=control.tobytes() == candidate.tobytes(),
        first_row_unchanged=control[0].tobytes() == candidate[0].tobytes(),
        q_kind=type(a).__name__ if a is not None else None,
        candidate_kind=type(b).__name__ if b is not None else None,
        q_decode_error=error_a, candidate_decode_error=error_b,
        xyz_displacement_mm=None, wrist_displacement_deg=None, jaw_displacement_rad=None,
    )
    if a is not None and b is not None:
        result["xyz_displacement_mm"] = float(1000 * np.linalg.norm(a.position - b.position))
        result["wrist_displacement_deg"] = float(np.degrees(Rotation.from_matrix(a.frame.T @ b.frame).magnitude()))
        if isinstance(a, PoseMove) and isinstance(b, PoseMove):
            result["jaw_displacement_rad"] = abs(a.gripper - b.gripper)
    return result


def _stats(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return dict(
        comparisons=len(values), median=float(np.median(values)) if values else None,
        maximum=max(values) if values else None,
    )


def _summary(rows):
    valid = [row for row in rows if row["q_kind"] is not None and row["candidate_kind"] is not None]
    matched = [row for row in valid if row["q_kind"] == row["candidate_kind"]]
    return dict(
        holds=len(rows), first_chunks_byte_exact=sum(row["first_chunk_unchanged"] for row in rows),
        first_rows_byte_exact=sum(row["first_row_unchanged"] for row in rows),
        both_decodable=len(valid), type_changes=len(valid) - len(matched),
        q_decode_failures=sum(row["q_kind"] is None for row in rows),
        candidate_decode_failures=sum(row["candidate_kind"] is None for row in rows),
        kind_pairs=Counter(f"{row['q_kind']}→{row['candidate_kind']}" for row in rows),
        xyz_displacement_mm=_stats(valid, "xyz_displacement_mm"),
        wrist_displacement_deg=_stats(valid, "wrist_displacement_deg"),
        jaw_displacement_rad=_stats(matched, "jaw_displacement_rad"),
        same_type_xyz_displacement_mm=_stats(matched, "xyz_displacement_mm"),
        same_type_wrist_displacement_deg=_stats(matched, "wrist_displacement_deg"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, nargs=2, required=True)
    for name in ("q", "candidate", "prepared-reference", "training-seeds", "fit-families", "pair-reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output")
    references = _references(args)
    captures, holds = _held_inputs(args.captures, references)
    fit_families = set(_sealed_json(args.fit_families, FIT_FAMILIES_SHA))
    if len(fit_families) != 762 or {seed % SPLIT_SIZE for seed in holds} & fit_families:
        raise ValueError("Prepared hold families must be separate from the retained-stage fit")
    pair = _sealed_json(args.pair_reference, PAIR_SHA)
    archived = {row["seed"]: row["control"]["first_query"] for row in pair["rows"]}
    if captures != pair["exact_capture_sha256"] or holds.keys() != archived.keys():
        raise ValueError("Prepared capture receipts or held roster differ from the exact Q reference")
    q = _load(args.q, Q_FILES, args.device, conditioned=False)
    candidate = _load(args.candidate, RETAINED_FILES, args.device, conditioned=False)
    limits = _limits()
    rows = []
    with torch.inference_mode():
        for seed, (root, tape) in sorted(holds.items()):
            reference = references[seed]
            old_query = archived[seed]
            observation = _observation(root, tape, reference, old_query)
            base = _chunk(q, observation)
            if (
                _array_sha(base) != old_query["proposed_chunk_sha256"]
                or base[0].tolist() != old_query["executed_row"]
            ):
                raise RuntimeError(
                    f"Frozen Q proposal chunk differs at {seed}: "
                    f"{_array_sha(base)} != {old_query['proposed_chunk_sha256']}"
                )
            updated = _chunk(candidate, observation)
            rows.append(dict(
                seed=seed, domain=reference["domain"], capture_tick=reference["held_receipt"]["capture_tick"],
                **_compare(base, updated, limits),
            ))
    write_json(args.output, dict(
        split="validation", scope="first_query_only_no_physics", official_score_eligible=False,
        q_files=Q_FILES, candidate_files=RETAINED_FILES, candidate_training_step=24000,
        exact_q_archived_chunks=len(rows),
        prepared_families=48, original_protected_slots=3, proposals_per_chunk=CADENCE,
        pair_reference_sha256=PAIR_SHA, capture_manifest_sha256=captures, fit_families_sha256=FIT_FAMILIES_SHA,
        summary=_summary(rows),
        by_domain={domain: _summary([r for r in rows if r["domain"] == domain]) for domain in captures},
        rows=rows,
    ))


if __name__ == "__main__":
    main()
