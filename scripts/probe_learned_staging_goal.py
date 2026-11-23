"""Pair canonical learned goal decoding with zero residual on exact held fixtures."""

import argparse
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from so101_diamond.cube_labels import POSITION_SCALE_M
from so101_diamond.motion_context import MOTION_OUTPUT_SIZE

CANONICAL_CONFIDENCE = 0.75
CANONICAL_SCALE = 4.0


def write_scale_zero(source: Path, target: Path) -> None:
    source, target = source.resolve(), target.resolve()
    if target.exists() or target.is_relative_to(source):
        raise ValueError("Scale-zero checkpoint needs a new directory outside the source")
    config = json.loads((source / "config.json").read_text())
    if not config.get("use_learned_staging_goal") or not (source / "model.safetensors").is_file():
        raise ValueError("Expected a pretrained learned staging-goal checkpoint")
    config["staging_goal_anchor_scale"] = 0.0
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as work:
        ready = Path(work) / "checkpoint"
        shutil.copytree(
            source, ready, ignore=shutil.ignore_patterns("config.json"), copy_function=os.link
        )
        (ready / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        ready.rename(target)


@contextmanager
def traced_decoder(policy, count, scale):
    import torch

    from so101_diamond import modeling_diamond_act as model

    anchor_layer = policy.motion_anchors
    stage = anchor_layer.staging_anchor_slice
    raw_stage = slice(MOTION_OUTPUT_SIZE + stage.start, MOTION_OUTPUT_SIZE + stage.stop)
    condition = model.condition_staging_logits
    resolve = anchor_layer.resolve
    predict = policy.predict_motion_chunk_with_routing
    trace = SimpleNamespace(first=None, query_counts=[])
    pending = None

    def capture_condition(command, logits, active, anchor_slice, scale):
        nonlocal pending
        pending = command[0, :count, raw_stage], logits[0, :count], active[0, :count]
        return condition(command, logits, active, anchor_slice, scale)

    def capture_scores(*args, **kwargs):
        result = resolve(*args, **kwargs)
        scores = result[1][0, :count]
        after = scores.argmax(-1)
        if pending is not None:
            prior_stage, _, eligible = pending
            prior = torch.cat(
                (scores[..., : stage.start], prior_stage, scores[..., stage.stop :]), -1
            )
            counts = torch.stack((eligible.sum(), (prior.argmax(-1) != after).sum()))
            trace.query_counts.append(counts.tolist())
        elif trace.first is None:
            prior_stage = scores[..., stage]
        if trace.first is None:
            trace.first = {
                "prior_stage": prior_stage.float().cpu().numpy(),
                "stage_scores": scores[..., stage].float().cpu().numpy(),
                "winner": after.cpu().numpy(),
            }
            if pending is not None:
                _, logits, eligible = pending
                trace.first["probabilities"] = logits.float().softmax(-1).cpu().numpy()
                trace.first["eligible"] = eligible.cpu().numpy()
        return result

    def capture_predictions(batch, **kwargs):
        nonlocal pending
        pending = None
        first = trace.first is None
        result = predict(batch, **kwargs)
        if first:
            trace.first["actions"] = result[0][0, :count].float().cpu().numpy()
        return result

    original_scale = policy.config.staging_goal_anchor_scale
    policy.config.staging_goal_anchor_scale = scale
    try:
        with (
            patch.object(model, "condition_staging_logits", capture_condition),
            patch.object(anchor_layer, "resolve", capture_scores),
            patch.object(policy, "predict_motion_chunk_with_routing", capture_predictions),
        ):
            yield trace
    finally:
        policy.config.staging_goal_anchor_scale = original_scale


def summarize_first(off, canonical):
    if not np.allclose(off["stage_scores"], canonical["prior_stage"], rtol=0, atol=1e-5):
        raise RuntimeError("Paired first queries produced different pre-residual stage scores")
    delta = np.abs(canonical["actions"] - off["actions"])
    if not np.isfinite(delta).all():
        raise RuntimeError("Paired first queries produced nonfinite predicted actions")
    other = np.concatenate((delta[..., :8], delta[..., 10:]), axis=-1).max(-1)
    xy_mm = np.linalg.norm(delta[..., 8:10], axis=-1) * (1000 * POSITION_SCALE_M)
    probabilities = canonical["probabilities"]
    return [
        {
            "goal_class": int(probabilities[index].argmax()),
            "goal_confidence": float(probabilities[index].max()),
            "goal_probabilities": probabilities[index].tolist(),
            "eligible": bool(canonical["eligible"][index]),
            "stage_winner_before": int(off["stage_scores"][index].argmax()),
            "stage_winner_after": int(canonical["stage_scores"][index].argmax()),
            "resolved_anchor_before": int(off["winner"][index]),
            "resolved_anchor_after": int(canonical["winner"][index]),
            "xy_delta_mm": float(xy_mm[index]),
            "non_xy_max_abs_delta_native": float(other[index]),
        }
        for index in range(len(probabilities))
    ]


def evaluate_case(sim, manifest, row, actor, settings):
    from native_held_release import _restore_fixture

    from so101_diamond.held_placement_eval import _run_case
    from so101_diamond.joint_history import JointHistory

    result = {"fixture": row, "manifest": str(manifest)}
    traces = {}
    for role, scale in (("residual_off", 0.0), ("canonical", CANONICAL_SCALE)):
        fixture, probe = _restore_fixture(sim, manifest, row)
        history = JointHistory()
        for measurement in fixture.start.joint_history:
            history.advance(measurement)
        prefix = SimpleNamespace(
            sim=sim,
            history=history,
            motion_prehistory=lambda _, state=fixture.start.motion_prehistory: state,
            _staged=probe._staged,
        )
        with traced_decoder(actor[0], settings.motions_per_query, scale) as trace:
            outcome = _run_case(
                *actor, prefix, fixture.cube, fixture.occupied, row["seed"], row["group"], settings
            )
        traces[role] = trace
        result[role] = outcome | {
            "any_verified_release": outcome["success"],
            "verified_reference_slot_release": outcome["success"]
            and outcome["released_slot"] == fixture.slot,
            "prior_staging_retained": not outcome["disturbed_staged_cube"],
        }
    off, canonical = traces["residual_off"], traces["canonical"]
    result["first_query"] = summarize_first(off.first, canonical.first)
    result["canonical_queries"] = [
        {"eligible_macros": eligible, "changed_resolved_anchors": changed}
        for eligible, changed in canonical.query_counts
    ]
    return result


def summary(rows):
    def paired(field):
        pairs = [(row["residual_off"][field], row["canonical"][field]) for row in rows]
        return {
            "residual_off": sum(off for off, _ in pairs),
            "canonical": sum(on for _, on in pairs),
            "gains": sum(on and not off for off, on in pairs),
            "losses": sum(off and not on for off, on in pairs),
        }

    commands = [command for row in rows for command in row["first_query"]]
    eligible = sum(command["eligible"] for command in commands)
    return {
        "fixtures": len(rows),
        "first_query_proposals": len(commands),
        "first_query_eligible_proposals": eligible,
        "first_query_eligible_fraction": eligible / len(commands),
        "first_macro_eligible_fixtures": sum(row["first_query"][0]["eligible"] for row in rows),
        "first_query_eligible_fixtures": sum(
            any(p["eligible"] for p in r["first_query"]) for r in rows
        ),
        "first_query_changed_stage_winners": sum(
            p["stage_winner_before"] != p["stage_winner_after"] for p in commands
        ),
        "first_query_changed_resolved_anchors": sum(
            p["resolved_anchor_before"] != p["resolved_anchor_after"] for p in commands
        ),
        "ever_eligible_fixtures": sum(
            any(q["eligible_macros"] for q in row["canonical_queries"]) for row in rows
        ),
        "ever_changed_resolved_anchor_fixtures": sum(
            any(q["changed_resolved_anchors"] for q in row["canonical_queries"]) for row in rows
        ),
        "any_verified_release": paired("any_verified_release"),
        "verified_reference_slot_release": paired("verified_reference_slot_release"),
        "prior_staging_retained": paired("prior_staging_retained"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="*")
    parser.add_argument("--allow-incomplete-fixtures", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--write-scale-zero-checkpoint", type=Path)
    args = parser.parse_args()
    if bool(args.fixtures) != bool(args.report) or not (
        args.report or args.write_scale_zero_checkpoint
    ):
        parser.error("Supply fixtures and a report path, or request a scale-zero checkpoint")
    if (args.report and args.report.exists()) or (args.limit is not None and args.limit < 1):
        parser.error("Choose an unused report path and a positive fixture limit")
    if args.write_scale_zero_checkpoint:
        write_scale_zero(args.checkpoint, args.write_scale_zero_checkpoint)
    if not args.fixtures:
        return

    import torch
    from audit_first_held_command import fixture_rows
    from collect_native_midpoint import CADENCE
    from native_held_release import EVENT, _check_policy, write_json

    from so101_diamond.held_placement_eval import MAX_STEPS
    from so101_diamond.learning import SPLIT_SIZE, _load_act, seeds
    from so101_diamond.sim import HOLD_STEPS, DiamondSim

    fixtures = list(
        fixture_rows(
            args.fixtures, EVENT, seeds("validation", 0, SPLIT_SIZE), args.allow_incomplete_fixtures
        )
    )[: args.limit]
    if not fixtures:
        parser.error("Supply exact independent first-held fixtures")
    settings = SimpleNamespace(
        max_steps=MAX_STEPS,
        motions_per_query=CADENCE["primary"],
        recover_gripper=True,
        recover_upward_line=True,
        recover_joint_target=False,
    )
    actor = _load_act(str(args.checkpoint), args.device)[:2]
    policy, _ = actor
    _check_policy(policy, settings.motions_per_query)
    config = policy.config
    if (
        not config.use_learned_staging_goal
        or config.use_desired_staging_slot
        or config.staging_goal_confidence != CANONICAL_CONFIDENCE
        or config.staging_goal_anchor_scale != CANONICAL_SCALE
    ):
        parser.error("Expected the canonical unconditioned learned staging goal (.75, scale 4)")
    rows = []
    with DiamondSim() as sim, torch.inference_mode():
        for manifest, row in fixtures:
            case = evaluate_case(sim, manifest, row, actor, settings)
            rows.append(case)
            print(
                row["domain"],
                row["seed"],
                case["residual_off"]["success"],
                case["canonical"]["success"],
                flush=True,
            )
    write_json(
        args.report,
        {
            "objective": "held_learned_staging_goal_residual_ablation",
            "official_score_eligible": False,
            "split": "validation",
            "checkpoint": str(args.checkpoint.resolve()),
            "canonical_goal_confidence": CANONICAL_CONFIDENCE,
            "canonical_residual_scale": CANONICAL_SCALE,
            "rollout_settings": vars(settings),
            "release_hold_ticks": HOLD_STEPS,
            "first_query_unit": "macro_proposals_before_boundary_or_controller_refresh",
            "overall": summary(rows),
            "by_staged_count": {
                str(count): summary(
                    [row for row in rows if row["fixture"]["staged_cubes"] == count]
                )
                for count in sorted({row["fixture"]["staged_cubes"] for row in rows})
            },
            "episodes": rows,
        },
    )


if __name__ == "__main__":
    main()
