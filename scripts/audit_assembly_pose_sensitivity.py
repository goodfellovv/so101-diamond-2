"""Compare RGB and exact-pose assembly rollouts in a simulator-only diagnostic.

The diagnostic supplies privileged MuJoCo geometry through temporary hooks.
The paired results measure sensitivity to the original RGB pose estimates.
"""

import argparse
import json
from collections import defaultdict
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment


def _matched_poses(estimated, exact):
    errors = np.linalg.norm(estimated[:, None, :3] - exact[None, :, :3], axis=-1)
    finite = np.isfinite(errors)
    penalty = (errors[finite].max(initial=1.0) + 1) * len(exact)
    queries, cubes = linear_sum_assignment(np.where(finite, errors, penalty))
    in_query_order = np.empty_like(exact)
    in_query_order[queries] = exact[cubes]
    return in_query_order, errors[queries, cubes]


def _fixture_options(fixture, episode_count, device, face_names):
    if fixture.get("objective") != "assembly" or not fixture.get("staged_checkpoint"):
        raise ValueError("The fixture must be an assembly report with a compression checkpoint")
    if any(key.endswith("_checkpoint") and key != "staged_checkpoint" for key in fixture):
        raise ValueError("Use a fixture with only primary and compression ACT checkpoints")

    episodes = fixture["episodes"]
    if not episodes or (episode_count is not None and not 0 < episode_count <= len(episodes)):
        raise ValueError("The requested count must fit the fixture's episodes")
    groups = [row["group"] for row in episodes]
    group = groups[0] if len(set(groups)) == 1 else "mixed"
    schedule = face_names if group == "mixed" else (group,)
    if any(actual != expected for actual, expected in zip(groups, cycle(schedule), strict=False)):
        raise ValueError("The fixture's group order differs from the rollout schedule")
    selected = episodes[:episode_count]
    start = selected[0]["seed"]
    candidates = range(start, start + len(selected))
    if [row["seed"] for row in selected] != list(candidates):
        raise ValueError("Use an unmerged fixture with consecutive seeds")
    return {
        "checkpoint": fixture["checkpoint"],
        "device": device,
        "group": group,
        "candidates": candidates,
        "limit": fixture["max_steps"],
        "batch_size": 1,
        "domain": fixture["domain"],
        "objective": "assembly",
        "motions_per_query": fixture["motions_per_query"],
        "staged_checkpoint": fixture["staged_checkpoint"],
        "staged_motions_per_query": fixture["staged_motions_per_query"],
        "staged_yaw_tolerance_deg": fixture.get("staged_yaw_tolerance_deg"),
        "recover_gripper": fixture.get("recover_gripper", False),
        "recover_upward_line": fixture.get("recover_upward_line", False),
        "recover_joint_target": fixture.get("recover_joint_target", False),
    }


def _diagnose(options):
    from so101_diamond import macro_rollout
    from so101_diamond.cube_labels import POSE_SIZE, POSITION_SCALE_M, encode_cube_poses
    from so101_diamond.modeling_diamond_act import DiamondACTPolicy
    from so101_diamond.scene import CUBE_COUNT

    observe = macro_rollout._MacroRollout.observe
    estimate_poses = DiamondACTPolicy._estimate_poses
    frame = None
    errors_by_seed = defaultdict(list)

    def capture(rollout, renderer=None):
        nonlocal frame
        observation = observe(rollout, renderer)
        exact = encode_cube_poses(
            rollout.sim.cube_positions, rollout.sim.cube_rotations.as_matrix()
        )
        frame = rollout.seed, exact.reshape(CUBE_COUNT, POSE_SIZE)
        return observation

    def substitute(policy, batch):
        predicted = estimate_poses(policy, batch)
        if frame is None or predicted.shape != (1, CUBE_COUNT, POSE_SIZE):
            raise RuntimeError("The diagnostic requires one captured scene per query")
        seed, exact = frame
        matched, errors = _matched_poses(predicted[0].detach().float().cpu().numpy(), exact)
        errors_by_seed[seed].append(errors * POSITION_SCALE_M * 1000)
        return predicted.new_tensor(matched).unsqueeze(0)

    print("Diagnostic baseline using RGB estimates", flush=True)
    rgb = macro_rollout.evaluate_macro(**options)
    print("Diagnostic intervention using exact simulator poses", flush=True)
    with (
        patch.object(macro_rollout._MacroRollout, "observe", capture),
        patch.object(DiamondACTPolicy, "_estimate_poses", substitute),
    ):
        exact = macro_rollout.evaluate_macro(**options)

    keys = ("seed", "group", "domain", "arm_profile")
    paired = []
    for baseline, intervened in zip(rgb["episodes"], exact["episodes"], strict=True):
        if any(baseline[key] != intervened[key] for key in keys):
            raise RuntimeError("The two runs did not use identical initial layout schedules")
        replacements = errors_by_seed[intervened["seed"]]
        if not replacements:
            raise RuntimeError("The pose intervention was never called for an episode")
        errors = np.concatenate(replacements)
        valid = errors[np.isfinite(errors)]
        paired.append(
            {
                **{key: baseline[key] for key in keys},
                "rgb_success": baseline["success"],
                "exact_pose_success": intervened["success"],
                "pose_queries_intervened": len(replacements),
                "nonfinite_rgb_centers": int(len(errors) - len(valid)),
                "rgb_center_error_on_intervened_states_median_mm": (
                    float(np.median(valid)) if len(valid) else None
                ),
                "rgb_center_error_on_intervened_states_p90_mm": (
                    float(np.quantile(valid, 0.9)) if len(valid) else None
                ),
            }
        )
    return {
        "diagnostic": "assembly_pose_sensitivity",
        "privileged_simulator_intervention": True,
        "rgb": rgb,
        "exact_simulation_poses": exact,
        "paired": paired,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_report", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--episodes", type=int, help="use the first N fixture episodes")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.report.resolve() == args.fixture_report.resolve():
        parser.error("Write the diagnostic to a separate report")

    from so101_diamond.sim import FACE_NAMES

    fixture = json.loads(args.fixture_report.read_text())
    options = _fixture_options(fixture, args.episodes, args.device, FACE_NAMES)
    result = _diagnose(options)
    result["fixture_report"] = str(args.fixture_report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
