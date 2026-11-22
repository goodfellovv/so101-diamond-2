"""Diagnostic only. Replace the primary ACT pose estimate with exact simulated poses."""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from so101_diamond.cube_labels import POSE_SIZE, encode_cube_poses
from so101_diamond.scene import CUBE_COUNT, JOINTS

STATE = "observation.state"
DIAGNOSTIC_OBJECTIVE = "assembly_oracle_pose_diagnostic"


def oracle_poses(sim) -> np.ndarray:
    poses = encode_cube_poses(sim.cube_positions, sim.cube_rotations.as_matrix())
    poses = poses.reshape(CUBE_COUNT, POSE_SIZE)
    order = np.argsort(poses[:, 0] + 0.27 * poses[:, 1], kind="stable")
    return poses[order][None]


def run(macro_rollout, args):
    import torch

    load_native = macro_rollout._load_act
    predict_native = macro_rollout._predict_macro_outputs
    evaluate_native = macro_rollout.evaluate_macro
    primary = None
    observed = None
    active_poses = None
    oracle_calls = 0

    class ObservedRollout(macro_rollout._MacroRollout):
        def observe(self, renderer=None):
            nonlocal observed
            observation = super().observe(renderer)
            observed = self, self.steps, observation
            return observation

    def estimate(batch):
        nonlocal oracle_calls
        if active_poses is None:
            raise RuntimeError("Oracle pose requested outside a bound primary observation")
        joints = batch[STATE]
        if tuple(joints.shape) != (1, len(JOINTS)):
            raise ValueError("Oracle pose diagnostic requires one six-joint observation")
        oracle_calls += 1
        return joints.new_tensor(active_poses, dtype=torch.float32)

    with ExitStack() as patches:

        def load(checkpoint, device):
            nonlocal primary
            policy, preprocess, postprocess = load_native(checkpoint, device)
            if primary is None:
                if checkpoint != args.checkpoint:
                    raise RuntimeError("Native evaluator did not load the primary ACT first")
                if not (
                    policy.config.pose_encoder == "dense" and policy.config.use_spatial_motions
                ):
                    raise ValueError("Oracle pose diagnostic requires dense spatial ACT")
                patches.enter_context(patch.object(policy, "_estimate_poses", estimate))
                primary = policy
            return policy, preprocess, postprocess

        def predict(policy, preprocess, observations, *positional, **options):
            nonlocal active_poses
            if policy is not primary:
                return predict_native(policy, preprocess, observations, *positional, **options)
            if observed is None or len(observations) != 1 or observations[0] is not observed[2]:
                raise RuntimeError("Primary prediction does not match the current B1 observation")
            rollout, step, observation = observed
            if rollout.steps != step or not np.array_equal(observation[STATE], rollout.sim.state):
                raise RuntimeError("Simulation changed after the primary observation")
            active_poses = oracle_poses(rollout.sim)
            try:
                return predict_native(policy, preprocess, observations, *positional, **options)
            finally:
                active_poses = None

        def evaluate(*positional, **options):
            report = evaluate_native(*positional, **options)
            report["objective"] = DIAGNOSTIC_OBJECTIVE
            report["diagnostic"] = {
                "official_score_eligible": False,
                "uses_simulator_cube_poses": True,
                "overridden_actor": "primary",
                "overridden_method": "_estimate_poses",
                "oracle_pose_calls": oracle_calls,
                "native_routing_consumes_primary_poses": True,
            }
            return report

        patches.enter_context(patch.object(macro_rollout, "_MacroRollout", ObservedRollout))
        patches.enter_context(patch.object(macro_rollout, "_load_act", load))
        patches.enter_context(patch.object(macro_rollout, "_predict_macro_outputs", predict))
        patches.enter_context(patch.object(macro_rollout, "evaluate_macro", evaluate))
        macro_rollout.run_cli(args)


def main():
    from so101_diamond import macro_rollout

    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    args = parser.parse_args()
    if args.objective != "assembly" or args.batch_size != 1:
        parser.error("Oracle pose diagnostic requires batch-size 1 and the assembly objective")
    run(macro_rollout, args)


if __name__ == "__main__":
    main()
