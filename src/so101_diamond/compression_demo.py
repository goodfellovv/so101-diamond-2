"""Record compression trajectories from randomized staged cube arrangements."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .expert import OPEN, Expert
from .learning import collect, seeds
from .scene import GOAL_XY, HALF_CUBE, QUADRANTS, STAGING_OFFSET
from .sim import HOLD_STEPS, DiamondSim, sample_layout


class StagedSim(DiamondSim):
    def reset(self, seed: int, group: str = "blue_up", *, domain: str = "grid") -> None:
        rng = np.random.default_rng(66_900_000 + seed)
        nominal = sample_layout(seed, "blue_up")
        xy = GOAL_XY + (STAGING_OFFSET * rng.uniform(0.7, 1.3, 2)) * QUADRANTS
        xy += rng.uniform(-0.003, 0.003, size=xy.shape)
        turn = rng.uniform(-7.0, 7.0, len(xy))
        order = rng.permutation(len(xy))
        positions = np.column_stack((xy, np.full(len(xy), HALF_CUBE + 0.0005)))
        yaw = Rotation.from_rotvec(np.deg2rad(turn[:, None]) * [0, 0, 1])
        rotations = self.goal_rotations * yaw
        layout = replace(
            nominal,
            positions=positions[order],
            rotations=rotations[order],
            domain=domain,
        )
        if seed % 2:
            layout = self._expanded_arm_pose(layout, seed)
        self.set_layout(layout)


class CompressionExpert(Expert):
    def run(self) -> bool:
        distances = np.linalg.norm(GOAL_XY[:, None] - self.sim.cube_positions[None, :, :2], axis=-1)
        _, assignment = linear_sum_assignment(distances)
        self.placed = assignment.tolist()
        self._compress()
        self._gripper(OPEN, settle=HOLD_STEPS)
        return self.sim.succeeded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-offset", type=int, default=620_000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    collect(
        args.root,
        "local/diamond-compression",
        "blue_up",
        args.episodes,
        seeds("train", args.seed_offset, 4 * args.episodes),
        workers=args.workers,
        teacher=CompressionExpert,
        simulation=StagedSim,
        outcome="compression",
    )


if __name__ == "__main__":
    main()
