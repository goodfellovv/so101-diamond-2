"""Evaluate full assembly from fresh resets with an exact count of blue-down cubes."""

import argparse
import json
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from so101_diamond import macro_rollout
from so101_diamond.sim import FACE_ROTATIONS, DiamondSim, Layout

OFFSETS = {"grid": 120_000, "continuous": 124_000}
COUNT_STRIDE = 1_000


# Same fixture as held_reference.py at 6c6da09, without importing the training code.
def _layout_with_down_count(layout: Layout, seed: int, count: int) -> Layout:
    faces = layout.faces.copy()
    down = np.flatnonzero(faces == 1)
    missing = count - len(down)
    if missing == 0:
        return layout

    rng = np.random.default_rng([seed, count])
    if missing > 0:
        changed = rng.choice(np.flatnonzero(faces != 1), missing, replace=False)
        faces[changed] = 1
    else:
        changed = rng.choice(down, -missing, replace=False)
        faces[changed] = rng.choice((0, 2, 3, 4, 5), size=-missing)

    # Remove the original face rotation before applying the new face, keeping each sampled yaw.
    yaw = layout.rotations[changed] * FACE_ROTATIONS[layout.faces[changed]].inv()
    quaternions = layout.rotations.as_quat()
    quaternions[changed] = (yaw * FACE_ROTATIONS[faces[changed]]).as_quat()
    return replace(layout, faces=faces, rotations=Rotation.from_quat(quaternions))


class _ExactDownSim(DiamondSim):
    def __init__(self, count: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.count = count

    def reset(self, seed: int, group: str = "blue_down", *, domain: str = "grid") -> None:
        super().reset(seed, group, domain=domain)
        layout = _layout_with_down_count(self.layout, seed, self.count)
        if layout is not self.layout:
            self.set_layout(layout)
        actual = np.count_nonzero(self.cube_rotations.as_matrix()[:, 2, 2] <= -0.96)
        if actual != self.count:
            raise RuntimeError(
                f"Seed {seed} ({domain}) settled with {actual} blue-down cubes, "
                f"expected {self.count}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.set_defaults(group="blue_down", split="validation")
    parser.add_argument("--blue-down-count", type=int, choices=(2, 3, 4), required=True)
    args = parser.parse_args()
    if args.group != "blue_down" or args.objective != "assembly":
        parser.error("Exact blue-down resets require --group blue_down and --objective assembly")
    if args.seed_offset is None:
        if args.episodes > COUNT_STRIDE:
            parser.error("Use an explicit --seed-offset for more than 1000 episodes")
        args.seed_offset = OFFSETS[args.domain] + COUNT_STRIDE * (args.blue_down_count - 2)

    # Limit the alternate reset to this invocation of the normal motion evaluator.
    with patch.object(macro_rollout, "DiamondSim", partial(_ExactDownSim, args.blue_down_count)):
        macro_rollout.run_cli(args)

    report = json.loads(args.report.read_text())
    report.update(
        initial_blue_down_count=args.blue_down_count, split=args.split, seed_offset=args.seed_offset
    )
    for episode in report["episodes"]:
        episode["initial_blue_down_count"] = args.blue_down_count
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
