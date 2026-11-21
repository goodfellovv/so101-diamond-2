"""Record physical prefixes ending after the first successful lift."""

import argparse
from pathlib import Path

from .expert import Expert
from .learning import collect, seeds
from .sim import PLACEMENT_DOMAINS, DiamondSim

LIFT_Z = 0.060


class _FirstLift(Exception):
    """The teacher reached the first grip and lift."""


def lifted(sim: DiamondSim) -> bool:
    return bool(sim.cube_positions[:, 2].max() >= LIFT_Z)


class FirstLiftExpert(Expert):
    def _pick(self, idx, cube_position, orientation):
        super()._pick(idx, cube_position, orientation)
        raise _FirstLift

    def run(self) -> bool:
        try:
            super().run()
        except _FirstLift:
            return lifted(self.sim)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, required=True)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-offset", type=int, required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    collect(
        args.root,
        f"local/diamond-first-lift-{args.domain}",
        "mixed",
        args.episodes,
        seeds("train", args.seed_offset, 3 * args.episodes),
        workers=args.workers,
        domain=args.domain,
        teacher=FirstLiftExpert,
        verify=lifted,
        outcome="first_lift",
    )


if __name__ == "__main__":
    main()
