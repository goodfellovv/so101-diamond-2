"""Record strict assemblies from layouts with one to three pre-seated cubes."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import OPEN, PICK_ORDER_DIRECTION, Expert, ExpertFailure
from .learning import collect, seeds
from .scene import CUBE_COUNT, HALF_CUBE
from .sim import FACE_NAMES, HOLD_STEPS, PLACEMENT_DOMAINS, DiamondSim, sample_layout

SEED_OFFSETS = {"grid": 630_000, "continuous": 640_000}


class PartialStagedSim(DiamondSim):
    """Vary staged occupancy while keeping one requested non-up face among loose cubes."""

    def reset(self, seed: int, group: str = "mixed", *, domain: str = "grid") -> None:
        super().reset(seed, group, domain=domain)
        source = self.layout
        rng = np.random.default_rng(67_600_000 + seed)
        bodies = np.arange(CUBE_COUNT)
        if source.group == "blue_down":
            sentinel = rng.choice(bodies[source.faces == 1])
            bodies = bodies[bodies != sentinel]
        elif source.group == "blue_side":
            sentinel = rng.choice(bodies[source.faces >= 2])
            bodies = bodies[bodies != sentinel]
        count = int(rng.integers(1, CUBE_COUNT))
        staged = rng.choice(bodies, count, replace=False)
        slots = rng.choice(CUBE_COUNT, count, replace=False)

        positions = source.positions.copy()
        centers = np.stack([Expert._staging_xy(int(slot)) for slot in slots])
        positions[staged, :2] = centers + rng.uniform(-0.0015, 0.0015, (count, 2))
        positions[staged, 2] = HALF_CUBE + 0.0005
        yaw = rng.uniform(-0.035, 0.035, (count, 1)) * [0, 0, 1]
        staged_rotations = self.goal_rotations[slots] * Rotation.from_rotvec(yaw)
        quaternions = source.rotations.as_quat()
        quaternions[staged] = staged_rotations.as_quat()
        faces = source.faces.copy()
        faces[staged] = 0
        layout = replace(
            source,
            positions=positions,
            rotations=Rotation.from_quat(quaternions),
            faces=faces,
        )

        for attempt in range(40):
            candidate = layout
            arm_seed = seed if attempt == 0 else seed + 68_000_000 + attempt
            if attempt:
                arm = sample_layout(arm_seed, source.group).arm
                candidate = replace(layout, arm=arm, arm_profile="nominal")
            if seed % 2 and candidate.arm_profile != "expanded":
                candidate = self._expanded_arm_pose(candidate, arm_seed)
                if candidate.arm_profile != "expanded":
                    continue
            self.set_layout(candidate, settle_steps=0)
            if self._arm_in_contact():
                continue
            self.set_layout(candidate)
            if not self._arm_in_contact():
                return
        raise RuntimeError(f"Could not find a contact-free partial start for seed {seed}")


def staged_assignments(expert: Expert) -> dict[int, int]:
    return {
        slot: cube
        for slot in range(CUBE_COUNT)
        for cube in range(CUBE_COUNT)
        if expert._staged(cube, slot)
    }


class PartialAssemblyExpert(Expert):
    """Keep already staged cubes in place and finish the remaining task."""

    def run(self) -> bool:
        staged = staged_assignments(self)
        if not 0 < len(staged) < CUBE_COUNT:
            raise ExpertFailure("Expected one to three occupied staging slots")
        remaining = [
            int(cube)
            for cube in np.argsort(self.sim.cube_positions[:, :2] @ PICK_ORDER_DIRECTION)
            if cube not in staged.values()
        ]
        vacant = [slot for slot in range(CUBE_COUNT) if slot not in staged]
        assignments = staged.copy()
        for slot, cube in zip(vacant, remaining, strict=True):
            self._stage(cube, slot)
            assignments[slot] = cube

        self.placed = [assignments[slot] for slot in range(CUBE_COUNT)]
        for slot, cube in enumerate(self.placed):
            if self._staged(cube, slot):
                continue
            if slot in staged:
                raise ExpertFailure("A pre-seated cube moved during placement")
            self._stage(cube, slot)
        if any(not self._staged(cube, slot) for slot, cube in enumerate(self.placed)):
            raise ExpertFailure("A staged cube moved during recovery")
        self._compress()
        self._gripper(OPEN, settle=HOLD_STEPS)
        return self.sim.succeeded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--domain", choices=PLACEMENT_DOMAINS, default="grid")
    parser.add_argument("--group", choices=("mixed", *FACE_NAMES), default="mixed")
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed-offset", type=int)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    offset = SEED_OFFSETS[args.domain] if args.seed_offset is None else args.seed_offset
    collect(
        args.root,
        f"local/diamond-partial-{args.domain}",
        args.group,
        args.episodes,
        seeds("train", offset, 4 * args.episodes),
        workers=args.workers,
        domain=args.domain,
        teacher=PartialAssemblyExpert,
        simulation=PartialStagedSim,
        outcome="partial_assembly",
    )


if __name__ == "__main__":
    main()
